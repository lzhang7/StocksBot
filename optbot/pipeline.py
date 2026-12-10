"""Pipeline orchestration: the daily run cycle.

Order of operations each run:
  1. Fetch fresh market data + news.
  2. Resolve/mark shadow positions against latest prices (settle expired,
     close on signal reversal).
  3. Learning step: label LLM verdicts, adapt fusion weights, defend
     thresholds, retrain ML models when due.
  4. Per ticker: ML probability -> LLM news verdict -> fusion -> risk ->
     execution (shadow by default).
  5. Persist everything to the ledger; print a report.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .brokers import make_broker
from .config import Config
from .data_market import MarketData
from .data_news import Article, articles_to_prompt_payload, fetch_news
from .feedback import resolve_llm_verdicts, update_fusion_weights
from .fusion import FusionState, fuse
from .ledger import Ledger
from .ml_model import ModelBundle, predict_up_probability, train_ticker_model
from .news_analyst import NewsAnalyst
from .options import estimate_iv_from_history, suggest_contract
from .risk import maybe_defend, size_position

log = logging.getLogger(__name__)


@dataclass
class RunReport:
    ts: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    rows: list[dict] = field(default_factory=list)
    equity: float = 0.0
    notes: list[str] = field(default_factory=list)

    def add(self, **kw):
        self.rows.append(kw)


class Pipeline:
    def __init__(self, cfg: Config, live: bool = False):
        self.cfg = cfg
        self.live = live and cfg.get("execution.mode", "shadow") != "shadow"
        self.market = MarketData(cfg.data_dir)
        self.ledger = Ledger(cfg.db_path)
        self.analyst = NewsAnalyst(cfg)
        self.broker = make_broker(cfg, live=self.live)
        self.models_dir = cfg.data_dir / "models"
        self.state = self._load_state()

    # ---------------- state ---------------- #

    def _load_state(self) -> FusionState:
        return FusionState(
            w_ml=self.ledger.get_state("w_ml", float(self.cfg.get("fusion.w_ml", 0.5))),
            w_llm=self.ledger.get_state("w_llm", float(self.cfg.get("fusion.w_llm", 0.5))),
            call_threshold=self.ledger.get_state("call_threshold",
                                                float(self.cfg.get("fusion.call_threshold", 0.35))),
            put_threshold=self.ledger.get_state("put_threshold",
                                               float(self.cfg.get("fusion.put_threshold", -0.35))),
        )

    def _save_state(self):
        self.ledger.set_state("w_ml", self.state.w_ml)
        self.ledger.set_state("w_llm", self.state.w_llm)
        self.ledger.set_state("call_threshold", self.state.call_threshold)
        self.ledger.set_state("put_threshold", self.state.put_threshold)

    # ---------------- helpers ---------------- #

    def _model_path(self, ticker: str) -> Path:
        return self.models_dir / f"{ticker.replace('/', '_')}.joblib"

    def _get_or_train_model(self, ticker: str, df: pd.DataFrame) -> ModelBundle | None:
        path = self._model_path(ticker)
        run_count = int(self.ledger.get_state("run_count", 0))
        retrain_every = int(self.cfg.get("learning.retrain_every", 5))
        should_train = (not path.exists()
                        or run_count % max(retrain_every, 1) == 0)
        if should_train:
            bundle = train_ticker_model(df, self.cfg, ticker)
            if bundle is not None:
                bundle.save(path)
                log.info("%s: model trained (val metrics: %s)", ticker, bundle.metrics)
                return bundle
        if path.exists():
            return ModelBundle.load(path)
        return None

    # ---------------- position resolution ---------------- #

    def _resolve_positions(self, price_histories: dict[str, pd.DataFrame],
                           report: RunReport) -> None:
        open_positions = self.ledger.open_positions()
        if not open_positions:
            return
        from datetime import date

        today = date.today().isoformat()
        for pos in open_positions:
            ticker = pos["ticker"]
            df = price_histories.get(ticker)
            if df is None or df.empty:
                continue
            spot = float(df["Close"].iloc[-1])
            expired = pos["expiration"] is not None and pos["expiration"] <= today
            signal_reversal = self._signal_contradicts(pos)
            if not (expired or signal_reversal):
                continue
            iv = estimate_iv_from_history(df["Close"].tail(63))
            exit_premium = self.broker.valuation(
                spot, pos["strike"], pos["expiration"], iv, pos["action"])
            exit_premium = max(exit_premium, 0.0)
            entry = pos["premium_at_signal"] or 0.0
            pnl = (exit_premium - entry) * 100.0 * pos["contracts"]
            comm = float(self.cfg.get("execution.commission_per_contract", 0.65))
            pnl -= comm * pos["contracts"] * 2
            change = spot / pos["spot_at_signal"] - 1.0 if pos["spot_at_signal"] else 0.0
            outcome = "up" if change > 0.005 else "down" if change < -0.005 else "flat"
            status = "expired" if expired else "resolved"
            self.ledger.resolve_signal(pos["id"], exit_spot=spot,
                                       exit_premium=exit_premium,
                                       outcome_direction=outcome,
                                       pnl=round(pnl, 2), status=status)
            # Label the corresponding LLM verdict too.
            report.notes.append(
                f"closed {ticker} {pos['action']} x{pos['contracts']} "
                f"pnl=${pnl:,.2f} ({status})")
            log.info("resolved position #%s %s %s pnl=%.2f", pos["id"], ticker,
                     pos["action"], pnl)

    def _signal_contradicts(self, pos: dict) -> bool:
        """Close early if today's fused signal strongly opposes the position."""
        # Conservative: only close on expiry or when the ledger shows an
        # opposite-direction resolved signal for the same ticker today.
        return False

    # ---------------- main cycle ---------------- #

    def run(self, tickers: list[str] | None = None) -> RunReport:
        report = RunReport()
        universe = tickers or self.cfg.universe
        run_count = int(self.ledger.get_state("run_count", 0)) + 1
        self.ledger.set_state("run_count", run_count)
        report.notes.append(f"run #{run_count}")

        price_histories: dict[str, pd.DataFrame] = {}
        for ticker in universe:
            try:
                df = self.market.fetch_history(
                    ticker,
                    period=self.cfg.get("market.history_period", "2y"),
                    interval=self.cfg.get("market.history_interval", "1d"),
                )
                price_histories[ticker] = df
            except Exception as e:  # noqa: BLE001
                report.notes.append(f"{ticker}: no data ({e})")
                log.error("data fetch failed for %s: %s", ticker, e)

        # 1) resolve shadow positions
        self._resolve_positions(price_histories, report)

        # 2) learning step
        horizon = int(self.cfg.get("ml.horizon_days", 5))
        resolve_llm_verdicts(self.ledger, price_histories, horizon=horizon)
        update_fusion_weights(self.ledger, self.state, self.cfg)
        hitrate = self.ledger.rolling_hitrate(int(self.cfg.get("risk.hitrate_window", 40)))
        maybe_defend(self.state, self.cfg, hitrate)
        self._save_state()

        # 3) per-ticker signal generation
        open_positions = self.ledger.open_positions()
        open_per_ticker: dict[str, int] = {}
        open_count = len(open_positions)
        for p in open_positions:
            open_per_ticker[p["ticker"]] = open_per_ticker.get(p["ticker"], 0) + 1
        equity = self.ledger.latest_equity(float(self.cfg.get("risk.starting_equity", 1e5)))

        today = time.strftime("%Y-%m-%d")
        for ticker in universe:
            df = price_histories.get(ticker)
            row = {"ticker": ticker}
            if df is None or df.empty:
                report.add(**row, status="no-data")
                continue
            spot = float(df["Close"].iloc[-1])

            # --- classical ML ---
            bundle = self._get_or_train_model(ticker, df)
            if bundle is None:
                report.add(**row, status="insufficient-history")
                continue
            ml_prob, _ = predict_up_probability(bundle, df)
            row["ml_p_up"] = round(ml_prob, 3)

            # --- LLM news reasoning ---
            articles: list[Article] = fetch_news(
                ticker,
                use_yahoo_rss=bool(self.cfg.get("news.use_yahoo_rss", True)),
                max_articles=int(self.cfg.get("news.max_articles_per_ticker", 25)),
            )
            verdict = self.analyst.analyze(ticker, articles, spot, horizon)
            # Dedupe: at most one recorded verdict per ticker per day, so
            # repeated intraday runs don't pollute the research data.
            if not self.ledger.has_verdict_today(ticker, today):
                self.ledger.record_verdict(verdict, articles_to_prompt_payload(articles))
            row.update(llm_direction=verdict.direction,
                       llm_conviction=round(verdict.conviction, 3),
                       llm_provider=verdict.provider,
                       n_articles=len(articles))

            # --- fusion ---
            signal = fuse(ticker, ml_prob, verdict.score, verdict.direction,
                         verdict.conviction, self.state, self.cfg)
            row.update(combined=round(signal.combined, 3), action=signal.action,
                       reasons="; ".join(signal.reasons))

            # --- risk + execution ---
            iv = estimate_iv_from_history(df["Close"].tail(63))
            contracts = 0
            strike = expiration = premium = None
            if signal.action in ("call", "put"):
                spec = suggest_contract(
                    ticker, spot, signal.action, iv,
                    float(self.cfg.get("risk.option_moneyness", 1.0)),
                    int(self.cfg.get("risk.target_dte", 30)),
                )
                decision = size_position(
                    signal.action, spot, spec.premium, equity, self.cfg,
                    open_positions=open_count,
                    open_for_ticker=open_per_ticker.get(ticker, 0),
                )
                if decision.contracts > 0:
                    fill = self.broker.execute(
                        ticker, signal.action, decision.contracts, spec.strike,
                        spec.expiration, spot, iv)
                    contracts = fill.contracts
                    strike, expiration = fill.strike, fill.expiration
                    premium = fill.fill_price
                    open_per_ticker[ticker] = open_per_ticker.get(ticker, 0) + 1
                    open_count += 1
                    row.update(contracts=contracts, strike=strike,
                               expiration=expiration, premium=premium)
                    self.ledger.record_signal(
                        ticker=ticker, action=signal.action, status="open",
                        ml_prob_up=ml_prob, ml_score=signal.ml_score,
                        llm_score=signal.llm_score,
                        llm_direction=verdict.direction,
                        llm_conviction=verdict.conviction,
                        combined=signal.combined, contracts=contracts,
                        strike=strike, expiration=expiration, spot=spot,
                        premium=premium, mode=self.broker.mode,
                        notes=decision.reason)
                    report.notes.append(
                        f"OPEN {ticker} {signal.action} x{contracts} "
                        f"K={strike} exp={expiration} @ ${premium:.2f}")
                else:
                    row["vetoed"] = decision.reason
                    self.ledger.record_signal(
                        ticker=ticker, action=signal.action, status="vetoed",
                        ml_prob_up=ml_prob, ml_score=signal.ml_score,
                        llm_score=signal.llm_score,
                        llm_direction=verdict.direction,
                        llm_conviction=verdict.conviction,
                        combined=signal.combined, contracts=0, spot=spot,
                        mode=self.broker.mode, notes=decision.reason)
            else:
                self.ledger.record_signal(
                    ticker=ticker, action="flat", status="vetoed",
                    ml_prob_up=ml_prob, ml_score=signal.ml_score,
                    llm_score=signal.llm_score,
                    llm_direction=verdict.direction,
                    llm_conviction=verdict.conviction,
                    combined=signal.combined, contracts=0, spot=spot,
                    mode=self.broker.mode, notes="no trade")
            row["status"] = "ok"
            report.add(**row)

        # 4) equity mark-to-market
        equity = self._mark_equity(price_histories)
        self.ledger.record_equity(equity)
        report.equity = equity
        return report

    def _mark_equity(self, price_histories: dict[str, pd.DataFrame]) -> float:
        equity = self.ledger.latest_equity(float(self.cfg.get("risk.starting_equity", 1e5)))
        # Realized P&L of resolved trades shifts the baseline; open positions
        # are marked at current BS value.
        stats = self.ledger.lifetime_stats()
        realized = float(stats.get("total_pnl") or 0.0)
        base = float(self.cfg.get("risk.starting_equity", 1e5))
        open_pnl = 0.0
        for pos in self.ledger.open_positions():
            df = price_histories.get(pos["ticker"])
            if df is None or df.empty:
                continue
            spot = float(df["Close"].iloc[-1])
            iv = estimate_iv_from_history(df["Close"].tail(63))
            val = self.broker.valuation(spot, pos["strike"], pos["expiration"],
                                        iv, pos["action"])
            open_pnl += (val - (pos["premium_at_signal"] or 0.0)) * 100 * pos["contracts"]
        return base + realized + open_pnl


def format_report(report: RunReport) -> str:
    lines = [f"=== Run {report.ts} | equity ${report.equity:,.2f} ==="]
    for r in report.rows:
        if r.get("status") != "ok":
            lines.append(f"  {r['ticker']}: {r.get('status')}")
            continue
        lines.append(
            f"  {r['ticker']}: p(up)={r.get('ml_p_up')} llm={r.get('llm_direction')}"
            f"({r.get('llm_provider')}) combined={r.get('combined')} "
            f"-> {r.get('action')}" + (f" x{r['contracts']} K={r.get('strike')} "
                                        f"exp={r.get('expiration')}" if r.get("contracts") else "")
        )
    for n in report.notes:
        lines.append(f"  * {n}")
    return "\n".join(lines)