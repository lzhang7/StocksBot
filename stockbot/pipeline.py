"""Pipeline orchestration: the daily run cycle (v2 — books).

Order of operations each run, per book:
  1. Fetch fresh market data + news (recency window enforced in the data
     layer, not left to the LLM).
  2. Resolve open positions against latest prices using each position's
     instrument exit rules (equity: target hit / deadline / stop; legacy
     options rows: expiry settlement).
  3. Learning step: label LLM verdicts at their own recorded horizon, adapt
     per-book fusion weights, defend thresholds, retrain ML models when due.
  4. Per ticker: ML probability (+ magnitude head -> target price) ->
     LLM news verdict -> fusion gate -> instrument sizing -> execution
     (shadow by default) -> ledger.
  5. Theme rollup, per-book equity mark-to-market, daily brief.

Books are independent: separate horizons, fusion state, defence thresholds
and model files. Nothing crosses between books (NOTES.md anti-corruption
rule: a book's horizon drives its ML target, LLM prompt and verdict
labelling in lockstep).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .actions import FLAT
from .books import Book, load_books, theme_rollup
from .brokers import make_broker
from .config import Config
from .data_market import MarketData
from .data_news import Article, articles_to_prompt_payload, fetch_news
from .feedback import resolve_llm_verdicts, update_fusion_weights
from .fusion import FusionState, fuse
from .instruments import _business_days_ahead, make_instrument
from .ledger import Ledger
from .ml_model import (ModelBundle, bundle_metrics, predict_forward_return,
                       predict_up_probability, train_ticker_model)
from .news_analyst import NewsAnalyst
from .risk import maybe_defend

log = logging.getLogger(__name__)


@dataclass
class RunReport:
    ts: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    rows: list[dict] = field(default_factory=list)
    equity: float = 0.0
    notes: list[str] = field(default_factory=list)
    themes: list[dict] = field(default_factory=list)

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
        self.books: dict[str, Book] = load_books(cfg)
        self.states: dict[str, FusionState] = {
            name: self._load_state(name) for name in self.books
        }

    # ---------------- state ---------------- #

    def _load_state(self, book: str) -> FusionState:
        """Per-book learned state (ledger keys are '{book}:w_ml' etc.).

        Pre-v2 global keys (w_ml/call_threshold/...) are intentionally NOT
        carried over: they held only baseline values, and per-book state is
        the source of truth now.
        """
        b = self.books[book]
        g = lambda key, default: self.ledger.get_state(f"{book}:{key}", default)  # noqa: E731
        return FusionState(
            w_ml=g("w_ml", float(b.get("fusion.w_ml", 0.5))),
            w_llm=g("w_llm", float(b.get("fusion.w_llm", 0.5))),
            long_threshold=g("long_threshold",
                             float(b.get("fusion.long_threshold", 0.35))),
            short_threshold=g("short_threshold",
                              float(b.get("fusion.short_threshold", -0.35))),
        )

    def _save_state(self, book: str):
        st = self.states[book]
        self.ledger.set_state(f"{book}:w_ml", st.w_ml)
        self.ledger.set_state(f"{book}:w_llm", st.w_llm)
        self.ledger.set_state(f"{book}:long_threshold", st.long_threshold)
        self.ledger.set_state(f"{book}:short_threshold", st.short_threshold)

    # ---------------- helpers ---------------- #

    def _model_path(self, book: str, ticker: str) -> Path:
        # Keyed per book: two books may track the same ticker at different
        # horizons, and models are horizon-specific.
        safe = ticker.replace("/", "_").replace("^", "_")
        return self.models_dir / book / f"{safe}.joblib"

    def _get_or_train_model(self, book: Book, ticker: str,
                            df: pd.DataFrame) -> ModelBundle | None:
        path = self._model_path(book.name, ticker)
        run_count = int(self.ledger.get_state("run_count", 0))
        retrain_every = max(int(book.get("learning.retrain_every", 5)), 1)
        should_train = (not path.exists()
                        or run_count % retrain_every == 0)
        if not should_train and path.exists():
            # Horizon anti-corruption: a bundle trained at a different horizon
            # predicts a different label — never serve it under a new book
            # horizon (e.g. after the owner edits ml.horizon_days in Setup).
            # Pre-stamp bundles (horizon_days None) retrain once, then carry
            # the stamp.
            try:
                saved_horizon = getattr(ModelBundle.load(path), "horizon_days", None)
            except Exception:  # noqa: BLE001
                saved_horizon = None
            if saved_horizon != book.horizon_days:
                log.info("%s/%s: horizon changed (%s -> %s), forcing retrain",
                         book.name, ticker, saved_horizon, book.horizon_days)
                should_train = True
        if should_train:
            bundle = train_ticker_model(df, book.cfg, ticker,
                                        horizon=book.horizon_days)
            if bundle is not None:
                bundle.save(path)
                log.info("%s/%s: model trained (val metrics: %s)",
                         book.name, ticker, bundle.metrics)
                # Audit trail for the Health view's AUC/Brier trend.
                self.ledger.record_model_run(
                    book=book.name, ticker=ticker,
                    horizon_days=book.horizon_days,
                    metrics=bundle_metrics(bundle))
                return bundle
        if path.exists():
            return ModelBundle.load(path)
        return None

    @staticmethod
    def _action_vocab(book: Book) -> tuple[str, ...]:
        """Legal action vocabulary for a book's instrument (owner decision:
        v1 is long-only, so bearish fused signals stay flat, never short)."""
        if book.instrument_kind == "equity-long":
            return ("buy",)
        if book.instrument_kind == "options":
            return ("call", "put")   # Phase 3+ seam
        return (FLAT,)

    def _google_query(self, book: Book, ticker: str) -> str:
        """Search-layer query: owner-supplied company names when present
        (plan §2.3.1 — query by name, not just symbol), plus optional
        theme suffix."""
        names = book.get(f"names.{ticker}", None)
        if isinstance(names, list) and names:
            q = " OR ".join(str(n) for n in names[:4])
        else:
            q = ticker
        suffix = str(book.get("news.google_news_query_suffix", "") or "").strip()
        if suffix:
            q = f"{q} {suffix}"
        return q

    @staticmethod
    def _annualized_vol(df: pd.DataFrame, window: int = 21) -> float | None:
        try:
            close = df["Close"].astype(float).tail(window + 1)
            if len(close) < 8:
                return None
            rets = np.diff(np.log(np.maximum(close.values, 1e-9)))
            if len(rets) < 5:
                return None
            return float(np.std(rets, ddof=1) * np.sqrt(252))
        except Exception:  # noqa: BLE001
            return None

    # ---------------- position resolution ---------------- #

    def _resolve_positions(self, price_histories: dict[str, pd.DataFrame],
                           report: RunReport) -> None:
        """Resolve open positions using each position's instrument exit rules.

        Equity positions: target hit / deadline / stop. Legacy options rows
        (instrument NULL/'options'): expiry-only settlement via BS valuation
        (reversal close remains stubbed, per NOTES.md).
        """
        open_positions = self.ledger.open_positions()
        if not open_positions:
            return

        today = date.today().isoformat()
        for pos in open_positions:
            ticker = pos["ticker"]
            df = price_histories.get(ticker)
            if df is None or df.empty:
                continue
            spot = float(df["Close"].iloc[-1])
            instrument = pos.get("instrument") or ""
            book = self.books.get(pos.get("book") or "")

            if instrument in ("", "options"):
                # Legacy options path: settle at expiry.
                expired = pos["expiration"] is not None and pos["expiration"] <= today
                if not expired:
                    continue
                from .options import estimate_iv_from_history
                iv = estimate_iv_from_history(df["Close"].tail(63))
                exit_premium = self.broker.valuation(
                    spot, pos["strike"], pos["expiration"], iv, pos["action"])
                exit_premium = max(exit_premium, 0.0)
                entry = pos["premium_at_signal"] or 0.0
                pnl = (exit_premium - entry) * 100.0 * (pos["contracts"] or 0)
                comm = float(self.cfg.get("execution.commission_per_contract", 0.65))
                pnl -= comm * (pos["contracts"] or 0) * 2
                exit_reason = "expiry"
                exit_premium_out = exit_premium
                status = "expired"
            else:
                # Equity path: instrument exit rules (target/deadline/stop).
                inst = make_instrument(instrument, book.cfg if book else self.cfg)
                entry = float(pos["premium_at_signal"] or pos["spot_at_signal"] or 0.0)
                shares = int(pos.get("shares") or 0)
                stop_price = None
                frac = float((book.cfg if book else self.cfg).get("risk.stop_fraction", 0.0) or 0.0)
                if frac and entry > 0:
                    stop_price = entry * (1.0 - frac)
                decision = inst.exit_check(
                    spot=spot,
                    target_price=pos.get("target_price"),
                    deadline=pos.get("deadline_date"),
                    stop_price=stop_price,
                    today=today,
                )
                if not decision.exit_:
                    continue
                exit_reason = decision.reason
                pnl = inst.pnl(spot=spot, entry_price=entry, shares=shares)
                comm_ps = float(self.cfg.get("execution.commission_per_share", 0.0) or 0.0)
                pnl -= comm_ps * shares * 2
                exit_premium_out = spot
                status = "resolved"

            change = (spot / pos["spot_at_signal"] - 1.0
                      if pos.get("spot_at_signal") else 0.0)
            outcome = "up" if change > 0.005 else "down" if change < -0.005 else "flat"
            self.ledger.resolve_signal(pos["id"], exit_spot=spot,
                                       exit_premium=exit_premium_out,
                                       outcome_direction=outcome,
                                       pnl=round(pnl, 2), status=status,
                                       exit_reason=exit_reason)
            report.notes.append(
                f"closed {pos.get('book') or '?'} {ticker} {pos['action']} "
                f"pnl=${pnl:,.2f} ({exit_reason})")
            log.info("resolved position #%s %s %s pnl=%.2f (%s)",
                     pos["id"], pos.get("book"), ticker, pnl, exit_reason)

    # ---------------- main cycle ---------------- #

    def run(self, tickers: list[str] | None = None) -> RunReport:
        report = RunReport()
        run_count = int(self.ledger.get_state("run_count", 0)) + 1
        self.ledger.set_state("run_count", run_count)
        report.notes.append(f"run #{run_count}")

        today = time.strftime("%Y-%m-%d")
        total_equity = 0.0
        price_histories: dict[str, pd.DataFrame] = {}

        # Fetch every book's history first (cache is per-ticker, shared).
        for book in self.books.values():
            book_tickers = tickers or book.tickers
            for ticker in book_tickers:
                if ticker in price_histories:
                    continue
                try:
                    price_histories[ticker] = self.market.fetch_history(
                        ticker,
                        period=book.get("market.history_period", "2y"),
                        interval=book.get("market.history_interval", "1d"),
                    )
                except Exception as e:  # noqa: BLE001
                    report.notes.append(f"{ticker}: no data ({e})")
                    log.error("data fetch failed for %s: %s", ticker, e)

        # Position resolution + learning steps span ALL books, so they run
        # once per cycle (not per book): resolution settles any open position
        # regardless of book; verdict labelling keys off each verdict's own
        # horizon column; the weight update groups resolved trades by book
        # internally and advances a single global high-water mark.
        self._resolve_positions(price_histories, report)
        resolve_llm_verdicts(self.ledger, price_histories)
        update_fusion_weights(self.ledger, self.states, self.cfg)

        for book in self.books.values():
            book_tickers = tickers or book.tickers
            if not book_tickers:
                report.notes.append(f"book {book.name}: empty universe")
                continue

            # 2) per-book defence: rolling hit-rate is scoped to THIS book
            #    (one bad book must not widen another book's thresholds).
            hitrate = self.ledger.rolling_hitrate(
                int(book.get("risk.hitrate_window", 40)), book=book.name)
            maybe_defend(self.states[book.name], book.cfg, hitrate)
            self._save_state(book.name)

            # 4) per-ticker signal generation
            instrument = make_instrument(book.instrument_kind, book.cfg)
            actions_vocab = self._action_vocab(book)
            open_positions = [p for p in self.ledger.open_positions()
                              if (p.get("book") or "options_v1") == book.name]
            open_per_ticker: dict[str, int] = {}
            for p in open_positions:
                open_per_ticker[p["ticker"]] = open_per_ticker.get(p["ticker"], 0) + 1
            open_count = len(open_positions)
            equity = self.ledger.latest_equity(
                float(book.get("risk.starting_equity", 1e5)), book=book.name)

            fused_by_ticker: dict[str, float] = {}
            action_by_ticker: dict[str, str] = {}

            for ticker in book_tickers:
                df = price_histories.get(ticker)
                row = {"ticker": ticker, "book": book.name}
                if df is None or df.empty:
                    report.add(**row, status="no-data")
                    continue
                spot = float(df["Close"].iloc[-1])

                # --- classical ML (direction + magnitude) ---
                bundle = self._get_or_train_model(book, ticker, df)
                if bundle is None:
                    report.add(**row, status="insufficient-history")
                    continue
                ml_prob, _ = predict_up_probability(bundle, df)
                row["ml_p_up"] = round(ml_prob, 3)

                target_price = None
                if bundle.magnitude is not None:
                    fwd_ret = predict_forward_return(bundle.magnitude, df)
                    if fwd_ret > 0.005:
                        target_price = round(spot * (1.0 + fwd_ret), 2)
                row["target_price"] = target_price

                # --- LLM news reasoning (recency window in the data layer) ---
                articles: list[Article] = fetch_news(
                    ticker,
                    use_yahoo_rss=bool(book.get("news.use_yahoo_rss", True)),
                    max_articles=int(book.get("news.max_articles_per_ticker", 25)),
                    recency_days=book.get("news.recency_days", None),
                    fallback_recency_days=book.get("news.fallback_recency_days", None),
                    use_google_news=bool(book.get("news.use_google_news", False)),
                    google_query=self._google_query(book, ticker),
                )
                verdict = self.analyst.analyze(ticker, articles, spot,
                                              book.horizon_days,
                                              actions=actions_vocab)
                if not self.ledger.has_verdict_today(ticker, today, book=book.name):
                    self.ledger.record_verdict(
                        verdict, articles_to_prompt_payload(articles),
                        book=book.name, horizon_days=book.horizon_days,
                        cited_urls=verdict.cited_urls,
                        hallucination_flag=verdict.hallucination_flag)
                row.update(llm_direction=verdict.direction,
                           llm_conviction=round(verdict.conviction, 3),
                           llm_causal_chain=verdict.causal_chain,
                           llm_hallucination=verdict.hallucination_flag,
                           llm_provider=verdict.provider,
                           n_articles=len(articles))

                # --- fusion (shared gate: same function the backtest uses) ---
                signal = fuse(ticker, ml_prob, verdict.score, verdict.direction,
                             verdict.conviction, self.states[book.name], book.cfg,
                             long_action=actions_vocab[0],
                             short_action=actions_vocab[1] if len(actions_vocab) > 1 else None)
                row.update(combined=round(signal.combined, 3), action=signal.action,
                           reasons="; ".join(signal.reasons))
                if signal.action != FLAT:
                    fused_by_ticker[ticker] = signal.combined
                    action_by_ticker[ticker] = signal.action

                # --- risk + execution ---
                veto_reason = ""
                if signal.action == FLAT:
                    veto_reason = "no trade"
                if signal.action != FLAT:
                    ann_vol = self._annualized_vol(df)
                    size = instrument.size(
                        signal_score=signal.combined, spot=spot, equity=equity,
                        open_positions=open_count,
                        open_for_ticker=open_per_ticker.get(ticker, 0),
                        ann_vol=ann_vol)
                    if size.shares > 0:
                        fill = self.broker.execute_equity(
                            ticker, signal.action, size.shares, spot)
                        shares = fill.contracts  # Fill.contracts carries share count
                        deadline = _business_days_ahead(book.horizon_days)
                        open_per_ticker[ticker] = open_per_ticker.get(ticker, 0) + 1
                        open_count += 1
                        row.update(shares=shares, entry=fill.fill_price,
                                   deadline=deadline)
                        self.ledger.record_signal(
                            ticker=ticker, action=signal.action, status="open",
                            ml_prob_up=ml_prob, ml_score=signal.ml_score,
                            llm_score=signal.llm_score,
                            llm_direction=verdict.direction,
                            llm_conviction=verdict.conviction,
                            combined=signal.combined, contracts=0,
                            spot=spot, premium=fill.fill_price,
                            mode=self.broker.mode, notes=size.reason,
                            book=book.name, instrument=instrument.kind,
                            shares=shares, entry_date=today,
                            target_price=target_price, deadline_date=deadline)
                        report.notes.append(
                            f"OPEN {book.name} {ticker} {signal.action} x{shares} "
                            f"@ ${fill.fill_price:.2f} target={target_price} "
                            f"deadline={deadline}")
                    else:
                        veto_reason = size.reason
                if veto_reason:
                    row["vetoed"] = veto_reason
                    self.ledger.record_signal(
                        ticker=ticker, action=signal.action, status="vetoed",
                        ml_prob_up=ml_prob, ml_score=signal.ml_score,
                        llm_score=signal.llm_score,
                        llm_direction=verdict.direction,
                        llm_conviction=verdict.conviction,
                        combined=signal.combined, contracts=0,
                        mode=self.broker.mode, notes=veto_reason,
                        book=book.name, instrument=book.instrument_kind)
                row["status"] = "ok"
                report.add(**row)

            # 5) theme rollup + per-book equity
            rollup = theme_rollup(book, fused_by_ticker, action_by_ticker)
            report.themes.extend([dict(r, book=book.name) for r in rollup])
            equity = self._mark_equity(price_histories, book.name)
            self.ledger.record_equity(equity, book=book.name)
            report.rows.append({"book": book.name, "equity": equity,
                                "status": "book"})
            total_equity += equity

        report.equity = total_equity
        return report

    # ---------------- equity marking ---------------- #

    def _mark_equity(self, price_histories: dict[str, pd.DataFrame],
                     book_name: str) -> float:
        book = self.books[book_name]
        base = float(book.get("risk.starting_equity", 1e5))
        stats = self.ledger.lifetime_stats(book=book_name)
        realized = float(stats.get("total_pnl") or 0.0)
        open_pnl = 0.0
        for pos in self.ledger.open_positions():
            if (pos.get("book") or "options_v1") != book_name:
                continue
            df = price_histories.get(pos["ticker"])
            if df is None or df.empty:
                continue
            spot = float(df["Close"].iloc[-1])
            instrument = pos.get("instrument") or ""
            if instrument in ("", "options"):
                from .options import estimate_iv_from_history
                iv = estimate_iv_from_history(df["Close"].tail(63))
                val = self.broker.valuation(spot, pos["strike"], pos["expiration"],
                                            iv, pos["action"])
                open_pnl += (val - (pos["premium_at_signal"] or 0.0)) * 100 * (pos["contracts"] or 0)
            else:
                inst = make_instrument(instrument, book.cfg)
                entry = float(pos["premium_at_signal"] or pos["spot_at_signal"] or 0.0)
                shares = int(pos.get("shares") or 0)
                open_pnl += inst.pnl(spot=spot, entry_price=entry, shares=shares)
        return base + realized + open_pnl


def format_report(report: RunReport) -> str:
    lines = [f"=== Run {report.ts} | equity ${report.equity:,.2f} ==="]
    for r in report.rows:
        if r.get("status") == "book":
            lines.append(f"  [book {r['book']}] equity ${r['equity']:,.2f}")
            continue
        if r.get("status") != "ok":
            lines.append(f"  {r.get('book', '?')}/{r['ticker']}: {r.get('status')}")
            continue
        extra = ""
        if r.get("shares"):
            extra = (f" x{r['shares']} @ ${r.get('entry', 0):.2f} "
                     f"target={r.get('target_price')} deadline={r.get('deadline')}")
        line = (f"  {r.get('book', '?')}/{r['ticker']}: p(up)={r.get('ml_p_up')} "
                f"llm={r.get('llm_direction')} combined={r.get('combined')} "
                f"-> {r.get('action')}{extra}")
        if r.get("vetoed"):
            line += f" | vetoed: {r['vetoed']}"
        lines.append(line)
    for t in report.themes:
        lines.append(f"  ~ theme[{t['book']}] {t['theme']}: "
                     f"median={t['median_score']:+.3f} "
                     f"bullish={t['n_bullish']}/{t['n_scored']}"
                     + (" UNANIMOUS" if t["unanimous_bullish"] else ""))
    for n in report.notes:
        lines.append(f"  * {n}")
    return "\n".join(lines)