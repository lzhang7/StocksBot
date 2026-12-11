"""Historical backtest harness for the ML leg (news is not backtested —
historical news retrieval is unreliable; the search layer accumulates that
corpus in shadow mode instead).

v2: books. The backtest simulates the book's instrument (equity-long in v1)
and — critically — uses the SAME gate function as the live pipeline
(``fusion.gate``), so backtest and live cannot diverge on entry rules.
The pre-v2 backtest reimplemented a looser gate (p >= 0.5 + threshold/2);
that divergence is gone by construction.

Walk-forward: the model trains on everything before the test window and
only predicts on unseen future dates. Features are strictly causal.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score

from .actions import FLAT
from .books import Book
from .features import FEATURE_COLUMNS, build_features, make_target
from .fusion import FusionState, gate
from .instruments import EquityLong
from .ml_model import _make_magnitude_model, _make_model

log = logging.getLogger(__name__)


@dataclass
class TickerResult:
    ticker: str
    n_test: int = 0
    n_signals: int = 0
    n_trades: int = 0
    hits: int = 0
    total_pnl: float = 0.0
    brier: float | None = None
    auc: float | None = None
    equity_final: float = 0.0
    exits: dict = field(default_factory=dict)   # exit_reason -> count


def _business_day(d: date, n: int) -> date:
    """n trading days after d (weekends skipped; holidays not — the market
    calendar lives in the price history, and a deadline landing on a holiday
    simply resolves at the next tradeable bar)."""
    added = 0
    while added < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            added += 1
    return d


def backtest_ticker(df: pd.DataFrame, book: Book, ticker: str,
                    start_equity: float = 100000.0) -> TickerResult:
    """Walk-forward backtest of one ticker for one book's strategy.

    Entry gate: ``fusion.gate`` — the exact function the live pipeline uses
    (LLM leg neutral: no historical news). Sizing: the book's instrument
    (EquityLong dollar-risk budget). Exits: target hit / deadline / stop —
    the same rules the live resolver applies.
    """
    cfg = book.cfg
    horizon = book.horizon_days
    res = TickerResult(ticker=ticker)

    feats = build_features(df)
    target = make_target(df["Close"], horizon)
    X = feats[FEATURE_COLUMNS]
    valid = target.notna()
    Xv, yv = X[valid], target[valid]
    if len(Xv) < int(cfg.get("ml.min_train_rows", 300)):
        return res

    test_frac = float(cfg.get("ml.test_size", 0.2))
    split = int(len(Xv) * (1 - test_frac))
    pipe = _make_model(int(cfg.get("ml.n_estimators", 400)))
    pipe.fit(Xv.iloc[:split], yv.iloc[:split])
    proba_test = pipe.predict_proba(Xv.iloc[split:])[:, 1]
    y_test = yv.iloc[split:].values
    res.n_test = len(y_test)
    if len(y_test) > 30 and len(np.unique(y_test)) == 2:
        res.brier = round(float(brier_score_loss(y_test, proba_test)), 4)
        res.auc = round(float(roc_auc_score(y_test, proba_test)), 4)

    # Magnitude head (target prices), trained on the same train split.
    mag_pipe = None
    if cfg.get("ml.target_quantile", None) is not None:
        q = min(0.95, max(0.5, float(cfg.get("ml.target_quantile", 0.75))))
        mag_pipe = _make_magnitude_model(int(cfg.get("ml.n_estimators", 400)), q)
        mag_pipe.fit(Xv.iloc[:split],
                     _fwd_ret(Xv.index, df, horizon).iloc[:split].values)

    # Gate state: baseline thresholds from the book config (the live pipeline's
    # *learned* state lives in the ledger and adapts over time; the backtest
    # measures the baseline policy).
    state = FusionState(
        long_threshold=float(cfg.get("fusion.long_threshold", 0.35)),
        short_threshold=float(cfg.get("fusion.short_threshold", -0.35)),
    )
    long_action = "buy" if book.instrument_kind == "equity-long" else FLAT
    instrument = EquityLong(cfg)

    slip_bps = float(cfg.get("execution.equity_slippage_bps", 5.0))
    comm_ps = float(cfg.get("execution.commission_per_share", 0.0))
    frac = float(cfg.get("risk.risk_fraction_per_trade", 0.02))
    stop_fraction = float(cfg.get("risk.stop_fraction", 0.0) or 0.0)

    test_index = Xv.index[split:]
    equity = start_equity
    position = None  # (shares, entry_price, target_price, deadline, stop_price)
    close_map = df["Close"]

    w_ml = max(0.0, float(cfg.get("fusion.w_ml", 0.5)))
    w_llm = max(0.0, float(cfg.get("fusion.w_llm", 0.5)))
    total_w = (w_ml + w_llm) if (w_ml + w_llm) > 0 else 1.0

    for i, dt in enumerate(test_index):
        p = float(proba_test[i])
        spot = float(close_map.loc[dt])

        # --- exit rules (same semantics as the live resolver) ---
        if position is not None:
            shares, entry_price, target_price, deadline, stop_price = position
            exit_reason = None
            if target_price is not None and spot >= target_price:
                exit_reason = "target"
            elif stop_price is not None and spot <= stop_price:
                exit_reason = "stop"
            elif str(dt) >= deadline:
                exit_reason = "deadline"
            if exit_reason:
                pnl = (spot - entry_price) * shares - comm_ps * shares * 2
                equity += pnl
                res.total_pnl += pnl
                res.n_trades += 1
                res.hits += int(pnl > 0)
                res.exits[exit_reason] = res.exits.get(exit_reason, 0) + 1
                position = None

        # --- entry gate: the SHARED live gate function ---
        # combined is computed exactly as fusion.fuse does with the book's
        # weights and a neutral (0.0) LLM leg — no historical news exists.
        if position is None:
            combined = (w_ml * (2.0 * p - 1.0) + w_llm * 0.0) / total_w
            action, _reasons = gate(
                combined=combined,
                ml_prob_up=p,
                llm_normalized=FLAT,
                state=state,
                cfg=cfg,
                long_action=long_action,
                short_action=None,
            )
            if action != FLAT:
                budget = equity * frac
                shares = int(budget // spot) if spot > 0 else 0
                if shares > 0:
                    fill = spot * (1.0 + slip_bps / 10_000.0)
                    target_price = None
                    if mag_pipe is not None:
                        try:
                            fwd = float(mag_pipe.predict(Xv.iloc[[split + i]])[0])
                            if fwd > 0.005:
                                target_price = round(fill * (1.0 + fwd), 2)
                        except Exception:  # noqa: BLE001
                            target_price = None
                    deadline = _business_day(
                        dt.date() if hasattr(dt, "date") else dt, horizon).isoformat()
                    stop_price = (fill * (1.0 - stop_fraction)
                                  if stop_fraction else None)
                    position = (shares, fill, target_price, deadline, stop_price)
                    res.n_signals += 1

    res.equity_final = round(equity, 2)
    return res


def _fwd_ret(index, df: pd.DataFrame, horizon: int) -> pd.Series:
    """Forward return aligned to a labeled index (NaN where future missing)."""
    close = df["Close"].astype(float)
    fwd = close.shift(-horizon)
    return (fwd / close - 1.0).reindex(index)


def run_backtest(books: dict[str, Book], histories: dict[str, pd.DataFrame],
                 start_equity: float = 100000.0) -> list[TickerResult]:
    """Backtest every book over its own universe. Returns one result per
    (book, ticker); ``TickerResult.ticker`` is prefixed with the book name."""
    results: list[TickerResult] = []
    for book in books.values():
        for ticker in book.tickers:
            df = histories.get(ticker)
            if df is None or df.empty:
                log.warning("backtest %s/%s: no data", book.name, ticker)
                continue
            try:
                r = backtest_ticker(df, book, ticker, start_equity)
                r.ticker = f"{book.name}/{ticker}"
                results.append(r)
            except Exception as e:  # noqa: BLE001
                log.error("backtest %s/%s failed: %s", book.name, ticker, e)
                r = TickerResult(ticker=f"{book.name}/{ticker}")
                results.append(r)
    return results