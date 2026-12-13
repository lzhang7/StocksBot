"""Historical backtest harness for the ML leg.

The news leg is tracked separately (see ``stockbot/news_backtest.py`` — its
own harness; on hold pending a provider decision, see
NEWS_BACKTEST_EVALUATION.md).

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
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .actions import BUY, FLAT
from .books import Book
from .features import FEATURE_COLUMNS, build_features, make_target
from .fusion import FusionState, gate
from .instruments import EquityLong, _business_days_ahead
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


def _causal_ann_vol(close: pd.Series, window: int = 21) -> pd.Series:
    """Rolling annualized vol per bar, using ONLY data up to that bar
    (matches the live pipeline's trailing-vol sizing input)."""
    rets = close.astype(float).pct_change()
    return rets.rolling(window).std() * np.sqrt(252)


def backtest_ticker(df: pd.DataFrame, book: Book, ticker: str,
                    start_equity: float | None = None) -> TickerResult:
    """Walk-forward backtest of one ticker for one book's strategy.

    Entry gate: ``fusion.gate`` — the exact function the live pipeline uses
    (LLM leg neutral — the news leg is validated separately). Sizing: the
    book's instrument
    (EquityLong dollar-risk budget). Exits: target hit / deadline / stop —
    the same rules the live resolver applies.
    """
    cfg = book.cfg
    horizon = book.horizon_days
    if start_equity is None:
        start_equity = float(cfg.get("risk.starting_equity", 100000.0))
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
    long_action = BUY if book.instrument_kind == "equity-long" else FLAT
    instrument = EquityLong(cfg)
    ann_vol_series = _causal_ann_vol(df["Close"])

    slip_bps = float(cfg.get("execution.equity_slippage_bps", 5.0))
    comm_ps = float(cfg.get("execution.commission_per_share", 0.0))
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
        # weights and a neutral (0.0) LLM leg (news leg is validated
        # separately — see stockbot/news_backtest.py).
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
                # Sizing goes through the SAME instrument the live pipeline
                # uses (dollar budget + inverse-vol scaling + per-order cap),
                # so backtest and live cannot diverge on size either. The
                # trailing vol is causal per test bar (matches live's
                # trailing-window input). NOTE: max_open_positions is a
                # cross-ticker cap; a per-ticker backtest can only enforce
                # max_positions_per_ticker (accepted divergence, documented).
                av = ann_vol_series.get(dt, np.nan)
                size = instrument.size(
                    signal_score=combined, spot=spot, equity=equity,
                    open_positions=0 if position is None else 1,
                    open_for_ticker=0,
                    ann_vol=None if not np.isfinite(av) else float(av))
                if size.shares > 0:
                    fill = spot * (1.0 + slip_bps / 10_000.0)
                    target_price = None
                    if mag_pipe is not None:
                        try:
                            fwd = float(mag_pipe.predict(Xv.iloc[[split + i]])[0])
                            if fwd > 0.005:
                                target_price = round(fill * (1.0 + fwd), 2)
                        except Exception:  # noqa: BLE001
                            target_price = None
                    deadline = _business_days_ahead(
                        horizon, start=dt.date() if hasattr(dt, "date") else dt)
                    stop_price = (fill * (1.0 - stop_fraction)
                                  if stop_fraction else None)
                    position = (size.shares, fill, target_price, deadline, stop_price)
                    res.n_signals += 1

    res.equity_final = round(equity, 2)
    return res


def _fwd_ret(index, df: pd.DataFrame, horizon: int) -> pd.Series:
    """Forward return aligned to a labeled index (NaN where future missing)."""
    close = df["Close"].astype(float)
    fwd = close.shift(-horizon)
    return (fwd / close - 1.0).reindex(index)


def run_backtest(books: dict[str, Book], histories: dict[str, pd.DataFrame],
                 start_equity: float | None = None) -> list[TickerResult]:
    """Backtest every book over its own universe. Returns one result per
    (book, ticker); ``TickerResult.ticker`` is prefixed with the book name.

    Each book is backtested from ITS OWN configured starting equity unless an
    explicit ``start_equity`` override is given.
    """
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