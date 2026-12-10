"""Historical backtest harness for the ML leg (news is not backtested —
historical news retrieval is unreliable; use shadow mode to build that corpus).

Walk-forward: the model trains on everything before the test window and
only predicts on unseen future dates. Features are strictly causal, so
predictions at date t use only information available at t.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score

from .features import FEATURE_COLUMNS, build_features, make_target
from .ml_model import _make_model
from .options import bs_price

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


def _realized_vol(close: pd.Series, window: int = 21) -> float:
    if len(close) < window + 1:
        return 0.3
    rets = np.asarray(close, dtype=float)[-(window + 1):]
    r = np.diff(np.log(np.maximum(rets, 1e-9)))
    if len(r) < 5:
        return 0.3
    return float(np.std(r, ddof=1) * math.sqrt(252))


def backtest_ticker(df: pd.DataFrame, cfg, ticker: str, risk_per_trade: float,
                    start_equity: float = 100000.0) -> TickerResult:
    horizon = int(cfg.get("ml.horizon_days", 5))
    call_t = float(cfg.get("fusion.call_threshold", 0.35))
    put_t = float(cfg.get("fusion.put_threshold", -0.35))
    min_p = float(cfg.get("fusion.min_ml_probability", 0.55))
    target_dte = int(cfg.get("risk.target_dte", 30))

    feats = build_features(df)
    target = make_target(df["Close"], horizon)
    X = feats[FEATURE_COLUMNS]
    valid = target.notna()
    Xv, yv = X[valid], target[valid]
    if len(Xv) < int(cfg.get("ml.min_train_rows", 300)):
        return TickerResult(ticker, 0)

    test_frac = float(cfg.get("ml.test_size", 0.2))
    split = int(len(Xv) * (1 - test_frac))
    pipe = _make_model(int(cfg.get("ml.n_estimators", 400)))
    pipe.fit(Xv.iloc[:split], yv.iloc[:split])
    proba_test = pipe.predict_proba(Xv.iloc[split:])[:, 1]
    y_test = yv.iloc[split:].values
    slip = float(cfg.get("execution.slippage_per_contract", 0.02))
    res = TickerResult(ticker=ticker, n_test=len(y_test))
    if len(y_test) > 30 and len(np.unique(y_test)) == 2:
        res.brier = round(float(brier_score_loss(y_test, proba_test)), 4)
        res.auc = round(float(roc_auc_score(y_test, proba_test)), 4)

    # Simulate trades over the test window using the test-date index.
    test_index = Xv.index[split:]
    equity = start_equity
    position = None  # (action, strike, entry_date, contracts, entry_premium)
    dates = list(test_index)
    close_map = df["Close"]

    for i, dt in enumerate(dates):
        p = float(proba_test[i])
        # mark-to-market of open position
        if position is not None:
            action, strike, entry_dt, exp_dt, contracts, entry_premium = position
            # Value with time REMAINING to expiration (not time elapsed).
            t_remaining = max(_years_between(dt, exp_dt), 0.0)
            spot = float(close_map.loc[dt])
            iv = _realized_vol(close_map.loc[:dt].tail(63))
            val = bs_price(spot, strike, t_remaining, 0.045, max(iv, 1e-4), action)
            mtm = (val - entry_premium) * 100 * contracts
            # close on expiry or reversal
            expired = dt >= exp_dt
            reversed_sig = (action == "call" and p < 0.5 - 0.1) or \
                           (action == "put" and p > 0.5 + 0.1)
            if expired or reversed_sig:
                pnl = mtm - 2 * float(cfg.get("execution.commission_per_contract", 0.65)) * contracts
                equity += pnl
                res.total_pnl += pnl
                res.n_trades += 1
                res.hits += int(pnl > 0)
                position = None
        # enter new position
        if position is None and len(close_map.loc[:dt]) > 60:
            spot = float(close_map.loc[dt])
            iv = _realized_vol(close_map.loc[:dt].tail(63))
            action = None
            if p - 0.5 >= call_t * 0.5 and p >= min_p:
                action = "call"
            elif (1 - p) - 0.5 >= abs(put_t) * 0.5 and (1 - p) >= min_p:
                action = "put"
            if action:
                strike = round(spot, 2 if spot < 200 else 0)
                exp_dt = dates[min(i + target_dte, len(dates) - 1)]
                t = _years_between(dt, exp_dt)
                # Include slippage so backtest fills match ShadowBroker fills.
                premium = bs_price(spot, strike, max(t, 1 / 365), 0.045, max(iv, 1e-4), action) + slip
                budget = equity * risk_per_trade
                contracts = int(budget // (premium * 100)) if premium > 0 else 0
                if contracts > 0:
                    position = (action, strike, dt, exp_dt, contracts, premium)
                    res.n_signals += 1

    # Settle any position still open at the end of the test window so its
    # P&L is not silently dropped from the results.
    if position is not None:
        action, strike, entry_dt, exp_dt, contracts, entry_premium = position
        last_dt = dates[-1]
        spot = float(close_map.loc[last_dt])
        iv = _realized_vol(close_map.loc[:last_dt].tail(63))
        val = bs_price(spot, strike, max(_years_between(last_dt, exp_dt), 0.0),
                       0.045, max(iv, 1e-4), action)
        pnl = (val - entry_premium) * 100 * contracts \
            - 2 * float(cfg.get("execution.commission_per_contract", 0.65)) * contracts
        equity += pnl
        res.total_pnl += pnl
        res.n_trades += 1
        res.hits += int(pnl > 0)
        position = None

    res.equity_final = round(equity, 2)
    return res


def _years_between(d0, d1) -> float:
    return max((d1 - d0).days, 0) / 365.0


def run_backtest(pipelines_data: dict[str, pd.DataFrame], cfg) -> list[TickerResult]:
    risk = float(cfg.get("risk.risk_fraction_per_trade", 0.02))
    results = []
    for ticker, df in pipelines_data.items():
        try:
            results.append(backtest_ticker(df, cfg, ticker, risk))
        except Exception as e:  # noqa: BLE001
            log.error("backtest failed for %s: %s", ticker, e)
            results.append(TickerResult(ticker, 0))
    return results