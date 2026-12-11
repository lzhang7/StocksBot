"""Feature engineering for daily OHLCV bars.

All features are computed with strictly backward-looking windows so that
feature rows align with what would have been known at that date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def _macd(close: pd.Series, fast: int = 12, slow: int = 26) -> pd.Series:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    return ema_fast - ema_slow


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature frame (columns = FEATURE_COLUMNS) for ``df``.

    All features are strictly backward-looking, so each row uses only data
    known at that date. The binary label is built separately by
    :func:`make_target`."""
    out = pd.DataFrame(index=df.index)
    close = df["Close"].astype(float)
    vol = df["Volume"].astype(float)

    ret_1 = close.pct_change()
    out["ret_1"] = ret_1
    for w in (2, 3, 5, 10, 21, 63):
        out[f"ret_{w}"] = close.pct_change(w)
    out["vol_5"] = ret_1.rolling(5).std()
    out["vol_21"] = ret_1.rolling(21).std()
    out["vol_ratio"] = out["vol_5"] / out["vol_21"].replace(0, np.nan)
    out["rsi_14"] = _rsi(close)
    macd = _macd(close)
    out["macd"] = macd
    out["macd_norm"] = macd / close
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_norm"] = (macd - signal) / close
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    out["px_vs_sma20"] = close / sma_20 - 1
    out["px_vs_sma50"] = close / sma_50 - 1
    high_20 = df["High"].astype(float).rolling(20).max()
    low_20 = df["Low"].astype(float).rolling(20).min()
    rng = (high_20 - low_20).replace(0, np.nan)
    out["in_range_20"] = (close - low_20) / rng
    vol_mean = vol.rolling(20).mean()
    out["vol_z"] = (vol - vol_mean) / vol.rolling(20).std().replace(0, np.nan)
    out["dow"] = pd.Series(df.index.dayofweek, index=df.index, dtype=float)
    # Distance from 52w high/low
    hh = close.rolling(252, min_periods=60).max()
    ll = close.rolling(252, min_periods=60).min()
    out["vs_52w_high"] = close / hh - 1
    out["vs_52w_low"] = close / ll - 1

    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def make_target(close: pd.Series, horizon_days: int) -> pd.Series:
    """1 if close[t+horizon] > close[t]; NaN for the last `horizon` rows
    (their future close doesn't exist yet, so no label is possible)."""
    fwd = close.shift(-horizon_days)
    target = (fwd > close).astype(float)
    target[fwd.isna()] = np.nan
    return target


FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_21", "ret_63",
    "vol_5", "vol_21", "vol_ratio", "rsi_14", "macd_norm", "macd_hist_norm",
    "px_vs_sma20", "px_vs_sma50", "in_range_20", "vol_z", "dow",
    "vs_52w_high", "vs_52w_low",
]