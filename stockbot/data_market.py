"""Market data: daily OHLCV via yfinance with local CSV caching."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


class MarketData:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, ticker: str) -> Path:
        safe = ticker.replace("/", "_").replace("^", "_")
        return self.cache_dir / f"{safe}_daily.csv"

    def fetch_history(self, ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
        """Fetch daily bars; merge with cache so history accumulates locally."""
        import yfinance as yf

        fresh = pd.DataFrame()
        try:
            tk = yf.Ticker(ticker)
            fresh = tk.history(period=period, interval=interval, auto_adjust=True)
        except Exception as e:  # noqa: BLE001
            log.warning("yfinance fetch failed for %s: %s", ticker, e)

        cached = self._load_cache(ticker)
        if fresh is not None and len(fresh):
            fresh.index = pd.to_datetime(fresh.index).tz_localize(None)
            fresh = fresh[OHLCV_COLS].astype(float)
            # yfinance can serve an in-progress/unsettled bar with NaN prices
            # (confirmed on SPY 2026-12-10: Volume present, OHLC NaN). Never
            # cache or return price-less rows — the next fetch replaces them
            # with the settled bar.
            fresh = fresh.dropna(subset=["Close"])
            merged = pd.concat([cached, fresh]) if len(cached) else fresh
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            merged = merged.dropna(subset=["Close"])
            merged.to_csv(self._cache_path(ticker))
            return merged
        if len(cached):
            return cached
        raise RuntimeError(f"No data available for {ticker} (fetch failed and no cache)")

    def _load_cache(self, ticker: str) -> pd.DataFrame:
        p = self._cache_path(ticker)
        if not p.exists():
            return pd.DataFrame(columns=OHLCV_COLS)
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df = df.sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df

    def latest_close(self, ticker: str) -> float:
        df = self.fetch_history(ticker)
        return float(df["Close"].iloc[-1])

    def cached_history(self, ticker: str) -> pd.DataFrame:
        """Read-only cache access — NO network. Used by the dashboard so the
        local page never triggers yfinance fetches on its own."""
        return self._load_cache(ticker)

    def cache_info(self, ticker: str) -> dict:
        """Freshness metadata for the Health view: file mtime, row count and
        the date of the last cached bar."""
        import time as _time
        p = self._cache_path(ticker)
        if not p.exists():
            return {"exists": False, "rows": 0, "last_date": None, "mtime": None}
        st = p.stat()
        rows, last_date = 0, None
        try:
            df = self._load_cache(ticker)
            rows = len(df)
            if rows:
                last_date = str(df.index[-1].date())
        except Exception:  # noqa: BLE001
            pass
        return {"exists": True, "rows": rows, "last_date": last_date,
                "mtime": _time.strftime("%Y-%m-%dT%H:%M:%S",
                                        _time.localtime(st.st_mtime))}