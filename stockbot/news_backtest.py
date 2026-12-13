"""News-leg backtest harness (Phase 3A).

Measures the LLM news leg's standalone predictive value against realized
price outcomes, using the keyless Google News RSS historical adapter
(``after:``/``before:`` operators — verified working 2026-12-10, see
NEWS_BACKTEST_EVALUATION.md). No account signups, no keys.

Method (mirrors the live conventions exactly):
  * One window per calendar month, per ticker. The verdict date (``as_of``)
    is the last trading day present in the price history within the window.
  * The SAME ``NewsAnalyst`` prompt/model the live pipeline uses produces the
    verdict (direction is validated against the book's action vocabulary).
  * Outcomes are labelled with the SAME convention as
    ``feedback.resolve_llm_verdicts``: close[t] -> close[t+horizon] trading
    days, ±0.5% dead band -> long | short | flat. Windows whose horizon has
    not yet elapsed are labelled ``pending`` and excluded from hit-rates.
  * A directional verdict is a HIT when its sign matches the realized
    outcome; a realized ``flat`` counts as a miss for a directional verdict
    (the predicted move did not materialize). Flat verdicts are unscored
    and reported separately.

Honest caveats (NEWS_BACKTEST_EVALUATION.md — read before trusting numbers):
  * Google News RSS caps at ~100 items/query. Empirically EVERY month of the
    first 12-month run returned exactly 100 items (2026-12-13 audit), so the
    cap truncates all months, not just busy ones: the corpus is a sample
    biased toward high-volume news, not a census.
  * Headlines only (RSS carries no full text), so the backtest corpus is
    strictly less information than the live path (which also sees yfinance
    summaries). Keep comparisons conservative.
  * No point-in-time guarantee from the provider. The shadow-mode ledger
    corpus remains the PRIMARY validation channel; this harness is a
    historical sanity check, not ground truth.
  * If the verdict stream is single-direction (e.g. every window says 'buy',
    as in the first run), the hit-rate is IDENTICAL to the always-long
    baseline by construction — the comparison carries no information until
    the analyst emits flat/short verdicts. Check the CLI's 'direction mix'
    line before interpreting any hit-rate.
  * Corner case: an empty fetch result is indistinguishable from a feed
    failure (the adapter degrades to [] on every error). Empties are NOT
    cached (see ``_window_articles``), so a transient outage self-heals on
    the next run; a genuinely news-less month re-hits the feed each run
    (acceptable: rare, and the feed caps at ~100 items even for quiet months).
  * Cosmetic: cached Articles carry the search QUERY in their ``ticker``
    field (the adapter's attribution convention), not the symbol — the real
    ticker is passed to the analyst separately.

Transports are injectable (``fetch_fn``/``sleep_fn``) so tests run offline.
Fetched articles are cached under ``data/news_history/<TICKER>/<WINDOW>.json``
so re-runs never re-hit the feed.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .actions import sign_of
from .data_news import Article, fetch_google_news_history

log = logging.getLogger(__name__)


@dataclass
class WindowOutcome:
    ticker: str
    book: str
    window: str              # YYYY-MM
    as_of: str               # verdict date: last trading day in the window
    n_articles: int
    provider: str
    model: str
    direction: str
    conviction: float
    hallucination_flag: int
    realized: str             # long | short | flat | pending
    hit: int | None           # 1 | 0 | None (flat verdict or pending)


def month_windows(months: int, today: date | None = None
                  ) -> list[tuple[str, date, date]]:
    """The last ``months`` calendar months (oldest first), each as
    (label YYYY-MM, first_day, last_day). The current (partial) month is
    included — its ``as_of`` is simply the latest trading day so far."""
    if months < 1:
        raise ValueError("months must be >= 1")
    today = today or date.today()
    idx = today.year * 12 + (today.month - 1)
    out: list[tuple[str, date, date]] = []
    for k in range(idx - months + 1, idx + 1):
        y, m0 = divmod(k, 12)
        first = date(y, m0 + 1, 1)
        last = (date(y, 12, 31) if m0 == 11
                else date(y, m0 + 2, 1) - timedelta(days=1))
        out.append((f"{y:04d}-{m0 + 1:02d}", first, last))
    return out


def label_realized(df: pd.DataFrame, as_of: str, horizon: int) -> str:
    """Realized outcome at the book's horizon, using the exact convention of
    ``feedback.resolve_llm_verdicts`` (verdict-date bar included, ±0.5% band).
    Returns 'pending' when the horizon has not elapsed within the history."""
    idx = df.index.astype(str).str[:10]
    after = df[idx >= as_of]
    if len(after) < horizon + 1:
        return "pending"
    start_px = float(after["Close"].iloc[0])
    end_px = float(after["Close"].iloc[horizon])
    change = (end_px / start_px - 1.0) if start_px else 0.0
    if change > 0.005:
        return "long"
    if change < -0.005:
        return "short"
    return "flat"


def _hit(direction: str, realized: str) -> int | None:
    """1/0 for directional verdicts with a resolved outcome; None when the
    verdict is flat or the outcome is not yet known."""
    s = sign_of(direction)
    if s == 0.0 or realized in ("pending",):
        return None
    r_sign = {"long": 1.0, "short": -1.0}.get(realized, 0.0)
    if r_sign == 0.0:
        return 0          # realized flat: the predicted move did not happen
    return int(s == r_sign)


class NewsHistoryCache:
    """Per-(ticker, window) JSON cache of fetched headlines under
    ``data/news_history/`` — re-runs never re-hit the unofficial feed."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)

    def _path(self, ticker: str, window: str) -> Path:
        safe = ticker.replace("/", "_").replace("^", "_")
        return self.cache_dir / safe / f"{window}.json"

    def get(self, ticker: str, window: str) -> list[Article] | None:
        p = self._path(ticker, window)
        if not p.exists():
            return None
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
            return [Article(**r) for r in rows]
        except (json.JSONDecodeError, TypeError, OSError) as e:
            log.warning("news cache unreadable (%s): %s — refetching", p, e)
            return None

    def put(self, ticker: str, window: str, articles: list[Article]) -> None:
        p = self._path(ticker, window)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps([asdict(a) for a in articles]),
                       encoding="utf-8")
        tmp.replace(p)


def run_news_backtest(pipe, tickers: list[str] | None = None,
                      months: int = 12, sleep_s: float = 2.0,
                      refresh: bool = False,
                      fetch_fn=None, sleep_fn=time.sleep) -> list[WindowOutcome]:
    """Run the news-leg backtest across the configured books.

    ``pipe`` is a :class:`stockbot.pipeline.Pipeline` — the harness reuses
    its books, analyst and Google-query builder so the prompt, vocabulary
    and query construction are IDENTICAL to the live path (no second
    source of truth). ``fetch_fn``/``sleep_fn`` are injectable for tests.
    """
    fetch = fetch_fn or fetch_google_news_history
    ledger = pipe.ledger
    cache = NewsHistoryCache(Path(ledger.path).parent / "news_history")

    outcomes: list[WindowOutcome] = []
    windows = month_windows(months)

    for book in pipe.books.values():
        book_tickers = tickers or book.tickers
        if not book_tickers:
            continue
        vocab = pipe._action_vocab(book)
        for ticker in book_tickers:
            try:
                df = pipe.market.fetch_history(
                    ticker, book.get("market.history_period", "5y"))
            except Exception as e:  # noqa: BLE001
                log.warning("news-backtest %s/%s: no price history (%s)",
                            book.name, ticker, e)
                continue
            idx = df.index.astype(str).str[:10]
            for label, first, last in windows:
                f_s, l_s = first.isoformat(), last.isoformat()
                in_win = (idx >= f_s) & (idx <= l_s)
                if not in_win.any():
                    continue  # no trading days in this window (holiday month?)
                as_of = str(idx[in_win][-1])
                articles = _window_articles(
                    cache, ticker, label, first, last, fetch,
                    refresh=refresh, pipe=pipe, book=book,
                    ticker_q=ticker, sleep_fn=sleep_fn, sleep_s=sleep_s)
                spot = float(df.loc[idx == as_of, "Close"].iloc[0])
                verdict = pipe.analyst.analyze(
                    ticker, articles, spot, book.horizon_days, actions=vocab)
                realized = label_realized(df, as_of, book.horizon_days)
                hit = _hit(verdict.direction, realized)
                outcomes.append(WindowOutcome(
                    ticker=ticker, book=book.name, window=label,
                    as_of=as_of, n_articles=len(articles),
                    provider=verdict.provider, model=verdict.model,
                    direction=verdict.direction,
                    conviction=round(verdict.conviction, 3),
                    hallucination_flag=verdict.hallucination_flag,
                    realized=realized, hit=hit))
                ledger.record_news_backtest(
                    ticker=ticker, book=book.name, window=label,
                    as_of=as_of, n_articles=len(articles),
                    provider=verdict.provider, model=verdict.model,
                    direction=verdict.direction,
                    conviction=verdict.conviction,
                    hallucination_flag=verdict.hallucination_flag,
                    realized=realized, hit=hit)
    return outcomes


def _window_articles(cache: NewsHistoryCache, ticker: str, window: str,
                     first: date, last: date, fetch, *, refresh: bool,
                     pipe, book, ticker_q: str, sleep_fn,
                     sleep_s: float) -> list[Article]:
    """Cache-first fetch of one window's headlines, then a LOCAL date filter
    (data-layer guarantee: the recency/window contract is enforced on parsed
    dates here, never left to the feed or the LLM)."""
    if not refresh:
        cached = cache.get(ticker, window)
        if cached is not None:
            return _filter_window(cached, first, last)
    query = pipe._google_query(book, ticker_q)
    arts = fetch(query, first.isoformat(), last.isoformat())
    if arts:
        cache.put(ticker, window, arts)
    else:
        # Corner case: [] is indistinguishable from a feed failure (the
        # adapter swallows every error into an empty list). Never cache an
        # empty result — a transient outage would otherwise poison this
        # window permanently. Retry on the next run instead.
        log.warning("news-backtest %s/%s: empty fetch — not caching",
                    ticker, window)
    sleep_fn(sleep_s)  # polite pacing of the unofficial feed (every real fetch)
    return _filter_window(arts, first, last)


def _filter_window(articles: list[Article], first: date, last: date
                   ) -> list[Article]:
    """Keep articles whose parsed pubDate falls in [first, last]; unknown
    dates are KEPT (same philosophy as ``apply_recency_window``: a missing
    date must never silently delete a headline — they sort last)."""
    from .data_news import _parse_any_date
    lo = first.isoformat()
    hi = last.isoformat()
    out = []
    for a in articles:
        dt = _parse_any_date(a.published)
        if dt is None:
            out.append(a)
            continue
        d = dt.date().isoformat()
        if lo <= d <= hi:
            out.append(a)
    out.sort(key=lambda a: a.published or "", reverse=True)
    return out


def summarize(outcomes: list[WindowOutcome]) -> dict:
    """Aggregate hit-rates for the CLI report. Scored = directional verdicts
    with a resolved (non-pending) outcome. Also computes the always-long
    baseline over the same scored windows, for an honest comparison."""
    scored = [o for o in outcomes if o.hit is not None]
    directional = [o for o in outcomes
                   if sign_of(o.direction) != 0.0]
    pending = [o for o in outcomes if o.realized == "pending"]
    flat_verdicts = [o for o in outcomes if sign_of(o.direction) == 0.0]
    flagged = [o for o in outcomes if o.hallucination_flag]
    no_news = [o for o in outcomes if o.n_articles == 0]
    # Direction mix of the directional verdicts. If this is a single value,
    # hit_rate == always_long_baseline BY CONSTRUCTION (see module docstring).
    direction_mix: dict[str, int] = {}
    for o in directional:
        direction_mix[o.direction] = direction_mix.get(o.direction, 0) + 1
    n = len(scored)
    hits = sum(o.hit for o in scored)
    baseline = sum(1 for o in scored if o.realized == "long")
    by_ticker: dict[str, dict] = {}
    for o in outcomes:
        t = by_ticker.setdefault(o.ticker, {
            "windows": 0, "scored": 0, "hits": 0, "articles": 0,
            "flagged": 0, "no_news": 0})
        t["windows"] += 1
        t["articles"] += o.n_articles
        t["flagged"] += o.hallucination_flag
        t["no_news"] += int(o.n_articles == 0)
        if o.hit is not None:
            t["scored"] += 1
            t["hits"] += o.hit
    return {
        "windows": len(outcomes),
        "scored": n,
        "hits": hits,
        "hit_rate": (hits / n) if n else None,
        "always_long_baseline": (baseline / n) if n else None,
        "pending": len(pending),
        "flat_verdicts": len(flat_verdicts),
        "directional_verdicts": len(directional),
        "hallucination_flagged": len(flagged),
        "no_news_windows": len(no_news),
        "direction_mix": direction_mix,
        "by_ticker": by_ticker,
    }