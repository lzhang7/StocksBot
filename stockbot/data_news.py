"""News ingestion: yfinance ticker news with Yahoo RSS fallback.

Articles are normalized to a common shape:
    {ticker, title, summary, link, published (ISO date), source}
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import requests

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; StockBot/0.2)"
_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"


@dataclass
class Article:
    ticker: str
    title: str
    summary: str = ""
    link: str = ""
    published: str = ""  # ISO-8601 when parseable, else raw string
    source: str = ""


def _clean_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "").strip()


def _parse_date(value: str) -> str:
    """Normalize a date string to ISO-8601 UTC.

    Handles the three shapes news sources actually serve: ISO-8601 ("...Z"),
    RFC-822 with numeric offset ("+0000"), and RFC-822 with the literal
    "GMT" zone — which Python's strptime %z does NOT accept (confirmed
    empirically; this was a silent bug that left every Yahoo RSS article
    date unparseable, breaking recency filtering and newest-first sorting).
    """
    if not value:
        return ""
    # RFC-822 with a literal 'GMT' zone: parsedate_to_datetime handles it.
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(value)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError):
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(value, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except ValueError:
            continue
    return value


def _parse_any_date(value: str) -> datetime | None:
    """Best-effort parse of any date shape we've seen in the wild; returns a
    tz-aware UTC datetime, or None when unparseable. Never raises."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        dt = None
    if dt is None:
        try:
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def article_age_days(published: str, now: datetime | None = None) -> float | None:
    """Age of an article in days, or None if the date is unparseable.

    The recency window (owner decision: 7d preferred, 28d fallback) filters
    on this — an unparseable date is treated as UNKNOWN age, never as
    'infinite age', so unknown-date articles are kept (they sort last).
    """
    dt = _parse_any_date(published)
    if dt is None:
        return None
    now = now or datetime.now(timezone.utc)
    return (now - dt).total_seconds() / 86400.0


def fetch_yahoo_rss(ticker: str, timeout: int = 15) -> list[Article]:
    try:
        resp = requests.get(
            _RSS_URL.format(ticker=ticker),
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        out: list[Article] = []
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc = _clean_html(item.findtext("description") or "")
            pub = _parse_date((item.findtext("pubDate") or "").strip())
            source = (item.findtext("{https://finance.yahoo.com/rss}source")
                      or item.findtext("source") or "Yahoo Finance")
            if title:
                out.append(Article(ticker, title, desc, link, pub, source))
        return out
    except Exception as e:  # noqa: BLE001
        log.warning("RSS fetch failed for %s: %s", ticker, e)
        return []


_GOOGLE_NEWS_URL = ("https://news.google.com/rss/search"
                     "?q={query}&hl=en-US&gl=US&ceid=US:en")


def _parse_google_rss(content: bytes, query: str) -> list[Article]:
    """Parse a Google News RSS response into normalized Articles.

    Shared by the live (recency-window) and historical (after:/before:)
    adapters so both get identical normalization — including the GMT-zone
    date fix (bug #16) applied once, not twice.

    Convention (cosmetic, by design): every Article's ``ticker`` field holds
    the search QUERY, not a symbol — it is an attribution tag, and the query
    may be a multi-name/theme expression. Callers that need the real symbol
    keep it separately (the news-backtest harness passes the ticker to the
    analyst as its own argument).
    """
    root = ET.fromstring(content)
    out: list[Article] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = _clean_html(item.findtext("description") or "")
        pub = _parse_date((item.findtext("pubDate") or "").strip())
        source = (item.findtext("{https://news.google.com/rss}source")
                  or item.findtext("source") or "Google News")
        if title:
            out.append(Article(ticker=query, title=title, summary=desc,
                               link=link, published=pub, source=source))
    return out


def fetch_google_news(query: str, timeout: int = 15,
                      recency_days: int | None = None) -> list[Article]:
    """Search-layer adapter (plan §2.3): Google News RSS search, free/no key.

    ``query`` is a search expression (e.g. "Exxon Mobil OR Chevron oil").
    Google News supports date-qualified queries ("when:7d", "after:2026-12-01")
    but the feed is unofficial and can change — so the recency window is ALSO
    enforced locally on parsed dates (data-layer guarantee, not LLM hope).
    Returns Articles tagged with the query as their 'ticker' field so the
    caller can attribute them; failures degrade to an empty list.
    """
    q = query
    if recency_days:
        q = f"{query} when:{min(recency_days, 30)}d"
    try:
        resp = requests.get(_GOOGLE_NEWS_URL.format(query=requests.utils.quote(q)),
                            headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        return _parse_google_rss(resp.content, query)
    except Exception as e:  # noqa: BLE001
        log.warning("Google News fetch failed for %r: %s", query, e)
        return []


def build_history_query(query: str, start: str, end: str) -> str:
    """Date-qualified Google News search expression for a historical window.

    ``after:``/``before:`` operators take YYYY-MM-DD. Verified working keyless
    on 2026-12-10 (NEWS_BACKTEST_EVALUATION.md): a Jan-2024 window returned
    real headlines with correct pubDates. The feed caps at ~100 items/query,
    so busy months truncate — callers must report article volume next to any
    hit-rate (sample bias, not a census).
    """
    return f"{query} after:{start} before:{end}"


def fetch_google_news_history(query: str, start: str, end: str,
                              timeout: int = 20) -> list[Article]:
    """Historical Google News RSS adapter (Phase 3A news-leg backtest).

    Fetches headlines published within [start, end] (ISO dates) for a search
    expression. Unofficial feed: failures degrade to an empty list, and the
    caller should cache + pace requests (the harness sleeps between windows).
    """
    q = build_history_query(query, start, end)
    try:
        resp = requests.get(_GOOGLE_NEWS_URL.format(query=requests.utils.quote(q)),
                            headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        return _parse_google_rss(resp.content, q)
    except Exception as e:  # noqa: BLE001
        log.warning("Google News history fetch failed for %r: %s", q, e)
        return []


def fetch_yfinance_news(ticker: str) -> list[Article]:
    try:
        import yfinance as yf

        news = yf.Ticker(ticker).news or []
        out: list[Article] = []
        for item in news:
            # yfinance news items have changed shape across versions; be defensive.
            content = item.get("content") if isinstance(item.get("content"), dict) else None
            title = item.get("title") or (content or {}).get("title") or ""
            summary = item.get("summary") or item.get("description") or ""
            if not summary and content:
                summary = _clean_html(str(content.get("displayName", "")))
            provider = item.get("provider") or {}
            source = provider.get("displayName", "") if isinstance(provider, dict) else ""
            pub_raw = item.get("pubDate") or item.get("display_time") or ""
            if isinstance(pub_raw, (int, float)):
                try:
                    pub = datetime.fromtimestamp(pub_raw, tz=timezone.utc).isoformat()
                except (OverflowError, OSError, ValueError):
                    pub = ""
            else:
                pub = _parse_date(str(pub_raw))
            link = item.get("link") or ""
            if title:
                out.append(Article(ticker, title, summary, link, pub, source or "yfinance"))
        return out
    except Exception as e:  # noqa: BLE001
        log.warning("yfinance news failed for %s: %s", ticker, e)
        return []


def apply_recency_window(articles: list[Article], recency_days: int | None,
                         fallback_recency_days: int | None,
                         max_articles: int) -> list[Article]:
    """Pure recency filter (owner decision #7): keep articles within
    ``recency_days``; if fewer than ``max_articles`` survive, widen to
    ``fallback_recency_days`` (e.g. 7 -> 28). Articles with unparseable or
    missing dates are treated as UNKNOWN age and always kept (they sort
    last) — never silently dropped, never crashing the fetch.
    """
    ordered = list(articles)
    if recency_days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=recency_days)
        recent = [a for a in ordered
                  if _within(a.published, cutoff)]
        if fallback_recency_days is not None and len(recent) < max_articles:
            cutoff2 = datetime.now(timezone.utc) - timedelta(days=fallback_recency_days)
            recent = [a for a in ordered if _within(a.published, cutoff2)]
        ordered = recent
    # Newest first; unknown-date articles sort last.
    ordered.sort(key=lambda a: a.published or "", reverse=True)
    return ordered[:max_articles]


def _within(published: str, cutoff) -> bool:
    """True when an article is at least as new as ``cutoff``. Unknown dates
    pass (kept, sorted last) — a missing date must never delete a headline."""
    dt = _parse_any_date(published)
    return dt is None or dt >= cutoff


def fetch_news(ticker: str, use_yahoo_rss: bool = True, max_articles: int = 25,
               recency_days: int | None = None,
               fallback_recency_days: int | None = None,
               use_google_news: bool = False,
               google_query: str = "") -> list[Article]:
    """Fetch and dedupe news for a ticker; newest first.

    Recency window (owner decision #7): when ``recency_days`` is set, prefer
    articles within that window; if fewer than ``max_articles`` survive, widen
    to ``fallback_recency_days`` (e.g. 7 -> 28). Articles with unparseable
    dates are kept (they sort last), never silently dropped.
    """
    articles: list[Article] = []
    seen: set[str] = set()

    def _add(batch: list[Article]) -> None:
        for a in batch:
            key = re.sub(r"\W+", "", a.title.lower())[:80]
            if key and key not in seen:
                seen.add(key)
                articles.append(a)

    _add(fetch_yfinance_news(ticker))
    if use_yahoo_rss:
        _add(fetch_yahoo_rss(ticker))
    if use_google_news:
        # Search-layer adapter: query by company name / theme, not just the
        # ticker symbol (symbol letters collide with common words — plan
        # §2.3.1). The caller supplies the query; empty query disables it.
        q = google_query or ticker
        _add(fetch_google_news(q, recency_days=recency_days))

    return apply_recency_window(articles, recency_days,
                                fallback_recency_days, max_articles)


def articles_to_prompt_payload(articles: list[Article]) -> list[dict]:
    return [asdict(a) for a in articles]