"""News ingestion: yfinance ticker news with Yahoo RSS fallback.

Articles are normalized to a common shape:
    {ticker, title, summary, link, published (ISO date), source}
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import requests

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; CallPutBot/0.1)"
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
    if not value:
        return ""
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%a, %d %b %Y %H:%M:%S %z", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(value, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except ValueError:
            continue
    return value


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


def fetch_news(ticker: str, use_yahoo_rss: bool = True, max_articles: int = 25) -> list[Article]:
    """Fetch and dedupe news for a ticker; newest first."""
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

    articles.sort(key=lambda a: a.published or "", reverse=True)
    return articles[:max_articles]


def articles_to_prompt_payload(articles: list[Article]) -> list[dict]:
    return [asdict(a) for a in articles]