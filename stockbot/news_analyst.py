"""LLM reasoning layer: reads the news flow for a ticker and produces a
structured verdict (direction, conviction, causal chain, cited sources).

Providers:
  * openai-compatible chat completions (OpenAI, LM Studio, Ollama, vLLM, ...)
  * deterministic keyword heuristic fallback when no API key is available,
    so the pipeline always produces a verdict.

v2: the prompt is book-aware — the action vocabulary (buy/flat for equity
books, call/put/flat for options books) and the horizon come from config,
not hardcoded options language. Verdicts carry a causal chain and cited
URLs; cited URLs are checked against the fetched article set and flagged
as hallucinations when they don't match (plan §2.3.5).
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import requests

from .actions import normalize_direction
from .data_news import Article, USER_AGENT

log = logging.getLogger(__name__)

# Book-aware system prompt. {actions} is the legal direction vocabulary for
# the book ("buy or flat" for equity-long; "call, put or flat" for options).
SYSTEM_PROMPT = """You are a disciplined equity research analyst. You will receive
recent news about one security (headlines with their age in days), plus a small
amount of market context. Reason about how the news should affect the underlying
over the next {horizon_text}, and decide whether the position should be {actions}.

Rules:
- Be skeptical: priced-in news, one-off events and clickbait deserve low conviction.
- Direction must be one of: {actions}.
- conviction is your probability the directional view is correct, 0.5-1.0
  (use 0.5 when flat).
- Build an explicit causal chain for your view, e.g.
  "Iran conflict -> supply risk -> crude up -> energy equities up".
- Cite ONLY the numbered articles provided. If you cite a source that is not
  in the provided list, your verdict is flagged as a hallucination.

Respond with STRICT JSON only, matching this schema:
{{"direction": "{actions_json}", "conviction": 0.0, "sentiment_score": -1.0,
 "causal_chain": "...", "cited_articles": [1, 2], "cited_urls": ["..."],
 "catalysts": ["..."], "risks": ["..."], "reasoning": "..."}}

sentiment_score is in [-1, 1]: net expected directional pressure from the news.
cited_articles are the 1-based numbers of the articles driving your view.
"""

USER_TEMPLATE = """Ticker: {ticker}
Current price: {spot}
Assumed horizon: {horizon_days} trading days (~{horizon_text})
News articles (newest first, with age in days):
{articles_block}

Respond with the JSON object only."""


def _horizon_text(horizon_days: int) -> str:
    """Human-readable horizon for the prompt ('~1 month', '~2 months', ...)."""
    months = horizon_days / 21.0
    if months < 0.75:
        return f"~{horizon_days} trading days"
    if months < 1.5:
        return "~1 month"
    return f"~{round(months)} months"


@dataclass
class NewsVerdict:
    ticker: str
    direction: str                 # book vocabulary: buy | flat | (call | put)
    conviction: float              # 0.5 - 1.0
    sentiment_score: float         # -1..1
    causal_chain: str = ""
    cited_articles: list[int] = field(default_factory=list)
    cited_urls: list[str] = field(default_factory=list)
    catalysts: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    reasoning: str = ""
    provider: str = "heuristic"
    model: str = ""
    raw: str = ""
    hallucination_flag: int = 0    # 1 = cited something not in the fetched set

    @property
    def score(self) -> float:
        """Signed score in [-1, 1] used by the fusion engine."""
        sign = {"buy": 1.0, "call": 1.0, "sell": -1.0, "put": -1.0}.get(
            self.direction, 0.0)
        if sign == 0.0:
            return 0.0
        return sign * abs(self.sentiment_score) * self.conviction_weight

    @property
    def conviction_weight(self) -> float:
        return max(0.0, min(1.0, (self.conviction - 0.5) * 2.0))


def _articles_block(articles: list[Article], max_articles: int) -> str:
    """Numbered article list WITH ages in days (owner decision: the LLM sees
    news age relative to today for dissemination weighting)."""
    now = datetime.now(timezone.utc)
    lines = []
    for i, a in enumerate(articles[:max_articles]):
        date = (a.published or "")[:10]
        age = ""
        if a.published:
            try:
                dt = datetime.fromisoformat(a.published)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age = f", {(now - dt).days}d ago"
            except ValueError:
                age = ", date unknown"
        summary = (a.summary or "")[:300]
        link = f" <{a.link}>" if a.link else ""
        lines.append(f"[{i + 1}] ({date}{age}) {a.title}{link}"
                     + (f" — {summary}" if summary else ""))
    return "\n".join(lines) if lines else "(no news retrieved)"


class NewsAnalyst:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = cfg.get("llm.model", "") or ""
        self.temperature = float(cfg.get("llm.temperature", 0.2))
        self.max_articles = int(cfg.get("llm.max_articles", 12))
        self.timeout = int(cfg.get("llm.timeout_s", 60))
        self.json_mode = bool(cfg.get("llm.json_mode", False))
        self.fallback_ok = bool(cfg.get("llm.fallback_heuristic", True))
        self._client = None
        self._resolved_model: str | None = None

    # ------------------------------------------------------------------ #

    def analyze(self, ticker: str, articles: list[Article], spot: float,
                horizon_days: int, actions: tuple[str, ...] = ("buy", "flat"),
                ) -> NewsVerdict:
        """Produce a verdict for one ticker.

        ``actions`` is the book's legal direction vocabulary (e.g.
        ("buy", "flat") for equity-long books). The prompt, parsing and
        validation all key off it — vocabulary never leaks between books.
        """
        if not articles:
            return NewsVerdict(ticker, "flat", 0.5, 0.0, provider="no-news")
        try:
            verdict = self._analyze_llm(ticker, articles, spot, horizon_days, actions)
        except Exception as e:  # noqa: BLE001
            log.warning("LLM analysis failed for %s: %s", ticker, e)
            if self.fallback_ok:
                verdict = self._analyze_heuristic(ticker, articles)
            else:
                raise
        self._check_citations(verdict, articles)
        return verdict

    @staticmethod
    def _check_citations(verdict: NewsVerdict, articles: list[Article]) -> None:
        """Hallucination guard (plan §2.3.5): every cited URL must appear in
        the actually-fetched article set; cited article numbers must be in
        range. Mutates verdict.hallucination_flag."""
        fetched_urls = {a.link for a in articles if a.link}
        bad_urls = [u for u in verdict.cited_urls if u and u not in fetched_urls]
        bad_nums = [n for n in verdict.cited_articles
                    if not isinstance(n, int) or n < 1 or n > len(articles)]
        if bad_urls or bad_nums:
            verdict.hallucination_flag = 1
            log.warning("hallucination flag for %s: %d unknown URL(s), %d bad article ref(s)",
                        verdict.ticker, len(bad_urls), len(bad_nums))

    # ------------------------------------------------------------------ #

    def _resolve_api_key(self) -> str | None:
        env_name = self.cfg.get("llm.api_key_env", "") or ""
        if env_name:
            key = os.environ.get(env_name, "")
            if key:
                return key
        base = self.cfg.get("llm.base_url", "")
        if "localhost" in base or "127.0.0.1" in base:
            return "not-needed"  # local servers (LM Studio, Ollama) ignore the key
        return None

    _NON_CHAT_HINTS = ("embed", "whisper", "tts", "audio", "kokoro", "speech", "rerank")

    def _get_model(self) -> str:
        """Resolve model: explicit id, or auto-detect from the server's
        /v1/models list (first non-embedding/STT/TTS model)."""
        if self.model and self.model != "auto":
            return self.model
        if self._resolved_model:
            return self._resolved_model
        base = (self.cfg.get("llm.base_url", "") or "").rstrip("/")
        try:
            resp = requests.get(f"{base}/models",
                               headers={"User-Agent": USER_AGENT}, timeout=10)
            resp.raise_for_status()
            ids = [m.get("id", "") for m in resp.json().get("data", [])]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"cannot list models at {base}: {e}") from e
        chat = [m for m in ids if m and not any(h in m.lower() for h in self._NON_CHAT_HINTS)]
        if not chat:
            raise RuntimeError(f"no chat models loaded on {base} (only: {ids})")
        self._resolved_model = chat[0]
        log.info("auto-selected LLM model: %s (of %d loaded)", self._resolved_model, len(ids))
        return self._resolved_model

    def _analyze_llm(self, ticker: str, articles: list[Article], spot: float,
                     horizon_days: int, actions: tuple[str, ...]) -> NewsVerdict:
        api_key = self._resolve_api_key()
        if api_key is None:
            raise RuntimeError("no API key configured")
        from openai import OpenAI

        if self._client is None:
            self._client = OpenAI(
                base_url=self.cfg.get("llm.base_url"),
                api_key=api_key,
                timeout=self.timeout,
            )
        model = self._get_model()
        actions_text = " or ".join(actions)
        actions_json = ", ".join(actions)
        system = SYSTEM_PROMPT.format(
            actions=actions_text,
            actions_json=actions_json,
            horizon_text=_horizon_text(horizon_days),
        )
        kwargs = dict(
            model=model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": USER_TEMPLATE.format(
                    ticker=ticker,
                    spot=spot,
                    horizon_days=horizon_days,
                    horizon_text=_horizon_text(horizon_days),
                    articles_block=_articles_block(articles, self.max_articles),
                )},
            ],
        )
        if self.json_mode:
            try:
                resp = self._client.chat.completions.create(
                    **kwargs, response_format={"type": "json_object"})
            except Exception:
                # Server/model rejects response_format: latch off, retry plain.
                log.info("server rejected response_format; disabling json_mode")
                self.json_mode = False
        if not self.json_mode:
            resp = self._client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        verdict = self._parse_response(ticker, text, actions)
        verdict.provider = "llm"
        verdict.model = model
        verdict.raw = text
        return verdict

    def _parse_response(self, ticker: str, text: str,
                        actions: tuple[str, ...]) -> NewsVerdict:
        # Tolerate markdown fences / leading prose.
        match = re.search(r"\{.*\}", text, re.DOTALL)
        payload = json.loads(match.group(0)) if match else {}
        raw_direction = str(payload.get("direction", "flat")).lower().strip()
        # Validate against the BOOK's vocabulary; anything else is flat
        # (fail safe — an out-of-vocabulary answer is not a trade).
        if raw_direction in actions:
            direction = raw_direction
        else:
            direction = "flat"
        conviction = payload.get("conviction", 0.5)
        try:
            conviction = max(0.5, min(1.0, float(conviction)))
        except (TypeError, ValueError):
            conviction = 0.5
        sentiment = payload.get("sentiment_score", 0.0)
        try:
            sentiment = max(-1.0, min(1.0, float(sentiment)))
        except (TypeError, ValueError):
            sentiment = 0.0
        catalysts = payload.get("catalysts") or []
        risks = payload.get("risks") or []
        causal_chain = str(payload.get("causal_chain", ""))
        cited_urls = payload.get("cited_urls") or []
        cited_articles = payload.get("cited_articles") or []
        return NewsVerdict(
            ticker=ticker, direction=direction, conviction=conviction,
            sentiment_score=sentiment, causal_chain=causal_chain,
            cited_articles=[int(n) for n in cited_articles if isinstance(n, (int, float))][:8],
            cited_urls=[str(u) for u in cited_urls][:8],
            catalysts=[str(c) for c in catalysts][:8],
            risks=[str(r) for r in risks][:8],
            reasoning=str(payload.get("reasoning", "")),
        )

    # ------------------------------------------------------------------ #
    # Deterministic fallback scorer (no external dependencies).

    _BULLISH = {
        "beat", "beats", "raises", "raised", "upgrade", "upgraded", "record",
        "surge", "soars", "gain", "gains", "rally", "buyback", "outperform",
        "profit", "growth", "approval", "breakthrough", "contract", "win",
    }
    _BEARISH = {
        "miss", "misses", "cuts", "cut", "downgrade", "layoff", "layoffs",
        "investigation", "lawsuit", "fine", "probe", "drop", "falls", "slump",
        "plunge", "warning", "guidance cut", "recall", "ban", "antitrust",
        "fraud", "decline", "lower", "worries", "fear",
    }

    @classmethod
    def _word_patterns(cls) -> tuple[list, list]:
        """Word-boundary regexes for the keyword sets.

        Plain substring matching produced false positives on common finance
        words (e.g. 'ban' in 'bank', 'cut' in 'execution', 'gain' in
        'again'). Match on whole words instead.
        """
        def _pats(words):
            return [re.compile(r"\b" + re.escape(w) + r"\b") for w in words]
        return _pats(cls._BULLISH), _pats(cls._BEARISH)

    def _analyze_heuristic(self, ticker: str, articles: list[Article],
                           actions: tuple[str, ...] = ("buy", "flat")) -> NewsVerdict:
        bull_pats, bear_pats = self._word_patterns()
        bull = bear = 0
        catalysts: list[str] = []
        for a in articles:
            text = f"{a.title} {a.summary}".lower()
            b = sum(1 for p in bull_pats if p.search(text))
            s = sum(1 for p in bear_pats if p.search(text))
            if b > s:
                bull += 1
                catalysts.append(a.title[:120])
            elif s > b:
                bear += 1
                catalysts.append(a.title[:120])
        total = bull + bear
        if total == 0:
            return NewsVerdict(ticker, "flat", 0.5, 0.0,
                               provider="heuristic", reasoning="no directional news")
        net = (bull - bear) / max(len(articles), 1)
        score = max(-1.0, min(1.0, net * 4))
        # Map the score onto the book's vocabulary.
        long_action = actions[0] if actions else "buy"
        short_action = actions[1] if len(actions) > 1 else None
        if score > 0.1:
            direction = long_action
        elif score < -0.1 and short_action:
            direction = short_action
        else:
            direction = "flat"
        conviction = 0.5 + min(0.25, abs(score))
        return NewsVerdict(
            ticker=ticker, direction=direction, conviction=round(conviction, 3),
            sentiment_score=round(score, 3), catalysts=catalysts[:8],
            provider="heuristic",
            reasoning=f"keyword heuristic: {bull} bullish / {bear} bearish headlines",
        )