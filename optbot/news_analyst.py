"""LLM reasoning layer: reads the news flow for a ticker and produces a
structured verdict (direction, conviction, catalysts, risk notes).

Providers:
  * openai-compatible chat completions (OpenAI, LM Studio, Ollama, vLLM, ...)
  * deterministic keyword heuristic fallback when no API key is available,
    so the pipeline always produces a verdict.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field

import requests

from .data_news import Article, USER_AGENT

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a disciplined equity options analyst. You will receive
recent news headlines/summaries about one ticker, plus a small amount of market
context. Reason about how the news should affect the underlying over the next
~1-2 weeks and decide whether an options trader should buy CALLS, PUTS, or
stay FLAT (no edge).

Rules:
- Be skeptical: priced-in news, one-off events and clickbait deserve low conviction.
- Direction must be one of: call, put, flat.
- conviction is your probability the directional view is correct, 0.5-1.0
  (use 0.5 when flat).
- Cite the specific headlines driving your view.

Respond with STRICT JSON only, matching this schema:
{"direction": "call|put|flat", "conviction": 0.0, "sentiment_score": -1.0,
 "catalysts": ["..."], "risks": ["..."], "reasoning": "..."}

sentiment_score is in [-1, 1]: net expected directional pressure from the news.
"""

USER_TEMPLATE = """Ticker: {ticker}
Current price: {spot}
Assumed horizon: {horizon_days} trading days

News articles (newest first):
{articles_block}

Respond with the JSON object only."""


@dataclass
class NewsVerdict:
    ticker: str
    direction: str                 # call | put | flat
    conviction: float              # 0.5 - 1.0
    sentiment_score: float         # -1..1
    catalysts: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    reasoning: str = ""
    provider: str = "heuristic"
    model: str = ""
    raw: str = ""

    @property
    def score(self) -> float:
        """Signed score in [-1, 1] used by the fusion engine."""
        if self.direction == "flat":
            return 0.0
        sign = 1.0 if self.direction == "call" else -1.0
        return sign * abs(self.sentiment_score) * self.conviction_weight

    @property
    def conviction_weight(self) -> float:
        return max(0.0, min(1.0, (self.conviction - 0.5) * 2.0))


def _articles_block(articles: list[Article], max_articles: int) -> str:
    lines = []
    for i, a in enumerate(articles[:max_articles]):
        date = (a.published or "")[:10]
        summary = (a.summary or "")[:300]
        lines.append(f"[{i + 1}] ({date}) {a.title}" + (f" — {summary}" if summary else ""))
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
                horizon_days: int) -> NewsVerdict:
        if not articles:
            return NewsVerdict(ticker, "flat", 0.5, 0.0, provider="no-news")
        try:
            return self._analyze_llm(ticker, articles, spot, horizon_days)
        except Exception as e:  # noqa: BLE001
            log.warning("LLM analysis failed for %s: %s", ticker, e)
            if self.fallback_ok:
                return self._analyze_heuristic(ticker, articles)
            raise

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
                     horizon_days: int) -> NewsVerdict:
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
        kwargs = dict(
            model=model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(
                    ticker=ticker,
                    spot=spot,
                    horizon_days=horizon_days,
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
        verdict = self._parse_response(ticker, text)
        verdict.provider = "llm"
        verdict.model = model
        verdict.raw = text
        return verdict

    @staticmethod
    def _parse_response(ticker: str, text: str) -> NewsVerdict:
        # Tolerate markdown fences / leading prose.
        match = re.search(r"\{.*\}", text, re.DOTALL)
        payload = json.loads(match.group(0)) if match else {}
        direction = str(payload.get("direction", "flat")).lower()
        if direction not in ("call", "put", "flat"):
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
        return NewsVerdict(
            ticker=ticker, direction=direction, conviction=conviction,
            sentiment_score=sentiment,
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

    def _analyze_heuristic(self, ticker: str, articles: list[Article]) -> NewsVerdict:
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
        direction = "call" if score > 0.1 else "put" if score < -0.1 else "flat"
        conviction = 0.5 + min(0.25, abs(score))
        return NewsVerdict(
            ticker=ticker, direction=direction, conviction=round(conviction, 3),
            sentiment_score=round(score, 3), catalysts=catalysts[:8],
            provider="heuristic",
            reasoning=f"keyword heuristic: {bull} bullish / {bear} bearish headlines",
        )