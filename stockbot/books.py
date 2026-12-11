"""Strategy books: the pivot's core abstraction.

    Book = (name, horizon, instrument kind, universe, risk profile)

v1 ships one book (``core``: long-only equities/ETFs, 21-trading-day default
horizon per owner decision #3). The architecture keeps the door open for more
books (months-scale, options sleeve) as pure config — books never share
horizons, fusion state, or defence thresholds (owner decision + NOTES.md
anti-corruption rule: horizon stays coupled across a book's ML target, LLM
prompt and verdict labelling).

Config v2 (``config.yaml``)::

    books:
      core:
        horizon_days: 21
        instrument: equity-long
        universe:
          - ticker: SPY
            themes: [broad]
          - ticker: XLE
            themes: [energy]
        fusion:
          long_threshold: 0.35
          short_threshold: -0.35     # informational in v1 (long-only: no short action)
          require_llm_agreement: true
          min_ml_probability: 0.55
        risk:
          risk_fraction_per_trade: 0.02
          vol_scale_sizing: true
          stop_fraction: 0.0          # 0 = stop disabled
        learning:
          weight_lr: 0.02
          retrain_every: 5
        ml:
          horizon_days: 21            # optional per-book override (defaults to book horizon)
          target_quantile: 0.75       # magnitude head quantile (owner decision: 75th pct)

Legacy flat config (pre-v2: top-level ``universe`` + ``ml.horizon_days`` +
``fusion.*`` + ``risk.*``) is migrated automatically into a single ``core``
book by :func:`load_books`, so the old config.yaml keeps working.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class UniverseEntry:
    ticker: str
    themes: list[str] = field(default_factory=list)


@dataclass
class Book:
    """One strategy book. ``cfg`` is a dotted-access config view scoped to
    this book (global defaults <- book overrides), same interface as
    :class:`stockbot.config.Config`."""
    name: str
    cfg: Any
    instrument_kind: str = "equity-long"
    universe: list[UniverseEntry] = field(default_factory=list)

    # ---- convenience accessors ---- #

    @property
    def horizon_days(self) -> int:
        return int(self.cfg.get("ml.horizon_days", 21))

    @property
    def tickers(self) -> list[str]:
        return [e.ticker for e in self.universe]

    def get(self, path: str, default: Any = None) -> Any:
        return self.cfg.get(path, default)

    def themes_of(self, ticker: str) -> list[str]:
        for e in self.universe:
            if e.ticker == ticker:
                return e.themes
        return []


class _BookConfigView:
    """Dotted-path config view over a raw dict (same semantics as Config.get)."""

    def __init__(self, raw: dict):
        self.raw = raw

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]


def _merge_global_under_book(global_raw: dict, book_raw: dict) -> dict:
    """Deep-merge a book's overrides on top of the global config.

    Global keys outside ``books`` act as defaults; the book's own block wins.
    """
    def deep_merge(base: dict, over: dict) -> dict:
        out = dict(base)
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = deep_merge(out[k], v)
            else:
                out[k] = v
        return out

    base = {k: v for k, v in global_raw.items() if k != "books"}
    return deep_merge(base, book_raw or {})


def _entry(raw: Any) -> UniverseEntry:
    if isinstance(raw, str):
        return UniverseEntry(ticker=raw)
    if isinstance(raw, dict):
        themes = raw.get("themes") or []
        if isinstance(themes, str):
            themes = [themes]
        return UniverseEntry(ticker=str(raw.get("ticker", "")), themes=[str(t) for t in themes])
    raise ValueError(f"bad universe entry: {raw!r}")


def migrate_legacy_config(global_raw: dict) -> dict:
    """Synthesize a ``books`` block from legacy flat config keys (public;
    used by config.load_config when the user's yaml has no ``books:`` block).

    Legacy: top-level ``universe`` (list of str), ``ml.horizon_days``,
    ``fusion.call_threshold``/``put_threshold``, ``risk.*``.
    """
    legacy_universe = global_raw.get("universe") or []
    fusion = global_raw.get("fusion") or {}
    ml = global_raw.get("ml") or {}
    book = {
        "instrument": "equity-long",
        "ml": {"horizon_days": ml.get("horizon_days", 21)},
        "universe": [_entry(u) for u in legacy_universe],
        "fusion": {
            # legacy call/put thresholds map onto long/short markers
            "long_threshold": fusion.get("call_threshold", 0.35),
            "short_threshold": fusion.get("put_threshold", -0.35),
            "require_llm_agreement": fusion.get("require_llm_agreement", True),
            "min_ml_probability": fusion.get("min_ml_probability", 0.55),
        },
        "risk": dict(global_raw.get("risk") or {}),
        "learning": dict(global_raw.get("learning") or {}),
    }
    return {"core": book}


# Backwards-compatible alias
_migrate_legacy = migrate_legacy_config


def load_books(cfg) -> dict[str, Book]:
    """Return {name: Book} from a loaded Config (v2 ``books:`` block, or
    migrated legacy flat config)."""
    raw = cfg.raw
    books_raw = raw.get("books")
    if not books_raw:
        books_raw = migrate_legacy_config(raw)
    books: dict[str, Book] = {}
    for name, book_raw in books_raw.items():
        book_raw = book_raw or {}
        scoped = _merge_global_under_book(raw, book_raw)
        universe = [_entry(u) for u in (book_raw.get("universe") or [])]
        books[name] = Book(
            name=name,
            cfg=_BookConfigView(scoped),
            instrument_kind=book_raw.get("instrument", "equity-long"),
            universe=universe,
        )
    if not books:
        raise ValueError("no books defined (empty config?)")
    return books


# ---------------- theme rollup ---------------- #

def theme_rollup(book: Book, fused_by_ticker: dict[str, float],
                 action_by_ticker: dict[str, str]) -> list[dict]:
    """Aggregate per-ticker fused scores into theme-level rows.

    Returns one row per theme present in the book's universe:
      {theme, members, n_bullish, median_score, agreement, action}

    ``agreement`` is True when every member with a fused score clears the
    book's long threshold in the same direction — the rollup's signal that a
    theme-level view exists (owner use case: "oil & gas will go up with high
    confidence -> recommend the energy ETF").
    """
    long_t = float(book.get("fusion.long_threshold", 0.35))
    by_theme: dict[str, list[str]] = {}
    for e in book.universe:
        for t in e.themes:
            by_theme.setdefault(t, []).append(e.ticker)

    rows = []
    for theme, members in sorted(by_theme.items()):
        scores = [fused_by_ticker[m] for m in members if m in fused_by_ticker]
        actions = [action_by_ticker[m] for m in members if m in action_by_ticker]
        if not scores:
            continue
        scores_sorted = sorted(scores)
        n = len(scores_sorted)
        median = scores_sorted[n // 2] if n % 2 else 0.5 * (scores_sorted[n // 2 - 1] + scores_sorted[n // 2])
        bullish = sum(1 for s in scores if s >= long_t)
        rows.append({
            "theme": theme,
            "members": members,
            "n_scored": n,
            "n_bullish": bullish,
            "median_score": round(median, 3),
            "unanimous_bullish": bullish == n,
            "actions": actions,
        })
    return rows