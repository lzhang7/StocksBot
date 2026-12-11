"""Local web dashboard — Phase 2 (plan §3.3).

FastAPI + plain JS, same-origin, no build step, no framework, no cloud.
Four views — Today / Book / Health / Setup — all reading the same SQLite
ledger and effective config the CLI uses.

Write discipline (plan §3.3): *the page never writes state the CLI doesn't
own.* Every mutation goes through the same modules the CLI uses:

  * hide / unhide      -> Ledger (same tables as ``run.py hide``)
  * owner notes         -> Ledger ``owner_notes`` table
  * universe + knobs    -> ``overrides.yaml`` overlay, deep-merged on top of
                           the commented ``config.yaml`` by ``load_config``
                           (machine-managed, comment-free by design)

Signal and equity rows stay owned by the pipeline; the dashboard only appends
owner-curated rows and config overrides. The server binds to 127.0.0.1 by
default — anything beyond localhost is out of scope (plan §3.3).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .books import load_books, theme_rollup
from .config import (Config, apply_dotted_update, load_config, load_overrides,
                     save_overrides)
from .data_market import MarketData
from .ledger import Ledger

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# Owner-editable knobs (plan §3.2). Anything outside this set is rejected —
# the Setup view must not become an arbitrary config-write hole (e.g. LLM
# base_url or execution.mode stay hand-edited in config.yaml).
_KNOB_TYPES: dict[str, type] = {
    "ml.horizon_days": int,
    "ml.target_quantile": float,
    "fusion.long_threshold": float,
    "fusion.short_threshold": float,
    "fusion.min_ml_probability": float,
    "fusion.require_llm_agreement": bool,
    "risk.risk_fraction_per_trade": float,
    "risk.stop_fraction": float,
    "risk.hitrate_floor": float,
    "risk.hitrate_window": int,
    "risk.threshold_widening_step": float,
    "risk.max_threshold": float,
    "learning.weight_lr": float,
    "learning.retrain_every": int,
    "news.recency_days": int,
    "news.fallback_recency_days": int,
    "news.max_articles_per_ticker": int,
}

# Sanity bounds for owner-editable knobs (Phase 2 review): the Setup view must
# not be able to write values that break the pipeline (horizon 0 → degenerate
# labels, negative windows → empty queries, thresholds outside [-1, 1] → gate
# never fires / always fires).
_KNOB_BOUNDS: dict[str, tuple[float, float]] = {
    "ml.horizon_days": (1, 2000),
    "ml.target_quantile": (0.05, 0.95),
    "fusion.long_threshold": (-1.0, 1.0),
    "fusion.short_threshold": (-1.0, 1.0),
    "fusion.min_ml_probability": (0.0, 1.0),
    "risk.risk_fraction_per_trade": (0.0, 1.0),
    "risk.stop_fraction": (0.0, 1.0),
    "risk.hitrate_floor": (0.0, 1.0),
    "risk.hitrate_window": (1, 10000),
    "risk.threshold_widening_step": (0.0, 1.0),
    "risk.max_threshold": (0.0, 1.0),
    "learning.weight_lr": (0.0, 1.0),
    "learning.retrain_every": (1, 1000),
    "news.recency_days": (0, 3650),
    "news.fallback_recency_days": (0, 3650),
    "news.max_articles_per_ticker": (1, 200),
}

# Threshold knobs whose effective value lives in LEDGER learned state, not the
# config baseline (pipeline._load_state prefers `{book}:long_threshold`). When
# the owner edits a baseline via Setup, the learned state is snapped to it —
# otherwise the knob would be silently ignored by the gate (review finding).
_STATE_SNAP_KNOBS = {
    "fusion.long_threshold": "long_threshold",
    "fusion.short_threshold": "short_threshold",
}


def _coerce_knob(dotted: str, value: Any) -> Any:
    t = _KNOB_TYPES.get(dotted)
    if t is None:
        return value
    if t is bool:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if t is int:
        return int(float(value))
    return float(value)


def _json_list(raw: Any) -> list:
    """Parse a JSON list column defensively (None / "" / garbage -> [])."""
    if not raw:
        return []
    try:
        val = json.loads(raw) if isinstance(raw, str) else raw
        return val if isinstance(val, list) else []
    except Exception:  # noqa: BLE001
        return []


def _normalize_universe(entries) -> list[dict]:
    """Book.universe entries -> [{"ticker": str, "themes": [str]}]."""
    out = []
    for e in entries or []:
        ticker = getattr(e, "ticker", None)
        themes = getattr(e, "themes", None)
        if ticker is None and isinstance(e, dict):
            ticker = e.get("ticker")
            themes = e.get("themes") or []
        if ticker:
            out.append({"ticker": str(ticker),
                        "themes": [str(t) for t in (themes or [])]})
    return out


def create_app(cfg_path: str | Path | None = None) -> FastAPI:
    """Build the dashboard app. ``cfg_path`` pins the active config file
    (defaults to the project-root ``config.yaml``); the overrides overlay
    always sits next to it."""
    state: dict[str, Any] = {
        "cfg_path": Path(cfg_path) if cfg_path else DEFAULT_CONFIG_PATH,
    }

    def cfg() -> Config:
        # Fresh load per request: Setup writes (overrides.yaml) take effect
        # immediately, and the page always shows the *effective* config.
        return load_config(state["cfg_path"])

    def overrides_path() -> Path:
        return state["cfg_path"].resolve().parent / "overrides.yaml"

    app = FastAPI(title="stockbot dashboard", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/ping")
    def ping():
        return {"ok": True, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    # ------------------------------ Today ------------------------------ #

    @app.get("/api/today")
    def api_today():
        c = cfg()
        books = load_books(c)
        ledger = Ledger(c.db_path)
        day = date.today().isoformat()
        out: dict[str, Any] = {
            "day": day,
            "run_count": ledger.get_state("run_count", 0),
            "books": [],
        }
        for name, book in books.items():
            # Per-book hide scope: rows hidden for THIS book or globally
            # (book IS NULL). A book-scoped hide must not blank other books.
            hidden = ledger.hidden_tickers(book=name)
            latest: dict[str, dict] = {}
            for s in ledger.signals_on(day, book=name):
                latest[s["ticker"]] = s  # oldest first -> last wins
            latest_v: dict[str, dict] = {}
            for v in ledger.verdicts_on(day, book=name):
                latest_v[v["ticker"]] = v

            fused_by: dict[str, float] = {}
            action_by: dict[str, str] = {}
            rows = []
            for ticker in book.tickers:
                s = latest.get(ticker)
                v = latest_v.get(ticker)
                is_hidden = ticker in hidden
                row: dict[str, Any] = {
                    "ticker": ticker,
                    "themes": book.themes_of(ticker),
                    "hidden": is_hidden,
                    "recorded": s is not None,
                    "ts": s["ts"] if s else None,
                    "action": s["action"] if s else None,
                    "status": s["status"] if s else None,
                    "ml_p_up": s["ml_prob_up"] if s else None,
                    "combined": s["combined"] if s else None,
                    "target_price": s["target_price"] if s else None,
                    "deadline": s["deadline_date"] if s else None,
                    "spot": s["spot_at_signal"] if s else None,
                    "veto": (s["notes"] if s and s["status"] == "vetoed" else "") or "",
                    "verdict": None,
                }
                if v is not None:
                    row["verdict"] = {
                        "direction": v["direction"],
                        "conviction": v["conviction"],
                        "sentiment_score": v["sentiment_score"],
                        "causal_chain": v["causal_chain"] or v["reasoning"] or "",
                        "reasoning": v["reasoning"] or "",
                        "catalysts": _json_list(v["catalysts"]),
                        "risks": _json_list(v["risks"]),
                        "provider": v["provider"],
                        "model": v["model"],
                        "hallucination_flag": v["hallucination_flag"] or 0,
                        "cited_urls": _json_list(v["cited_urls"]),
                        "n_articles": len(_json_list(v["articles"])),
                        "resolved_direction": v["resolved_direction"],
                        "ts": v["ts"],
                    }
                if s is not None and s["action"] not in (None, "flat") and not is_hidden:
                    fused_by[ticker] = s["combined"] or 0.0
                    action_by[ticker] = s["action"]
                rows.append(row)

            themes = theme_rollup(book, fused_by, action_by)
            baseline_long = float(book.get("fusion.long_threshold", 0.35))
            learned_long = ledger.get_state(f"{name}:long_threshold", baseline_long)
            learned_short = ledger.get_state(f"{name}:short_threshold",
                                             float(book.get("fusion.short_threshold", -0.35)))
            out["books"].append({
                "name": name,
                "instrument": book.instrument_kind,
                "horizon": book.horizon_days,
                "equity": ledger.latest_equity(
                    float(book.get("risk.starting_equity", 1e5)), book=name),
                "threshold": {"long_baseline": baseline_long,
                              "long_learned": learned_long,
                              "short_learned": learned_short},
                "hidden_tickers": sorted(t for t in hidden
                                         if t in set(book.tickers)),
                "rows": rows,
                "themes": themes,
            })
        return out

    # ------------------------------ Book ------------------------------- #

    @app.get("/api/book")
    def api_book():
        c = cfg()
        books = load_books(c)
        ledger = Ledger(c.db_path)
        md = MarketData(c.data_dir)
        today = date.today()
        out_books = []
        for name, book in books.items():
            stats = ledger.lifetime_stats(book=name)
            hitrate = ledger.rolling_hitrate(
                int(book.get("risk.hitrate_window", 40)), book=name)
            equity = ledger.latest_equity(
                float(book.get("risk.starting_equity", 1e5)), book=name)
            opens = []
            for p in ledger.open_positions():
                if (p.get("book") or "options_v1") != name:
                    continue
                spot = None
                try:
                    df = md.cached_history(p["ticker"])
                    if len(df):
                        spot = float(df["Close"].iloc[-1])
                except Exception:  # noqa: BLE001
                    pass
                days_held = None
                if p.get("entry_date"):
                    try:
                        days_held = (today - date.fromisoformat(p["entry_date"])).days
                    except ValueError:
                        pass
                opens.append({**p, "spot": spot, "days_held": days_held,
                              "horizon": book.horizon_days})
            resolved = [r for r in ledger.recent_resolved(limit=200)
                        if (r.get("book") or "options_v1") == name]
            curve = ledger.equity_curve(book=name, limit=200)
            out_books.append({
                "name": name,
                "instrument": book.instrument_kind,
                "horizon": book.horizon_days,
                "stats": {k: (stats.get(k) or 0) for k in
                          ("n", "resolved", "wins", "losses", "total_pnl")},
                "hitrate": hitrate,
                "hitrate_window": int(book.get("risk.hitrate_window", 40)),
                "hitrate_floor": float(book.get("risk.hitrate_floor", 0.52)),
                "equity": equity,
                "open_positions": opens,
                "resolved": resolved,
                "equity_curve": curve,
            })
        return {"books": out_books}

    # ------------------------------ Health ----------------------------- #

    @app.get("/api/health")
    def api_health():
        c = cfg()
        books = load_books(c)
        ledger = Ledger(c.db_path)
        md = MarketData(c.data_dir)
        today = date.today()
        warnings: list[str] = []
        out_books = []
        for name, book in books.items():
            hitrate = ledger.rolling_hitrate(
                int(book.get("risk.hitrate_window", 40)), book=name)
            floor = float(book.get("risk.hitrate_floor", 0.52))
            baseline_long = float(book.get("fusion.long_threshold", 0.35))
            baseline_short = float(book.get("fusion.short_threshold", -0.35))
            learned_long = ledger.get_state(f"{name}:long_threshold", baseline_long)
            learned_short = ledger.get_state(f"{name}:short_threshold", baseline_short)
            w_ml = ledger.get_state(f"{name}:w_ml", float(book.get("fusion.w_ml", 0.5)))
            w_llm = ledger.get_state(f"{name}:w_llm", float(book.get("fusion.w_llm", 0.5)))
            defence = abs(float(learned_long) - baseline_long) > 1e-9 or \
                abs(float(learned_short) - baseline_short) > 1e-9
            if defence:
                warnings.append(f"book '{name}': defence active "
                               f"(long_t {baseline_long:+.3f} -> {float(learned_long):+.3f})")
            if hitrate is not None and hitrate < floor:
                warnings.append(f"book '{name}': rolling hit-rate {hitrate:.3f} "
                               f"< floor {floor:.3f}")

            ticker_rows = []
            for ticker in book.tickers:
                cache = md.cache_info(ticker)
                stale = None
                if cache.get("last_date"):
                    try:
                        age = (today - date.fromisoformat(cache["last_date"])).days
                        # >7 calendar days: survives a long holiday week
                        # (e.g. Christmas break + weekend) without false alarms.
                        stale = age > 7
                        if stale:
                            warnings.append(f"{name}/{ticker}: cached data stale "
                                            f"(last bar {cache['last_date']})")
                    except ValueError:
                        pass
                elif cache.get("exists") is False:
                    warnings.append(f"{name}/{ticker}: no cached market data")
                history = ledger.model_run_history(ticker=ticker, book=name, limit=12)
                ticker_rows.append({
                    "ticker": ticker,
                    "themes": book.themes_of(ticker),
                    "cache": cache,
                    "stale": stale,
                    "model_runs": [
                        {"ts": r["ts"], "horizon_days": r["horizon_days"],
                         "metrics": r["metrics"]}
                        for r in reversed(history)
                    ],
                    "verdicts": ledger.verdict_stats(book=name, ticker=ticker),
                })
            out_books.append({
                "name": name,
                "instrument": book.instrument_kind,
                "horizon": book.horizon_days,
                "fusion": {"w_ml": w_ml, "w_llm": w_llm,
                           "long_baseline": baseline_long,
                           "long_learned": learned_long,
                           "short_baseline": baseline_short,
                           "short_learned": learned_short,
                           "defence_active": defence},
                "hitrate": hitrate,
                "hitrate_floor": floor,
                "hitrate_window": int(book.get("risk.hitrate_window", 40)),
                "verdicts": ledger.verdict_stats(book=name),
                "tickers": ticker_rows,
            })
        return {"run_count": ledger.get_state("run_count", 0),
                "books": out_books, "warnings": warnings}

    # ------------------------------ Setup ------------------------------ #

    @app.get("/api/setup")
    def api_setup():
        c = cfg()
        books = load_books(c)
        ledger = Ledger(c.db_path)
        out_books = []
        for name, book in books.items():
            knobs = {dotted: book.get(dotted) for dotted in _KNOB_TYPES}
            out_books.append({
                "name": name,
                "instrument": book.instrument_kind,
                "universe": _normalize_universe(book.universe),
                "knobs": knobs,
            })
        return {
            "books": out_books,
            "hidden": sorted(ledger.hidden_tickers()),
            "notes": ledger.list_notes(limit=100),
            "knob_allowlist": sorted(_KNOB_TYPES.keys()),
            "overrides": load_overrides(overrides_path()),
            "overrides_path": str(overrides_path()),
        }

    # --------------------------- writes ------------------------------- #
    # Every mutation below goes through the same module the CLI uses.

    @app.post("/api/hide")
    async def api_hide(request: Request):
        body = await request.json()
        ticker = str(body.get("ticker") or "").strip().upper()
        if not ticker:
            raise HTTPException(400, "ticker is required")
        book = body.get("book") or None
        note = str(body.get("note") or "")
        Ledger(cfg().db_path).hide(ticker, book=book, note=note)
        return {"ok": True}

    @app.post("/api/unhide")
    async def api_unhide(request: Request):
        body = await request.json()
        ticker = str(body.get("ticker") or "").strip().upper()
        if not ticker:
            raise HTTPException(400, "ticker is required")
        Ledger(cfg().db_path).unhide(ticker, book=body.get("book") or None)
        return {"ok": True}

    @app.post("/api/notes")
    async def api_add_note(request: Request):
        body = await request.json()
        ticker = str(body.get("ticker") or "").strip().upper()
        text = str(body.get("text") or "").strip()
        if not ticker or not text:
            raise HTTPException(400, "ticker and text are required")
        Ledger(cfg().db_path).add_note(
            book=body.get("book") or None, ticker=ticker,
            note_date=date.today().isoformat(), text=text)
        return {"ok": True}

    @app.delete("/api/notes/{note_id}")
    def api_delete_note(note_id: int):
        Ledger(cfg().db_path).delete_note(note_id)
        return {"ok": True}

    @app.post("/api/universe")
    async def api_universe(request: Request):
        body = await request.json()
        book_name = str(body.get("book") or "").strip()
        ticker = str(body.get("ticker") or "").strip().upper()
        action = str(body.get("action") or "")
        themes = body.get("themes") or []
        if not book_name or not ticker or action not in ("add", "remove"):
            raise HTTPException(400, "book, ticker and action(add|remove) required")
        books = load_books(cfg())
        if book_name not in books:
            raise HTTPException(404, f"no book '{book_name}'")
        entries = _normalize_universe(books[book_name].universe)
        if action == "add":
            existing = next((e for e in entries if e["ticker"] == ticker), None)
            clean_themes = [str(t).strip() for t in themes if str(t).strip()]
            if existing is not None:
                if clean_themes:
                    existing["themes"] = clean_themes
            else:
                entries.append({"ticker": ticker, "themes": clean_themes})
        else:
            entries = [e for e in entries if e["ticker"] != ticker]
        ov = load_overrides(overrides_path())
        books_ov = ov.setdefault("books", {})
        books_ov[book_name] = {**books_ov.get(book_name, {}), "universe": entries}
        save_overrides(overrides_path(), ov)
        return {"ok": True, "universe": entries}

    @app.post("/api/book-config")
    async def api_book_config(request: Request):
        body = await request.json()
        book_name = str(body.get("book") or "").strip()
        updates = body.get("updates") or {}
        if not book_name or not isinstance(updates, dict) or not updates:
            raise HTTPException(400, "book and non-empty updates required")
        books = load_books(cfg())
        if book_name not in books:
            raise HTTPException(404, f"no book '{book_name}'")
        unknown = [k for k in updates if k not in _KNOB_TYPES]
        if unknown:
            raise HTTPException(400, f"knobs not owner-editable: {unknown}")
        # Coerce + bounds-check BEFORE writing anything: a rejected request
        # must not leave a half-applied overlay behind.
        coerced: dict[str, Any] = {}
        problems: list[str] = []
        for dotted, value in updates.items():
            try:
                cv = _coerce_knob(dotted, value)
            except (TypeError, ValueError):
                problems.append(f"{dotted}: cannot read {value!r} as a number")
                continue
            lo, hi = _KNOB_BOUNDS.get(dotted, (None, None))
            if cv is None or (lo is not None and not (lo <= cv <= hi)):
                problems.append(f"{dotted}: {value!r} outside [{lo}, {hi}]")
                continue
            coerced[dotted] = cv
        if problems:
            raise HTTPException(400, "; ".join(problems))
        ov = load_overrides(overrides_path())
        book_ov = ov.setdefault("books", {}).setdefault(book_name, {})
        for dotted, value in coerced.items():
            apply_dotted_update(book_ov, dotted, value)
        save_overrides(overrides_path(), ov)
        # Threshold knobs: the gate reads LEDGER learned state, which shadows
        # the config baseline (pipeline._load_state). Snap the learned state
        # to the owner's new baseline so the knob takes effect immediately;
        # the defence loop re-widens from there if hit-rate degrades.
        ledger = Ledger(cfg().db_path)
        for dotted, state_key in _STATE_SNAP_KNOBS.items():
            if dotted in coerced:
                ledger.set_state(f"{book_name}:{state_key}", coerced[dotted])
        return {"ok": True, "overrides": ov}

    return app