"""SQLite ledger: every signal, fill, resolution, verdict and learning
parameter lives here. This is the single source of truth for shadow-mode
performance and for the learning loop."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    ticker TEXT NOT NULL,
    action TEXT NOT NULL,                -- buy | sell | call | put | flat (see actions.py)
    status TEXT NOT NULL DEFAULT 'open', -- open | resolved | expired | vetoed
    ml_prob_up REAL,
    ml_score REAL,
    llm_score REAL,
    llm_direction TEXT,
    llm_conviction REAL,
    combined REAL,
    contracts INTEGER DEFAULT 0,
    strike REAL,
    expiration TEXT,
    spot_at_signal REAL,
    premium_at_signal REAL,
    exit_spot REAL,
    exit_premium REAL,
    exit_ts TEXT,
    pnl REAL,
    outcome_direction TEXT,               -- up | down | flat (realized vs signal)
    mode TEXT NOT NULL DEFAULT 'shadow',
    notes TEXT,
    -- v2 (pivot) columns, added by migration:
    book TEXT,
    instrument TEXT,
    shares INTEGER DEFAULT 0,
    entry_date TEXT,
    target_price REAL,
    deadline_date TEXT,
    exit_reason TEXT                      -- target | deadline | stop | expiry | reversal
);
CREATE TABLE IF NOT EXISTS equity_curve (
    ts TEXT NOT NULL,
    equity REAL NOT NULL,
    book TEXT
);
CREATE TABLE IF NOT EXISTS learning_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_ts TEXT
);
CREATE TABLE IF NOT EXISTS llm_verdicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    ticker TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    direction TEXT,
    conviction REAL,
    sentiment_score REAL,
    catalysts TEXT,
    risks TEXT,
    reasoning TEXT,
    articles TEXT,                        -- JSON snapshot: the news->outcome corpus
    resolved_direction TEXT,                -- what actually happened (learning)
    resolved_ts TEXT,
    -- v2 columns:
    book TEXT,
    horizon_days INTEGER,
    cited_urls TEXT,                        -- JSON list; hallucination-checked
    hallucination_flag INTEGER DEFAULT 0     -- 1 = cited an unfetched URL
);
CREATE TABLE IF NOT EXISTS hidden (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    ticker TEXT NOT NULL,
    book TEXT,
    note TEXT
);
CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    book TEXT,
    ticker TEXT NOT NULL,
    horizon_days INTEGER,
    metrics TEXT NOT NULL          -- JSON: validation metrics (binary head + magnitude)
);
CREATE TABLE IF NOT EXISTS owner_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    book TEXT,
    ticker TEXT NOT NULL,
    note_date TEXT,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS news_backtest (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    ticker TEXT NOT NULL,
    book TEXT,
    window TEXT NOT NULL,          -- YYYY-MM of the news window
    as_of TEXT NOT NULL,           -- verdict date: last trading day in window
    n_articles INTEGER DEFAULT 0,
    provider TEXT,
    model TEXT,
    direction TEXT,
    conviction REAL,
    hallucination_flag INTEGER DEFAULT 0,
    realized TEXT,                 -- long | short | flat | pending
    hit INTEGER                    -- 1 | 0 | NULL (flat verdict / pending)
);
CREATE INDEX IF NOT EXISTS idx_signals_ticker ON signals(ticker, status);
CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(ts);
CREATE INDEX IF NOT EXISTS idx_model_runs_ticker ON model_runs(ticker, book);
"""

# v2 indexes — created AFTER migration so they exist on both fresh and
# migrated databases (an old signals table lacks the book column until then).
_V2_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_signals_book ON signals(book, status)",
]

# v2 additive migration: columns that may be missing on a pre-pivot ledger.db.
_V2_SIGNAL_COLUMNS = {
    "book": "TEXT",
    "instrument": "TEXT",
    "shares": "INTEGER DEFAULT 0",
    "entry_date": "TEXT",
    "target_price": "REAL",
    "deadline_date": "TEXT",
    "exit_reason": "TEXT",
}
_V2_VERDICT_COLUMNS = {
    "book": "TEXT",
    "horizon_days": "INTEGER",
    "cited_urls": "TEXT",
    "hallucination_flag": "INTEGER DEFAULT 0",
    # Phase 2 review: the plan's verdict schema (§2.3.5) includes causal_chain,
    # but record_verdict only persisted `reasoning` — the LLM's causal chain
    # was parsed and then dropped at the ledger boundary. Additive column.
    "causal_chain": "TEXT",
}
_V2_EQUITY_COLUMNS = {
    "book": "TEXT",
}


def _migrate(c, table: str, columns: dict[str, str]) -> None:
    """Additively ALTER TABLE ... ADD COLUMN for any missing v2 columns."""
    have = {row[1] for row in c.execute(f"PRAGMA table_info({table})")}
    for col, decl in columns.items():
        if col not in have:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)
            _migrate(c, "signals", _V2_SIGNAL_COLUMNS)
            _migrate(c, "llm_verdicts", _V2_VERDICT_COLUMNS)
            _migrate(c, "equity_curve", _V2_EQUITY_COLUMNS)
            for stmt in _V2_INDEXES:
                c.execute(stmt)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---------------- signals ---------------- #

    def record_signal(self, *, ticker, action, status, ml_prob_up, ml_score,
                      llm_score, llm_direction, llm_conviction, combined,
                      contracts=0, strike=None, expiration=None, spot=None,
                      premium=None, mode="shadow", notes="",
                      book=None, instrument=None, shares=0, entry_date=None,
                      target_price=None, deadline_date=None) -> int:
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO signals(ts, ticker, action, status, ml_prob_up,
                   ml_score, llm_score, llm_direction, llm_conviction, combined,
                   contracts, strike, expiration, spot_at_signal, premium_at_signal,
                   mode, notes, book, instrument, shares, entry_date,
                   target_price, deadline_date)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), ticker, action, status, ml_prob_up, ml_score, llm_score,
                 llm_direction, llm_conviction, combined, contracts, strike,
                 expiration, spot, premium, mode, notes, book, instrument,
                 shares, entry_date, target_price, deadline_date),
            )
            return int(cur.lastrowid)

    def open_positions(self):
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM signals WHERE status='open' ORDER BY ts")]

    def resolve_signal(self, signal_id: int, *, exit_spot, exit_premium,
                       outcome_direction: str, pnl: float, status="resolved",
                       exit_reason=None):
        with self._conn() as c:
            c.execute(
                """UPDATE signals SET status=?, exit_spot=?, exit_premium=?,
                   exit_ts=?, pnl=?, outcome_direction=?, exit_reason=? WHERE id=?""",
                (status, exit_spot, exit_premium, _now(), pnl, outcome_direction,
                 exit_reason, signal_id),
            )

    def recent_resolved(self, limit: int = 40):
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                """SELECT * FROM signals WHERE status IN ('resolved','expired')
                   ORDER BY exit_ts DESC LIMIT ?""", (limit,))]

    def rolling_hitrate(self, window: int, book: str | None = None) -> float | None:
        rows = self.recent_resolved(window)
        # A position is "directional" when it carries size — equity trades use
        # `shares` (contracts=0), options use `contracts`.
        directional = [r for r in rows
                       if r["pnl"] is not None
                       and ((r["contracts"] or 0) > 0 or (r.get("shares") or 0) > 0)
                       and (book is None or (r.get("book") or "options_v1") == book)]
        if not directional:
            return None
        hits = sum(1 for r in directional if r["pnl"] > 0)
        return hits / len(directional)

    def total_signal_count(self, book: str | None = None) -> int:
        """Count of ALL signal rows for a book (including flat/vetoed),
        for honest reporting in the CLI (lifetime_stats counts directional
        rows only)."""
        with self._conn() as c:
            if book is None:
                row = c.execute("SELECT COUNT(*) n FROM signals").fetchone()
            else:
                row = c.execute(
                    "SELECT COUNT(*) n FROM signals WHERE book=? OR (book IS NULL AND ?='options_v1')",
                    (book, book)).fetchone()
        return int(row["n"]) if row else 0

    def lifetime_stats(self, book: str | None = None) -> dict:
        with self._conn() as c:
            if book is None:
                row = c.execute(
                    """SELECT COUNT(*) n,
                              SUM(CASE WHEN status IN ('resolved','expired') THEN 1 ELSE 0 END) resolved,
                              SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) wins,
                              SUM(CASE WHEN pnl <= 0 AND status IN ('resolved','expired') THEN 1 ELSE 0 END) losses,
                              SUM(COALESCE(pnl,0)) total_pnl
                       FROM signals WHERE action != 'flat'""").fetchone()
            else:
                row = c.execute(
                    """SELECT COUNT(*) n,
                              SUM(CASE WHEN status IN ('resolved','expired') THEN 1 ELSE 0 END) resolved,
                              SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) wins,
                              SUM(CASE WHEN pnl <= 0 AND status IN ('resolved','expired') THEN 1 ELSE 0 END) losses,
                              SUM(COALESCE(pnl,0)) total_pnl
                       FROM signals WHERE action != 'flat' AND book=?""",
                    (book,)).fetchone()
        return dict(row) if row else {}

    # ---------------- equity ---------------- #

    def record_equity(self, equity: float, book: str | None = None):
        with self._conn() as c:
            c.execute("INSERT INTO equity_curve(ts, equity, book) VALUES (?,?,?)",
                      (_now(), equity, book))

    def latest_equity(self, default: float, book: str | None = None) -> float:
        with self._conn() as c:
            if book is None:
                row = c.execute(
                    "SELECT equity FROM equity_curve ORDER BY rowid DESC LIMIT 1").fetchone()
            else:
                row = c.execute(
                    "SELECT equity FROM equity_curve WHERE book=? ORDER BY rowid DESC LIMIT 1",
                    (book,)).fetchone()
        return float(row["equity"]) if row else default

    # ---------------- learning state ---------------- #

    def get_state(self, key: str, default):
        with self._conn() as c:
            row = c.execute("SELECT value FROM learning_state WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return default

    def set_state(self, key: str, value) -> None:
        with self._conn() as c:
            c.execute(
                """INSERT INTO learning_state(key, value, updated_ts) VALUES (?,?,?)
                   ON CONFLICT(key) DO UPDATE SET value=excluded.value,
                   updated_ts=excluded.updated_ts""",
                (key, json.dumps(value), _now()),
            )

    # ---------------- LLM verdicts (outcome labelling / research data) ---------------- #

    def record_verdict(self, verdict, articles_snapshot: list[dict],
                       book: str | None = None, horizon_days: int | None = None,
                       cited_urls: list[str] | None = None,
                       hallucination_flag: int = 0) -> int:
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO llm_verdicts(ts, ticker, provider, model, direction,
                   conviction, sentiment_score, catalysts, risks, reasoning,
                   causal_chain, articles, book, horizon_days, cited_urls,
                   hallucination_flag)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), verdict.ticker, verdict.provider, verdict.model,
                 verdict.direction, verdict.conviction, verdict.sentiment_score,
                 json.dumps(verdict.catalysts), json.dumps(verdict.risks),
                 verdict.reasoning, verdict.causal_chain,
                 json.dumps(articles_snapshot), book,
                 horizon_days, json.dumps(cited_urls or []), hallucination_flag),
            )
            return int(cur.lastrowid)

    def mark_verdict_resolved(self, verdict_id: int, resolved_direction: str):
        with self._conn() as c:
            c.execute("""UPDATE llm_verdicts SET resolved_direction=?, resolved_ts=?
                         WHERE id=?""", (resolved_direction, _now(), verdict_id))

    def pending_verdicts(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM llm_verdicts WHERE resolved_direction IS NULL ORDER BY ts")]

    def resolved_after(self, last_id: int, limit: int = 50) -> list[dict]:
        """Resolved/expired signals with id > last_id (oldest first).

        Used by the feedback loop so each resolved trade is learned from
        exactly once (high-water-mark pattern).
        """
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                """SELECT * FROM signals
                   WHERE status IN ('resolved','expired') AND id > ?
                   ORDER BY id ASC LIMIT ?""", (last_id, limit))]

    def has_verdict_today(self, ticker: str, day: str,
                          book: str | None = None) -> bool:
        """True if a verdict for this ticker was already recorded on `day`
        (ISO date). Used to dedupe repeated intraday runs. Per-book when
        multiple books track the same ticker (v2)."""
        with self._conn() as c:
            if book is None:
                row = c.execute(
                    "SELECT 1 FROM llm_verdicts WHERE ticker=? AND substr(ts,1,10)=? LIMIT 1",
                    (ticker, day)).fetchone()
            else:
                row = c.execute(
                    "SELECT 1 FROM llm_verdicts WHERE ticker=? AND substr(ts,1,10)=? "
                    "AND book=? LIMIT 1", (ticker, day, book)).fetchone()
        return row is not None

    # ---------------- hide list (owner decision #8) ---------------- #

    def hide(self, ticker: str, book: str | None = None, note: str = "") -> None:
        with self._conn() as c:
            c.execute("INSERT INTO hidden(ts, ticker, book, note) VALUES (?,?,?,?)",
                      (_now(), ticker, book, note))

    def unhide(self, ticker: str, book: str | None = None) -> None:
        with self._conn() as c:
            if book is None:
                c.execute("DELETE FROM hidden WHERE ticker=?", (ticker,))
            else:
                c.execute("DELETE FROM hidden WHERE ticker=? AND book=?", (ticker, book))

    def hidden_tickers(self, book: str | None = None) -> set[str]:
        """Hidden ticker set. With ``book``: rows hidden for that book OR
        globally (book IS NULL — the CLI's hide path). Without: everything."""
        with self._conn() as c:
            if book is None:
                return {r[0] for r in c.execute("SELECT DISTINCT ticker FROM hidden")}
            return {r[0] for r in c.execute(
                "SELECT DISTINCT ticker FROM hidden WHERE book=? OR book IS NULL",
                (book,))}

    def verdict_stats(self, book: str | None = None,
                      ticker: str | None = None) -> dict:
        """LLM-verdict counts for the Health view: total, hallucination-flagged,
        resolved (outcome known) vs pending."""
        with self._conn() as c:
            sql = ("SELECT COUNT(*) total, "
                   "SUM(CASE WHEN hallucination_flag=1 THEN 1 ELSE 0 END) flagged, "
                   "SUM(CASE WHEN resolved_direction IS NOT NULL THEN 1 ELSE 0 END) resolved "
                   "FROM llm_verdicts")
            where, args = [], []
            if book is not None:
                where.append("book=?")
                args.append(book)
            if ticker is not None:
                where.append("ticker=?")
                args.append(ticker)
            if where:
                sql += " WHERE " + " AND ".join(where)
            row = c.execute(sql, args).fetchone()
        return {k: (row[k] or 0) for k in ("total", "flagged", "resolved")} | {
            "pending": (row["total"] or 0) - (row["resolved"] or 0)}

    # ---------------- model training history (Phase 2 Health view) ---------------- #

    def record_model_run(self, *, book: str | None, ticker: str,
                         horizon_days: int | None, metrics: dict) -> int:
        """Append one row of walk-forward validation metrics per training.

        The Health view trends AUC/Brier over time from this table; the joblib
        bundles remain the prediction source, this is the audit trail."""
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO model_runs(ts, book, ticker, horizon_days, metrics)"
                " VALUES (?,?,?,?,?)",
                (_now(), book, ticker, horizon_days, json.dumps(metrics)))
            return int(cur.lastrowid)

    def model_run_history(self, ticker: str | None = None,
                          book: str | None = None, limit: int = 60) -> list[dict]:
        with self._conn() as c:
            sql = "SELECT * FROM model_runs"
            where, args = [], []
            if ticker is not None:
                where.append("ticker=?")
                args.append(ticker)
            if book is not None:
                where.append("book=?")
                args.append(book)
            if where:
                sql += " WHERE " + " AND ".join(where)
            sql += " ORDER BY id DESC LIMIT ?"
            args.append(limit)
            rows = [dict(r) for r in c.execute(sql, args)]
        for r in rows:
            try:
                r["metrics"] = json.loads(r["metrics"])
            except json.JSONDecodeError:
                r["metrics"] = {}
        return rows

    # ---------------- owner notes (Phase 2 Setup view; plan §3.2) ---------------- #

    def add_note(self, *, book: str | None, ticker: str, note_date: str,
                 text: str) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO owner_notes(ts, book, ticker, note_date, text)"
                " VALUES (?,?,?,?,?)", (_now(), book, ticker, note_date, text))
            return int(cur.lastrowid)

    def list_notes(self, book: str | None = None, ticker: str | None = None,
                   limit: int = 200) -> list[dict]:
        with self._conn() as c:
            sql = "SELECT * FROM owner_notes"
            where, args = [], []
            if book is not None:
                where.append("book=?")
                args.append(book)
            if ticker is not None:
                where.append("ticker=?")
                args.append(ticker)
            if where:
                sql += " WHERE " + " AND ".join(where)
            sql += " ORDER BY id DESC LIMIT ?"
            args.append(limit)
            return [dict(r) for r in c.execute(sql, args)]

    def delete_note(self, note_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM owner_notes WHERE id=?", (note_id,))

    # ---------------- news-leg backtest (Phase 3A) ---------------- #

    def record_news_backtest(self, *, ticker: str, book: str | None,
                             window: str, as_of: str, n_articles: int,
                             provider: str, model: str, direction: str,
                             conviction: float,
                             hallucination_flag: int = 0,
                             realized: str = "pending",
                             hit: int | None = None) -> int:
        """One row per (ticker, window) verdict from the news-leg backtest
        harness. Append-only by design: re-running the harness appends a new
        measurement per window (ts disambiguates); it does NOT replace prior
        rows, so the table can hold duplicates for the same (ticker, window).
        Use news_backtest_latest() to read the latest per window; the CLI
        harness itself summarizes its in-memory run, not this table."""
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO news_backtest(ts, ticker, book, window, as_of,
                   n_articles, provider, model, direction, conviction,
                   hallucination_flag, realized, hit)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), ticker, book, window, as_of, n_articles, provider,
                 model, direction, conviction, hallucination_flag, realized,
                 hit))
            return int(cur.lastrowid)

    def news_backtest_latest(self, book: str | None = None,
                             ticker: str | None = None) -> list[dict]:
        """Latest measurement per (ticker, book, window). Available for
        future report/dashboard use; not yet wired into any view."""
        with self._conn() as c:
            clauses, args = [], []
            if book is not None:
                clauses.append("book=?")
                args.append(book)
            if ticker is not None:
                clauses.append("ticker=?")
                args.append(ticker)
            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            sql = f"""SELECT nb.* FROM news_backtest nb
                     JOIN (SELECT MAX(id) mid FROM news_backtest
                          {where}
                          GROUP BY ticker, COALESCE(book,''), window) latest
                     ON nb.id = latest.mid
                     ORDER BY nb.ticker, nb.window"""
            return [dict(r) for r in c.execute(sql, args)]

    # ---------------- dashboard read helpers ---------------- #

    def signals_on(self, day: str, book: str | None = None) -> list[dict]:
        """All signal rows recorded on `day` (ISO date), oldest first."""
        with self._conn() as c:
            sql = "SELECT * FROM signals WHERE substr(ts,1,10)=?"
            args: list = [day]
            if book is not None:
                sql += " AND (book=? OR (book IS NULL AND ?='options_v1'))"
                args += [book, book]
            sql += " ORDER BY id ASC"
            return [dict(r) for r in c.execute(sql, args)]

    def verdicts_on(self, day: str, ticker: str | None = None,
                    book: str | None = None) -> list[dict]:
        """All LLM verdicts recorded on `day` (ISO date), oldest first."""
        with self._conn() as c:
            sql = "SELECT * FROM llm_verdicts WHERE substr(ts,1,10)=?"
            args: list = [day]
            if ticker is not None:
                sql += " AND ticker=?"
                args.append(ticker)
            if book is not None:
                sql += " AND book=?"
                args.append(book)
            sql += " ORDER BY id ASC"
            return [dict(r) for r in c.execute(sql, args)]

    def equity_curve(self, book: str | None = None, limit: int = 200) -> list[dict]:
        with self._conn() as c:
            if book is None:
                rows = [dict(r) for r in c.execute(
                    "SELECT ts, equity, book FROM equity_curve ORDER BY rowid DESC LIMIT ?",
                    (limit,))]
            else:
                rows = [dict(r) for r in c.execute(
                    "SELECT ts, equity, book FROM equity_curve WHERE book=?"
                    " ORDER BY rowid DESC LIMIT ?", (book, limit))]
        return list(reversed(rows))