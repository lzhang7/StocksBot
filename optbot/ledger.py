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
    action TEXT NOT NULL,                -- call | put | flat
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
    notes TEXT
);
CREATE TABLE IF NOT EXISTS equity_curve (
    ts TEXT NOT NULL,
    equity REAL NOT NULL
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
    articles TEXT,                        -- JSON snapshot for fine-tuning
    resolved_direction TEXT,                -- what actually happened (learning)
    resolved_ts TEXT
);
CREATE INDEX IF NOT EXISTS idx_signals_ticker ON signals(ticker, status);
CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(ts);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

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
                      premium=None, mode="shadow", notes="") -> int:
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO signals(ts, ticker, action, status, ml_prob_up,
                   ml_score, llm_score, llm_direction, llm_conviction, combined,
                   contracts, strike, expiration, spot_at_signal, premium_at_signal,
                   mode, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), ticker, action, status, ml_prob_up, ml_score, llm_score,
                 llm_direction, llm_conviction, combined, contracts, strike,
                 expiration, spot, premium, mode, notes),
            )
            return int(cur.lastrowid)

    def open_positions(self):
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM signals WHERE status='open' ORDER BY ts")]

    def resolve_signal(self, signal_id: int, *, exit_spot, exit_premium,
                       outcome_direction: str, pnl: float, status="resolved"):
        with self._conn() as c:
            c.execute(
                """UPDATE signals SET status=?, exit_spot=?, exit_premium=?,
                   exit_ts=?, pnl=?, outcome_direction=? WHERE id=?""",
                (status, exit_spot, exit_premium, _now(), pnl, outcome_direction, signal_id),
            )

    def recent_resolved(self, limit: int = 40):
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                """SELECT * FROM signals WHERE status IN ('resolved','expired')
                   ORDER BY exit_ts DESC LIMIT ?""", (limit,))]

    def rolling_hitrate(self, window: int) -> float | None:
        rows = self.recent_resolved(window)
        directional = [r for r in rows if r["pnl"] is not None and r["contracts"] > 0]
        if not directional:
            return None
        hits = sum(1 for r in directional if r["pnl"] > 0)
        return hits / len(directional)

    def lifetime_stats(self) -> dict:
        with self._conn() as c:
            row = c.execute(
                """SELECT COUNT(*) n,
                          SUM(CASE WHEN status IN ('resolved','expired') THEN 1 ELSE 0 END) resolved,
                          SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) wins,
                          SUM(CASE WHEN pnl <= 0 AND status IN ('resolved','expired') THEN 1 ELSE 0 END) losses,
                          SUM(COALESCE(pnl,0)) total_pnl
                   FROM signals WHERE action != 'flat'""").fetchone()
        return dict(row) if row else {}

    # ---------------- equity ---------------- #

    def record_equity(self, equity: float):
        with self._conn() as c:
            c.execute("INSERT INTO equity_curve(ts, equity) VALUES (?,?)", (_now(), equity))

    def latest_equity(self, default: float) -> float:
        with self._conn() as c:
            row = c.execute("SELECT equity FROM equity_curve ORDER BY rowid DESC LIMIT 1").fetchone()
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

    def record_verdict(self, verdict, articles_snapshot: list[dict]) -> int:
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO llm_verdicts(ts, ticker, provider, model, direction,
                   conviction, sentiment_score, catalysts, risks, reasoning, articles)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), verdict.ticker, verdict.provider, verdict.model,
                 verdict.direction, verdict.conviction, verdict.sentiment_score,
                 json.dumps(verdict.catalysts), json.dumps(verdict.risks),
                 verdict.reasoning, json.dumps(articles_snapshot)),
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

    def has_verdict_today(self, ticker: str, day: str) -> bool:
        """True if a verdict for this ticker was already recorded on `day`
        (ISO date). Used to dedupe repeated intraday runs."""
        with self._conn() as c:
            row = c.execute(
                "SELECT 1 FROM llm_verdicts WHERE ticker=? AND substr(ts,1,10)=? LIMIT 1",
                (ticker, day)).fetchone()
        return row is not None