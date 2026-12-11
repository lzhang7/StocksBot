"""Instrument layer: what a trade actually *is*.

An instrument knows how to:
  1. size a position from a signal + equity + risk config,
  2. value an open position at current spot (mark-to-market),
  3. decide whether an open position should exit (exit rules).

v1 ships one instrument: ``EquityLong`` (long-only shares/ETFs, owner
decision: start long-only). Future instruments (options call/put, short)
plug in behind the same seam without touching the pipeline.

Exit rules for EquityLong (owner use case: "buy at the 21d horizon and
sell at or before $[highest likely value]"):
  * **target hit** — spot >= target_price  → exit (take profit),
  * **deadline**   — today >= deadline_date → exit (time-based discipline),
  * **stop**       — spot <= stop_price (if configured, default off).

Exit reasons are recorded in the ledger so resolved-trade stats can separate
"target hit" from "deadline" from "stop" outcomes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, timedelta

log = logging.getLogger(__name__)


@dataclass
class SizeDecision:
    shares: int
    reason: str
    vetoed: bool = False


@dataclass
class ExitDecision:
    exit_: bool
    reason: str = ""          # target | deadline | stop | ""
    exit_spot: float | None = None


def _business_days_ahead(n: int, start: date | None = None) -> str:
    """ISO date n *trading days* ahead (weekends skipped; holidays are not —
    the market calendar lives in the price history, and a deadline landing on
    a weekend/holiday simply exits at the next tradeable bar)."""
    d = start or date.today()
    added = 0
    while added < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            added += 1
    return d.isoformat()


class EquityLong:
    """Long-only equity/ETF instrument.

    Sizing: dollar risk budget = equity * risk_fraction_per_trade, converted
    to shares at spot. Optional inverse-vol scaling keeps a 60-vol name from
    receiving the same share count as SPY (config: risk.vol_scale_sizing).
    """

    kind = "equity-long"

    def __init__(self, cfg):
        self.cfg = cfg

    # ---------------- sizing ---------------- #

    def size(self, *, signal_score: float, spot: float, equity: float,
             open_positions: int, open_for_ticker: int,
             ann_vol: float | None = None) -> SizeDecision:
        max_pos = int(self.cfg.get("risk.max_open_positions", 5))
        max_per_ticker = int(self.cfg.get("risk.max_positions_per_ticker", 1))
        if open_positions >= max_pos:
            return SizeDecision(0, "max open positions reached", vetoed=True)
        if open_for_ticker >= max_per_ticker:
            return SizeDecision(0, "already positioned in ticker", vetoed=True)
        if not math.isfinite(spot) or spot <= 0:
            return SizeDecision(0, "invalid spot", vetoed=True)

        frac = float(self.cfg.get("risk.risk_fraction_per_trade", 0.02))
        budget = max(equity, 0.0) * frac
        shares = int(budget // spot)

        # Optional inverse-vol scaling: scale the budget by ref_vol/ann_vol,
        # clamped so no position gets more than 2x or less than 0.25x budget.
        if bool(self.cfg.get("risk.vol_scale_sizing", False)) and ann_vol and ann_vol > 0:
            ref_vol = float(self.cfg.get("risk.ref_ann_vol", 0.20))
            scale = min(2.0, max(0.25, ref_vol / ann_vol))
            shares = int((budget * scale) // spot)

        if shares <= 0:
            return SizeDecision(0, f"budget ${budget:.0f} < 1 share @ ${spot:.2f}",
                               vetoed=True)
        shares = min(shares, int(self.cfg.get("risk.max_shares_per_order", 10000)))
        return SizeDecision(shares, f"budget ${budget:.0f} @ ${spot:.2f}/sh")

    # ---------------- valuation ---------------- #

    def valuation(self, *, spot: float, entry_price: float, shares: int) -> float:
        """Mark-to-market value of the position (cash equivalent, not P&L)."""
        return max(spot, 0.0) * shares

    def pnl(self, *, spot: float, entry_price: float, shares: int) -> float:
        """Realized-style P&L if exited at `spot` (before commissions)."""
        return (spot - entry_price) * shares

    # ---------------- exit rules ---------------- #

    def exit_check(self, *, spot: float, target_price: float | None,
                   deadline: str | None, stop_price: float | None,
                   today: str | None = None) -> ExitDecision:
        today = today or date.today().isoformat()
        if target_price is not None and target_price > 0 and spot >= target_price:
            return ExitDecision(True, "target", spot)
        if stop_price is not None and stop_price > 0 and spot <= stop_price:
            return ExitDecision(True, "stop", spot)
        if deadline is not None and today >= deadline:
            return ExitDecision(True, "deadline", spot)
        return ExitDecision(False)


class OptionsInstrument:
    """Seam for the future options sleeve (Phase 3+). Deliberately inert:
    the v1 pipeline never constructs it, and raising loudly here keeps the
    seam honest until it is implemented."""

    kind = "options"

    def __init__(self, cfg):
        self.cfg = cfg

    def size(self, **kw):
        raise NotImplementedError("Options instrument is a Phase 3+ seam.")

    def valuation(self, **kw):
        raise NotImplementedError("Options instrument is a Phase 3+ seam.")

    def pnl(self, **kw):
        raise NotImplementedError("Options instrument is a Phase 3+ seam.")

    def exit_check(self, **kw):
        raise NotImplementedError("Options instrument is a Phase 3+ seam.")


_INSTRUMENTS = {"equity-long": EquityLong, "options": OptionsInstrument}


def make_instrument(kind: str, cfg):
    try:
        return _INSTRUMENTS[kind](cfg)
    except KeyError:
        raise ValueError(
            f"unknown instrument kind {kind!r}; available: {sorted(_INSTRUMENTS)}") from None