"""Risk management: position sizing, exposure caps, defensive threshold
widening when rolling hit-rate degrades.

v2: sizing is instrument-aware — equity books size through
``instruments.EquityLong``; the premium-budget path here remains for the
future options sleeve. Threshold state fields are long/short (see fusion.py).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    ticker: str
    action: str                # buy | sell | call | put | flat (may be vetoed)
    contracts: int
    reason: str
    vetoed: bool = False


def size_position(action: str, spot: float, premium: float, equity: float,
                  cfg, open_positions: int, open_for_ticker: int) -> RiskDecision:
    """Options-style premium-budget sizing (Phase 3+ seam; v1 books are
    long-only equity and size via instruments.EquityLong instead)."""
    from .actions import FLAT, is_directional

    if action == FLAT or not is_directional(action):
        return RiskDecision("", FLAT, 0, "no signal")
    if premium <= 0 or not math.isfinite(premium):
        return RiskDecision("", action, 0, "invalid premium", vetoed=True)

    max_pos = int(cfg.get("risk.max_open_positions", 5))
    max_per_ticker = int(cfg.get("risk.max_positions_per_ticker", 1))
    if open_positions >= max_pos:
        return RiskDecision("", action, 0, "max open positions reached", vetoed=True)
    if open_for_ticker >= max_per_ticker:
        return RiskDecision("", action, 0, "already positioned in ticker", vetoed=True)

    frac = float(cfg.get("risk.risk_fraction_per_trade", 0.02))
    budget = max(equity, 0.0) * frac
    contracts = int(budget // (premium * 100.0))
    if contracts <= 0:
        return RiskDecision("", action, 0,
                           f"premium ${premium:.2f} too rich for ${budget:.0f} budget",
                           vetoed=True)
    contracts = min(contracts, 100)  # hard per-order cap
    return RiskDecision("", action, contracts,
                       f"budget ${budget:.0f} @ ~${premium:.2f}/sh")


def maybe_defend(state, cfg, rolling_hitrate: float | None) -> tuple[float, float]:
    """Widen thresholds when rolling hit-rate falls below the floor.

    Returns the (possibly updated) (long, short) thresholds. State is mutated.
    Widening is capped at `risk.max_threshold` so repeated degraded runs
    cannot push the thresholds to absurd values.
    """
    floor = float(cfg.get("risk.hitrate_floor", 0.52))
    step = float(cfg.get("risk.threshold_widening_step", 0.05))
    cap = float(cfg.get("risk.max_threshold", 0.90))
    # Note: hitrate == 0.0 (all losses) MUST trigger defence; the previous
    # `> 0` guard silently excluded the worst case.
    if rolling_hitrate is not None and rolling_hitrate < floor:
        state.long_threshold = min(cap, state.long_threshold + step)
        state.short_threshold = max(-cap, state.short_threshold - step)
        log.warning("Defensive mode: rolling hit-rate %.3f < floor %.3f -> "
                    "thresholds widened to [+%.3f, %.3f]",
                    rolling_hitrate, floor, state.long_threshold, state.short_threshold)
    elif rolling_hitrate is not None and rolling_hitrate > floor + 0.08:
        # Recover gradually back toward the configured baseline.
        base_long = float(cfg.get("fusion.long_threshold", 0.35))
        base_short = float(cfg.get("fusion.short_threshold", -0.35))
        state.long_threshold = max(base_long, state.long_threshold - step * 0.5)
        state.short_threshold = min(base_short, state.short_threshold + step * 0.5)
    return state.long_threshold, state.short_threshold