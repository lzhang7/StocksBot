"""Feedback / learning loop.

Three learning mechanisms, all driven by the shadow ledger:

1. Fusion weight adaptation — multiplicative-weights update on the two
   signal components (ML vs LLM) after each resolved trade. Each trade is
   learned from exactly once (high-water-mark `feedback_last_id` in the
   ledger), so repeated runs never re-reinforce old trades.
2. Defensive threshold widening — when rolling hit-rate degrades, the
   call/put thresholds widen automatically (and recover slowly).
3. LLM verdict labelling — every resolved LLM verdict is labelled with the
   realized outcome, building a news→outcome research dataset in the ledger
   (the LLM itself is not fine-tuned; this data documents its calibration).
"""

from __future__ import annotations

import logging
import math

from .ledger import Ledger

log = logging.getLogger(__name__)


def update_fusion_weights(ledger: Ledger, state, cfg) -> None:
    """Multiplicative weights: reinforce the component that 'voted' on
    winning trades, dampen the one behind losing trades.

    Each resolved trade is learned from exactly once: we track a
    high-water-mark signal id in the ledger and only process trades
    newer than it, so repeated runs never re-reinforce old trades.
    """
    lr = float(cfg.get("learning.weight_lr", 0.02))
    last_id = int(ledger.get_state("feedback_last_id", 0))
    rows = ledger.resolved_after(last_id, limit=50)
    directional = [r for r in rows if r["contracts"] and r["contracts"] > 0 and r["pnl"] is not None]
    if not directional:
        # Still advance the mark so future runs don't rescan old rows.
        if rows:
            ledger.set_state("feedback_last_id", max(r["id"] for r in rows))
        return
    wins = sum(1 for r in directional if r["pnl"] > 0)
    hitrate = wins / len(directional)
    log.info("feedback: %d resolved trades in window, hit-rate %.3f", len(directional), hitrate)

    # Signed component values in the trade's direction.
    for r in directional:
        sign = 1.0 if r["action"] == "call" else -1.0
        won = r["pnl"] > 0
        # ML component contributed sign*(ml_score); LLM sign*(llm_score).
        ml_contrib = sign * (r["ml_score"] or 0.0)
        llm_contrib = sign * (r["llm_score"] or 0.0)
        if ml_contrib > 0.05:  # ML pointed the winning/losing way
            state.w_ml *= math.exp(lr if won else -lr)
        if llm_contrib > 0.05:
            state.w_llm *= math.exp(lr if won else -lr)

    state.w_ml = max(0.05, min(5.0, state.w_ml))
    state.w_llm = max(0.05, min(5.0, state.w_llm))
    ledger.set_state("w_ml", state.w_ml)
    ledger.set_state("w_llm", state.w_llm)
    ledger.set_state("feedback_last_id", max(r["id"] for r in rows))
    log.info("fusion weights -> ml=%.3f llm=%.3f (learned from %d new trades)",
             state.w_ml, state.w_llm, len(directional))


def resolve_llm_verdicts(ledger: Ledger, price_histories: dict,
                         horizon: int = 5) -> int:
    """Label pending LLM verdicts with the realized direction once the
    prediction horizon has elapsed. Returns number resolved."""
    pending = ledger.pending_verdicts()
    resolved = 0
    for v in pending:
        ticker = v["ticker"]
        df = price_histories.get(ticker)
        if df is None or df.empty:
            continue
        # verdict ts is ISO with tz; take the date part.
        try:
            vdate = v["ts"][:10]
        except Exception:  # noqa: BLE001
            continue
        idx = df.index.astype(str).str[:10]
        # Include the verdict-date bar itself so the measured window matches
        # the ML target convention (close[t+horizon] vs close[t], t = signal
        # date). Previously this started one day late.
        after = df[idx >= vdate]
        if len(after) < horizon + 1:
            continue  # horizon not elapsed yet
        start_px = float(after["Close"].iloc[0])
        end_px = float(after["Close"].iloc[min(horizon, len(after) - 1)])
        change = (end_px / start_px - 1.0) if start_px else 0.0
        if change > 0.005:
            outcome = "call"
        elif change < -0.005:
            outcome = "put"
        else:
            outcome = "flat"
        ledger.mark_verdict_resolved(v["id"], outcome)
        resolved += 1
    if resolved:
        log.info("resolved %d LLM verdicts with realized outcomes", resolved)
    return resolved