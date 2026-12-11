"""Feedback / learning loop.

Three learning mechanisms, all driven by the shadow ledger:

1. Fusion weight adaptation — multiplicative-weights update on the two
   signal components (ML vs LLM) after each resolved trade. Each trade is
   learned from exactly once (high-water-mark `feedback_last_id` in the
   ledger), so repeated runs never re-reinforce old trades. Weights are
   per-book (v2): rows are grouped by their `book` column.
2. Defensive threshold widening — when rolling hit-rate degrades, the
   long/short thresholds widen automatically (and recover slowly).
3. LLM verdict labelling — every resolved LLM verdict is labelled with the
   realized outcome at *its own book's horizon*, building the news→outcome
   research corpus in the ledger (the LLM itself is not fine-tuned).
"""

from __future__ import annotations

import logging
import math

from .actions import sign_of
from .ledger import Ledger

log = logging.getLogger(__name__)


def update_fusion_weights(ledger: Ledger, states: dict, cfg) -> None:
    """Multiplicative weights per book: reinforce the component that 'voted'
    on winning trades, dampen the one behind losing trades.

    ``states`` maps book name -> FusionState. Sign comes from actions.sign_of
    (the pre-pivot hardcoded ``action == "call"`` check would have scored
    every winning 'buy' trade as bearish — fail-safe by construction now).

    Each resolved trade is learned from exactly once: we track a
    high-water-mark signal id in the ledger and only process trades
    newer than it, so repeated runs never re-reinforce old trades.
    """
    lr = float(cfg.get("learning.weight_lr", 0.02))
    last_id = int(ledger.get_state("feedback_last_id", 0))
    rows = ledger.resolved_after(last_id, limit=50)
    # Group directional trades by book (legacy NULL-book rows -> 'options_v1').
    # A trade is directional when it carries size: equity uses `shares`
    # (contracts=0), options use `contracts`.
    by_book: dict[str, list] = {}
    for r in rows:
        sized = (r["contracts"] or 0) > 0 or (r.get("shares") or 0) > 0
        if sized and r["pnl"] is not None:
            by_book.setdefault(r["book"] or "options_v1", []).append(r)

    if not by_book:
        # Still advance the mark so future runs don't rescan old rows.
        if rows:
            ledger.set_state("feedback_last_id", max(r["id"] for r in rows))
        return

    for book_name, directional in by_book.items():
        state = states.get(book_name)
        if state is None:
            log.warning("feedback: no fusion state for book %r — %d trades unlearned",
                        book_name, len(directional))
            continue
        wins = sum(1 for r in directional if r["pnl"] > 0)
        hitrate = wins / len(directional)
        log.info("feedback[%s]: %d resolved trades, hit-rate %.3f",
                 book_name, len(directional), hitrate)

        for r in directional:
            sign = sign_of(r["action"])
            if sign == 0.0:
                continue  # flat outcome — nothing to reinforce
            won = r["pnl"] > 0
            # Signed component values in the trade's direction.
            ml_contrib = sign * (r["ml_score"] or 0.0)
            llm_contrib = sign * (r["llm_score"] or 0.0)
            if ml_contrib > 0.05:  # ML pointed the winning/losing way
                state.w_ml *= math.exp(lr if won else -lr)
            if llm_contrib > 0.05:
                state.w_llm *= math.exp(lr if won else -lr)

        state.w_ml = max(0.05, min(5.0, state.w_ml))
        state.w_llm = max(0.05, min(5.0, state.w_llm))
        ledger.set_state(f"{book_name}:w_ml", state.w_ml)
        ledger.set_state(f"{book_name}:w_llm", state.w_llm)
        log.info("fusion weights[%s] -> ml=%.3f llm=%.3f (learned from %d trades)",
                 book_name, state.w_ml, state.w_llm, len(directional))

    ledger.set_state("feedback_last_id", max(r["id"] for r in rows))


def resolve_llm_verdicts(ledger: Ledger, price_histories: dict,
                         horizon: int | None = None) -> int:
    """Label pending LLM verdicts with the realized direction once the
    prediction horizon has elapsed. Returns number resolved.

    Each verdict is labelled at its OWN recorded horizon (``horizon_days``
    column, v2) — books never share horizons. ``horizon`` is only a fallback
    for pre-v2 verdict rows without one.
    """
    pending = ledger.pending_verdicts()
    resolved = 0
    for v in pending:
        ticker = v["ticker"]
        df = price_histories.get(ticker)
        if df is None or df.empty:
            continue
        h = int(v["horizon_days"] or horizon or 21)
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
        if len(after) < h + 1:
            continue  # horizon not elapsed yet
        start_px = float(after["Close"].iloc[0])
        end_px = float(after["Close"].iloc[min(h, len(after) - 1)])
        change = (end_px / start_px - 1.0) if start_px else 0.0
        if change > 0.005:
            outcome = "long"
        elif change < -0.005:
            outcome = "short"
        else:
            outcome = "flat"
        ledger.mark_verdict_resolved(v["id"], outcome)
        resolved += 1
    if resolved:
        log.info("resolved %d LLM verdicts with realized outcomes", resolved)