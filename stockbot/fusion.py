"""Signal fusion: combines the calibrated ML direction probability with the
LLM news verdict into a single tradeable score, with adaptive weights that
the feedback loop tunes over time.

v2: the action vocabulary is book-specific (see actions.py). ``fuse`` takes
the legal action space for the book — equity-long books use ("buy", None)
meaning long-only (bearish fused signals become informational flats); future
options books will use ("call", "put").
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .actions import FLAT, normalize_direction, sign_of


@dataclass
class FusionState:
    """Persisted, learnable parameters (stored in the ledger DB, per book)."""
    w_ml: float = 0.5
    w_llm: float = 0.5
    long_threshold: float = 0.35
    short_threshold: float = -0.35


@dataclass
class FusedSignal:
    ticker: str
    ml_score: float            # 2*p(up) - 1, in [-1, 1]
    llm_score: float           # in [-1, 1]
    combined: float
    action: str                # book action space: buy | flat | (call | put)
    ml_prob_up: float
    llm_direction: str
    llm_conviction: float
    reasons: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.combined


def gate(combined: float, ml_prob_up: float, llm_normalized: str,
         state: FusionState, cfg, long_action: str = "buy",
         short_action: str | None = None) -> tuple[str, list[str]]:
    """The single source of truth for the trade gate (shared by the live
    pipeline AND the backtest — they must not diverge).

    Returns (action, reasons). ``llm_normalized`` is 'long'/'short'/'flat'
    (from actions.normalize_direction). ``short_action=None`` means the book
    is long-only: a bearish fused signal yields FLAT (with an explanatory
    reason), never a short position.
    """
    min_p = float(cfg.get("fusion.min_ml_probability", 0.55))
    require_agreement = bool(cfg.get("fusion.require_llm_agreement", True))

    reasons: list[str] = []
    action = FLAT
    if combined >= state.long_threshold and ml_prob_up >= min_p:
        action = long_action
    elif (short_action is not None and combined <= state.short_threshold
          and (1.0 - ml_prob_up) >= min_p):
        action = short_action

    if action != FLAT and require_agreement:
        want = "long" if sign_of(action) > 0 else "short"
        if llm_normalized not in (FLAT, want):
            # LLM actively disagrees with the fused direction -> stand aside.
            reasons.append(f"blocked: LLM says '{llm_normalized}' vs fused '{action}'")
            action = FLAT

    if action != FLAT:
        side = "long" if sign_of(action) > 0 else "short"
        thr = state.long_threshold if side == "long" else state.short_threshold
        reasons.append(f"combined {combined:+.3f} {'>=' if side == 'long' else '<='} {thr:+.3f}")
    else:
        reasons.append(f"combined {combined:+.3f} within thresholds "
                       f"[{state.short_threshold:.3f}, +{state.long_threshold:.3f}]")
    return action, reasons


def fuse(ticker: str, ml_prob_up: float, llm_score: float, llm_direction: str,
         llm_conviction: float, state: FusionState, cfg,
         long_action: str = "buy", short_action: str | None = None) -> FusedSignal:
    w_ml = max(0.0, state.w_ml)
    w_llm = max(0.0, state.w_llm)
    total_w = w_ml + w_llm if (w_ml + w_llm) > 0 else 1.0
    ml_score = 2.0 * ml_prob_up - 1.0
    combined = (w_ml * ml_score + w_llm * llm_score) / total_w

    llm_normalized = normalize_direction(llm_direction)
    action, reasons = gate(combined, ml_prob_up, llm_normalized, state, cfg,
                           long_action=long_action, short_action=short_action)

    return FusedSignal(
        ticker=ticker, ml_score=ml_score, llm_score=llm_score,
        combined=combined, action=action, ml_prob_up=ml_prob_up,
        llm_direction=llm_direction, llm_conviction=llm_conviction,
        reasons=reasons,
    )