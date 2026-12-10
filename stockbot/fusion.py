"""Signal fusion: combines the calibrated ML direction probability with the
LLM news verdict into a single tradeable score, with adaptive weights that
the feedback loop tunes over time."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FusionState:
    """Persisted, learnable parameters (stored in the ledger DB)."""
    w_ml: float = 0.5
    w_llm: float = 0.5
    call_threshold: float = 0.35
    put_threshold: float = -0.35


@dataclass
class FusedSignal:
    ticker: str
    ml_score: float            # 2*p(up) - 1, in [-1, 1]
    llm_score: float           # in [-1, 1]
    combined: float
    action: str                # call | put | flat
    ml_prob_up: float
    llm_direction: str
    llm_conviction: float
    reasons: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.combined


def fuse(ticker: str, ml_prob_up: float, llm_score: float, llm_direction: str,
         llm_conviction: float, state: FusionState, cfg) -> FusedSignal:
    w_ml = max(0.0, state.w_ml)
    w_llm = max(0.0, state.w_llm)
    total_w = w_ml + w_llm if (w_ml + w_llm) > 0 else 1.0
    ml_score = 2.0 * ml_prob_up - 1.0
    combined = (w_ml * ml_score + w_llm * llm_score) / total_w

    min_p = float(cfg.get("fusion.min_ml_probability", 0.55))
    require_agreement = bool(cfg.get("fusion.require_llm_agreement", True))

    reasons: list[str] = []
    action = "flat"
    if combined >= state.call_threshold and ml_prob_up >= min_p:
        action = "call"
    elif combined <= state.put_threshold and (1.0 - ml_prob_up) >= min_p:
        action = "put"

    if action != "flat" and require_agreement and llm_direction not in ("flat", action):
        # LLM actively disagrees with the fused direction -> stand aside.
        reasons.append(f"blocked: LLM says '{llm_direction}' vs fused '{action}'")
        action = "flat"

    if action == "call":
        reasons.append(f"combined {combined:+.3f} >= +{state.call_threshold:.3f}")
    elif action == "put":
        reasons.append(f"combined {combined:+.3f} <= {state.put_threshold:.3f}")
    else:
        reasons.append(f"combined {combined:+.3f} within thresholds "
                       f"[{state.put_threshold:.3f}, +{state.call_threshold:.3f}]")

    return FusedSignal(
        ticker=ticker, ml_score=ml_score, llm_score=llm_score,
        combined=combined, action=action, ml_prob_up=ml_prob_up,
        llm_direction=llm_direction, llm_conviction=llm_conviction,
        reasons=reasons,
    )