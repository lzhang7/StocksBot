"""Action vocabulary and sign helpers.

The action space is instrument- and book-specific:
  * equity-long books emit ``buy | flat``
  * future options/short books emit ``call | put | flat`` (or sell)

Every module that used to hardcode the strings 'call'/'put' must go through
this module instead, so the vocabulary stays in one place and the feedback
loop's sign logic can never misread an action (the latent bug this replaces:
``sign = 1.0 if action == "call" else -1.0`` would have scored every winning
``buy`` trade as bearish).
"""

from __future__ import annotations

# Canonical action names
BUY = "buy"
SELL = "sell"
CALL = "call"
PUT = "put"
FLAT = "flat"

# Actions that represent a bullish (long-direction) exposure
_LONG_ACTIONS = frozenset({BUY, CALL})
# Actions that represent a bearish (short-direction) exposure
_SHORT_ACTIONS = frozenset({SELL, PUT})

ALL_ACTIONS = _LONG_ACTIONS | _SHORT_ACTIONS | {FLAT}


def sign_of(action: str) -> float:
    """+1.0 for long-direction actions, -1.0 for short-direction, 0.0 for flat.

    Unknown actions score 0.0 (neutral) rather than being silently treated
    as bearish — fail safe, not fail wrong.
    """
    if action in _LONG_ACTIONS:
        return 1.0
    if action in _SHORT_ACTIONS:
        return -1.0
    return 0.0


def is_directional(action: str) -> bool:
    return action in ALL_ACTIONS and action != FLAT


# Synonyms an LLM might use for a bullish / bearish view, mapped to canonical
# long/short markers. The book layer decides which canonical marker (buy vs
# call, flat vs sell) is legal for its instrument.
_BULLISH = frozenset({"buy", "long", "bullish", "call", "up", "accumulate"})
_BEARISH = frozenset({"sell", "short", "bearish", "put", "down", "reduce"})
_FLATISH = frozenset({"flat", "hold", "none", "no-edge", "no edge", "", "neutral"})


def normalize_direction(direction: str) -> str:
    """Map an LLM verdict direction onto a canonical marker:
    'long' | 'short' | 'flat'. Unknown input degrades to 'flat' (fail safe).
    """
    d = (direction or "").strip().lower()
    if d in _BULLISH:
        return "long"
    if d in _BEARISH:
        return "short"
    if d in _FLATISH:
        return FLAT
    return FLAT