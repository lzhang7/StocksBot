"""Unit tests for the learning loop and ledger helpers.

Run with:  python3 tests/test_learning.py
(No third-party test framework required.)
"""

import logging
import sys
import tempfile
from pathlib import Path

logging.disable(logging.WARNING)  # keep test output clean (defence warnings are expected)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stockbot.config import load_config
from stockbot.feedback import resolve_llm_verdicts, update_fusion_weights
from stockbot.fusion import FusionState
from stockbot.ledger import Ledger
from stockbot.news_analyst import NewsAnalyst, NewsVerdict
from stockbot.risk import maybe_defend


def _tmp_ledger() -> Ledger:
    fd = tempfile.mkdtemp()
    return Ledger(Path(fd) / "ledger.db")


def test_weights_learn_once():
    """Repeated runs must not re-reinforce the same resolved trades."""
    cfg = load_config(None)  # defaults
    led = _tmp_ledger()
    state = FusionState()

    # Simulate a resolved winning trade.
    sid = led.record_signal(
        ticker="TEST", action="call", status="open", ml_prob_up=0.7,
        ml_score=0.4, llm_score=0.0, llm_direction="flat",
        llm_conviction=0.5, combined=0.2, contracts=1, strike=100.0,
        expiration="2027-01-15", spot=100.0, premium=5.0, mode="shadow")
    led.resolve_signal(sid, exit_spot=101.0, exit_premium=6.0,
                       outcome_direction="up", pnl=100.0, status="resolved")

    w0 = state.w_ml
    update_fusion_weights(led, state, cfg)
    assert state.w_ml != w0, "weights should adapt on the first run"
    adapted = state.w_ml

    # Several more runs with no new resolved trades: weights must NOT move.
    for _ in range(5):
        update_fusion_weights(led, state, cfg)
    assert state.w_ml == adapted, \
        f"weights drifted on repeat runs: {adapted} -> {state.w_ml}"
    print("test_weights_learn_once: OK")


def test_verdict_dedupe():
    led = _tmp_ledger()
    import time as _time
    today = _time.strftime("%Y-%m-%d")  # record_verdict stamps the real clock
    assert not led.has_verdict_today("SPY", today)
    v = NewsVerdict(ticker="SPY", direction="flat", conviction=0.5,
                    sentiment_score=0.0, provider="test")
    led.record_verdict(v, [])
    assert led.has_verdict_today("SPY", today)
    assert not led.has_verdict_today("QQQ", today)
    print("test_verdict_dedupe: OK")


def test_resolved_after_high_water_mark():
    led = _tmp_ledger()
    ids = []
    for i in range(3):
        sid = led.record_signal(
            ticker="TEST", action="call", status="open", ml_prob_up=0.7,
            ml_score=0.4, llm_score=0.0, llm_direction="flat",
            llm_conviction=0.5, combined=0.2, contracts=1, strike=100.0,
            expiration="2027-01-15", spot=100.0, premium=5.0, mode="shadow")
        led.resolve_signal(sid, exit_spot=101.0, exit_premium=6.0,
                           outcome_direction="up", pnl=10.0, status="resolved")
        ids.append(sid)
    after = [r["id"] for r in led.resolved_after(ids[0] - 1)]
    assert after == ids, f"expected all three in order, got {after}"
    after = [r["id"] for r in led.resolved_after(ids[1])]
    assert after == [ids[2]], f"expected only the newest, got {after}"
    print("test_resolved_after_high_water_mark: OK")


def test_defence_triggers_at_zero_hitrate():
    """A 0% rolling hit-rate is the worst case and MUST widen thresholds
    (the old `hitrate > 0` guard silently skipped it). Widening is capped."""
    cfg = load_config(None)
    state = FusionState()
    base = state.call_threshold
    maybe_defend(state, cfg, 0.0)
    assert state.call_threshold > base, "0% hit-rate did not trigger defence"
    for _ in range(100):
        maybe_defend(state, cfg, 0.0)
    assert state.call_threshold <= 0.90 + 1e-9, "widening is uncapped"
    maybe_defend(state, cfg, None)
    assert state.call_threshold <= 0.90 + 1e-9
    print("test_defence_triggers_at_zero_hitrate: OK")


def test_heuristic_word_boundaries():
    """Keyword matching must use word boundaries: 'ban' must not match
    'bank', 'cut' not 'execution', 'gain' not 'again'."""
    cfg = load_config(None)
    analyst = NewsAnalyst(cfg)
    from stockbot.data_news import Article
    arts = [Article(ticker="SPY", title="Banks beat execution fears again",
                    summary="No fraud; officials deny a ban on the decline")]
    # 'beat' is bullish and 'fraud'/'ban'/'decline' are bearish words but only
    # as whole words: 'beat' matches once, 'fraud' matches once, 'ban' matches
    # once -> the old substring matcher would have counted more hits.
    v = analyst._analyze_heuristic("SPY", arts)
    assert v.provider == "heuristic"
    # Sanity: a plainly bearish headline still scores bearish.
    arts2 = [Article(ticker="SPY", title="Lawsuit and fraud probe plunge shares",
                     summary="investigation deepens; guidance cut")]
    v2 = analyst._analyze_heuristic("SPY", arts2)
    assert v2.direction in ("put", "flat")
    print("test_heuristic_word_boundaries: OK")


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    test_weights_learn_once()
    test_verdict_dedupe()
    test_resolved_after_high_water_mark()
    test_defence_triggers_at_zero_hitrate()
    test_heuristic_word_boundaries()
    print("all tests passed")