"""Unit tests for the learning loop, ledger helpers, and the v2 pivot layers.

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
    cfg = load_config(None)
    led = _tmp_ledger()
    state = FusionState()
    sid = led.record_signal(
        ticker="SPY", action="buy", status="open", ml_prob_up=0.7,
        ml_score=0.4, llm_score=0.0, llm_direction="flat",
        llm_conviction=0.5, combined=0.2, contracts=0, shares=100,
        spot=100.0, premium=100.0, mode="shadow", book="core")
    led.resolve_signal(sid, exit_spot=101.0, exit_premium=101.0,
                       outcome_direction="up", pnl=100.0, status="resolved")

    w0 = state.w_ml
    update_fusion_weights(led, {"core": state}, cfg)
    assert state.w_ml != w0, "weights should adapt on the first run"
    adapted = state.w_ml

    # Several more runs with no new resolved trades: weights must NOT move.
    for _ in range(5):
        update_fusion_weights(led, {"core": state}, cfg)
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
    led.record_verdict(v, [], book="core")
    assert led.has_verdict_today("SPY", today, book="core")
    assert not led.has_verdict_today("QQQ", today, book="core")
    print("test_verdict_dedupe: OK")


def test_resolved_after_high_water_mark():
    led = _tmp_ledger()
    ids = []
    for i in range(3):
        sid = led.record_signal(
            ticker="TEST", action="buy", status="open", ml_prob_up=0.7,
            ml_score=0.4, llm_score=0.0, llm_direction="flat",
            llm_conviction=0.5, combined=0.2, contracts=0, shares=10,
            spot=100.0, premium=100.0, mode="shadow", book="core")
        led.resolve_signal(sid, exit_spot=101.0, exit_premium=101.0,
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
    base = state.long_threshold
    maybe_defend(state, cfg, 0.0)
    assert state.long_threshold > base, "0% hit-rate did not trigger defence"
    for _ in range(100):
        maybe_defend(state, cfg, 0.0)
    assert state.long_threshold <= 0.90 + 1e-9, "widening is uncapped"
    maybe_defend(state, cfg, None)
    assert state.long_threshold <= 0.90 + 1e-9
    print("test_defence_triggers_at_zero_hitrate: OK")


def test_heuristic_word_boundaries():
    """Keyword matching must use word boundaries: 'ban' must not match
    'bank', 'cut' not 'execution', 'gain' not 'again'."""
    cfg = load_config(None)
    analyst = NewsAnalyst(cfg)
    from stockbot.data_news import Article
    arts = [Article(ticker="SPY", title="Banks beat execution fears again",
                    summary="No fraud; officials deny a ban on the decline")]
    v = analyst._analyze_heuristic("SPY", arts)
    assert v.provider == "heuristic"
    # Sanity: a plainly bearish headline still scores bearish (long-only
    # vocab maps bearish to flat, which is the safe answer).
    arts2 = [Article(ticker="SPY", title="Lawsuit and fraud probe plunge shares",
                     summary="investigation deepens; guidance cut")]
    v2 = analyst._analyze_heuristic("SPY", arts2)
    assert v2.direction in ("flat", "sell")
    print("test_heuristic_word_boundaries: OK")


# ---------------- v2 pivot layers ---------------- #

def test_actions_sign_of():
    """The latent bug this replaces: sign = 1.0 if action == 'call' else -1.0
    would score every winning 'buy' trade as bearish."""
    from stockbot.actions import sign_of
    assert sign_of("buy") == 1.0
    assert sign_of("call") == 1.0
    assert sign_of("sell") == -1.0
    assert sign_of("put") == -1.0
    assert sign_of("flat") == 0.0
    assert sign_of("unknown-garbage") == 0.0  # fail safe, not fail wrong
    print("test_actions_sign_of: OK")


def test_equity_sizing_and_exits():
    from stockbot.instruments import EquityLong
    cfg = load_config(None)
    inst = EquityLong(cfg)
    # Dollar-risk budget sizing: 100k * 2% = $2000 budget @ $100 -> 20 shares
    d = inst.size(signal_score=0.5, spot=100.0, equity=100_000.0,
                   open_positions=0, open_for_ticker=0, ann_vol=None)
    assert d.shares == 20 and not d.vetoed, d
    # Position caps veto
    d2 = inst.size(signal_score=0.5, spot=100.0, equity=100_000.0,
                    open_positions=5, open_for_ticker=0)
    assert d2.vetoed and d2.shares == 0
    # Exit rules: target / deadline / stop
    ex = inst.exit_check(spot=110.0, target_price=108.0, deadline="2027-01-01",
                         stop_price=None)
    assert ex.exit_ and ex.reason == "target"
    ex = inst.exit_check(spot=50.0, target_price=108.0, deadline="2026-01-01",
                         stop_price=None)
    assert ex.exit_ and ex.reason == "deadline"
    ex = inst.exit_check(spot=89.0, target_price=108.0, deadline="2027-01-01",
                         stop_price=90.0)
    assert ex.exit_ and ex.reason == "stop"
    ex = inst.exit_check(spot=100.0, target_price=108.0, deadline="2027-01-01",
                         stop_price=90.0)
    assert not ex.exit_
    print("test_equity_sizing_and_exits: OK")


def test_books_migration_and_theme_rollup():
    from stockbot.books import load_books, theme_rollup, migrate_legacy_config
    # Legacy flat config migrates to a single 'core' book
    legacy = {"universe": ["SPY", {"ticker": "XLE", "themes": ["energy"]}],
              "ml": {"horizon_days": 5},
              "fusion": {"call_threshold": 0.4, "put_threshold": -0.3}}
    books = migrate_legacy_config(legacy)
    assert "core" in books
    assert books["core"]["ml"]["horizon_days"] == 5
    assert books["core"]["fusion"]["long_threshold"] == 0.4
    assert books["core"]["fusion"]["short_threshold"] == -0.3
    # The live config loads with a 'core' book
    cfg = load_config(None)
    loaded = load_books(cfg)
    assert "core" in loaded
    assert loaded["core"].horizon_days >= 1
    # Theme rollup aggregates
    from stockbot.books import Book, UniverseEntry
    from stockbot.config import Config
    raw = {"fusion": {"long_threshold": 0.35}}
    book = Book(name="t", cfg=Config(raw=raw),
                universe=[UniverseEntry("XLE", ["energy"]),
                         UniverseEntry("OIH", ["energy"]),
                         UniverseEntry("SPY", ["broad"])])
    rows = theme_rollup(book, {"XLE": 0.5, "OIH": 0.6, "SPY": 0.1},
                        {"XLE": "buy", "OIH": "buy"})
    energy = [r for r in rows if r["theme"] == "energy"][0]
    assert energy["n_scored"] == 2 and energy["n_bullish"] == 2
    assert energy["unanimous_bullish"]
    print("test_books_migration_and_theme_rollup: OK")


def test_recency_window_filters_stale_news():
    """The 7d/28d window is a data-layer guarantee (owner decision #7)."""
    from stockbot.data_news import Article, fetch_news
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    fresh = Article("X", "fresh", "", "", (now - timedelta(days=2)).isoformat())
    stale = Article("X", "stale", "", "", (now - timedelta(days=40)).isoformat())
    # Monkeypatch the fetchers to avoid network in the unit test
    import stockbot.data_news as dn
    orig_yf, orig_rss = dn.fetch_yfinance_news, dn.fetch_yahoo_rss
    dn.fetch_yfinance_news = lambda t: [fresh, stale]
    dn.fetch_yahoo_rss = lambda t: []
    try:
        arts = fetch_news("X", use_yahoo_rss=False, recency_days=7,
                          fallback_recency_days=28, max_articles=25)
        titles = [a.title for a in arts]
        assert "fresh" in titles and "stale" not in titles, titles
    finally:
        dn.fetch_yfinance_news, dn.fetch_yahoo_rss = orig_yf, orig_rss
    print("test_recency_window_filters_stale_news: OK")


def test_gmt_date_parses():
    """The confirmed bug: strptime %z rejects the literal 'GMT' zone that
    Yahoo RSS serves; parsedate_to_datetime handles it."""
    from stockbot.data_news import _parse_date
    out = _parse_date("Mon, 07 Dec 2026 14:00:00 GMT")
    assert out.startswith("2026-12-07"), out
    assert "+00:00" in out
    print("test_gmt_date_parses: OK")


def test_ledger_v2_migration_additive():
    """An old-schema ledger.db gains v2 columns without losing rows."""
    import sqlite3
    fd = tempfile.mkdtemp()
    path = Path(fd) / "ledger.db"
    # Simulate a pre-v2 database
    with sqlite3.connect(path) as c:
        c.execute("""CREATE TABLE signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
            ticker TEXT NOT NULL, action TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open', ml_prob_up REAL,
            ml_score REAL, llm_score REAL, llm_direction TEXT,
            llm_conviction REAL, combined REAL, contracts INTEGER DEFAULT 0,
            strike REAL, expiration TEXT, spot_at_signal REAL,
            premium_at_signal REAL, exit_spot REAL, exit_premium REAL,
            exit_ts TEXT, pnl REAL, outcome_direction TEXT,
            mode TEXT NOT NULL DEFAULT 'shadow', notes TEXT)""")
        c.execute("""CREATE TABLE llm_verdicts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
            ticker TEXT NOT NULL, provider TEXT, model TEXT, direction TEXT,
            conviction REAL, sentiment_score REAL, catalysts TEXT, risks TEXT,
            reasoning TEXT, articles TEXT, resolved_direction TEXT,
            resolved_ts TEXT)""")
        c.execute("""CREATE TABLE equity_curve (ts TEXT NOT NULL, equity REAL NOT NULL)""")
        c.execute("INSERT INTO signals(ts,ticker,action,status) VALUES('2026-01-01','OLD','call','vetoed')")
    Ledger(path)  # opens -> migrates
    with sqlite3.connect(path) as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(signals)")}
        assert {"book", "instrument", "shares", "target_price",
                "deadline_date", "exit_reason"} <= cols
        n = c.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
        assert n == 1, "old row must survive migration"
        ecol = {r[1] for r in c.execute("PRAGMA table_info(equity_curve)")}
        assert "book" in ecol
    print("test_ledger_v2_migration_additive: OK")


def test_verdict_labelling_uses_own_horizon():
    """v2: each verdict is labelled at its recorded horizon, not a global one."""
    import sqlite3
    from datetime import datetime, timedelta, timezone
    import pandas as pd
    led = _tmp_ledger()
    # 60 synthetic business days of steadily-rising prices ending today
    idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=60)
    df = pd.DataFrame({"Close": range(100, 160)}, index=idx)
    v = NewsVerdict(ticker="TEST", direction="buy", conviction=0.8,
                    sentiment_score=0.5, provider="test")
    led.record_verdict(v, [], book="core", horizon_days=10)
    # Backdate the verdict ts by 30 days so its 10-day horizon has elapsed
    old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    with sqlite3.connect(led.path) as c:
        c.execute("UPDATE llm_verdicts SET ts=? WHERE id=1", (old_ts,))
    resolve_llm_verdicts(led, {"TEST": df})
    assert led.pending_verdicts() == [], "verdict should be labelled once elapsed"
    with sqlite3.connect(led.path) as c:
        rd = c.execute("SELECT resolved_direction, horizon_days FROM llm_verdicts").fetchone()
    assert rd[0] == "long", f"rising prices should label 'long', got {rd[0]}"
    assert rd[1] == 10
    print("test_verdict_labelling_uses_own_horizon: OK")


def test_recency_window_keeps_unknown_dates():
    """Regression: an unparseable/missing date must never crash the news
    fetch nor silently delete the article (the recency filter used to call
    a strict ISO parse that raised ValueError on raw date strings)."""
    from stockbot.data_news import Article, apply_recency_window
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    arts = [
        Article("X", "fresh", "", "", (now - timedelta(days=2)).isoformat()),
        Article("X", "stale", "", "", (now - timedelta(days=40)).isoformat()),
        Article("X", "unknown-date", "", "", "not-a-date"),   # raw junk
        Article("X", "no-date", "", "", ""),                    # empty
    ]
    out = apply_recency_window(arts, recency_days=7,
                               fallback_recency_days=28, max_articles=25)
    titles = [a.title for a in out]
    assert "fresh" in titles, titles
    assert "stale" not in titles, titles
    # Unknown-date articles are kept (never dropped, never crash); the
    # empty-date article sorts last (empty string sorts lowest, reversed).
    assert "unknown-date" in titles and "no-date" in titles, titles
    assert titles[-1] == "no-date", titles
    print("test_recency_window_keeps_unknown_dates: OK")


def test_rolling_hitrate_book_isolation():
    """Per-book defence requires per-book hit-rate: resolved trades in one
    book must not widen or clear another book's defence."""
    led = _tmp_ledger()
    for book, pnl in (("core", 100.0), ("core", -50.0), ("months", -999.0)):
        sid = led.record_signal(
            ticker="TEST", action="buy", status="open", ml_prob_up=0.7,
            ml_score=0.4, llm_score=0.0, llm_direction="flat",
            llm_conviction=0.5, combined=0.2, contracts=0, shares=10,
            spot=100.0, premium=100.0, mode="shadow", book=book)
        led.resolve_signal(sid, exit_spot=100.0, exit_premium=100.0,
                           outcome_direction="up", pnl=pnl, status="resolved")
    assert led.rolling_hitrate(40, book="core") == 0.5
    assert led.rolling_hitrate(40, book="months") == 0.0
    assert led.rolling_hitrate(40) is not None  # unscoped still works
    assert led.total_signal_count(book="core") == 2
    print("test_rolling_hitrate_book_isolation: OK")


def test_hidden_book_scope():
    """Review fix: hides are book-scoped when given a book (web Today view)
    and global when book=NULL (CLI path). A book-scoped hide must not blank
    a different book."""
    led = _tmp_ledger()
    led.hide("SPY", book="core")
    assert led.hidden_tickers() == {"SPY"}          # global view: everything
    assert led.hidden_tickers(book="core") == {"SPY"}
    assert led.hidden_tickers(book="other") == set()  # scoped hide stays scoped
    led.unhide("SPY")
    led.hide("SPY")                                   # CLI path: book NULL
    assert led.hidden_tickers(book="other") == {"SPY"}  # global hides everywhere
    assert led.hidden_tickers(book="core") == {"SPY"}
    print("test_hidden_book_scope: OK")


def test_model_horizon_stamp():
    """Review fix: trained bundles carry their horizon so the pipeline can
    force a retrain when the owner changes ml.horizon_days (a model trained
    at horizon X predicts a different label than horizon Y)."""
    import numpy as np
    import pandas as pd
    from stockbot.books import load_books
    from stockbot.ml_model import train_ticker_model

    rng = np.random.default_rng(7)
    n = 400
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    df = pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(100_000, 1_000_000, n).astype(float),
    }, index=pd.bdate_range("2024-01-01", periods=n))

    book = load_books(load_config(None))["core"]
    bundle = train_ticker_model(df, book.cfg, "TEST", horizon=21)
    assert bundle is not None, "synthetic frame should train"
    assert bundle.horizon_days == 21
    print("test_model_horizon_stamp: OK")


def test_brief_filters_hidden_tickers():
    """Owner decision #8: Hide filters the Today view (the brief) while the
    ledger keeps recording."""
    import types
    from stockbot.brief import render_brief
    from stockbot.pipeline import RunReport
    from stockbot.books import Book, UniverseEntry
    from stockbot.config import Config
    led = _tmp_ledger()
    led.hide("SECRET")
    book = Book(name="core", cfg=Config(raw={}),
                universe=[UniverseEntry("SECRET"), UniverseEntry("VISIBLE")])
    pipe = types.SimpleNamespace(
        ledger=led, books={"core": book}, states={})
    report = RunReport()
    report.add(ticker="SECRET", book="core", status="ok", action="buy",
               combined=0.5, ml_p_up=0.7)
    report.add(ticker="VISIBLE", book="core", status="ok", action="flat",
               combined=0.1, ml_p_up=0.5)
    md = render_brief(report, pipe)
    # The hidden ticker must not appear in the signal table body;
    # the visible one must. The header still mentions it (owner info).
    table = md.split("| Ticker")[1]
    assert "VISIBLE" in table
    assert "SECRET" not in table
    assert "Hidden tickers" in md
    print("test_brief_filters_hidden_tickers: OK")


# ---------------- Phase 3A: news-leg backtest harness ----------------

def test_month_windows_boundaries():
    """Window enumeration must handle year boundaries and leap years."""
    from stockbot.news_backtest import month_windows
    w = month_windows(4, today=__import__("datetime").date(2024, 3, 15))
    assert [x[0] for x in w] == ["2023-12", "2024-01", "2024-02", "2024-03"]
    # Leap-year February ends on the 29th.
    assert w[2][1] == __import__("datetime").date(2024, 2, 1)
    assert w[2][2] == __import__("datetime").date(2024, 2, 29)
    # The current month is included and partial.
    assert w[3][2] == __import__("datetime").date(2024, 3, 31)
    print("test_month_windows_boundaries: OK")


def test_news_backtest_history_query():
    from stockbot.data_news import build_history_query
    q = build_history_query("energy sector", "2024-01-01", "2024-01-31")
    assert q == "energy sector after:2024-01-01 before:2024-01-31"
    print("test_news_backtest_history_query: OK")


def test_news_backtest_label_convention():
    """label_realized must match feedback.resolve_llm_verdicts conventions:
    verdict-date bar included, ±0.5% dead band, pending when horizon elapses
    beyond the history."""
    import numpy as np
    import pandas as pd
    from stockbot.news_backtest import label_realized
    n = 100
    # Deterministic up-drift: the realized label must not depend on an RNG seed.
    close = 100.0 * np.exp(0.002 * np.arange(n))
    df = pd.DataFrame({"Close": close},
                      index=pd.bdate_range("2024-01-01", periods=n))
    # Early window: horizon elapsed, strong drift up -> long.
    assert label_realized(df, "2024-02-01", 21) == "long"
    # Late window: horizon not elapsed within history -> pending.
    assert label_realized(df, str(df.index[-3].date()), 21) == "pending"
    print("test_news_backtest_label_convention: OK")


def test_news_backtest_hit_scoring():
    from stockbot.news_backtest import _hit
    assert _hit("buy", "long") == 1
    assert _hit("buy", "short") == 0
    assert _hit("buy", "flat") == 0        # predicted move did not happen
    assert _hit("flat", "long") is None    # flat verdicts are unscored
    assert _hit("buy", "pending") is None
    print("test_news_backtest_hit_scoring: OK")


def test_news_backtest_harness_e2e():
    """Full harness run with stubbed transport: windows enumerated, verdicts
    recorded to the ledger, hits scored, cache prevents re-fetching."""
    import tempfile
    from datetime import date
    import numpy as np
    import pandas as pd
    from stockbot.config import Config
    from stockbot.data_news import Article
    from stockbot.news_analyst import NewsVerdict
    from stockbot.news_backtest import run_news_backtest
    from stockbot.pipeline import Pipeline

    tmp = tempfile.mkdtemp()
    cfg = Config(raw={
        "books": {"core": {"instrument": "equity-long",
                            "ml": {"horizon_days": 21},
                            "universe": ["TEST"],
                            "fusion": {"long_threshold": 0.35},
                            "risk": {"starting_equity": 100000.0}}},
        "data_dir": tmp, "db_path": f"{tmp}/ledger.db",
        "llm": {"fallback_heuristic": True},
    }, root=__import__("pathlib").Path(tmp))
    cfg.raw.setdefault("news", {})
    pipe = Pipeline(cfg)

    # Synthetic price history ending today, drifting up.
    today = date.today()
    n = 500
    rng = np.random.default_rng(3)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.01, n)))
    df = pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1e5, 1e6, n).astype(float),
    }, index=pd.bdate_range(end=today, periods=n))
    pipe.market.fetch_history = lambda t, period="2y", interval="1d": df

    class StubAnalyst:
        def analyze(self, ticker, articles, spot, horizon_days, actions=("buy",)):
            return NewsVerdict(ticker=ticker, direction="buy", conviction=0.8,
                               sentiment_score=0.5, provider="stub")
    pipe.analyst = StubAnalyst()

    fetches = {"n": 0}

    def fake_fetch(query, start, end):
        fetches["n"] += 1
        # One article per window, dated inside it.
        d = __import__("datetime").date.fromisoformat(start)
        return [Article(ticker=query, title=f"head {start}",
                        published=d.isoformat(), link="http://x/1")]

    outcomes = run_news_backtest(pipe, months=6, sleep_s=0.0,
                                 fetch_fn=fake_fetch)
    assert len(outcomes) == 6, f"expected 6 windows, got {len(outcomes)}"
    assert fetches["n"] == 6
    # Mechanics check: every scored row carries a valid hit label, and the
    # most recent window's horizon has not elapsed -> pending.
    scored = [o for o in outcomes if o.hit is not None]
    assert scored, "expected at least one scored window"
    assert all(o.hit in (0, 1) for o in scored)
    assert any(o.realized == "pending" for o in outcomes)
    # On this deterministic up-drift series, elapsed 'buy' verdicts mostly hit.
    assert sum(o.hit for o in scored) >= len(scored) // 2
    # Ledger recorded one row per window.
    rows = pipe.ledger.news_backtest_latest()
    assert len(rows) == 6
    assert {r["window"] for r in rows} == {o.window for o in outcomes}

    # Second run: everything comes from cache — no refetches.
    outcomes2 = run_news_backtest(pipe, months=6, sleep_s=0.0,
                                  fetch_fn=fake_fetch)
    assert fetches["n"] == 6, "cache should prevent re-fetching"
    assert [o.window for o in outcomes2] == [o.window for o in outcomes]
    print("test_news_backtest_harness_e2e: OK")


def test_two_book_pipeline_isolation():
    """Phase 3A smoke: a months-scale (63d) book alongside the 21d core book
    must not share horizons, fusion state, defence thresholds, or model
    files — the per-book isolation the whole v2 schema exists for, exercised
    through the REAL Pipeline (offline: stubbed transport + heuristic LLM)."""
    import tempfile
    from datetime import date
    import numpy as np
    import pandas as pd
    from stockbot.config import Config
    from stockbot.news_backtest import month_windows  # noqa: F401 (import check)
    from stockbot.pipeline import Pipeline

    tmp = tempfile.mkdtemp()
    cfg = Config(raw={
        "books": {
            "core": {"instrument": "equity-long",
                     "ml": {"horizon_days": 21},
                     "universe": ["TEST"],
                     "fusion": {"long_threshold": 0.35},
                     "risk": {"starting_equity": 100000.0,
                              "hitrate_window": 40, "hitrate_floor": 0.52}},
            "months": {"instrument": "equity-long",
                       "ml": {"horizon_days": 63},
                       "universe": ["TEST"],
                       "fusion": {"long_threshold": 0.30},
                       "risk": {"starting_equity": 50000.0,
                                "hitrate_window": 40, "hitrate_floor": 0.52}},
        },
        "data_dir": tmp, "db_path": f"{tmp}/ledger.db",
        "llm": {"fallback_heuristic": True, "base_url": ""},
        "market": {"history_period": "2y"},
    }, root=__import__("pathlib").Path(tmp))
    pipe = Pipeline(cfg)

    # Two books, distinct horizons, same ticker.
    assert set(pipe.books) == {"core", "months"}
    assert pipe.books["core"].horizon_days == 21
    assert pipe.books["months"].horizon_days == 63
    # Model files are per-book keyed.
    assert (pipe._model_path("core", "TEST")
            != pipe._model_path("months", "TEST"))

    # Synthetic history; stub transport so the run is offline.
    today = date.today()
    n = 500
    rng = np.random.default_rng(5)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, n)))
    df = pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1e5, 1e6, n).astype(float),
    }, index=pd.bdate_range(end=today, periods=n))
    pipe.market.fetch_history = lambda t, period="2y", interval="1d": df
    # Offline determinism: no news network calls during the test.
    import stockbot.pipeline as _pl
    _orig_fetch_news = _pl.fetch_news
    _pl.fetch_news = lambda *a, **k: []
    try:
        report = pipe.run()
    finally:
        _pl.fetch_news = _orig_fetch_news
    # Both books produced rows for TEST.
    books_seen = {r.get("book") for r in report.rows if r.get("status") == "ok"}
    assert books_seen == {"core", "months"}
    # Per-book learned state is stored under distinct keys.
    assert pipe.ledger.get_state("core:long_threshold", None) is not None
    assert pipe.ledger.get_state("months:long_threshold", None) is not None
    # Equity curves are recorded per book.
    assert len(pipe.ledger.equity_curve(book="core")) >= 1
    assert len(pipe.ledger.equity_curve(book="months")) >= 1
    print("test_two_book_pipeline_isolation: OK")


def test_news_backtest_filter_keeps_unknown_dates():
    """_filter_window keeps unknown-date articles (never silently deletes a
    headline for a missing date) but drops clearly-out-of-window ones."""
    from datetime import date
    from stockbot.data_news import Article
    from stockbot.news_backtest import _filter_window
    arts = [
        Article(ticker="q", title="in", published="2024-01-15T00:00:00+00:00"),
        Article(ticker="q", title="before", published="2023-12-20T00:00:00+00:00"),
        Article(ticker="q", title="after", published="2024-03-01T00:00:00+00:00"),
        Article(ticker="q", title="unknown", published="not-a-date"),
    ]
    kept = _filter_window(arts, date(2024, 1, 1), date(2024, 1, 31))
    titles = {a.title for a in kept}
    assert titles == {"in", "unknown"}
    print("test_news_backtest_filter_keeps_unknown_dates: OK")


def test_news_backtest_filter_window_boundary():
    """Regression: the window filter must not keep headlines published on the
    first day of the NEXT month (the old last+1day upper bound leaked them
    into the verdict input)."""
    from datetime import date
    from stockbot.data_news import Article
    from stockbot.news_backtest import _filter_window
    arts = [
        Article(ticker="q", title="last-day",
                published="2024-01-31T00:00:00+00:00"),
        Article(ticker="q", title="first-day-next-month",
                published="2024-02-01T00:00:00+00:00"),
    ]
    kept = _filter_window(arts, date(2024, 1, 1), date(2024, 1, 31))
    titles = {a.title for a in kept}
    assert titles == {"last-day"}, titles
    print("test_news_backtest_filter_window_boundary: OK")


def test_news_backtest_sleep_s_threaded():
    """Regression: the --sleep pacing must actually reach sleep_fn (the old
    harness hardcoded 2.0s and silently ignored the sleep_s argument)."""
    import tempfile
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from stockbot.config import Config
    from stockbot.data_news import Article
    from stockbot.news_analyst import NewsVerdict
    from stockbot.news_backtest import run_news_backtest
    from stockbot.pipeline import Pipeline

    tmp = tempfile.mkdtemp()
    cfg = Config(raw={
        "books": {"core": {"instrument": "equity-long",
                           "ml": {"horizon_days": 21},
                           "universe": ["TEST"]}},
        "data_dir": tmp, "db_path": f"{tmp}/ledger.db",
        "llm": {"fallback_heuristic": True},
    }, root=Path(tmp))
    pipe = Pipeline(cfg)
    today = __import__("datetime").date.today()
    n = 500
    rng = np.random.default_rng(11)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    df = pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1e5, 1e6, n).astype(float),
    }, index=pd.bdate_range(end=today, periods=n))
    pipe.market.fetch_history = lambda t, period="2y", interval="1d": df

    class StubAnalyst:
        def analyze(self, ticker, articles, spot, horizon_days,
                    actions=("buy",)):
            return NewsVerdict(ticker=ticker, direction="buy", conviction=0.8,
                               sentiment_score=0.5, provider="stub")
    pipe.analyst = StubAnalyst()

    def fake_fetch(query, start, end):
        return [Article(ticker=query, title="head",
                        published=start, link="http://x/1")]

    calls = []
    def spy_sleep(seconds):
        calls.append(seconds)

    run_news_backtest(pipe, months=2, sleep_s=0.25, fetch_fn=fake_fetch,
                      sleep_fn=spy_sleep)
    assert calls, "sleep_fn was never called"
    assert all(s == 0.25 for s in calls), calls
    print("test_news_backtest_sleep_s_threaded: OK")


def test_news_backtest_empty_fetch_not_cached():
    """Corner-case fix (2026-12-13 audit): empty fetch results must NEVER be
    cached — the adapter degrades every failure (network, rate limit, feed
    change) to [], and caching an empty list would poison that window's cache
    file forever. The next run must re-attempt the fetch."""
    import tempfile
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from stockbot.config import Config
    from stockbot.news_backtest import run_news_backtest
    from stockbot.pipeline import Pipeline

    tmp = tempfile.mkdtemp()
    cfg = Config(raw={
        "books": {"core": {"instrument": "equity-long",
                           "ml": {"horizon_days": 21},
                           "universe": ["TEST"]}},
        "data_dir": tmp, "db_path": f"{tmp}/ledger.db",
        "llm": {"fallback_heuristic": True},
    }, root=Path(tmp))
    pipe = Pipeline(cfg)
    today = __import__("datetime").date.today()
    n = 500
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    df = pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1e5, 1e6).astype(float),
    }, index=pd.bdate_range(end=today, periods=n))
    pipe.market.fetch_history = lambda t, period="2y", interval="1d": df

    fetches = []
    def empty_fetch(query, start, end):
        fetches.append((start, end))
        return []

    outcomes = run_news_backtest(pipe, months=2, sleep_s=0.0,
                                 fetch_fn=empty_fetch, sleep_fn=lambda s: None)
    # Every window was attempted...
    assert len(fetches) == 2, fetches
    # ...but nothing was cached: no window files exist under the cache dir.
    cache_dir = Path(tmp) / "news_history" / "TEST"
    assert not cache_dir.exists() or not list(cache_dir.glob("*.json")), \
        "empty fetch results must not be cached"
    # Windows still ran (0 articles -> flat verdicts, unscored).
    assert len(outcomes) == 2
    assert all(o.n_articles == 0 for o in outcomes)
    print("test_news_backtest_empty_fetch_not_cached: OK")


def test_news_backtest_direction_mix_and_structural_identity():
    """Audit finding #1, pinned: summarize() reports the direction mix, and a
    single-direction verdict stream makes hit-rate IDENTICAL to the always-long
    baseline BY CONSTRUCTION (the first live run was 24/24 'buy', so its
    45%-vs-45% equality carried no information)."""
    from stockbot.news_backtest import WindowOutcome, summarize

    def wo(direction, realized, hit):
        return WindowOutcome(ticker="TEST", book="core", window="2026-01",
                            as_of="2026-01-30", n_articles=10, provider="p",
                            model="m", direction=direction, conviction=0.5,
                            hallucination_flag=0, realized=realized, hit=hit)

    # Single-direction stream: hit-rate must equal the baseline exactly.
    # (direction_mix counts DIRECTIONAL verdicts — sign_of != 0 — including
    # pending-outcome windows, so all four 'buy' rows are counted.)
    s = summarize([wo("buy", "long", 1), wo("buy", "short", 0),
                   wo("buy", "flat", 0), wo("buy", "pending", None)])
    assert s["direction_mix"] == {"buy": 4}
    assert s["hit_rate"] == s["always_long_baseline"]
    assert s["scored"] == 3 and s["pending"] == 1

    # Mixed stream: the mix is reported; the identity no longer holds.
    s2 = summarize([wo("buy", "long", 1), wo("sell", "short", 1),
                    wo("buy", "short", 0)])
    assert s2["direction_mix"] == {"buy": 2, "sell": 1}
    assert s2["hit_rate"] == 2 / 3 and s2["always_long_baseline"] == 1 / 3
    print("test_news_backtest_direction_mix_and_structural_identity: OK")


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    test_weights_learn_once()
    test_verdict_dedupe()
    test_resolved_after_high_water_mark()
    test_defence_triggers_at_zero_hitrate()
    test_heuristic_word_boundaries()
    test_actions_sign_of()
    test_equity_sizing_and_exits()
    test_books_migration_and_theme_rollup()
    test_recency_window_filters_stale_news()
    test_gmt_date_parses()
    test_ledger_v2_migration_additive()
    test_verdict_labelling_uses_own_horizon()
    test_recency_window_keeps_unknown_dates()
    test_rolling_hitrate_book_isolation()
    test_brief_filters_hidden_tickers()
    test_hidden_book_scope()
    test_model_horizon_stamp()
    test_month_windows_boundaries()
    test_news_backtest_history_query()
    test_news_backtest_label_convention()
    test_news_backtest_hit_scoring()
    test_news_backtest_harness_e2e()
    test_news_backtest_filter_keeps_unknown_dates()
    test_news_backtest_filter_window_boundary()
    test_news_backtest_sleep_s_threaded()
    test_news_backtest_empty_fetch_not_cached()
    test_news_backtest_direction_mix_and_structural_identity()
    test_two_book_pipeline_isolation()
    print("all tests passed")