"""Tests for the Phase 2 web dashboard API (stockbot/web.py).

Run with:  python3 tests/test_web.py
(No third-party test framework required; drives the ASGI app via httpx.)
"""

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from stockbot.ledger import Ledger
from stockbot.news_analyst import NewsVerdict
from stockbot.web import create_app


class Client:
    """Minimal sync HTTP client driving the ASGI app in-process.

    httpx>=0.28 made ASGITransport async-only (and fastapi<0.110's
    TestClient is incompatible with it), so wrap AsyncClient per request."""

    def __init__(self, app):
        self.app = app

    def _request(self, method, url, **kw):
        async def run():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport,
                                        base_url="http://testserver") as ac:
                return await ac.request(method, url, **kw)
        return asyncio.run(run())

    def get(self, url, **kw):
        return self._request("GET", url, **kw)

    def post(self, url, **kw):
        return self._request("POST", url, **kw)

    def delete(self, url, **kw):
        return self._request("DELETE", url, **kw)

_CFG_TEMPLATE = """
books:
  core:
    instrument: equity-long
    ml:
      horizon_days: 21
    universe:
      - ticker: SPY
        themes: [broad]
    fusion:
      long_threshold: 0.35
data_dir: {data_dir}
db_path: {db_path}
"""


def _client() -> tuple[Client, Path, Ledger]:
    tmp = Path(tempfile.mkdtemp())
    cfg_path = tmp / "config.yaml"
    cfg_path.write_text(_CFG_TEMPLATE.format(data_dir=tmp / "data",
                                             db_path=tmp / "data" / "ledger.db"))
    return Client(create_app(cfg_path=cfg_path)), tmp, Ledger(tmp / "data" / "ledger.db")


def test_ping_and_index():
    client, _, _ = _client()
    assert client.get("/api/ping").json()["ok"] is True
    r = client.get("/")
    assert r.status_code == 200 and "stockbot" in r.text


def test_setup_universe_and_knobs():
    client, tmp, _ = _client()
    setup = client.get("/api/setup").json()
    assert [e["ticker"] for e in setup["books"][0]["universe"]] == ["SPY"]
    assert setup["books"][0]["knobs"]["ml.horizon_days"] == 21

    # Add a ticker with themes -> overrides.yaml overlay, effective immediately.
    r = client.post("/api/universe", json={"book": "core", "ticker": "xle",
                                           "action": "add", "themes": ["energy"]})
    assert r.status_code == 200
    assert (tmp / "overrides.yaml").exists()
    setup = client.get("/api/setup").json()
    tickers = [e["ticker"] for e in setup["books"][0]["universe"]]
    assert tickers == ["SPY", "XLE"]
    assert setup["books"][0]["universe"][1]["themes"] == ["energy"]

    # Remove -> back to SPY only.
    client.post("/api/universe", json={"book": "core", "ticker": "XLE",
                                       "action": "remove"})
    setup = client.get("/api/setup").json()
    assert [e["ticker"] for e in setup["books"][0]["universe"]] == ["SPY"]

    # Unknown book / bad action rejected.
    assert client.post("/api/universe", json={"book": "nope", "ticker": "X",
                                              "action": "add"}).status_code == 404
    assert client.post("/api/universe", json={"book": "core", "ticker": "X",
                                              "action": "bogus"}).status_code == 400

    # Knobs: allowlisted only, coerced, effective immediately.
    r = client.post("/api/book-config", json={"book": "core", "updates": {
        "fusion.long_threshold": 0.5, "ml.horizon_days": "30"}})
    assert r.status_code == 200
    setup = client.get("/api/setup").json()
    assert setup["books"][0]["knobs"]["fusion.long_threshold"] == 0.5
    assert setup["books"][0]["knobs"]["ml.horizon_days"] == 30
    # Non-allowlisted knob rejected (no arbitrary config-write hole).
    r = client.post("/api/book-config", json={"book": "core", "updates": {
        "llm.base_url": "http://evil"}})
    assert r.status_code == 400


def test_today_signals_verdicts_hidden():
    client, _, led = _client()
    import time
    led.record_signal(ticker="SPY", action="buy", status="open",
                      ml_prob_up=0.7, ml_score=0.4, llm_score=0.3,
                      llm_direction="buy", llm_conviction=0.8, combined=0.42,
                      contracts=0, shares=100, spot=100.0, premium=100.0,
                      book="core", instrument="equity-long",
                      entry_date=time.strftime("%Y-%m-%d"), target_price=110.0,
                      deadline_date="2027-01-15")
    v = NewsVerdict(ticker="SPY", direction="buy", conviction=0.8,
                    sentiment_score=0.5, causal_chain="rates down -> equities up",
                    catalysts=["CPI cool"], risks=["inflation rebound"],
                    cited_urls=["https://example.com/a"])
    led.record_verdict(v, [{"title": "a"}], book="core", horizon_days=21,
                       cited_urls=["https://example.com/a"])

    today = client.get("/api/today").json()
    book = today["books"][0]
    row = book["rows"][0]
    assert row["ticker"] == "SPY" and row["recorded"] and row["hidden"] is False
    assert row["action"] == "buy" and row["combined"] == 0.42
    assert row["verdict"]["direction"] == "buy"
    assert row["verdict"]["cited_urls"] == ["https://example.com/a"]
    # Theme rollup reflects the directional signal.
    assert book["themes"][0]["theme"] == "broad"
    assert book["themes"][0]["n_bullish"] == 1

    # Hide -> row flagged hidden; theme rollup excludes hidden tickers.
    assert client.post("/api/hide", json={"ticker": "SPY", "book": "core"}).status_code == 200
    today = client.get("/api/today").json()
    assert today["books"][0]["rows"][0]["hidden"] is True
    assert today["books"][0]["hidden_tickers"] == ["SPY"]
    assert client.post("/api/unhide", json={"ticker": "SPY"}).status_code == 200
    today = client.get("/api/today").json()
    assert today["books"][0]["rows"][0]["hidden"] is False


def test_book_and_health():
    client, _, led = _client()
    import time
    sid = led.record_signal(ticker="SPY", action="buy", status="open",
                            ml_prob_up=0.7, ml_score=0.4, llm_score=0.3,
                            llm_direction="buy", llm_conviction=0.8,
                            combined=0.42, contracts=0, shares=100,
                            spot=100.0, premium=100.0, book="core",
                            instrument="equity-long",
                            entry_date=time.strftime("%Y-%m-%d"))
    led.resolve_signal(sid, exit_spot=105.0, exit_premium=105.0,
                       outcome_direction="up", pnl=500.0, status="resolved",
                       exit_reason="target")
    led.record_equity(100500.0, book="core")
    led.record_model_run(book="core", ticker="SPY", horizon_days=21,
                         metrics={"auc": 0.6, "brier": 0.24, "hitrate": 0.58})

    book = client.get("/api/book").json()["books"][0]
    assert book["name"] == "core"
    assert book["stats"]["resolved"] == 1 and book["stats"]["wins"] == 1
    assert book["stats"]["total_pnl"] == 500.0
    assert len(book["open_positions"]) == 0
    assert len(book["resolved"]) == 1
    assert book["resolved"][0]["exit_reason"] == "target"
    assert book["equity_curve"][-1]["equity"] == 100500.0

    health = client.get("/api/health").json()
    hb = health["books"][0]
    assert hb["tickers"][0]["ticker"] == "SPY"
    assert hb["tickers"][0]["cache"]["exists"] is False  # no cache in tmp dir
    assert hb["tickers"][0]["model_runs"][-1]["metrics"]["auc"] == 0.6
    assert hb["verdicts"]["total"] == 0
    assert any("no cached market data" in w for w in health["warnings"])


def test_knob_validation_and_state_snap():
    """Review fixes: null/out-of-bounds knobs must 400 (never 500), and a
    threshold knob edit must snap the LEDGER learned state so the gate honours
    it immediately (the baseline alone is shadowed by learned state)."""
    client, _, led = _client()
    # Seed learned state as a live pipeline run would.
    led.set_state("core:long_threshold", 0.35)
    led.set_state("core:short_threshold", -0.35)

    # Null / out-of-bounds values are rejected with 400, nothing written.
    assert client.post("/api/book-config", json={
        "book": "core", "updates": {"ml.horizon_days": None}}).status_code == 400
    assert client.post("/api/book-config", json={
        "book": "core", "updates": {"ml.horizon_days": 0}}).status_code == 400
    assert client.post("/api/book-config", json={
        "book": "core", "updates": {"fusion.long_threshold": 5.0}}).status_code == 400
    assert client.post("/api/book-config", json={
        "book": "core", "updates": {"risk.hitrate_window": 0}}).status_code == 400

    # Valid threshold edit -> overrides AND learned state snapped.
    r = client.post("/api/book-config", json={
        "book": "core", "updates": {"fusion.long_threshold": 0.55,
                                     "fusion.short_threshold": -0.60}})
    assert r.status_code == 200
    assert led.get_state("core:long_threshold", None) == 0.55
    assert led.get_state("core:short_threshold", None) == -0.60
    health = client.get("/api/health").json()
    assert health["books"][0]["fusion"]["long_learned"] == 0.55
    assert health["books"][0]["fusion"]["short_learned"] == -0.60


def test_causal_chain_persisted():
    """Review fix: the plan's verdict schema (§2.3.5) causal_chain must
    survive the ledger boundary — it used to be parsed then dropped."""
    client, _, led = _client()
    v = NewsVerdict(ticker="SPY", direction="buy", conviction=0.8,
                    sentiment_score=0.5, causal_chain="rates down -> equities up",
                    reasoning="full reasoning text")
    vid = led.record_verdict(v, [{"title": "a"}], book="core", horizon_days=21)
    today = client.get("/api/today").json()
    verdict = today["books"][0]["rows"][0]["verdict"]
    assert verdict is not None
    assert verdict["causal_chain"] == "rates down -> equities up"
    assert verdict["reasoning"] == "full reasoning text"
    # Pre-migration rows (causal_chain NULL) fall back to reasoning client-side.
    with led._conn() as c:
        c.execute("UPDATE llm_verdicts SET causal_chain=NULL WHERE id=?", (vid,))
    today = client.get("/api/today").json()
    verdict = today["books"][0]["rows"][0]["verdict"]
    assert verdict["causal_chain"] == "full reasoning text"


def test_notes_crud():
    client, _, _ = _client()
    r = client.post("/api/notes", json={"book": "core", "ticker": "spy",
                                         "text": "owner view: neutral"})
    assert r.status_code == 200
    setup = client.get("/api/setup").json()
    assert len(setup["notes"]) == 1
    assert setup["notes"][0]["ticker"] == "SPY"
    note_id = setup["notes"][0]["id"]
    # Missing fields rejected.
    assert client.post("/api/notes", json={"ticker": "", "text": ""}).status_code == 400
    assert client.delete(f"/api/notes/{note_id}").status_code == 200
    setup = client.get("/api/setup").json()
    assert setup["notes"] == []


if __name__ == "__main__":
    test_ping_and_index()
    print("test_ping_and_index: OK")
    test_setup_universe_and_knobs()
    print("test_setup_universe_and_knobs: OK")
    test_today_signals_verdicts_hidden()
    print("test_today_signals_verdicts_hidden: OK")
    test_book_and_health()
    print("test_book_and_health: OK")
    test_knob_validation_and_state_snap()
    print("test_knob_validation_and_state_snap: OK")
    test_causal_chain_persisted()
    print("test_causal_chain_persisted: OK")
    test_notes_crud()
    print("test_notes_crud: OK")
    print("all web tests passed")