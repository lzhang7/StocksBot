"""Command-line interface.

Commands:
  run [--live] [--tickers A,B]   Full daily cycle (shadow by default); writes the daily brief
  train                          Fetch data + train/retrain ML models (all books)
  report                         Performance summary from the ledger (per book)
  resolve                        Mark/resolve open positions only
  backtest [--days N]             Walk-forward ML backtest (per book, shared live gate)
  state                          Show learned fusion parameters (per book)
  e2e                            End-to-end foundation check (plan §2.2): fetch ->
                                   train -> backtest -> news synthesis -> brief
  hide TICKER / unhide TICKER     Owner hide-list (plan §3.2; buy/sell happens outside)
  news-backtest [--months N]      News-leg backtest harness (Phase 3A): Google News RSS
                                   historical windows -> same analyst prompt -> realized
                                   outcomes; reports hit-rate vs always-long baseline
  web [--host H] [--port P]       Local dashboard (Phase 2, plan §3.3): Today / Book /
                                   Health / Setup views over the same ledger; binds
                                   127.0.0.1 by default
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config
from .pipeline import Pipeline, format_report


def _setup_logging(verbose: bool):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _do_run(args):
    """Shared full-cycle runner (used by `run` and `catchup`)."""
    cfg = load_config(args.config)
    tickers = args.tickers.split(",") if args.tickers else None
    pipe = Pipeline(cfg, live=args.live)
    report = pipe.run(tickers=tickers)
    print(format_report(report))
    from .brief import write_brief
    path = write_brief(report, pipe, cfg.data_dir / "reports")
    print(f"\nBrief: {path}")
    if pipe.broker.mode == "live":
        print("\n*** LIVE MODE — real orders were attempted. ***")
    else:
        if args.live:
            print("\n(note: --live was requested but config execution.mode=shadow; "
                  "staying in shadow mode)")
        print("\nShadow mode: suggestions simulated, no real orders.")
    # Catch-up marker (NOTES idea #7): `catchup` only runs a full cycle when
    # the last successful one is older than the staleness threshold.
    import time as _time
    pipe.ledger.set_state("last_successful_run", _time.time())


def cmd_run(args):
    _do_run(args)


def cmd_catchup(args):
    """Scheduler resilience (NOTES idea #7): run the full daily cycle ONLY if
    the last successful run is older than ``catchup_hours`` (default 20). With
    RunAtLoad in the launchd plist this recovers runs missed while the Mac was
    asleep or shut down — launchd's StartCalendarInterval does not fire for
    missed calendar slots."""
    import time as _time

    cfg = load_config(args.config)
    from .ledger import Ledger
    ledger = Ledger(cfg.db_path)
    threshold_h = float(cfg.get("scheduler.catchup_hours", 20))
    last = ledger.get_state("last_successful_run", None)
    if last is not None:
        age_h = (_time.time() - float(last)) / 3600.0
        if age_h < threshold_h:
            print(f"catchup: skipping — last successful run {age_h:.1f}h ago "
                  f"(< {threshold_h:.0f}h threshold)")
            return 0
    age = "never" if last is None else f"{(_time.time() - float(last)) / 3600.0:.1f}h ago"
    print(f"catchup: last successful run {age} — running full cycle")
    return _do_run(args)


def cmd_train(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    from .data_market import MarketData

    md = MarketData(cfg.data_dir)
    for book in pipe.books.values():
        for ticker in book.tickers:
            try:
                df = md.fetch_history(ticker, book.get("market.history_period", "2y"))
            except Exception as e:  # noqa: BLE001
                print(f"{book.name}/{ticker}: no data ({e})")
                continue
            from .ml_model import bundle_metrics, train_ticker_model
            bundle = train_ticker_model(df, book.cfg, ticker, horizon=book.horizon_days)
            if bundle:
                path = pipe._model_path(book.name, ticker)
                bundle.save(path)
                # Same audit trail the pipeline writes on scheduled retrains —
                # `train` must not create a blind spot in the Health trend.
                pipe.ledger.record_model_run(
                    book=book.name, ticker=ticker,
                    horizon_days=book.horizon_days,
                    metrics=bundle_metrics(bundle))
                print(f"{book.name}/{ticker}: trained, val metrics = {bundle.metrics}"
                      + (f", magnitude = {bundle.magnitude.metrics}"
                         if bundle.magnitude else ""))
            else:
                print(f"{book.name}/{ticker}: skipped (insufficient history)")


def cmd_resolve(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    from .data_market import MarketData

    md = MarketData(cfg.data_dir)
    histories = {}
    for book in pipe.books.values():
        for ticker in book.tickers:
            if ticker in histories:
                continue
            try:
                histories[ticker] = md.fetch_history(ticker)
            except Exception:  # noqa: BLE001
                pass
    from .pipeline import RunReport

    report = RunReport()
    pipe._resolve_positions(histories, report)
    for n in report.notes:
        print(n)
    print(f"open positions remaining: {len(pipe.ledger.open_positions())}")


def cmd_report(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    for book_name, book in pipe.books.items():
        stats = pipe.ledger.lifetime_stats(book=book_name)
        total_signals = pipe.ledger.total_signal_count(book=book_name)
        hitrate = pipe.ledger.rolling_hitrate(
            int(book.get("risk.hitrate_window", 40)), book=book_name)
        equity = pipe.ledger.latest_equity(
            float(book.get("risk.starting_equity", 1e5)), book=book_name)
        st = pipe.states[book_name]
        print(f"=== Book '{book_name}' ({book.instrument_kind}, "
              f"horizon {book.horizon_days}) ===")
        print(f"  signals recorded : {total_signals} total "
              f"({stats.get('n', 0)} directional)")
        print(f"  resolved         : {stats.get('resolved') or 0}")
        print(f"  wins / losses    : {stats.get('wins') or 0} / {stats.get('losses') or 0}")
        print(f"  realized P&L     : ${float(stats.get('total_pnl') or 0):,.2f}")
        print(f"  rolling hit-rate : {hitrate if hitrate is not None else 'n/a'}")
        print(f"  current equity   : ${equity:,.2f}")
        print(f"  fusion state     : w_ml={st.w_ml:.3f} w_llm={st.w_llm:.3f} "
              f"long_t={st.long_threshold:.3f} short_t={st.short_threshold:.3f}")
        opens = [p for p in pipe.ledger.open_positions()
                 if (p.get("book") or "options_v1") == book_name]
        print(f"  open positions   : {len(opens)}")
        for pos in opens:
            print(f"    #{pos['id']} {pos['ticker']} {pos['action']} "
                  f"x{pos.get('shares') or pos.get('contracts')} "
                  f"entry=${pos.get('premium_at_signal') or 0} "
                  f"target={pos.get('target_price') or '—'} "
                  f"deadline={pos.get('deadline_date') or pos.get('expiration') or '—'}")
        print()


def cmd_backtest(args):
    cfg = load_config(args.config)
    from .backtest import run_backtest
    from .data_market import MarketData

    pipe = Pipeline(cfg)
    md = MarketData(cfg.data_dir)
    histories = {}
    days = int(args.days) if args.days else int(cfg.get("backtest.days", 252))
    period = str(cfg.get("backtest.history_period", "5y"))
    for book in pipe.books.values():
        for ticker in book.tickers:
            if ticker in histories:
                continue
            try:
                df = md.fetch_history(ticker, period)
                if days:
                    df = df.tail(days * 2)
                histories[ticker] = df
            except Exception as e:  # noqa: BLE001
                print(f"{ticker}: no data ({e})")
    results = run_backtest(pipe.books, histories)
    print(f"{'book/ticker':<16}{'test_n':>8}{'signals':>8}{'trades':>8}{'hit%':>8}"
          f"{'P&L':>14}{'AUC':>8}{'Brier':>8}")
    for r in results:
        hit = (r.hits / r.n_trades * 100) if r.n_trades else float("nan")
        print(f"{r.ticker:<16}{r.n_test:>8}{r.n_signals:>8}{r.n_trades:>8}{hit:>8.1f}"
              f"{r.total_pnl:>14,.2f}"
              f"{(r.auc if r.auc is not None else float('nan')):>8.3f}"
              f"{(r.brier if r.brier is not None else float('nan')):>8.3f}")
        if r.exits:
            print(f"{'':<16} exits: " + ", ".join(f"{k}={v}" for k, v in r.exits.items()))
    total = sum(r.total_pnl for r in results)
    print(f"total backtest P&L: ${total:,.2f} (ML leg only — the news leg has its "
          f"own harness: run.py news-backtest)")


def cmd_state(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    out = {}
    for book_name, st in pipe.states.items():
        out[book_name] = {
            "w_ml": st.w_ml, "w_llm": st.w_llm,
            "long_threshold": st.long_threshold,
            "short_threshold": st.short_threshold,
        }
    out["run_count"] = pipe.ledger.get_state("run_count", 0)
    print(json.dumps(out, indent=2))


def cmd_e2e(args):
    """End-to-end foundation check (plan §2.2): exercises fetch -> train ->
    predict -> news synthesis -> ledger -> brief, and reports each layer."""
    cfg = load_config(args.config)
    tickers = args.tickers.split(",") if args.tickers else None
    pipe = Pipeline(cfg)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = ""):
        checks.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    print("=== stockbot E2E foundation check ===")
    # 1) data fetch
    try:
        from .data_market import MarketData
        md = MarketData(cfg.data_dir)
        fetched = {}
        for book in pipe.books.values():
            for t in (tickers or book.tickers):
                if t not in fetched:
                    fetched[t] = md.fetch_history(
                        t, book.get("market.history_period", "2y"))
        ok = all(len(df) >= 300 for df in fetched.values())
        check("market data fetch", ok,
              ", ".join(f"{t}:{len(df)} rows" for t, df in fetched.items()))
    except Exception as e:  # noqa: BLE001
        check("market data fetch", False, str(e)[:120])
        fetched = {}

    # 2) ML train + predict
    try:
        from .ml_model import predict_up_probability, train_ticker_model
        trained, probs = [], []
        for book in pipe.books.values():
            for t in (tickers or book.tickers):
                df = fetched.get(t)
                if df is None or df.empty:
                    continue
                b = train_ticker_model(df, book.cfg, t, horizon=book.horizon_days)
                if b is not None:
                    trained.append(f"{book.name}/{t}")
                    p, _ = predict_up_probability(b, df)
                    probs.append(p)
        check("ML train+predict", len(trained) > 0 and all(0 <= p <= 1 for p in probs),
              f"{len(trained)} model(s): {', '.join(trained[:6])}")
    except Exception as e:  # noqa: BLE001
        check("ML train+predict", False, str(e)[:120])

    # 3) news synthesis (search layer + recency window)
    try:
        from .data_news import fetch_news
        total_articles, parsed_dates = 0, 0
        for t in (tickers or list(fetched.keys()) or ["SPY"]):
            arts = fetch_news(
                t,
                use_yahoo_rss=True,
                max_articles=25,
                recency_days=int(cfg.get("news.recency_days", 7) or 0) or None,
                fallback_recency_days=int(cfg.get("news.fallback_recency_days", 28) or 0) or None,
                use_google_news=bool(cfg.get("news.use_google_news", False)),
                google_query=t,
            )
            total_articles += len(arts)
            parsed_dates += sum(1 for a in arts if a.published)
        check("news fetch + date parse", total_articles > 0,
              f"{total_articles} article(s), {parsed_dates} with parsed dates")
    except Exception as e:  # noqa: BLE001
        check("news fetch + date parse", False, str(e)[:120])

    # 4) LLM verdict (or heuristic fallback) — vocabulary and horizon come
    #    from the FIRST configured book, not from hardcoded literals.
    try:
        from .data_news import fetch_news
        from .news_analyst import NewsAnalyst
        analyst = NewsAnalyst(cfg)
        first_book = next(iter(pipe.books.values()))
        vocab = Pipeline._action_vocab(first_book)
        t0 = (tickers or first_book.tickers or ["SPY"])[0]
        arts = fetch_news(t0, max_articles=12)
        v = analyst.analyze(t0, arts, float(fetched[t0]["Close"].iloc[-1]) if t0 in fetched else 0.0,
                            first_book.horizon_days, actions=vocab)
        check("LLM news verdict", v.direction in tuple(vocab) + ("flat",),
              f"provider={v.provider} direction={v.direction} "
              f"conviction={v.conviction:.2f} hallucination_flag={v.hallucination_flag}")
    except Exception as e:  # noqa: BLE001
        check("LLM news verdict", False, str(e)[:120])

    # 5) full cycle + ledger + brief
    try:
        report = pipe.run(tickers=tickers)
        from .brief import write_brief
        path = write_brief(report, pipe, cfg.data_dir / "reports")
        check("full cycle + ledger + brief", path.exists(),
              f"run #{pipe.ledger.get_state('run_count', 0)}, {len(report.rows)} row(s), brief at {path}")
    except Exception as e:  # noqa: BLE001
        check("full cycle + ledger + brief", False, str(e)[:120])

    n_fail = sum(1 for _, ok, _ in checks if not ok)
    print(f"=== E2E: {len(checks) - n_fail}/{len(checks)} checks passed ===")
    return 1 if n_fail else 0


def cmd_news_backtest(args):
    """News-leg backtest harness (Phase 3A). Keyless Google News RSS
    historical windows; the SAME analyst prompt the live pipeline uses;
    outcomes labelled with the live convention. See NEWS_BACKTEST_EVALUATION
    .md for the honest caveats (sample bias, headlines-only, no point-in-time
    guarantee)."""
    from .news_backtest import run_news_backtest, summarize

    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    tickers = args.tickers.split(",") if args.tickers else None
    outcomes = run_news_backtest(
        pipe, tickers=tickers, months=args.months,
        sleep_s=args.sleep, refresh=args.refresh)
    s = summarize(outcomes)
    print(f"=== news-leg backtest: {s['windows']} window(s), "
          f"{s['scored']} scored ===")
    if not s["by_ticker"]:
        print("  (no windows ran — check tickers / network)")
        return 1
    print(f"{'ticker':<8}{'windows':>8}{'scored':>8}{'hit%':>8}"
          f"{'articles':>10}{'flagged':>9}{'no-news':>9}")
    for t, st in sorted(s["by_ticker"].items()):
        hit = (st["hits"] / st["scored"] * 100) if st["scored"] else float("nan")
        print(f"{t:<8}{st['windows']:>8}{st['scored']:>8}{hit:>8.1f}"
              f"{st['articles']:>10}{st['flagged']:>9}"
              f"{st['no_news']:>9}")
    if s["hit_rate"] is not None:
        print(f"overall hit-rate: {s['hit_rate'] * 100:.1f}% "
              f"(always-long baseline: {s['always_long_baseline'] * 100:.1f}%)")
    mix = s.get("direction_mix") or {}
    if mix:
        print("direction mix (directional verdicts): "
              + ", ".join(f"{d}×{c}" for d, c in sorted(mix.items())))
        if len(mix) == 1:
            print("  ⚠ single-direction verdict stream: hit-rate equals the "
                  "always-long baseline BY CONSTRUCTION — the comparison carries "
                  "no information until flat/short verdicts appear.")
    print(f"pending windows: {s['pending']} | flat verdicts: {s['flat_verdicts']}"
          f" | hallucination-flagged: {s['hallucination_flagged']}")
    print("\nCaveats (NEWS_BACKTEST_EVALUATION.md): ~100 items/query cap biases"
          " busy months;\nheadlines only; no point-in-time guarantee. The shadow-"
          "mode ledger corpus remains\nthe primary validation channel.")
    return 0


def cmd_web(args):
    cfg = load_config(args.config)
    import uvicorn

    from .web import create_app
    app = create_app(cfg_path=args.config)
    host = args.host or str(cfg.get("web.host", "127.0.0.1"))
    port = int(args.port or cfg.get("web.port", 8420))
    if str(host).lower() not in ("127.0.0.1", "localhost", "::1"):
        print("*** WARNING: binding beyond loopback exposes an UNAUTHENTICATED "
              "dashboard (no auth exists — plan §3.3 scopes this tool to "
              "localhost). ***")
    print(f"stockbot dashboard: http://{host}:{port}  (Ctrl-C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def cmd_hide(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    for t in args.tickers.split(","):
        t = t.strip()
        if not t:
            continue
        if args.remove:
            pipe.ledger.unhide(t)
            print(f"unhidden: {t}")
        else:
            pipe.ledger.hide(t, note=args.note or "")
            print(f"hidden: {t}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stockbot",
                                     description="stockbot: ML + LLM news fusion "
                                                 "stock prediction platform (books)")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="full daily cycle (shadow by default)")
    p_run.add_argument("--live", action="store_true",
                       help="attempt REAL orders (requires broker creds; fails closed)")
    p_run.add_argument("--tickers", default=None, help="override universe, e.g. AAPL,NVDA")
    p_run.set_defaults(func=cmd_run)

    p_catch = sub.add_parser("catchup",
                             help="run the daily cycle only if the last one is stale "
                                  "(scheduler resilience, NOTES idea #7)")
    p_catch.add_argument("--live", action="store_true",
                         help="attempt REAL orders (requires broker creds; fails closed)")
    p_catch.add_argument("--tickers", default=None, help="override universe")
    p_catch.set_defaults(func=cmd_catchup)

    p_train = sub.add_parser("train", help="fetch data and train ML models")
    p_train.set_defaults(func=cmd_train)

    p_rep = sub.add_parser("report", help="performance summary")
    p_rep.set_defaults(func=cmd_report)

    p_res = sub.add_parser("resolve", help="resolve open positions")
    p_res.set_defaults(func=cmd_resolve)

    p_bt = sub.add_parser("backtest", help="walk-forward ML backtest")
    p_bt.add_argument("--days", type=int, default=None)
    p_bt.set_defaults(func=cmd_backtest)

    p_st = sub.add_parser("state", help="show learned fusion parameters")
    p_st.set_defaults(func=cmd_state)

    p_e2e = sub.add_parser("e2e", help="end-to-end foundation check")
    p_e2e.add_argument("--tickers", default=None, help="comma-separated override")
    p_e2e.set_defaults(func=cmd_e2e)

    p_hide = sub.add_parser("hide", help="hide a ticker from the brief/report flow")
    p_hide.add_argument("tickers", help="comma-separated tickers")
    p_hide.add_argument("--note", default="")
    p_hide.add_argument("--remove", action="store_true", help="unhide instead")
    p_hide.set_defaults(func=cmd_hide)

    p_nb = sub.add_parser("news-backtest",
                          help="news-leg backtest harness (Phase 3A)")
    p_nb.add_argument("--tickers", default=None, help="comma-separated override")
    p_nb.add_argument("--months", type=int, default=12,
                      help="how many calendar months back (default 12)")
    p_nb.add_argument("--sleep", type=float, default=2.0,
                      help="seconds between feed requests (pacing)")
    p_nb.add_argument("--refresh", action="store_true",
                      help="re-fetch windows instead of using the cache")
    p_nb.set_defaults(func=cmd_news_backtest)

    p_web = sub.add_parser("web", help="local dashboard (Phase 2)")
    p_web.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=None, help="port (default from config web.port)")
    p_web.set_defaults(func=cmd_web)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    rc = args.func(args)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()