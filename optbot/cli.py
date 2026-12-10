"""Command-line interface.

Commands:
  run [--live] [--tickers A,B]   Full daily cycle (shadow by default)
  train                          Fetch data + train/retrain ML models
  report                         Performance summary from the ledger
  resolve                        Mark/resolve open shadow positions only
  backtest [--days N]            Walk-forward ML backtest on cached history
  state                          Show current learned fusion parameters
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


def cmd_run(args):
    cfg = load_config(args.config)
    tickers = args.tickers.split(",") if args.tickers else None
    pipe = Pipeline(cfg, live=args.live)
    report = pipe.run(tickers=tickers)
    print(format_report(report))
    if pipe.broker.mode == "live":
        print("\n*** LIVE MODE — real orders were attempted. ***")
    else:
        if args.live:
            print("\n(note: --live was requested but config execution.mode=shadow; "
                  "staying in shadow mode)")
        print("\nShadow mode: suggestions simulated, no real orders.")


def cmd_train(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    from .data_market import MarketData
    from .ml_model import train_ticker_model

    md = MarketData(cfg.data_dir)
    for ticker in cfg.universe:
        df = md.fetch_history(ticker, cfg.get("market.history_period", "2y"))
        bundle = train_ticker_model(df, cfg, ticker)
        if bundle:
            path = pipe.models_dir / f"{ticker.replace('/', '_')}.joblib"
            bundle.save(path)
            print(f"{ticker}: trained, val metrics = {bundle.metrics}")
        else:
            print(f"{ticker}: skipped (insufficient history)")


def cmd_resolve(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    from .data_market import MarketData

    md = MarketData(cfg.data_dir)
    histories = {}
    report_rows = []
    for ticker in cfg.universe:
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
    stats = pipe.ledger.lifetime_stats()
    hitrate = pipe.ledger.rolling_hitrate(int(cfg.get("risk.hitrate_window", 40)))
    equity = pipe.ledger.latest_equity(float(cfg.get("risk.starting_equity", 1e5)))
    print("=== Lifetime (all modes) ===")
    print(f"  signals recorded : {stats.get('n', 0)}")
    print(f"  resolved         : {stats.get('resolved') or 0}")
    print(f"  wins / losses    : {stats.get('wins') or 0} / {stats.get('losses') or 0}")
    print(f"  realized P&L     : ${float(stats.get('total_pnl') or 0):,.2f}")
    print(f"  rolling hit-rate : {hitrate if hitrate is not None else 'n/a'}")
    print(f"  current equity   : ${equity:,.2f}")
    print("=== Learned fusion state ===")
    print(f"  w_ml={pipe.state.w_ml:.3f} w_llm={pipe.state.w_llm:.3f} "
          f"call_t={pipe.state.call_threshold:.3f} put_t={pipe.state.put_threshold:.3f}")
    print("=== Open positions ===")
    for pos in pipe.ledger.open_positions():
        print(f"  #{pos['id']} {pos['ticker']} {pos['action']} x{pos['contracts']} "
              f"K={pos['strike']} exp={pos['expiration']} entry=${pos['premium_at_signal']}")


def cmd_backtest(args):
    cfg = load_config(args.config)
    from .backtest import run_backtest
    from .data_market import MarketData

    md = MarketData(cfg.data_dir)
    histories = {}
    days = int(args.days) if args.days else int(cfg.get("backtest.days", 252))
    for ticker in cfg.universe:
        try:
            df = md.fetch_history(ticker, "5y")
            if days:
                df = df.tail(days * 2)
            histories[ticker] = df
        except Exception as e:  # noqa: BLE001
            print(f"{ticker}: no data ({e})")
    results = run_backtest(histories, cfg)
    print(f"{'ticker':<8}{'test_n':>8}{'trades':>8}{'hit%':>8}{'P&L':>14}{'AUC':>8}{'Brier':>8}")
    for r in results:
        hit = (r.hits / r.n_trades * 100) if r.n_trades else float("nan")
        print(f"{r.ticker:<8}{r.n_test:>8}{r.n_trades:>8}{hit:>8.1f}"
              f"{r.total_pnl:>14,.2f}"
              f"{(r.auc if r.auc is not None else float('nan')):>8.3f}"
              f"{(r.brier if r.brier is not None else float('nan')):>8.3f}")
    total = sum(r.total_pnl for r in results)
    print(f"total backtest P&L: ${total:,.2f} (ML leg only; news not backtested)")


def cmd_state(args):
    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    print(json.dumps({
        "w_ml": pipe.state.w_ml, "w_llm": pipe.state.w_llm,
        "call_threshold": pipe.state.call_threshold,
        "put_threshold": pipe.state.put_threshold,
        "run_count": pipe.ledger.get_state("run_count", 0),
    }, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="callput-bot",
                                     description="Call/put signal bot: ML + LLM news fusion")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="full daily cycle (shadow by default)")
    p_run.add_argument("--live", action="store_true",
                       help="attempt REAL orders (requires broker creds; fails closed)")
    p_run.add_argument("--tickers", default=None, help="override universe, e.g. AAPL,NVDA")
    p_run.set_defaults(func=cmd_run)

    p_train = sub.add_parser("train", help="fetch data and train ML models")
    p_train.set_defaults(func=cmd_train)

    p_rep = sub.add_parser("report", help="performance summary")
    p_rep.set_defaults(func=cmd_report)

    p_res = sub.add_parser("resolve", help="resolve open shadow positions")
    p_res.set_defaults(func=cmd_resolve)

    p_bt = sub.add_parser("backtest", help="walk-forward ML backtest")
    p_bt.add_argument("--days", type=int, default=None)
    p_bt.set_defaults(func=cmd_backtest)

    p_st = sub.add_parser("state", help="show learned fusion parameters")
    p_st.set_defaults(func=cmd_state)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    args.func(args)


if __name__ == "__main__":
    main()