# Development Notes — callput-bot

Owner's vision (2026-12-06): combine classical ML time-series prediction with
LLM news reasoning to issue call/put suggestions on a small, flexible universe
(aggregate/ETF names like SPY fit the "deep compute on a handful" intent), with a
shadow mode that simulates suggestions and tracks success/failure **before real
money**. The LLM is *not* fine-tuned — learning applies to the traditional-ML /
fusion layer only. Broker of record: **Fidelity**.

## Decisions made (2026-12-06 review)

- **No LLM fine-tuning.** The ShareGPT corpus exporter was removed. LLM verdicts
  are still labelled with realized outcomes in `llm_verdicts` — useful as
  research data on how well the news leg predicts moves.
- **Universe is flexible** (`config.yaml: universe`). Default is now `[SPY]`;
  add QQQ/IWM/individual names freely. Broad aggregates reduce single-stock
  news noise and idiosyncratic gap risk.
- **Horizon is one knob** (`ml.horizon_days`, default 5): it drives the ML
  target, the LLM prompt, and verdict labelling. Keep them coupled — mixing
  horizons between legs would corrupt the fusion signal.
- **Daily automation via launchd** (`scripts/install_scheduler.sh`). Default
  13:30 local (30 min after US market close).
- **Fidelity has no official retail API** — see "Going live" below.

## Bugs fixed in this review

1. `feedback.update_fusion_weights` re-processed the same last-20 resolved
   trades on *every* run, drifting weights exponentially with no new
   information. Fixed with a high-water mark (`feedback_last_id` in the
   ledger): each resolved trade is learned from exactly once.
2. `ledger.export_finetune_examples` taught the model to reproduce its own
   (possibly wrong) verdicts. Removed entirely per decision above.
3. `pipeline.run` double-counted open positions when checking
   `risk.max_open_positions` (effective cap was ~half the configured value).
   Fixed with a live counter.
4. `backtest.backtest_ticker` valued open options with *elapsed* time as the
   option's `T` instead of *time remaining to expiry*. Mid-life marks (and
   reversal exits) were wrong. Fixed; positions now carry their expiration
   date and settle at `dt >= exp_dt`.
5. `cli.cmd_backtest` accepted `--days` but ignored it. Fixed.
6. `feedback.resolve_llm_verdicts` hardcoded horizon=5; now uses
   `ml.horizon_days`.
7. Dead config (`ml.train_window`, `learning.export_finetune_data`), unused
   `statsmodels` dependency, missing `joblib` pin, misleading docstrings and
   a stale news comment — all cleaned up.
8. Verdicts are deduped to one per ticker per day so repeated intraday runs
   don't pollute the research table.

## Bugs fixed in second review (2026-12-06, session 2)

9. `risk.maybe_defend` required `hitrate > 0` to widen thresholds — the
   worst case (0% hit-rate, all losses) silently never triggered defence.
   Fixed; widening is now also capped at `risk.max_threshold` (default 0.90)
   so repeated degraded runs can't push thresholds to absurd values.
10. `news_analyst._analyze_heuristic` matched keywords as substrings —
    'ban' matched 'bank', 'cut' matched 'execution', 'gain' matched 'again'.
    Now word-boundary regexes (regression test added).
11. `brokers.ShadowBroker.execute` had a no-op ternary (`mid + slip` in both
    branches) plus an unused `import math` — cleaned up.
12. `backtest.backtest_ticker` dropped any position still open at the end of
    the test window (P&L never counted). Now settled at the final bar; entry
    premium also includes configured slippage so backtest fills match
    ShadowBroker fills.
13. `feedback.resolve_llm_verdicts` measured the outcome window from the day
    AFTER the verdict date, one day off from the ML target convention
    (close[t] → close[t+horizon]). Verdict-date bar now included.
14. Dead code removed: unreachable check in `fusion.fuse`, unused
    `risk.estimate_iv` (duplicate of `options.estimate_iv_from_history`),
    stale `data/llm_finetune.jsonl` from the removed exporter.

## Known limitations (accepted for now)

- **Backtest covers the ML leg only.** Historical news retrieval is unreliable;
  the news leg is validated only through shadow mode over time.
- **Shadow option pricing** uses realized vol as an IV proxy and European
  exercise; real chains (bid/ask, skew, assignment) will differ.
- **Position resolution** only settles at expiry (early-close-on-reversal is
  stubbed: `pipeline._signal_contradicts` returns False deliberately).
- **Backtest expiry uses trading-day indexing** (`target_dte` trading days in
  the backtest vs calendar days in live `suggest_contract`) — minor mismatch.
- **AUCs near 0.5 are the honest baseline** for daily direction prediction;
  the gating thresholds exist to stay flat when edge is weak.

## Future development ideas (in rough priority order)

1. **Fidelity live path.** No official API exists. Options, in order of
   robustness:
   a. *Order-ticket assist mode* (recommended first step): the bot writes a
      daily order sheet (ticker, call/put, contracts, strike, expiry, limit
      price) to `data/orders_YYYY-MM-DD.csv` and you place orders manually at
      Fidelity. Zero ToS risk, keeps shadow/live P&L comparable.
   b. *Broker-agnostic seam*: implement `LiveBroker.execute` for a broker with
      a real API (e.g. Alpaca, IBKR) if/when you migrate.
   c. Unofficial Fidelity API libraries exist but violate Fidelity ToS — not
      recommended.
2. **News-leg backtest via the ledger.** Once shadow mode has accumulated
   labelled verdicts, evaluate the LLM leg's standalone hit-rate by outcome
   date; this is the only honest way to measure it.
3. **Early-close on signal reversal** (`_signal_contradicts`): close shadow
   positions when today's fused signal strongly opposes them, to measure the
   reversal rule's value before enabling it live.
4. **Calibration monitoring**: track Brier/AUC trends per ticker in the ledger
   and alert (log warning) when a model's validation degrades across retrains.
5. **Multi-horizon ensemble**: predict 1/5/21-day horizons and fuse, instead
   of a single horizon. Would need per-horizon thresholds.
6. **Tests**: expand `tests/` to cover fusion gating, risk sizing, and a
   synthetic-price backtest regression.
7. **Scheduler resilience**: launchd misses runs while the Mac sleeps; add a
   `RunAtLoad` catch-up check (run if last successful run > 20h ago) or use
   `pmset` repeat wake.
8. **Position-level risk**: per-ticker stop rules, max portfolio delta, and
   drawdown-based kill switch (stop opening new positions below X% equity).