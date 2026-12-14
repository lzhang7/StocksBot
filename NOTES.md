# Development Notes — stockbot

Owner's vision (2026-12-06): combine classical ML time-series prediction with
LLM news reasoning to issue call/put suggestions on a small, flexible universe
(aggregate/ETF names like SPY fit the "deep compute on a handful" intent), with a
shadow mode that simulates suggestions and tracks success/failure **before real
money**. The LLM is *not* fine-tuned — learning applies to the traditional-ML /
fusion layer only. Broker of record: **Fidelity**.

## Phase 3B (2026-12-13) — months-scale book live

First Phase 3B extension (picked by observed edge: the architecture already
supported it as config, the isolation smoke test covered it offline, and the
news-leg edge remains unproven so the months book is the safest place to put
the added complexity).

- `months` book added to `config.yaml`: 63-trading-day horizon (~2 months),
  long-only `equity-long`, same owner-curated universe (SPY + XLE) and `names:`
  search queries, own fusion thresholds (long 0.30), own risk profile
  ($50,000 starting equity, separate equity curve), per-book model files
  (`data/models/months/<ticker>.joblib`).
- No code change required — `books.py` deep-merges the new block; isolation is
  per-book by construction (horizons, state keys, equity curves, defence
  thresholds).
- Tests: full suite green (28 learning + 7 web), including the Phase 3A
  two-book isolation test. Live shadow run verified end-to-end: months/SPY flat,
  months/XLE buy x13 @ $58.85 (shadow, target $70.09, deadline 2027-03-10);
  `core` book unaffected (both flat). Brief written to
  `data/reports/daily_2026-12-13.md`.
- Next Phase 3B candidates (unstarted, picked by observed edge): puts/shorts/
  options instruments, multi-horizon ensemble fusion, Fidelity order-sheet assist,
  news-leg trust calibration (still gated on the news-leg provider decision).

## Phase 3A (2026-12-13) — news-leg backtest harness + scheduler resilience

**⚠ On hold 2026-12-13 (owner): the news-leg backtest is paused pending a
provider decision — do not trust its numbers or wire it into views until an
adequate source is chosen.**

Owner go-ahead given 2026-12-13: proceed with the next phase, **no account
signups** (Finnhub/GDELT stay deferred; the news-leg backtest uses only the
keyless Google News RSS path).

What Phase 3A added:

- **News-leg backtest harness** (`stockbot/news_backtest.py` +
  `run.py news-backtest`): the first honest measurement of the LLM news leg.
  Monthly windows via Google News RSS `after:`/`before:` history queries;
  the SAME `NewsAnalyst` prompt the live pipeline uses; outcomes labelled with
  the live convention (`feedback.resolve_llm_verdicts`: verdict-date bar
  included, ±0.5% band); hits scored against an always-long baseline.
  Headlines are cached under `data/news_history/<TICKER>/<WINDOW>.json` so
  re-runs never re-hit the feed; requests are paced (default 2 s apart).
  Results land in a new additive ledger table `news_backtest`.
  **First live measurement (2026-12-13, 12 months, SPY+XLE, local qwen4-35b):
  45% hit-rate vs 45% always-long baseline (20 scored windows). CAVEAT (audit
  pass below): every window got a `buy` verdict, so this equality is
  STRUCTURAL, not evidence of parity — a single-direction verdict stream makes
  hit-rate ≡ always-long baseline by construction. The comparison only becomes
  informative once flat/short verdicts appear; the corpus keeps accumulating
  via shadow mode.**
- **Historical news adapter** (`data_news.fetch_google_news_history` +
  `build_history_query`): shares one RSS parser with the live adapter
  (`_parse_google_rss`) so normalization/GMT-date handling can't diverge.
- **Scheduler resilience** (NOTES idea #7, now closed): `run.py catchup`
  runs the full cycle only when the last successful run is older than
  `scheduler.catchup_hours` (default 20); the launchd plist now invokes
  `catchup` with `RunAtLoad`, so runs missed while the Mac slept are recovered
  at next login/wake instead of being silently skipped. Verified live:
  today's 13:30 fire produced run #15, and the installer's RunAtLoad trigger
  correctly printed "catchup: skipping — last successful run 0.4h ago".
- **Universe expansion**: XLE (energy theme) added to the `core` book, with
  owner-curated `names:` search queries for SPY and XLE (plan §2.3.1). The
  theme rollup now has ≥2 themes to aggregate; live run confirms XLE trains,
  fetches news, and gates like SPY.
- **Two-book isolation smoke test** (`test_two_book_pipeline_isolation`): a
  63d `months` book alongside the 21d `core` book through the REAL Pipeline —
  asserts distinct horizons, per-book model paths, per-book learned state and
  equity curves. The per-book isolation guarantees (NOTES #22/#36) now have a
  regression test at the pipeline level, not just the ledger level.
- **Hygiene**: `.gitignore` hardened (.venv/, .pytest_cache/, .ruff_cache/,
  egg-info, .DS_Store); missing `: OK` prints added to the last two learning
  tests (the 15-vs-17 print mystery from the 2026-12-12 review — cosmetic,
  both tests were always executing); orphaned pre-v2 flat model files under
  `data/models/` deleted (the per-book `data/models/core/` files remain).

Tests: 17 → 24 learning at Phase 3A, → 26 after the bug-fix pass,
→ 28 after the audit pass below (all passing) + 7 web. Live-verified: `run`,
`e2e` (5/5), `report`, `news-backtest` (12-month SPY+XLE), `catchup` skip
path, launchd fire.

## Phase 3A audit pass (2026-12-13) — caveats, corner cases, gaps

Independent review of the Phase 3A work (code + ledger + cached corpus) against
its own claims. Verdict: the shipped claims held up — the 45%/45% numbers were
reproduced from the ledger (20 scored windows, 9 hits, 9 realized-long), and
all 24 cached windows contain exactly 100 articles with every pubDate inside
the correct month, so the `after:`/`before:` feed operators genuinely work.
Findings, fixes, and open gaps:

1. **The 45%-vs-45% headline was structurally vacuous, not evidence of
   parity.** Every one of the 24 windows got a `buy` verdict (0 flat, 0 short),
   so hit-rate ≡ always-long baseline *by construction* for any single-direction
   verdict stream. Fixed: `summarize()` now reports a `direction_mix`, and the
   CLI prints it with an explicit warning when the stream is single-direction.
   The caveat is documented in `news_backtest.py` and
   NEWS_BACKTEST_EVALUATION.md.
2. **The ~100-items/query cap truncates EVERY month, not just "busy" ones**
   (all 24 cached windows returned exactly 100 items). Caveat wording corrected
   in the module docstring and the evaluation doc.
3. **Cache-poisoning corner case (fixed):** `_window_articles` used to cache
   empty fetch results, and the adapter degrades every failure (network error,
   rate limit, feed change) to `[]` — a transient outage would have permanently
   poisoned that window's cache file. Empty results are now NOT cached; the
   window is retried on the next run. Trade-off documented: a genuinely
   news-less month re-hits the feed each run (acceptable: rare, and requests
   are paced).
4. **Append-only ledger duplicates are by design, now documented:** re-running
   the harness appends new `(ticker, window)` rows rather than replacing them
   (SPY 2026-10/11/12 are duplicated in `news_backtest` because the harness
   ran twice). `news_backtest_latest()` is the dedup read path; the CLI
   summarizes its in-memory run, not the table. The
   `record_news_backtest` docstring was corrected (it previously claimed
   `summarize()` reads the table — it doesn't).
5. **Cosmetic convention documented:** Google-News Articles carry the search
   QUERY in their `ticker` field (an attribution tag), not the symbol; the real
   ticker is passed to the analyst separately. Noted in `data_news.py` so no
   one "fixes" it into a bug.
6. **Doc tension resolved:** PIVOT_PLAN §2.2.3 said the RSS path is
   "unverified" while NEWS_BACKTEST_EVALUATION.md said "live-tested" — both
   are true but read as contradictory. PIVOT_PLAN wording now distinguishes
   "the feed works (verified)" from "its adequacy as a source is unproven
   (on hold)".

Open gap (owner decision, unchanged): the news leg stays **on hold** pending a
provider decision. Nothing in this audit changes that — until an adequate source
is chosen, the shadow-mode ledger corpus remains the primary validation channel,
and the harness numbers remain a sanity check only.

## Pivot to stockbot (2026-12-09/10) — Phase 1 complete

Owner decisions (PIVOT_PLAN.md §0): rename to stockbot; v1 long-only equities;
21-trading-day default horizon; target price = conservative quantile (75th pct);
LLM web-search news synthesis (7d→28d recency); Hide button instead of
approve/dismiss; existing Fidelity portfolio out of scope. See PIVOT_PLAN.md for
the full contract and roadmap.

What Phase 1 added:

- **Books** (`stockbot/books.py`): each book = (horizon, instrument, universe,
  risk profile). v1 ships one `core` book (equity-long, 21d). Legacy flat
  configs migrate automatically; books never share horizons/state.
- **Action vocabulary** (`stockbot/actions.py`): single source of truth for
  buy/sell/call/put/flat + `sign_of`. Fixes the latent feedback bug (the old
  `sign = 1.0 if action == "call" else -1.0` would have scored every winning
  `buy` trade as bearish).
- **Instruments** (`stockbot/instruments.py`): EquityLong with dollar-budget
  sizing (optional inverse-vol scaling) and target/deadline/stop exit rules;
  options kept as an inert Phase 3+ seam.
- **Magnitude head** (`ml_model.py`): quantile-regression HGB on forward
  returns → target prices; coverage metric tracked in validation.
- **Shared gate** (`fusion.gate`): the live pipeline AND the backtest now use
  the same entry-gate function — the pre-v2 backtest had a looser, divergent
  gate (p ≥ 0.5+threshold/2 vs live combined-threshold). Backtest results are
  correspondingly stricter now; that is the point.
- **Ledger v2**: additive migration (book/instrument/shares/target_price/
  deadline_date/exit_reason on signals; book/horizon/cited_urls/
  hallucination_flag on verdicts; book on equity_curve; `hidden` table). Old
  rows survive; migration is idempotent.
- **News search layer** (`data_news.py`): Google News RSS adapter, 7d→28d
  recency window enforced in the data layer, GMT-date parsing fix (see bugs).
- **Verdict schema**: causal_chain + cited_urls; cited URLs checked against
  the fetched article set → hallucination_flag in the ledger (it fired on real
  LM Studio output during E2E — the guard works).
- **Per-book fusion state & defence**: ledger keys `{book}:w_ml` etc.;
  feedback groups resolved trades by book.
- **Daily brief** (`brief.py`): data/reports/daily_YYYY-MM-DD.md — Layer A UX.
- **CLI**: `e2e` (5-layer foundation check), `hide`/`unhide`, per-book
  `report`/`state`/`backtest`.

## Pre-Phase-2 hardening pass (2026-12-10)

A debug / drift / tech-debt audit between Phase 1 and Phase 2. Findings fixed:

22. **Per-book defence leak**: `pipeline.run` called `ledger.rolling_hitrate()`
    without the `book=` scope, so the defence threshold would have been driven
    by a BLEND of every book's resolved trades (including legacy options rows)
    — violating the per-book isolation principle the whole v2 schema exists for.
    Latent while one book exists; a live bug the moment a second book ships.
    Fixed (`book=book.name`); regression test added.
23. **News fetch crash on malformed dates**: `fetch_news`'s recency filter
    called a strict ISO parse (`_dt_of`) that raised `ValueError` on any
    date string the normalizer couldn't canonicalize — contradicting its own
    docstring ("unknown-date articles are kept") and able to take down a
    whole daily run. Extracted a pure, never-raising `apply_recency_window`
    + `_parse_any_date`; unknown dates are kept and sort last. Regression test added.
24. **Backtest/live sizing divergence**: the backtest gate was shared with
    live (Phase 1) but its *sizing* was an inline reimplementation
    (`budget // spot`) that ignored inverse-vol scaling, `max_shares_per_order`
    and the position caps. Now the backtest calls the same `EquityLong.size()`
    with a causal trailing-vol input per test bar. Accepted residual divergence
    (documented in code): `max_open_positions` is a cross-ticker cap, which a
    per-ticker backtest cannot enforce.
25. **Second sign-map in `NewsVerdict.score`**: hardcoded
    `{"buy":1,"call":1,...}` instead of `actions.sign_of` — exactly the
    duplicated-source-of-truth bug class `actions.py` exists to prevent. Now
    routes through `sign_of`.
26. **Heuristic fallback ignored the book vocabulary**: `analyze()` called
    `_analyze_heuristic` without the book's `actions`, so a future options
    book would have gotten heuristic verdicts in equity vocabulary. Passthrough added.
27. **E2E check 4 hardcoded literals** (`21, actions=("buy",)`) — now derives
    horizon + vocabulary from the first configured book.
28. **Hide was write-only**: the `hidden` table and CLI existed but nothing
    consumed them — plan §3.2 promises hides filter the Today view. The brief
    now filters hidden tickers from the signal table (header still lists them;
    the ledger keeps recording). Regression test added.
29. **Redundant per-book learning work**: `resolve_llm_verdicts` and
    `update_fusion_weights` are global operations but were called once per
    book inside the cycle loop (the weight update even advanced the global
    high-water mark on the first book's iteration). Hoisted to run once per
    cycle, before the book loop.
30. **Misleading `report` output**: "signals recorded: 0" while the ledger
    held 16 vetoed rows (`lifetime_stats` counts directional rows only). Added
    `ledger.total_signal_count`; the report now shows both counts. Also swept:
    stale `features.build_features` docstring, stale `Fill` comment, duplicate
    `datetime` import in `data_news`, dead `_business_day` duplicate in
    `backtest.py` (now imports the instruments helper), dead `article_age_days`
    (now used by `_articles_block`), hardcoded 100k backtest starting equity
    (now per-book config), and `config.yaml` gained a commented `names:`
    example documenting the company-name search queries (plan §2.3.1).

Test suite: 12 → 15 (all passing). Live E2E re-verified 5/5 after the changes;
`run.py backtest` and `run.py report` re-run clean.

**Observation — scheduler has never fired**: `launchctl print` shows
`com.stockbot.daily` loaded but `runs = 0`, "never exited", and
`data/scheduler.log` does not exist. The job was (re)installed after today's
13:30 slot, so its first automatic fire should be tomorrow 13:30 — verify it
appears in the log then. This is the concrete motivation for NOTES idea #7
(RunAtLoad catch-up), which remains open.

## Phase 2 — dashboard + news-history evaluation (2026-12-10)

What Phase 2 added:

- **Web dashboard** (`stockbot/web.py` + `stockbot/static/`): FastAPI + plain
  JS, same-origin, no build step, binds 127.0.0.1 (plan §3.3). Views:
  Today / Book / Health / Setup, all reading the same SQLite ledger. CLI:
  `run.py web [--host] [--port]` (default 8420; `web.host`/`web.port`).
- **`overrides.yaml` overlay** (`config.load_config`): machine-managed layer
  deep-merged ON TOP of the commented config.yaml — the dashboard Setup view's
  write path for universe + knobs. Gitignored. Write discipline held: hide/notes
  go through the same Ledger tables as the CLI; signal/equity rows stay owned
  by the pipeline. Knob writes are allowlisted (`web._KNOB_TYPES`) — the page
  is not an arbitrary config-write hole.
- **Ledger v2.1 (additive)**: `model_runs` (training-metric audit trail —
  pipeline records walk-forward metrics on every retrain; powers the Health
  view's AUC/Brier trend) and `owner_notes` (Setup-view notes). New read
  helpers: `signals_on`, `verdicts_on`, `equity_curve`, `verdict_stats`,
  `model_run_history`. Old rows and DBs untouched (CREATE TABLE IF NOT EXISTS).
- **Tests**: 15 → 20 → 24 after the review pass (see below). `tests/test_web.py`
  drives the ASGI app via httpx; fastapi<0.110's TestClient is incompatible with
  httpx>=0.28, hence the in-process wrapper.
- **News-history evaluation**: `NEWS_BACKTEST_EVALUATION.md`. Key empirical
  finding: Google News RSS supports keyless historical queries via
  `after:`/`before:` operators (~100 items/query cap) — a free, zero-key path
  to a true news-leg backtest. Awaiting owner go-ahead before building.

31. **`load_config` overlay merge was silently dead**: the overrides merge was
    assigned to the local `raw` name AFTER `Config(raw=raw, ...)` captured it,
    so `cfg.raw` never saw the overlay — universe/knob writes via the dashboard
    appeared to succeed but had no effect. Caught by `test_setup_universe_and_
    knobs` on its first run; fixed by merging before constructing the Config.
    Lesson recorded because it is the classic Python rebinding trap: a dataclass
    field holding a dict aliases it; rebinding the local name does not update it.

## Phase 2 review pass (2026-12-10) — technical debt / bugs / vision drift

A full audit of the Phase 2 additions and the vision contract (PIVOT_PLAN §0–§3).
Findings fixed, each with a regression test:

32. **Knob writes were unvalidated**: a null/blank knob crashed the request with
    a 500 (`int(float(None))`), and out-of-bounds values (horizon 0 → degenerate
    labels, threshold 5.0 → gate never fires) were accepted silently. Fixed:
    type coercion + bounds allowlist in `web.py` → 400 with a specific message;
    validation happens BEFORE any overlay write, so a rejected request leaves
    nothing behind.
33. **Setup threshold knobs were silently inert (vision drift)**: gating reads
    the LEDGER learned state (`{book}:long_threshold`), which shadows the config
    baseline; `maybe_defend` recovery only pulls state toward baseline when
    hit-rate is *good*. An owner raising the baseline in Setup saw no gating
    change at all. Fixed: saving a threshold knob snaps the learned state to the
    new baseline (explicit owner intent); the defence loop re-widens from there.
34. **Stale model after a horizon change**: `ModelBundle` carried no horizon
    stamp, so changing `ml.horizon_days` in Setup left the old-horizon classifier
    serving under the new book horizon — predicting the wrong label while every
    display said otherwise (the anti-corruption rule the whole v2 schema exists
    for). Fixed: bundles are stamped with `horizon_days`; the pipeline forces a
    retrain on mismatch (pre-stamp bundles retrain once, then carry the stamp).
    Verified live: "horizon changed (None -> 21), forcing retrain".
35. **`causal_chain` was dropped at the ledger boundary**: the plan's verdict
    schema (§2.3.5) includes causal_chain; `news_analyst` parses it but
    `record_verdict` persisted only `reasoning`. Fixed: additive `causal_chain`
    column; the Today view prefers causal_chain and falls back to reasoning for
    pre-migration rows.
36. **Book-scoped hides were write-only**: `ledger.hide` accepts a book, but
    `hidden_tickers()` ignored it — a book-scoped hide would have blanked the
    ticker in EVERY book (latent while one book exists; a live bug the moment a
    second ships — same class as NOTES #22). Fixed: `hidden_tickers(book=…)`
    filters scoped-or-global; the brief and the Today view scope per book.
37. **`run.py train` was a Health-trend blind spot**: it trained and saved
    models without recording `model_runs` (the pipeline's scheduled-retrain path
    did). Fixed via a shared `ml_model.bundle_metrics()` helper used by both.

Minor hardening from the same pass: stale-cache threshold 5 → 7 calendar days
(holiday-week false positives); `cmd_web` prints a warning when bound beyond
loopback (the dashboard has no auth — plan §3.3 scopes it to localhost).

Accepted / deferred (documented, not fixed):

- **Organization inputs (plan §3.2: group/sort/pin)** — deferred: one book and a
  handful of tickers don't justify sort/pin machinery yet; the Today table is
  already grouped by book. Revisit when a second book or a larger universe lands.
- **Defence EVENT log** — Health shows defence *state* (learned vs baseline),
  not discrete events; `maybe_defend` logs warnings to the scheduler log. An
  events table would be the honest way to trend defence frequency — defer until
  a second book makes cross-book comparison meaningful.
- **`_deep_merge` list aliasing** — lists are assigned by reference into the
  merged config; nothing mutates them in place today, but an in-place mutation
  of `cfg.raw` lists would corrupt `_DEFAULTS` across loads in one process.
  Watch item; deep-copying lists in the merge is the eventual fix.
- **Theme rollup bullish count** uses the config baseline threshold while gating
  uses learned state (informational display only; consistent with the pipeline).

Tests: 20 → 24 (17 learning + 7 web), all passing; live-verified against the
real ledger (400s, state snap, horizon re-stamp, causal-chain fallback).

## Bugs fixed in the Phase 1 review

15. `test_verdict_dedupe` hardcoded `today = "2026-12-06"` while
    `record_verdict` stamps the real clock — a time bomb that failed every day
    after it was written. Now uses the actual date.
16. **Yahoo RSS dates never parsed**: `strptime %z` rejects the literal "GMT"
    zone the feed serves, so every RSS article kept a raw RFC-822 string —
    breaking newest-first sorting and any recency filter. Fixed with
    `email.utils.parsedate_to_datetime` (regression test added). This mattered
    directly for the owner's 7d/28d window requirement.
17. **Backtest/live gate divergence**: the backtest reimplemented a looser
    entry rule than the live gate. Now both call `fusion.gate`.
18. **NaN in-progress bars cached**: yfinance served SPY's 2026-12-10 bar with
    Volume present but OHLC NaN; the cache accepted it and `spot` became NaN
    (brief showed `target=nan`). `data_market.fetch_history` now drops
    price-less rows before caching/returning.
19. **Feedback sign bug (latent)**: see actions.py above — fixed by routing
    every sign decision through `sign_of`.
20. **Verdict dedupe conflated books**: `has_verdict_today` is now per
    (ticker, book, day); model files are keyed per book
    (`data/models/<book>/<ticker>.joblib`).
21. Stale branding swept: USER_AGENT (CallPutBot → StockBot/0.2), __init__
    docstring, version 0.2.0.

Note: pre-v2 global learning_state keys (w_ml/call_threshold/...) remain in the
DB but are intentionally unused — per-book `{book}:*` keys are the source of
truth. Old flat model files under `data/models/*.joblib` are likewise orphaned
(harmless; delete at leisure).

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

- **Backtest covers the ML leg only.** The news leg has a historical harness
  (Phase 3A) but it is on hold pending a provider decision; until then the news
  leg is validated only through shadow mode over time.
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