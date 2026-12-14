# Pivot Plan — callput-bot → stockbot: Generalized Stock Prediction Platform

*Prepared 2026-12-09, revised same day with owner decisions. Educational analysis,
not financial advice.*

## 0. Decisions locked by the owner (2026-12-09)

1. **Rename the project to `stockbot`.**
2. **v1 is long-only**, starting with a months-scale horizon book. An **E2E SPY
   backtest** (historical data → fetch → predict → synthesize news → report) is a
   standing validation goal, not a phase-0 task — it exercises every layer end to end.
3. **Default horizon: 21 trading days** (~1 month).
4. **UI/UX is to be designed from first principles** (what information must be seen,
   what inputs the owner provides) rather than copying past project UIs.
5. **The owner's existing Fidelity portfolio is out of scope.** stockbot targets a
   curated, specific ticker universe (e.g. SPY, sector ETFs). Canonical use case:
   *"the model predicts oil & gas will rise with high confidence → recommend buying
   [energy ETF] at the 21d horizon, sell at or before $[highest likely value]."*
6. **Target price = a conservative quantile** of the predicted distribution (75th
   percentile default, configurable), not a predicted maximum.
7. **News synthesis is LLM-driven web search**: the LLM searches for the latest news
   (last 7d preferred, 28d fallback) about the ticker, the companies within it, and
   macro events affecting those prices (e.g. war in Iran → oil & gas rally), reasons
   causally, and hands natural-language insight to a reasoning layer that combines it
   with traditional ML time-series predictions and math to issue the recommendation.
8. **No approve/dismiss in the dashboard** — buy/sell happens outside this tool. The
   dashboard gets a **Hide** action plus organizational features instead.

---

## 1. Inventory — what already exists and what has been proven

### callput-bot (the project being pivoted)

~2,200 lines across 14 modules; two full code-review passes (14 bugs fixed, documented
in `NOTES.md`); a live end-to-end test ran 2026-12-06; the launchd job
`com.callputbot.daily` is **installed and firing daily**. The ledger holds 13 signals —
all correctly `flat/vetoed`, i.e. the gating is honestly refusing weak edge (expected
at this sample size, and the behavior is by design).

What is already **generic and survives the pivot unchanged or nearly so**:

| Module | Pivot role |
|---|---|
| `data_market.py` (yfinance OHLCV + accumulating CSV cache) | Works for any equity/ETF ticker. No change needed. Caches exist for AAPL, MSFT, NVDA, SPY, TSLA. |
| `data_news.py` (yfinance news + Yahoo RSS, deduped) | Per-ticker, instrument-agnostic. No change. |
| `features.py` (causal feature engineering + labels) | Generic; labels are horizon-parameterized already. |
| `ml_model.py` (calibrated HGB classifier, walk-forward metrics) | Generic binary direction classifier. Needs a **magnitude/quantile head** for target-price exits (see §2.4). |
| `news_analyst.py` (LM Studio LLM verdicts + heuristic fallback) | Generic; prompt takes horizon as a parameter. |
| `fusion.py`, `feedback.py`, `risk.py` (maybe_defend) | Logic is generic; state must be keyed **per book**, not global. |
| `ledger.py` (SQLite: signals, llm_verdicts, equity_curve, learning_state) | Needs schema v2 (additive migration, keep history). |
| `brokers.py` (ShadowBroker + LiveBroker seam) | Shadow valuation becomes instrument-aware. |
| `options.py` (Black-Scholes, IV proxy, contract suggestion) | Deferred — options remain a *future instrument*, not v1 scope. |
| `backtest.py`, `pipeline.py`, `cli.py` | Orchestration changes; CLI grows commands. |

### portfolio_tracker (sibling project — a resource, not the target)

Agent-driven dividend-income toolbase (Alpha Vantage quotes/dividends, pure formulas,
projection patterns). One asset matters: **Alpha Vantage is already wired and tested
here** — a second free data source beside yfinance (today's "Free Open Source Stock
API" session reached the same conclusion). Its code-quality bar (pure functions,
provenance labels, injectable transports) is the standard the pivot should match.
The portfolio-construction documents and the Fidelity-account overlay are **out of
scope** per decision #5.

### Sessions in this chat (history)

- *ML & LLM Hybrid Options Trading Bot* — built callput-bot (LM Studio local LLM decision).
- *Code Review & Bug Identification* — the 14-bug pass now recorded in `NOTES.md`.
- *Live End-to-End Test* — verified the daily cycle live (2026-12-06).
- *Free Open Source Stock API* (today) — data-source research: yfinance / Alpha Vantage /
  Stooq / OpenBB are the credible free options; yfinance + Alpha Vantage already cover us.

### What does NOT exist yet

- **Any UI.** Current UX: CLI + terminal report + launchd log file.
- Git version control (`callput-bot` is not a repo).
- Multi-book / multi-instrument concepts (the point of the pivot).
- Target-price exits and magnitude prediction (needed for use case #5's
  "sell at or before $[highest likely value]").

---

## 2. The pivot, stated precisely

**From:** one global horizon (5 trading days), one action space (call/put/flat),
options-only sizing, one universe.

**To:** a platform of **strategy books**, each defined by:

```
StrategyBook = (horizon, instrument set, universe, risk profile)
```

v1 ships **one book**; the architecture keeps the door open for more:

| Book | Status | Holding window | Instruments | Horizon |
|---|---|---|---|---|
| **core** (v1) | ships in Phase 1 | ~21 trading days default (owner decision #3); configurable per book | long-only equity/ETF shares | 21d default |
| months-scale book (2mo+) | Phase 3 candidate | 2mo+ | long-only equity/ETF | 63+ |
| options sleeve | Phase 3+ candidate | event-driven | calls/puts | existing BS path |

Key conceptual shifts:

1. **Horizon becomes per-book, not global.** Today `ml.horizon_days` drives the ML
   target, the LLM prompt, and verdict labelling in lockstep — that coupling was a
   deliberate anti-corruption decision (NOTES.md) and it survives: each *book* keeps
   its horizon coupled across its three legs. Books never share horizons.
2. **Action space: long-only in v1.** `buy | flat` for equities/ETFs. Puts/shorts and
   options are future instruments behind the same seam; the ledger schema carries
   `instrument` so history stays interpretable.
3. **Exit rules for v1 (per use case #5):** a recommendation is a **triplet** —
   *entry now, target price (sell at or before), horizon deadline*. A position
   resolves when **either** the target price is touched **or** the horizon expires,
   whichever comes first. This replaces expiry-only settlement and is the single
   biggest behavioral change in the pipeline.
4. **Magnitude prediction.** "Sell at or before $[highest likely value]" requires
   more than binary P(up): the ML layer gains a **regression/quantile head** (e.g.
   gradient boosting on forward return, or quantile regression) producing a predicted
   price distribution at the horizon; the target price is a conservative quantile of
   it (config knob, default ~75th percentile — deliberately *not* the max, since
   "highest likely value" must stay honest). The binary classifier keeps its job
   (gating); the magnitude head supplies the price target. Both are walk-forward
   validated and tracked separately.
5. **Sizing generalizes.** Equities use dollar-risk-budget sizing
   (`risk_fraction_per_trade × equity`, optionally inverse-vol scaled so a 60-vol
   name doesn't get SPY's share count). Options sizing returns in Phase 3+.
6. **Ledger schema v2 (additive).** Add columns `book`, `instrument`, `shares`,
   `entry_date`, `target_price`, `deadline_date`, `exit_reason`; keep every existing
   row (old rows read as `book='options_v1'`). Fusion/defense state keys become
   `core:w_ml`, etc.
7. **Fusion weights & defense are per-book.** One bad week must not widen another
   book's thresholds.

### 2.1 Theme/sector view (use case #5)

The owner's example works at the *sector* level ("oil & gas will go up → buy an
energy ETF"). v1 supports this with a simple, explicit mechanism:

- **Universe entries carry tags** (`config.yaml`: ticker + optional theme, e.g.
  `XLE: [energy]`, `SPY: [broad]`).
- A **theme rollup** aggregates member predictions (median fused score, agreement
  count) so the daily brief can say "energy: 3/3 members bullish, combined 0.62".
- **Representative-instrument recommendation**: when a theme fires, the brief names
  the most liquid member (or a configured preferred ETF) as the vehicle, with entry,
  target price, deadline, and the full provenance chain.

No scraping of sector maps, no NLP theme discovery in v1 — tags are owner-curated
inputs (see §3). Multi-ETF baskets per theme are a later refinement.

### 2.2 E2E SPY validation (standing goal, owner decision #2)

A repeatable end-to-end exercise — `stockbot e2e-check` (or `backtest --e2e`):

1. **Fetch**: pull SPY history via yfinance (2y window; note training needs ≥300 rows
   per `ml.min_train_rows`, so "2 months of data" means the *test window*, not the
   training set), verify cache accumulation.
2. **Predict**: walk-forward backtest of the ML leg over the recent window (e.g. last
   3–6 months) with the 21d horizon; report AUC/Brier/hit-rate.
3. **News synthesis**: exercise the search layer (§2.3) live for SPY — query planning,
   fetch, date-filter, LLM verdict with cited URLs — and record the verdict.
   A historical news harness exists (`run.py news-backtest`, Phase 3A) but is
   **on hold pending a provider decision**. The RSS feed itself is verified to
   work (after:/before: windows return correctly-dated headlines), but its
   adequacy AS A SOURCE is unproven (~100 items/query cap truncates every
   month, headlines only, no point-in-time guarantee) — that is what is
   unverified, not the feed's mechanics.
   The search layer still accumulates a queried-articles + verdicts +
   realized-outcomes corpus from day one, which remains the primary way to measure
   the news leg over time.
4. **Ledger/report**: confirm the run writes signals, verdicts, equity curve, and the
   daily brief correctly.

This is wired as a CLI command + test fixture so every future phase re-runs it.

### 2.3 News synthesis — the search layer (owner decision #7)

The news leg becomes an active **search-and-reason** capability, not a passive feed:

```
query planning → search adapters → date filter/dedupe → LLM causal reasoning → verdict → fusion
```

1. **Query planning.** For each ticker, queries are built from the company name(s),
   major constituents (for ETFs), theme tags, and known macro catalysts. Query by
   company name, not just symbol — ticker letters collide with common words and pull
   in homonym noise.
2. **Search adapters (provider-agnostic, cached).** v1: **Google News RSS** (free,
   no key, supports date-qualified queries) plus the existing yfinance news endpoint.
   Optional later: archived/paid providers (Alpha Vantage News & Sentiment, Finnhub,
   Marketaux). Every adapter returns `{title, url, source, published_date, snippet}`
   — dates and URLs are mandatory, so the recency window is a **data-layer guarantee,
   not an LLM hope**.
3. **Recency window.** Prefer the last **7 days**; fall back to **28** when fewer than
   N results. Applied in the adapter and stated explicitly in the prompt so the LLM
   can weight decay (old news is usually priced in).
4. **Constituent awareness.** A small owner-curated YAML maps theme/ETF → major
   holdings (e.g. `energy: {etf: XLE, majors: [XOM, CVX, COP, SLB]}`). Auto-deriving
   holdings is fragile; curated is honest and tiny at this universe size. Theme tags
   (§2.1) provide the grouping half.
5. **Verdict schema gains a causal chain.** The LLM returns structured JSON:
   `direction, conviction, catalysts[], causal_chain (e.g. "Iran conflict → supply
   risk → crude ↑ → energy equities ↑"), cited_urls[], risks[]`. Cited URLs are
   checked against the actually-fetched article set; a verdict citing an unfetched
   article is flagged as a hallucination in the ledger. This keeps the reasoning
   honest and auditable.
6. **Role division in fusion (feedback on the vision).** The *numeric* fusion stays
   the learned, auditable arithmetic (w_ml/w_llm, defensive widening) so the learning
   loop and calibration metrics remain meaningful. The LLM's natural-language insight
   (causal chain, catalysts) feeds the score *and* the recommendation card narrative —
   the reasoning layer *explains and contextualizes*, it does not silently override
   the learned weights. If a future agent-style arbitrator is added, its overrides
   get logged and measured against the arithmetic baseline before any trust shift.
7. **Cost/latency at this scale** (a handful of tickers, daily) is a non-issue;
   adapters cache queries per day and fall back to the heuristic scorer when a
   provider is unreachable (existing behavior preserved).
8. **Re-using the harness tool-loop pattern.** Agent harnesses (incl. LM Studio
   Bionic) give models web access the same way: the app sends tool schemas with the
   conversation (OpenAI-compatible `tools` param or MCP), the model emits structured
   tool calls, the *app* executes them (HTTP fetch/search) and returns results as tool
   messages. The model never browses by itself — the harness's tool implementations
   do. stockbot re-uses that **pattern** with a thin, deterministic loop: the LLM
   proposes search queries (via native tool-calling when the loaded model supports it,
   JSON-prompt fallback otherwise — the existing `news_analyst` pattern), stockbot
   executes them through the search adapters, and feeds dated results back for the
   verdict. For a daily batch job, orchestrated tool calls beat a free-form agent loop
   on robustness; MCP servers are a valid future route but add runtime dependencies to
   a launchd job — not v1.
9. **The corpus is future context** (owner decision #6): queried articles + verdicts +
   realized outcomes accumulate in the ledger from day one. Later phases can feed an
   LLM its own historical synthesis results as context for assessing relevancy and
   calibrating trust per theme/ticker — self-assessment grounded in measured outcomes
   rather than vibes.

---

## 3. UI/UX — designed from the information model, not from past attempts

Owner decision #4: design from first principles. The two questions that matter:
**what must the owner see**, and **what inputs does the owner provide**. Everything
else is incidental.

### 3.1 What the owner needs to see (read surface)

Ordered by decision frequency — the eye should land here first:

1. **Today** (the only screen that matters daily). One card per tracked ticker,
   presenting **data side-by-side**: left column = deterministic math (P(up), fused
   score, threshold state, magnitude forecast, target price + deadline), right column
   = LLM news reasoning (causal chain, catalysts, cited articles with ages). v1
   *presents* the data, forecast and reasoning — no LLM-driven final recommendation
   (that arrives later, once the corpus exists to justify it). Flat/vetoed signals are
   shown *with their veto reason* — "no trade" is information, not an absence.
2. **The book**: open positions with days-held vs horizon, current price vs target,
   mark-to-market P&L; resolved history with exit reason (target-hit vs deadline)
   and outcome. This is the feedback surface for the learning loop.
3. **Model health**: per-ticker AUC/Brier trend, rolling hit-rate vs defence floor,
   defence events, data-freshness warnings (stale cache, missing news). Alerts, not
   decoration — this is where "is the machine lying to me" gets answered.
4. **Learning state**: current fusion weights per book, threshold drift, verdict
   outcome-rate for the news leg (how well does the LLM's reasoning predict reality).

### 3.2 What the owner provides (input surface)

Deliberately small — every input should change system behavior:

- **Universe management**: specify which tickers and which *kinds* of stock to track
  and run opportunity predictions for (add/remove tickers + theme tags, the §2.1
  mechanism). This is the owner's primary control over what the platform watches.
- **Horizon & risk knobs per book**: horizon days, risk fraction, target quantile,
  thresholds (defence still auto-widens; owner sets the baseline).
- **Hide** a recommendation (owner decision #8 — buy/sell happens outside this tool).
  Hides persist in the ledger (`hidden` table: ticker, date, reason-free) and filter
  the Today view; hidden items remain queryable in the Book view so nothing is lost.
- **Organization**: group/sort by theme, book, confidence, or deadline; pin items;
  free-text notes per recommendation. Optional later: a manual trade log where the
  owner records actual fills, letting the dashboard reconcile recommendations vs
  real execution (P&L truth, not just shadow).
- **Live-mode toggle**: stays double opt-in (config + CLI flag) forever.

### 3.3 Stack recommendation

Given past UI attempts were mixed and partially abandoned, the design bias is
**durability over sophistication**:

- **Phase 1 ships Layer A only**: the daily brief as a rendered markdown file
  (`data/reports/daily_YYYY-MM-DD.md`) + the existing CLI. Zero new dependencies;
  readable in any editor; survives everything else churning.
- **Phase 2 adds a single local web page**: FastAPI + plain JS, same-origin,
  no build step, no framework, no cloud — the CoAuthor stack, chosen here because it
  is the owner's proven pattern for local single-user tools and because the read
  surface (§3.1) is four static tables/charts over the same SQLite ledger. The CLI
  remains the automation surface; the page never writes state the CLI doesn't own.
- **Deferred/optional**: anything requiring a build step, auth, or a server beyond
  localhost is out of scope for this project.

---

## 4. Phased roadmap

**Phase 0 — Rename & safety net.** ✅ *executed 2026-12-09*.
`git init`; pre-pivot baseline committed. Directory renamed to `stockbot/`, package
`optbot` → `stockbot`, launchd job reinstalled as `com.stockbot.daily`, all doc
references updated. Data caches, ledger.db and models moved with the directory — no
loss. Scheduler verified firing post-rename.

**Phase 1 — Core book + long-only equities (the pivot).** ✅ *executed 2026-12-10*.
- Config v2: `books:` block (v1: one `core` book — universe+themes, horizon 21,
  instrument `equity-long`, thresholds, risk). Legacy flat configs migrate
  automatically (`books.migrate_legacy_config`).
- `stockbot/instruments.py`: `EquityLong` — share sizing (dollar risk budget,
  optional inverse-vol scaling), target-price + deadline + stop exit rules.
- Magnitude/quantile head in `ml_model.py` (walk-forward validated; coverage
  metric tracked apart from the binary head).
- Theme tags + rollup (`books.theme_rollup`); the brief surfaces theme rows.
- Ledger schema v2 (additive migration; old rows preserved; `hidden` table).
  Action vocabulary centralized in `stockbot/actions.py` — fixes the latent
  feedback sign bug that would have mis-scored every `buy` trade.
- Per-book fusion state and defence (`{book}:*` ledger keys); per-book model
  files; per-(ticker,book,day) verdict dedupe.
- E2E validation command (`run.py e2e`, §2.2) — **5/5 checks passing live**;
  test suite expanded to 12 (book migration, sizing, exit rules, sign_of,
  recency window, GMT dates, ledger v2 migration, per-horizon verdict labelling).
- Daily brief markdown (Layer A UX) ships with this phase.
- Shared gate: backtest and live now both call `fusion.gate` (divergence fixed).
- Search layer: Google News RSS adapter + 7d→28d recency window enforced in
  the data layer; verdict schema gained causal_chain + cited_urls with
  hallucination flagging (guard fired on real LM Studio output during E2E).

**Pre-Phase-2 hardening pass — ✅ done 2026-12-10.**
Debug/drift/tech-debt audit between phases: 9 fixes (NOTES.md bugs 22–30),
notably per-book defence isolation, a news-fetch crash on malformed dates,
backtest sizing now sharing `EquityLong.size()` with live, and the Hide list
actually filtering the Today view. Tests 12→15; live E2E re-verified 5/5.
Open observation: the launchd job has never fired (`runs = 0`) — verify
tomorrow 13:30; RunAtLoad catch-up (NOTES idea #7) remains open.

**Phase 2 — Dashboard + news-history evaluation.** ◐ *dashboard ✅ 2026-12-10
(+ review pass: 6 bugs fixed, NOTES 32–37); news-history evaluation complete,
awaiting owner go-ahead.*
Local web page per §3.3 — **shipped**: `run.py web` (FastAPI + plain JS, no
build step, 127.0.0.1:8420), views Today / Book / Health / Setup over the same
ledger; Setup writes go through the ledger (hide/notes) or the `overrides.yaml`
overlay (universe/knobs), never around the CLI's ownership. Archived-news
evaluation: `NEWS_BACKTEST_EVALUATION.md` — Google News RSS keyless historical
queries verified working (`after:`/`before:`, ~100 items/query cap); Finnhub
free tier (1y company news) and GDELT (free, strict rate limits) as secondary
sources. Owner go-ahead given 2026-12-13 for the keyless path only (no signups):
the RSS historical adapter + harness shipped as Phase 3A (see below); Finnhub
and GDELT remain deferred.

**Phase 3A — News-leg validation + scheduler resilience. ✅ executed 2026-12-13.**
- News-leg backtest harness shipped (`run.py news-backtest`): keyless Google News RSS
  historical windows, same analyst prompt, live outcome convention, always-long baseline.
  First measurement: 45% vs 45% baseline (20 scored windows, SPY+XLE, 12mo) — no
  standalone news-leg edge yet; the honest baseline the plan predicted (NOTES: "AUCs near
  0.5 are the honest baseline"). Finnhub/GDELT deferred per owner (no signups).
- Scheduler resilience closed (NOTES idea #7): `run.py catchup` + RunAtLoad recovers
  missed runs; launchd fire verified live 2026-12-13 13:30.
- Universe expanded: XLE (energy theme) + owner-curated search names; theme rollup live.
- Two-book isolation regression test at the pipeline level (63d book smoke).

**Phase 3B — Extensions, picked by observed edge.**
- Months-scale (2mo+) book as a live book — ✅ executed 2026-12-13: the `months`
  book (63-trading-day horizon, long-only equity-long, SPY+XLE, own equity/risk
  profile) is live in `config.yaml`. Architecture required no code change; the
  Phase 3A isolation smoke test plus a live shadow run verified it end-to-end
  (months/XLE bought x13 shadow; months/SPY flat).
- Puts/shorts/options as additional instruments.
- Multi-horizon ensemble fusion (NOTES idea #5).
- Fidelity order-sheet assist mode (NOTES idea #1a) — plain stock orders are trivially
  placeable by hand; the brief's card format maps 1:1 to an order ticket.
- News-leg trust calibration once the shadow corpus + backtest corpus mature
  (e.g. per-theme verdict outcome rates in the Health view).

---

## 5. Questions — all resolved (2026-12-09)

1. Target-price quantile framing — **resolved: yes** (75th percentile default,
   configurable).
2. News-leg validation — **resolved: owner vision §2.3** (LLM web search, 7d/28d
   recency, constituent-aware queries, causal-chain verdicts). A historical
   harness was built (Phase 3A) but is on hold pending a provider decision; the
   search layer still accumulates the corpus instead.
3. Disposition feedback — **resolved: replaced by Hide + organization** (§3.2);
   buy/sell actions happen outside the dashboard.