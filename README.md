# stockbot — Generalized Stock Prediction Platform

A trading-signal platform for a **curated ticker universe**, built around
**strategy books**. Each book is one strategy: `(horizon, instrument,
universe, risk profile)`. v1 ships a single `core` book: **long-only
equities/ETFs at a 21-trading-day horizon**, with options as a Phase 3+ seam.

The platform combines:

1. **Classical ML** — a calibrated gradient-boosted classifier predicts
   P(close above today within the book's horizon) from ~20 strictly causal
   technical/statistical features, plus a **quantile-regression magnitude
   head** that produces the conservative target price for each recommendation
   (75th percentile of the predicted forward-return distribution — a
   deliberate "highest *likely* value", not a predicted maximum).
2. **LLM news reasoning (search layer)** — news is fetched per ticker from
   yfinance + Yahoo RSS + Google News RSS search, **date-filtered in the data
   layer** (7-day window preferred, 28-day fallback) and fed to an LLM hosted
   locally in **LM Studio** by default (any OpenAI-compatible endpoint works).
   The verdict schema includes direction, conviction, a **causal chain**
   (e.g. "Iran conflict → supply risk → crude ↑ → energy equities ↑"), and
   cited URLs — citations are checked against the fetched article set and
   **hallucinations are flagged in the ledger**.
3. **Signal fusion** — the ML and LLM views combine into one score with
   learnable per-book weights; the trade gate is a **single shared function
   (`fusion.gate`) used by both the live pipeline and the backtest**, so they
   cannot diverge.
4. **Learning from mistakes** — every suggestion lands in a SQLite ledger;
   realized outcomes feed per-book fusion weights and defensive threshold
   widening; LLM verdicts are labelled with realized outcomes *at their own
   book's horizon*, accumulating the news→outcome research corpus.
5. **Shadow mode by default** — suggestions are simulated with slippage and
   commissions. Real money requires explicit double opt-in (config **and**
   `--live`) plus broker credentials.

## Quick start

```bash
pip install -r requirements.txt

python run.py e2e              # end-to-end foundation check (5 layers)
python run.py backtest         # walk-forward ML backtest per book
python run.py news-backtest    # news-leg backtest: Google News RSS history vs realized outcomes
python run.py train            # fetch data + train models (all books)
python run.py run              # full daily cycle in SHADOW mode + daily brief
python run.py catchup          # run only if the last successful cycle is stale (>20h)
python run.py report           # per-book performance + learned parameters
python run.py state            # per-book fusion weights/thresholds
python run.py hide SPY         # owner hide-list (buy/sell happens outside)
python run.py web              # local dashboard: Today / Book / Health / Setup

./scripts/install_scheduler.sh  # optional: run daily automatically (launchd)
```

Universe and themes live under `books:` in `config.yaml` — fully flexible.
Legacy flat configs (top-level `universe:`) are migrated automatically.

## Books

```yaml
books:
  core:
    instrument: equity-long     # v1; "options" is a Phase 3+ seam
    ml:
      horizon_days: 21          # drives ML target + LLM prompt + verdict labelling
      target_quantile: 0.75     # magnitude head (target prices)
    universe:
      - ticker: SPY
        themes: [broad]
    fusion: {long_threshold: 0.35, ...}
    risk:   {risk_fraction_per_trade: 0.02, vol_scale_sizing: true, ...}
```

Books are independent: separate horizons, fusion state, defence thresholds and
model files (`data/models/<book>/<ticker>.joblib`). Nothing crosses between
books. `config.yaml` ships two books: `core` (21d) and `months` (63d, Phase 3B);
both are a config change, not a code change.

## LLM: LM Studio (default)

The bot talks to your local **LM Studio server** (default
`http://localhost:1234/v1`). No API key needed:

```yaml
llm:
  base_url: http://localhost:1234/v1
  api_key_env: ""      # local server, no key
  model: auto           # auto-picks the first loaded chat model
```

`model: auto` queries `/v1/models` and selects the first chat model
(skipping embedding/STT/TTS entries). If the endpoint is unreachable, the bot
falls back to a deterministic keyword-heuristic scorer (word-boundary matched)
so the pipeline and its learning loop still run.

## How a run cycle works (per book)

```
fetch OHLCV (yfinance, cached+accumulated, NaN bars dropped)
fetch news (yfinance + Yahoo RSS + Google News search; 7d→28d recency window)
        │
        ├─ resolve open positions (equity: target hit / deadline / stop)
        ├─ LEARNING STEP
        │    • label pending verdicts at their OWN horizon
        │    • per-book multiplicative-weight update of w_ml / w_llm
        │    • defensive threshold widening if rolling hit-rate < floor
        │    • retrain ML models every N runs (walk-forward validated)
        │
        └─ per ticker:
             ML: calibrated HGB → p(up); quantile head → target price
             LLM: news → {direction, conviction, causal_chain, cited_urls}
             fusion: combined = (w_ml·(2p−1) + w_llm·llm_score) / Σw
             gate: shared fusion.gate() — same function as the backtest
             risk: dollar-budget sizing, optional inverse-vol scaling, caps
             execution: ShadowBroker (default) or LiveBroker (seam)
             ledger: signal, verdict, equity curve → SQLite
        │
        └─ theme rollup → daily brief (data/reports/daily_YYYY-MM-DD.md)
```

## Daily brief (Layer A UX)

Every run writes `data/reports/daily_YYYY-MM-DD.md`: signal table per book
(deterministic math beside LLM reasoning), open positions with target/deadline,
theme rollup rows, veto reasons, and learned state. Zero dependencies, readable
in any editor.

## Web dashboard (Phase 2)

`python run.py web` serves a local single-page dashboard (FastAPI + plain JS,
same-origin, no build step) on **127.0.0.1:8420** by default (`web.host` /
`web.port` in config, or `--host`/`--port`). Four views, all reading the same
SQLite ledger as the CLI:

- **Today** — per-ticker signal table: P(up), combined vs threshold, action +
  veto reason, target/deadline, LLM direction/conviction, causal chain, cited
  sources (click a row to expand), theme rollup, hide buttons.
- **Book** — open positions with target progress and days-held vs horizon,
  resolved history with exit reasons, equity curve sparkline.
- **Health** — per-book fusion state vs baseline (defence badge), rolling
  hit-rate vs floor, cache freshness per ticker, model AUC/Brier trend from
  training history, verdict counts (incl. hallucination flags), warnings.
- **Setup** — universe editor (add/remove tickers + themes), per-book knobs
  (horizon, thresholds, risk fraction, …), hide list, owner notes.

Write discipline (plan §3.3): the page never writes state the CLI doesn't own.
Hide/notes go through the same ledger tables as `run.py hide`; universe and
knob changes go to `overrides.yaml` — a machine-managed overlay deep-merged
**on top of** the commented `config.yaml` (gitignored). Signal/equity rows stay
owned by the pipeline.

## Daily scheduling (macOS)

`./scripts/install_scheduler.sh [HH:MM]` installs the launchd job
`com.stockbot.daily` (default **13:30 local** = 30 min after US market close).
Logs go to `data/scheduler.log`. Remove with `--remove`. The job runs
`run.py catchup`, which executes the full cycle only when the last successful
run is older than `scheduler.catchup_hours` (default 20h); with `RunAtLoad`
in the plist, runs missed while the Mac slept are recovered at next login/wake
(launchd's calendar trigger alone does not fire for missed slots).

## Going live (deliberately hard)

Live trading is **off by default and fails closed**:

1. `execution.mode: live` in config **and** `--live` on the CLI.
2. Broker credentials in the environment.
3. `stockbot/brokers.py::LiveBroker.execute_equity` / `.execute` are
   unimplemented seams — wire them to your broker's API. The pipeline already
   produces every order field (ticker, action, shares, spot).

**Fidelity note:** Fidelity offers no official retail trading API; the
order-ticket assist mode (bot writes a daily order sheet, you place orders
manually) is the recommended path. See `NOTES.md`.

## Honest caveats

- Daily stock-direction prediction is genuinely hard; validation AUCs near
  0.5 are common (SPY currently validates at ~0.36–0.50 depending on window).
  The gating thresholds exist precisely so the bot stays flat when edge is
  weak — `flat` is a first-class signal.
- The ML backtest (`run.py backtest`) covers the ML leg only. The news leg has
  a historical harness too (`run.py news-backtest`, keyless Google News RSS
  `after:`/`before:` windows) — but it is **on hold pending a provider decision**:
  **sanity check, not ground truth** (~100 items/query cap truncates every
  month, RSS carries headlines only, no point-in-time guarantee). The shadow-mode
  ledger corpus remains the primary validation channel. First measurement
  (2026-12-13): 45% hit-rate vs 45% always-long baseline — but note that
  equality was **structural**: all 24 windows got a `buy` verdict, and any
  single-direction verdict stream makes hit-rate ≡ the always-long baseline by
  construction. The CLI prints a direction-mix line and warns on such streams;
  a hit-rate is only informative once flat/short verdicts appear.
- The Google News RSS adapter is unofficial and can change or rate-limit;
  adapters are pluggable and fail soft to the other sources.
- Nothing here is financial advice. Size positions so a total loss is
  acceptable.

## Layout

```
stockbot/
├── config.yaml            # books, LLM provider, global defaults
├── run.py                 # entry point
├── stockbot/
│   ├── actions.py         # action vocabulary + sign helpers (single source)
│   ├── books.py           # strategy books, legacy-config migration, theme rollup
│   ├── instruments.py     # EquityLong (sizing/valuation/exit rules); options seam
│   ├── config.py          # YAML + defaults, dotted access
│   ├── data_market.py     # yfinance OHLCV with accumulating cache
│   ├── data_news.py       # news ingestion (yfinance + RSS + Google News), recency window
│   ├── features.py        # causal feature engineering + labels
│   ├── ml_model.py        # calibrated HGB classifier + quantile magnitude head
│   ├── news_analyst.py    # LLM verdicts (causal chain, citations) + heuristic fallback
│   ├── fusion.py          # weighted fusion + shared gate() (live AND backtest)
│   ├── risk.py            # sizing caps, defensive mode
│   ├── options.py         # Black-Scholes, IV (Phase 3+ seam)
│   ├── brokers.py         # ShadowBroker equity fills / LiveBroker seam
│   ├── ledger.py          # SQLite: signals, verdicts, equity, state, hidden
│   ├── feedback.py        # per-book weight adaptation, verdict labelling
│   ├── backtest.py        # walk-forward backtest (shared gate)
│   ├── news_backtest.py   # news-leg backtest harness (Phase 3A)
│   ├── brief.py           # daily markdown brief
│   ├── pipeline.py        # per-book orchestration
│   ├── web.py             # Phase 2 dashboard API (FastAPI)
│   ├── static/            # dashboard front-end (plain JS, no build step)
│   └── cli.py             # argparse commands
├── scripts/
│   └── install_scheduler.sh
├── tests/
│   ├── test_learning.py   # unit tests (python3 tests/test_learning.py)
│   └── test_web.py        # dashboard API tests (python3 tests/test_web.py)
├── overrides.yaml          # machine-managed config overlay (gitignored)
└── data/                  # caches, models, ledger.db, reports/, scheduler.log
```