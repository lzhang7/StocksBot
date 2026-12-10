# Call/Put Bot — ML + LLM News Fusion Trading Signal Engine

A focused trading-signal bot for a **small universe of securities** that combines:

1. **Classical ML** — calibrated gradient-boosted classifiers predict the
   probability that each ticker closes *above* today's price within a
   configurable horizon (default 5 trading days), using ~20 engineered
   technical/statistical features, all strictly causal (no lookahead).
2. **LLM reasoning** — every run feeds the latest news flow per ticker to an
   LLM hosted locally in **LM Studio** by default (any OpenAI-compatible
   endpoint also works: OpenAI, Ollama, vLLM…), which returns a structured
   JSON verdict: direction, conviction, catalysts, risks.
3. **Signal fusion** — the two independent views are combined into one score
   with learnable weights; trades fire only when the fused score clears a
   threshold *and* the calibrated ML probability clears a minimum edge bar.
4. **Learning from mistakes** — every suggestion is tracked in a SQLite
   ledger; realized outcomes feed back into fusion weights and defensive
   threshold widening, and LLM verdicts are labelled with realized outcomes
   as research data.
5. **Shadow mode by default** — suggestions are simulated with Black-Scholes
   valuation, slippage and commissions. Real money requires an explicit
   double opt-in (config **and** `--live` flag) plus broker credentials.

## Quick start

```bash
pip install -r requirements.txt

python run.py backtest          # walk-forward ML backtest on real history
python run.py train             # fetch data + train models
python run.py run               # full daily cycle in SHADOW mode
python run.py report            # performance + learned parameters
python run.py state             # current fusion weights/thresholds

./scripts/install_scheduler.sh  # optional: run daily automatically (launchd)
```

Set `universe:` in `config.yaml` to your tickers — it is fully flexible.
Broad aggregate/ETF names (SPY, QQQ, …) make a natural core; fewer tickers
means more compute per name.

## LLM: LM Studio (default)

The bot talks to your local **LM Studio server** (default
`http://localhost:1234/v1` — the same server Bionic uses). Just have LM
Studio running with a chat model loaded; no API key needed:

```yaml
llm:
  base_url: http://localhost:1234/v1
  api_key_env: ""      # local server, no key
  model: auto           # auto-picks the first loaded chat model
  # or pin one:  model: qwen/qwen4-35b-a3b
```

`model: auto` queries `/v1/models` and selects the first chat model
(skipping embedding/STT/TTS entries). Pin an explicit model id for
determinism. If the endpoint is unreachable, the bot falls back to a
deterministic keyword-heuristic scorer so the pipeline (and its learning
loop) still runs.

To use a hosted model instead, point `llm.base_url` at it and set
`llm.api_key_env` to the name of the env var holding your key.

## How a run cycle works

```
fetch OHLCV (yfinance, cached+accumulated in data/*.csv)
fetch news (yfinance news + Yahoo RSS, deduped)
        │
        ├─ resolve/mark open shadow positions (expiry, reversals)
        ├─ LEARNING STEP
        │    • label pending LLM verdicts with realized outcomes
        │    • multiplicative-weight update of w_ml / w_llm
        │    • defensive threshold widening if rolling hit-rate < floor
        │    • retrain ML models every N runs (walk-forward validated)
        │
        └─ per ticker:
             ML: HistGradientBoosting + sigmoid calibration → p(up)
             LLM: news → {direction, conviction, catalysts, risks}
             fusion: combined = (w_ml·(2p−1) + w_llm·llm_score) / Σw
             gate: |combined| ≥ threshold AND p ≥ min_ml_probability
                   AND LLM does not actively disagree
             risk: premium budget sizing, position caps
             execution: ShadowBroker (default) or LiveBroker (seam)
             ledger: signal, verdict, equity curve → SQLite
```

## Shadow mode & the learning loop

- Every non-flat suggestion is stored in `data/ledger.db` (`signals`,
  `llm_verdicts`, `equity_curve`, `learning_state`).
- Positions are marked to market with Black-Scholes and settled at expiry or
  on reversal; P&L includes commission friction.
- Resolved outcomes drive three adaptive mechanisms (see
  `stockbot/feedback.py`): fusion weight adaptation (each resolved trade is
  learned from exactly once, via a high-water mark in the ledger),
  defensive threshold widening, and ground-truth labelling of LLM verdicts.
- The labelled verdicts accumulate in the `llm_verdicts` table as a
  news→outcome research dataset (the LLM itself is not fine-tuned; this
  data documents how well its reasoning predicts realized moves).

## Daily scheduling (macOS)

`./scripts/install_scheduler.sh [HH:MM]` installs a launchd job that runs
`python3 run.py run` once a day (default **13:30 local** = 30 min after the
US market close). Logs go to `data/scheduler.log`. Remove it with
`./scripts/install_scheduler.sh --remove`. Note that launchd jobs only fire
while the Mac is awake — check your energy/sleep settings if the machine is
asleep at the scheduled hour.

## Going live (deliberately hard)

Live trading is **off by default and fails closed**:

1. `execution.mode: live` in config **and** `--live` on the CLI.
2. Broker credentials in the environment (defaults expect
   `ALPACA_API_KEY` / `ALPACA_SECRET_KEY`; rename in `brokers.py` for any
   broker that offers an official API).
3. `stockbot/brokers.py::LiveBroker.execute` is an unimplemented seam — wire
   it to your broker's API. The pipeline already produces every order field
   (ticker, call/put, contracts, strike, expiry).

**Fidelity note:** Fidelity offers no official retail trading API, so a fully
automated live path is not available there today. See `NOTES.md` for the
options (order-ticket assist mode, or a broker with a real API).

## Honest caveats

- Daily stock-direction prediction is genuinely hard; validation AUCs near
  0.5 are common. The gating thresholds exist precisely so the bot stays flat
  when edge is weak — `flat` is a first-class signal.
- Shadow option pricing uses realized vol as an IV proxy and assumes
  European-style exercise; real option chains (bid/ask, assignment, IV skew)
  will differ. Treat shadow P&L as a *relative* skill signal, not a forecast
  of live fills.
- Backtests cover the ML leg only (historical news is unreliable); shadow mode
  is how you accumulate the news→outcome corpus.
- Nothing here is financial advice. Size positions so a total loss is
  acceptable.

## Layout

```
stockbot/
├── config.yaml            # universe, thresholds, LLM provider, risk, learning
├── run.py                 # entry point
├── stockbot/
│   ├── config.py           # YAML + defaults, dotted access
│   ├── data_market.py      # yfinance OHLCV with accumulating cache
│   ├── data_news.py        # news ingestion (yfinance + RSS), normalized
│   ├── features.py         # causal feature engineering + labels
│   ├── ml_model.py         # calibrated HGB classifier, walk-forward metrics
│   ├── news_analyst.py     # LLM verdicts + heuristic fallback
│   ├── fusion.py           # weighted fusion + agreement gating
│   ├── risk.py             # sizing, exposure caps, defensive mode
│   ├── options.py          # Black-Scholes, IV, contract suggestion
│   ├── brokers.py          # ShadowBroker (real friction) / LiveBroker seam
│   ├── ledger.py           # SQLite: signals, verdicts, equity, state
│   ├── feedback.py         # weight adaptation, verdict labelling
│   ├── backtest.py         # walk-forward ML backtest
│   ├── pipeline.py         # orchestration
│   └── cli.py              # argparse commands
├── scripts/
│   └── install_scheduler.sh  # daily launchd job installer/remover
├── tests/
│   └── test_learning.py      # learning-loop unit tests (python3 tests/test_learning.py)
└── data/                  # caches, models, ledger.db, scheduler.log
```