# FORKED_DEV_PLAN.md — the two-branch development plan

Created 2026-12-13. Complements `PIVOT_PLAN.md` (the phase roadmap) and
`NOTES.md` (the running decision/bug log). This document describes the
**feature split** between the two legs of the owner's vision — traditional
ML forecasting and news+LLM synthesis — how each branch develops
independently, and the contract under which they eventually merge back
into a single trading experience.

> Owner's vision (2026-12-06, unchanged): combine classical ML
> time-series prediction with LLM news reasoning to issue trade
> suggestions. The fork below is *how we get there without blocking on
> the hard part*.

---

## 1. The fork model

```
                    ┌──────────────────────────────┐
                    │  Branch T — traditional ML   │  price/volume only
                    │  (active, detailed below)    │  horizon targets, features,
                    │                              │  models, calibration, learning
                    └──────────────┬───────────────┘
                                   │  ml_score = 2·p(up) − 1
                                   ▼
        ┌────────────────────────────────────────────┐
        │        Fusion layer (fusion.py)           │  weighted combine + gate
        │  combined = (w_ml·ml + w_llm·llm)/Σw     │  single trade gate,
        │  require_llm_agreement, thresholds        │  shared live & backtest
        └──────────────▲────────────────────────────┘
                       │  llm_score ∈ [−1, 1], direction, conviction
                    ┌──┴─────────────────────────────┐
                    │  Branch N — news + LLM        │  sources, event reading,
                    │  (deliberately vague for now) │  trust calibration
                    └────────────────────────────────┘
```

Design principle: **the fusion layer is the only merge point.** Branches
never share state, horizons, model files, or ledger keys except through
`fuse()`/`gate()`. This keeps each branch independently testable,
independently rollback-able, and — critically — makes the news leg's
*marginal value* measurable as a paired delta rather than an act of faith.

Current code mapping:

| Concern | Branch | Modules |
|---|---|---|
| Data (prices) | T | `data_market.py`, `features.py`, `ml_model.py` |
| Forecasting + learning | T | `ml_model.py`, `feedback.py`, `backtest.py`, `ledger.py` |
| Sizing / risk / actions | shared | `risk.py`, `actions.py`, `instruments.py`, `options.py` |
| News fetch & reading | N | `data_news.py`, `news_analyst.py`, `news_backtest.py` |
| Combine + gate | merge | `fusion.py` |
| Presentation | merge | `brief.py`, `web.py`, `static/` |

---

## 2. Branch T — traditional ML (active branch; detailed short-term plan)

### 2.0 Current state (verified 2026-12-13)

- Two live shadow books: `core` (21 trading-day horizon, $100k shadow
  equity) and `months` (63-day horizon, $50k shadow equity). Long-only
  equity-long, universe SPY + XLE, owner-curated.
- Per-ticker sklearn pipeline: binary up/down head + optional quantile
  magnitude head; chronological train/val split, refit on all labeled data
  for production; validation metrics (Brier, log-loss, AUC, hit-rate)
  stored per bundle.
- Learning: online fusion-weight updates (`weight_lr`) + periodic retrain
  (`retrain_every`). These two mechanisms have **never been isolated**.
- Harnesses that exist and pass: full test suite (28 learning + 7 web),
  `run.py e2e`, `run.py backtest`, news-backtest harness (on hold with
  Branch N).

### 2.1 Step T1 — News-off mode + full E2E (first build item)

Goal: an end-to-end pipeline that exercises *everything except news*, so
the ML-only system is provably complete and forms the honest baseline.

- Config flag `news.enabled: false` (global, overridable per book).
  Pipeline skips fetch/analysis; fusion receives an explicit **neutral LLM
  input** (score 0, direction "neutral", conviction 0) rather than a
  missing one, so `require_llm_agreement` gating is bypassed cleanly
  instead of special-cased. Neutral input must be a first-class code path
  with a test, not an absence-of-data accident.
- `run.py run --no-news` flag; daily brief banner "news leg OFF (ML-only
  baseline)".
- Decide whether news *collection* continues while analysis is off
  (collect-but-don't-use). Recommendation: yes — the corpus accumulates
  from day one so the future Branch N backtest has same-period data.
- Extend `run.py e2e` to cover: both books, news-off mode, double-run
  ledger integrity (equity curves, verdict labelling, no horizon
  corruption), brief + web smoke.

### 2.2 Step T2 — The learning lab (self-learning vs regular re-training)

The owner asked for a comparison of self-learning (online fusion-weight
updates) vs regular re-training. Two tracks:

**Track A — offline, immediate.** Walk-forward replay of 12–24 months of
history through the real pipeline with four arms:

| Arm | weight_lr | retrain_every | question |
|---|---|---|---|
| A1 full | 0.02 | 5 | do both help? |
| A2 retrain-only | 0 | 5 | does the ML leg alone adapt? |
| A3 online-only | 0.02 | ∞ | do fusion weights alone adapt? |
| A4 frozen | 0 | ∞ | honest baseline |

Metrics per arm: equity curve, hit-rate over time, Brier/AUC per retrain
(bundle metrics already computed — persist per arm), threshold-widening
events, max drawdown. Caveat to record honestly: one historical replay is
one path through history; it *ranks* strategies, it does not prove edge.

**Track B — live, prospective (4–8 weeks).** Run the winning 1–2 arms as
parallel shadow books alongside `core`. Books are isolated per-book by
construction, but this introduces same-horizon books for the first time.
Required: a regression test proving two same-horizon books with different
learning configs keep fully separate fusion state, equity curves, model
files and defence thresholds; then relax the "books never share horizons"
rule to "same horizon allowed only for learning-variant books".

### 2.3 Step T3 — model, feature and calibration work (driven by lab results)

- **Model comparison**: add an interpretable baseline (regularized
  logistic regression on standardized features) alongside the current
  ensemble; compare walk-forward CV AUC/Brier per ticker. If the baseline
  ties, prefer it — simpler, calibratable, less overfit risk.
- **Calibration monitoring** (NOTES idea #4): track Brier/AUC trends per
  ticker across retrains in the ledger; warn on degradation. This is the
  same machinery Branch N will reuse for verdict-outcome trust.
- **Feature expansion, causal only**: multi-lookback momentum,
  realized-vol regime, relative strength (XLE vs SPY), calendar effects.
  No lookahead features — the anti-corruption rule stands.
- **Universe growth is config-only** whenever the owner wants it (e.g.
  QQQ/TLT/GLD for diversification). No code change required.

### 2.4 Step T4 — multi-horizon ensemble (Phase 3D candidate, not now)

Predict 5/21/63-day horizons and fuse (NOTES idea #5). Deliberately
deferred until the 21d and 63d books each have ~a month of shadow equity,
so per-horizon fusion thresholds are set on evidence.

### 2.5 Branch T invariants (do not break)

1. One horizon per book drives ML target, features and verdict labelling
   in lockstep (anti-corruption rule from NOTES.md).
2. The trade gate is a single shared function (`fusion.gate`) used by
   live pipeline AND backtest — they must not diverge.
3. Books never share state: horizons, fusion weights, equity curves,
   model files, defence thresholds.
4. Shadow mode is the default; real orders only via the order-sheet assist
   path, never automatically.
5. ML-only mode must remain a first-class, testable configuration forever
   — it is the control group for Branch N.

---

## 3. Branch N — news + LLM synthesis (deliberately vague; on hold)

Kept intentionally generic until the owner settles two open questions.
This section records context so the branch can be resumed without
re-deriving history.

### 3.1 Status

**On hold (owner decision, 2026-12-13).** The Phase 3A backtest harness
exists and works but is paused. Measured standalone news-leg edge so far:
45% vs 45% baseline (20 scored windows, SPY+XLE, 12 months) — i.e., no
standalone edge yet, consistent with the plan's "AUCs near 0.5 are the
honest baseline" framing.

### 3.2 Open questions blocking resumption (owner's notes to self)

1. **Interpretation reliability.** Can an LLM be *reliably relied upon*
   to interpret event-driven moves — e.g., "NVIDIA's CEO has an affair and
   the price drops"? Open sub-questions: which event classes are
   LLM-legible at all (executive conduct, M&A, guidance, regulatory,
   macro) vs which are noise; how to distinguish genuine causal chains
   from post-hoc narrative fitting; how to make verdicts falsifiable
   (the ledger already labels them — that machinery is the answer, keep
   it).
2. **Sources.** Requirement bar: free, reliable, recent, and broad
   ("collects news from anywhere relevant"). Candidate directions,
   unevaluated: RSS aggregators, public APIs with free tiers, government
   filings (e.g., EDGAR full-text search), community aggregators. No
   provider decisions made; Finnhub/GDELT were deferred earlier (no
   signups) and remain deferred.

### 3.3 Guiding principles (so vagueness doesn't become drift)

- The news leg earns its weight in `w_llm` through measured marginal
  value over the Branch T baseline (paired comparison, Track B style),
  never through enthusiasm.
- Every news verdict is falsifiable and ledger-labelled; trust calibration
  (per-theme verdict outcome rates) is the eventual gate, reusing Branch
  T's calibration-monitoring machinery.
- While Branch N is on hold, corpus *collection* (if enabled per T1)
  keeps accumulating so the resumption backtest has same-period data.
- The merge contract (§4) is unchanged by the hold: Branch N plugs into
  `fuse()` and nothing else.

---

## 4. The merge — one singular experience

The branches merge at exactly three surfaces; nothing else may merge:

1. **Signal**: `fusion.fuse()` — weighted combine + single trade gate.
   This is the only place an LLM verdict can influence a trade.
2. **Presentation**: the daily brief and web dashboard show both legs per
   ticker (ML probability, news verdict + causal chain, fused action and
   reasons). One experience, two attributable inputs.
3. **Ledger**: every signal row carries both `ml_*` and `llm_*` fields,
   so the marginal value of each leg is computable after the fact. This
   is what makes the merge evidence-based rather than aesthetic.

**Merge criteria for the news leg (proposal, to be confirmed when Branch
N resumes):** the LLM leg shows sustained standalone hit-rate above the
ML-only baseline over a meaningful window *and* improves fused outcomes in
a paired shadow comparison. Until then `w_llm` may be driven to ~0 by the
feedback loop — which is the system working as designed, not a failure.

**End-state experience (unchanged owner vision):** one daily brief /
dashboard where a suggestion is backed by both a calibrated statistical
forecast and an attributed news reading; shadow P&L per book; the owner
places orders at the broker of record (Fidelity) via the order-sheet
assist path.

---

## 5. Governance

- `PIVOT_PLAN.md` remains the phase roadmap; `NOTES.md` the decision/bug
  log; this file owns the fork/merge contract only.
- Any change to `fusion.py`, the ledger signal schema, or book isolation
  rules must be checked against §2.5 and §4 here before merge.
- Decision entries for this plan are appended to `NOTES.md` as usual.