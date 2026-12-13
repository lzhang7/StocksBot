# News-Leg Backtest — Source Evaluation (Phase 2)

> **⚠ On hold 2026-12-13 (owner): news-leg backtest is paused pending a provider
> decision.** The RSS harness below is a sanity check, not ground truth; do not
> trust its numbers until an adequate source is chosen.

*Evaluated 2026-12-10. Status (2026-12-13): the keyless Google News RSS adapter
+ harness were built and live-run, but the work is now **on hold pending a
provider decision** — the plan's standing position (PIVOT_PLAN §2.2.3) is that
historical news synthesis "cannot be honestly backtested"; this evaluation
tests whether free sources have changed that, empirically where possible.*

## Findings

| Source | Key? | Historical depth | Verified? | Verdict |
|---|---|---|---|---|
| **Google News RSS** (`after:`/`before:` operators) | none | arbitrary date windows | **✓ live-tested 2026-12-10**: Jan-2024 window returned 21 real headlines with correct pubDates; full-year window capped at ~100 items | **Primary candidate** — free, keyless, and stockbot already has this adapter |
| **GDELT DOC 2.0 API** | none | docs claim search back to 2017 | **blocked**: two burst requests triggered an IP block that outlasted 15+ minutes of cooldown from this network — needs re-verification from a clean network at the mandated ≤1 request / 5 s pace | Defer — best *in principle* for the macro/theme leg (owner use case #7), but unverified; do not build on it until it answers politely |
| **Finnhub free tier** (company-news endpoint) | free signup, no card | vendor docs: "1 year of historical news", North-American companies only | not tested (requires account) | Best *per-ticker structured* history among free options (headline, summary, datetime, related symbols); verify depth empirically after signup |
| **Alpha Vantage NEWS_SENTIMENT** | free key (25 req/day) | unclear on free tier (docs example shows `time_from` back to 2022) | not tested | Optional enrichment (GDELT-derived per-article sentiment); verify after key claim |
| NewsAPI.org developer (free) | key | **1 month only**, 24 h delay, dev-only license | vendor pricing page | Not viable for backtest |
| NewsAPI.ai free | key | last 30 days only (archive is paid, $90/mo) | vendor pricing page | Not viable |
| Marketaux free | key | latest only; 3 articles/request | vendor pricing page | Insufficient |
| Wayback Machine / Common Crawl | none | indefinite | known from sibling projects | Too heavy for a daily per-ticker loop; useful as spot-check only |

## Recommendation (pending go-ahead)

1. **Primary: Google News RSS historical adapter.** Extend the existing
   `data_news.py` adapter with date-qualified queries (`after:YYYY-MM-DD
   before:YYYY-MM-DD`), queried per ticker per month, cached daily in
   `data/news_history/`. Zero new dependencies, zero keys.
2. **Harness: `run.py news-backtest`.** For each ticker/month window: fetch
   headlines → run the *same* `NewsAnalyst` prompt (frozen model) → record one
   verdict per date → label with realized horizon returns using the existing
   feedback convention (`feedback.resolve_llm_verdicts` labelling) → report
   news-leg hit-rate / Brier next to the ML leg's walk-forward metrics.
3. **Secondary (requires owner signup): Finnhub free key** → 1 year of
   per-ticker structured history; verify depth empirically before trusting it.
4. **Optional macro layer: GDELT** at strict ≤1 req/5 s pacing, for theme and
   macro-catalyst queries (the owner's "war in Iran → oil & gas" example).

## Honest caveats (read before trusting any news-leg number)

- **~100 items/query cap** (Google News RSS): empirically EVERY month of the
  first 12-month run returned exactly 100 items (2026-12-13 audit), so the cap
  truncates all months, not just busy ones — the corpus is a *sample biased
  toward high-volume news*, not a census. Report per-ticker article volume
  next to hit-rate.
- **Single-direction verdict streams make the baseline comparison vacuous:**
  if every window gets the same directional verdict (as in the first run —
  24/24 `buy`), the hit-rate is IDENTICAL to the always-long baseline by
  construction, whatever the market did. The CLI now prints a direction-mix
  line and warns on single-direction streams; treat any hit-rate without
  directional diversity as uninformative.
- **Headlines only**: RSS carries title/link/pubDate — no full text or
  summary. The live path additionally sees yfinance summaries, so the backtest
  corpus is strictly less information than live. Keep comparisons conservative.
- **No point-in-time guarantee**: all archives reflect what the provider
  retained/indexed; retroactive curation is unlikely but unverifiable. The
  shadow-mode ledger corpus (plan §2.3.9) remains the *primary* validation
  channel — this evaluation only adds a historical sanity check.
- **ToS**: Google News RSS is licensed for "personal, non-commercial use" —
  fine for this educational project; revisit if stockbot ever commercializes.
- **GDELT rate limits are enforced by IP blocks that outlasted 15+ minutes**
  (observed 2026-12-10, after just two burst requests). Any future adapter must
  serialize at ≥5 s spacing, cache aggressively, and be tested from a clean
  network before being trusted.

## Decision requested from the owner

- [x] Approve building the Google News RSS historical adapter +
      `news-backtest` harness (free, keyless)? — **APPROVED 2026-12-13,
      BUILT and live-run same day** (`stockbot/news_backtest.py`,
      `run.py news-backtest`). First 12-month SPY+XLE measurement: 45% hit-rate
      vs 45% always-long baseline (20 scored windows). CAVEAT: every window got
      a `buy` verdict, so this equality is structural (single-direction stream),
      not evidence of parity — see the direction-mix warning above. The corpus
      accumulates via shadow mode.
- [ ] Approve registering a free Finnhub account for the 1-year per-ticker
      history check? — **DEFERRED 2026-12-13** (owner: no signups).
- [x] Defer GDELT / Alpha Vantage until the first two prove out? — **DEFERRED
      2026-12-13** (GDELT IP-block incident stands; revisit only if the RSS
      path proves insufficient).