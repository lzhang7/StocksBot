"""Daily brief — Layer A UX (plan §3.3).

A rendered markdown file per run: ``data/reports/daily_YYYY-MM-DD.md``.
Zero dependencies, readable in any editor, survives everything else churning.
The Phase 2 web dashboard will read the same ledger; this brief is the
persistent, tool-agnostic surface.

Structure (owner decision: data side-by-side with reasoning):
  * Header: run timestamp, equity, hidden-ticker count
  * Per book: signal table (deterministic math) + LLM reasoning column
  * Theme rollup rows
  * Open positions with target/deadline progress
  * Vetoed signals WITH their veto reason ("no trade" is information)
  * Learning state (weights, thresholds, defence events)
"""

from __future__ import annotations

from datetime import date
from pathlib import Path


def render_brief(report, pipeline) -> str:
    """Render a RunReport (and the pipeline's ledger/state) to markdown."""
    lines: list[str] = []
    today = date.today().isoformat()
    lines.append(f"# stockbot daily brief — {today}")
    lines.append("")
    lines.append(f"*Run {report.ts} · total equity ${report.equity:,.2f} · "
                 f"{len(report.rows)} ticker rows*")
    lines.append("")

    hidden = pipeline.ledger.hidden_tickers()
    if hidden:
        lines.append(f"**Hidden tickers (owner):** {', '.join(sorted(hidden))} "
                     "(filtered from the tables below; still recorded in the ledger)")
        lines.append("")

    # --- per-book sections ---
    book_names = list(pipeline.books.keys())
    for book_name in book_names:
        book = pipeline.books[book_name]
        # Per-book hide scope (book-scoped hides apply to their book; CLI
        # hides with book=NULL are global and apply everywhere).
        hidden_book = pipeline.ledger.hidden_tickers(book=book_name)
        rows = [r for r in report.rows
                if r.get("book") == book_name and r.get("status") != "book"
                and r.get("ticker") not in hidden_book]
        book_rows = [r for r in report.rows
                     if r.get("book") == book_name and r.get("status") == "book"]
        equity = book_rows[0]["equity"] if book_rows else float("nan")

        lines.append(f"## Book: {book_name}")
        lines.append("")
        lines.append(f"*{book.instrument_kind} · horizon {book.horizon_days} trading days · "
                     f"equity ${equity:,.2f}*")
        lines.append("")
        if not rows:
            lines.append("_No signals this run._")
            lines.append("")
            continue

        lines.append("| Ticker | p(up) | combined | action | target | deadline | LLM direction "
                     "(conviction) | LLM causal chain | notes |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            chain = (r.get("llm_causal_chain") or "").replace("|", "/")[:160]
            notes = r.get("vetoed") or r.get("reasons", "")
            lines.append(
                f"| {r['ticker']} "
                f"| {r.get('ml_p_up', '')} "
                f"| {r.get('combined', '')} "
                f"| {r.get('action', '')} "
                f"| {r.get('target_price') or '—'} "
                f"| {r.get('deadline') or '—'} "
                f"| {r.get('llm_direction', '')} ({r.get('llm_conviction', '')}) "
                f"| {chain or '—'} "
                f"| {str(notes)[:120] or '—'} |")
        lines.append("")

        # open positions for this book
        opens = [p for p in pipeline.ledger.open_positions()
                 if (p.get("book") or "options_v1") == book_name]
        if opens:
            lines.append("### Open positions")
            lines.append("")
            lines.append("| # | Ticker | shares | entry | target | deadline | spot | unrealized |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for p in opens:
                lines.append(
                    f"| {p['id']} | {p['ticker']} | {p.get('shares') or p.get('contracts')} "
                    f"| ${p.get('premium_at_signal') or 0:,.2f} "
                    f"| {p.get('target_price') or '—'} "
                    f"| {p.get('deadline_date') or p.get('expiration') or '—'} "
                    f"| — | — |")
            lines.append("")

    # --- theme rollup ---
    if report.themes:
        lines.append("## Theme rollup")
        lines.append("")
        lines.append("| Book | Theme | members scored | bullish | median score | unanimous |")
        lines.append("|---|---|---|---|---|---|")
        for t in report.themes:
            lines.append(f"| {t['book']} | {t['theme']} | {t['n_scored']} "
                         f"| {t['n_bullish']} | {t['median_score']:+.3f} "
                         f"| {'YES' if t['unanimous_bullish'] else '—'} |")
        lines.append("")

    # --- notes (fills, resolutions, defence) ---
    if report.notes:
        lines.append("## Notes")
        lines.append("")
        for n in report.notes:
            lines.append(f"* {n}")
        lines.append("")

    # --- learning state ---
    lines.append("## Learning state (per book)")
    lines.append("")
    for book_name, st in pipeline.states.items():
        lines.append(f"* **{book_name}**: w_ml={st.w_ml:.3f} w_llm={st.w_llm:.3f} "
                     f"long_t={st.long_threshold:.3f} short_t={st.short_threshold:.3f}")
    lines.append("")
    lines.append("*Shadow mode: suggestions simulated, no real orders. "
                 "Not financial advice.*")
    return "\n".join(lines)


def write_brief(report, pipeline, reports_dir: Path) -> Path:
    """Render and write the daily brief; returns the path."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"daily_{date.today().isoformat()}.md"
    path.write_text(render_brief(report, pipeline), encoding="utf-8")
    return path