"use strict";
/* stockbot dashboard — plain JS, no framework, no build step.
   Views: Today / Book / Health / Setup (plan §3.1-§3.3).
   All data comes from the same-origin /api/* endpoints in stockbot/web.py,
   which read the same SQLite ledger the CLI uses. Writes only go through
   the ledger (hide/notes) or the overrides.yaml overlay (universe/knobs). */

// ---------------- helpers ---------------- #

const $ = (sel, root = document) => root.querySelector(sel);

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g,
    c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}
function num(x, d = 3) {
  if (x === null || x === undefined || x === "" || Number.isNaN(Number(x))) return "—";
  const n = Number(x);
  return Number.isInteger(n) ? String(n) : n.toFixed(d);
}
function money(x) {
  if (x === null || x === undefined || Number.isNaN(Number(x))) return "—";
  return "$" + Number(x).toLocaleString("en-US", {maximumFractionDigits: 2, minimumFractionDigits: 2});
}
function pnlSpan(x) {
  const n = Number(x);
  if (Number.isNaN(n)) return "—";
  const cls = n > 0 ? "pos" : n < 0 ? "neg" : "";
  return `<span class="${cls}">${n >= 0 ? "+" : ""}${n.toFixed(2)}</span>`;
}
function sparkline(values, w = 110, h = 26, color = "var(--accent)") {
  const vals = (values || []).map(Number).filter(v => !Number.isNaN(v));
  if (!vals.length) return "";
  if (vals.length === 1) vals.push(vals[0]);
  const min = Math.min(...vals), max = Math.max(...vals);
  const span = (max - min) || 1;
  const pts = vals.map((v, i) =>
    `${(i / (vals.length - 1)) * w},${h - 2 - ((v - min) / span) * (h - 4)}`).join(" ");
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">` +
    `<polyline fill="none" stroke="${color}" stroke-width="1.5" points="${pts}"/></svg>`;
}
function bar(frac, cls = "") {
  const pct = Math.max(0, Math.min(1, frac)) * 100;
  return `<span class="bar"><i class="${cls}" style="width:${pct.toFixed(0)}%"></i></span>`;
}

let toastTimer = null;
function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (isError ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), 3500);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {headers: {"Content-Type": "application/json"}, ...opts});
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = j.detail || detail; } catch { /* noop */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.status === 204 ? null : res.json();
}

// ---------------- tab switching ---------------- #

const loaders = {today: loadToday, book: loadBook, health: loadHealth, setup: loadSetup};
let currentTab = "today";
let autoTimer = null;

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll("#tabs button").forEach(b =>
    b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".view").forEach(v =>
    v.classList.toggle("active", v.id === "view-" + tab));
  clearInterval(autoTimer);
  loadActive();
  // Auto-refresh the read-only views; Setup has form state — never clobber it.
  if (tab !== "setup") autoTimer = setInterval(loadActive, 60000);
}

async function loadActive() {
  const section = $("#view-" + currentTab);
  try {
    await loaders[currentTab]();
    $("#status").textContent = "updated " + new Date().toLocaleTimeString();
  } catch (e) {
    section.innerHTML = `<div class="card"><h2>error</h2><p class="neg">${esc(e.message)}</p></div>`;
    $("#status").textContent = "load failed";
  }
}

document.querySelectorAll("#tabs button").forEach(b =>
  b.addEventListener("click", () => switchTab(b.dataset.tab)));

// ---------------- Today ---------------- #

async function loadToday() {
  const data = await api("/api/today");
  const root = $("#view-today");
  let html = `<div class="toolbar"><span>day ${esc(data.day)} · run #${data.run_count}</span>
    <button class="btn" onclick="loadActive()">refresh</button></div>`;

  for (const book of data.books) {
    const thr = book.threshold;
    html += `<div class="card"><h2>book: ${esc(book.name)}
      <span class="eq muted">${esc(book.instrument)} · horizon ${book.horizon} td ·
      equity ${money(book.equity)} · long_t ${num(thr.long_learned)}</span></h2>`;

    if (book.hidden_tickers && book.hidden_tickers.length) {
      html += `<div class="chips">hidden: ` + book.hidden_tickers.map(t =>
        `<span class="chip">${esc(t)} <button title="unhide" onclick="unhideTicker('${esc(t)}','${esc(book.name)}')">✕</button></span>`).join("") + `</div>`;
    }

    const visible = book.rows.filter(r => !r.hidden);
    if (!visible.length) {
      html += `<p class="muted">No signals recorded today — run <span class="mono">python3 run.py run</span>.</p>`;
    } else {
      html += `<table><thead><tr>
        <th>Ticker</th><th class="num">p(up)</th><th>combined vs threshold</th>
        <th>action</th><th>target / deadline</th><th>LLM news</th><th>causal chain</th>
        <th>sources</th><th></th></tr></thead><tbody>`;
      visible.forEach((r, i) => {
        const v = r.verdict;
        const combined = r.combined;
        const clears = combined !== null && combined >= thr.long_learned;
        const chain = v ? esc(String(v.causal_chain || v.reasoning || "").slice(0, 90)) || "—" : "—";
        html += `<tr class="clickable" onclick="toggleDetail('d-${esc(book.name)}-${esc(r.ticker)}')">
          <td><strong>${esc(r.ticker)}</strong> ${(r.themes || []).map(t => `<span class="tag">${esc(t)}</span>`).join("")}</td>
          <td class="num">${num(r.ml_p_up)}</td>
          <td>${bar(combined === null ? 0 : Math.abs(combined))}${num(combined)}
            ${clears ? `<span class="badge buy">≥ ${num(thr.long_learned, 2)}</span>` : `<span class="badge flat muted">within [${num(thr.short_learned, 2)}, +${num(thr.long_learned, 2)}]</span>`}</td>
          <td>${r.action ? `<span class="badge ${esc(r.action)}">${esc(r.action)}</span>` : `<span class="badge flat">—</span>`}
            ${r.veto ? `<div class="muted" style="font-size:12px">${esc(String(r.veto).slice(0, 60))}</div>` : ""}</td>
          <td class="mono">${r.target_price !== null && r.target_price !== undefined ? money(r.target_price) : "—"}
            <div class="muted" style="font-size:12px">${esc(r.deadline || "")}</div></td>
          <td>${v ? `<span class="badge ${esc(v.direction)}">${esc(v.direction)}</span> ${num(v.conviction, 2)}` : `<span class="muted">no verdict</span>`}
            ${v && v.hallucination_flag ? ` <span class="badge bad" title="cited an unfetched URL">halluc?</span>` : ""}</td>
          <td class="muted">${chain}</td>
          <td class="muted">${v ? v.n_articles + " arts / " + (v.cited_urls || []).length + " cited" : "—"}</td>
          <td><button class="btn danger" onclick="event.stopPropagation();hideTicker('${esc(r.ticker)}','${esc(book.name)}')">hide</button></td>
        </tr>`;
        html += `<tr id="d-${esc(book.name)}-${esc(r.ticker)}" class="detail hidden"><td colspan="9">${verdictDetail(v, r)}</td></tr>`;
      });
      html += `</tbody></table>`;
    }

    if (book.themes && book.themes.length) {
      html += `<h2 style="margin-top:14px">theme rollup</h2><table><thead><tr>
        <th>Theme</th><th>members</th><th class="num">scored</th><th class="num">bullish</th>
        <th class="num">median</th><th>unanimous</th></tr></thead><tbody>`;
      for (const t of book.themes) {
        html += `<tr><td><strong>${esc(t.theme)}</strong></td>
          <td>${(t.members || []).map(m => `<span class="tag">${esc(m)}</span>`).join("")}</td>
          <td class="num">${t.n_scored}</td><td class="num">${t.n_bullish}</td>
          <td class="num">${num(t.median_score)}</td>
          <td>${t.unanimous_bullish ? `<span class="badge buy">YES</span>` : `<span class="muted">—</span>`}</td></tr>`;
      }
      html += `</tbody></table>`;
    }
    html += `</div>`;
  }
  root.innerHTML = html;
}

function verdictDetail(v, r) {
  if (!v) return `<span class="muted">No LLM verdict recorded for ${esc(r.ticker)} today.</span>`;
  const list = arr => (arr && arr.length) ? `<ul style="margin:4px 0">${arr.map(x => `<li>${esc(String(x).slice(0, 200))}</li>`).join("")}</ul>` : `<span class="muted">none</span>`;
  const urls = (v.cited_urls || []).map(u => `<li><a href="${esc(u)}" target="_blank" rel="noopener">${esc(u)}</a></li>`).join("");
  const reasoningBlock = (v.reasoning && v.reasoning !== v.causal_chain)
    ? `<p style="margin:8px 0 2px"><strong>reasoning</strong></p><div class="chain">${esc(v.reasoning)}</div>` : "";
  return `<div class="grid" style="grid-template-columns:1fr 1fr">
    <div><strong>causal chain</strong><div class="chain">${esc(v.causal_chain || "—")}</div>${reasoningBlock}
      <p style="margin:8px 0 2px"><strong>catalysts</strong></p>${list(v.catalysts)}
      <p style="margin:8px 0 2px"><strong>risks</strong></p>${list(v.risks)}</div>
    <div><p style="margin:0 0 2px"><strong>cited sources</strong></p>${urls ? `<ul style="margin:4px 0">${urls}</ul>` : `<span class="muted">none</span>`}
      <p class="muted" style="font-size:12px">provider ${esc(v.provider)}${v.model ? " · " + esc(v.model) : ""} · ${esc(v.ts || "")}
      · resolved: ${esc(v.resolved_direction || "pending")}
      ${v.hallucination_flag ? ` · <span class="badge bad">hallucination flag</span>` : ""}</p></div>
  </div>`;
}

function toggleDetail(id) {
  const el = document.getElementById(id);
  if (el) el.classList.toggle("hidden");
}

async function hideTicker(ticker, book) {
  try {
    await api("/api/hide", {method: "POST", body: JSON.stringify({ticker, book})});
    toast(`hidden ${ticker} (still recorded in the ledger; queryable in Book view)`);
    loadToday();
  } catch (e) { toast("hide failed: " + e.message, true); }
}
async function unhideTicker(ticker, book) {
  try {
    await api("/api/unhide", {method: "POST", body: JSON.stringify({ticker, book: book || null})});
    toast(`unhidden ${ticker}`);
    loadToday(); loadSetup();
  } catch (e) { toast("unhide failed: " + e.message, true); }
}

// ---------------- Book ---------------- #

async function loadBook() {
  const data = await api("/api/book");
  const root = $("#view-book");
  let html = `<div class="toolbar"><button class="btn" onclick="loadActive()">refresh</button></div>`;

  for (const book of data.books) {
    const s = book.stats;
    html += `<div class="card"><h2>book: ${esc(book.name)}
      <span class="eq">${esc(book.instrument)} · horizon ${book.horizon} td · ${money(book.equity)}</span></h2>`;

    html += `<div class="grid">
      ${statCard("directional signals", s.n)}
      ${statCard("resolved", s.resolved)}
      ${statCard("wins / losses", `${s.wins} / ${s.losses}`)}
      ${statCard("realized P&L", pnlSpan(s.total_pnl))}
      ${statCard("rolling hit-rate", book.hitrate === null ? "n/a" :
        `${(book.hitrate * 100).toFixed(1)}% <span class="muted" style="font-size:12px">/ floor ${(book.hitrate_floor * 100).toFixed(0)}%</span>`)}
      ${statCard("equity curve", sparkline((book.equity_curve || []).map(p => p.equity), 160, 30))}
    </div>`;

    html += `<h2 style="margin-top:14px">open positions (${(book.open_positions || []).length})</h2>`;
    if (!(book.open_positions || []).length) {
      html += `<p class="muted">none</p>`;
    } else {
      html += `<table><thead><tr><th>#</th><th>Ticker</th><th class="num">qty</th>
        <th class="num">entry</th><th class="num">spot</th><th>target progress</th>
        <th>deadline</th><th>held / horizon</th><th class="num">unrealized</th></tr></thead><tbody>`;
      for (const p of book.open_positions) {
        const entry = Number(p.premium_at_signal ?? p.spot_at_signal ?? 0);
        const spot = p.spot === null || p.spot === undefined ? null : Number(p.spot);
        const target = p.target_price === null || p.target_price === undefined ? null : Number(p.target_price);
        let progress = "—";
        if (spot !== null && target && target !== entry) {
          progress = bar((spot - entry) / (target - entry), (spot - entry) >= 0 ? "green" : "red");
        }
        const daysToDeadline = p.deadline_date
          ? Math.ceil((new Date(p.deadline_date) - Date.now()) / 86400000) : null;
        html += `<tr><td class="mono">${p.id}</td><td>${esc(p.ticker)}</td>
          <td class="num">${p.shares || p.contracts || 0}</td>
          <td class="num">${money(entry)}</td>
          <td class="num">${spot !== null ? money(spot) : `<span class="muted" title="no cached price">—</span>`}</td>
          <td>${progress} ${target ? money(target) : "—"}</td>
          <td class="mono">${esc(p.deadline_date || p.expiration || "—")}${daysToDeadline !== null ? `<div class="muted" style="font-size:12px">${daysToDeadline}d left</div>` : ""}</td>
          <td class="mono">${p.days_held !== null && p.days_held !== undefined ? p.days_held + "d" : "—"}<span class="muted"> / ${p.horizon} td</span></td>
          <td class="num">${spot !== null ? pnlSpan((spot - entry) * (p.shares || p.contracts || 0)) : "—"}</td></tr>`;
      }
      html += `</tbody></table>`;
    }

    const resolved = book.resolved || [];
    html += `<h2 style="margin-top:14px">resolved history (latest ${resolved.length})</h2>`;
    if (!resolved.length) {
      html += `<p class="muted">none yet</p>`;
    } else {
      html += `<table><thead><tr><th>exit ts</th><th>Ticker</th><th>action</th>
        <th class="num">entry</th><th class="num">exit</th><th class="num">P&L</th>
        <th>outcome</th><th>exit reason</th></tr></thead><tbody>`;
      for (const r of resolved) {
        html += `<tr><td class="mono muted">${esc(String(r.exit_ts || "").slice(0, 19))}</td>
          <td>${esc(r.ticker)}</td><td><span class="badge ${esc(r.action)}">${esc(r.action)}</span></td>
          <td class="num">${money(r.premium_at_signal ?? r.spot_at_signal)}</td>
          <td class="num">${money(r.exit_spot ?? r.exit_premium)}</td>
          <td class="num">${pnlSpan(r.pnl)}</td>
          <td>${esc(r.outcome_direction || "—")}</td>
          <td><span class="badge ${esc(r.exit_reason || "")}">${esc(r.exit_reason || "—")}</span></td></tr>`;
      }
      html += `</tbody></table>`;
    }
    html += `</div>`;
  }
  root.innerHTML = html;
}

function statCard(label, value) {
  return `<div class="stat"><div class="label">${esc(label)}</div><div class="value">${value}</div></div>`;
}

// ---------------- Health ---------------- #

async function loadHealth() {
  const data = await api("/api/health");
  const root = $("#view-health");
  let html = `<div class="toolbar"><span>run #${data.run_count}</span>
    <button class="btn" onclick="loadActive()">refresh</button></div>`;

  if ((data.warnings || []).length) {
    html += `<div class="card"><h2>warnings</h2><ul>` +
      data.warnings.map(w => `<li class="neg" style="color:var(--amber)">${esc(w)}</li>`).join("") +
      `</ul></div>`;
  }

  for (const book of data.books) {
    const f = book.fusion;
    html += `<div class="card"><h2>book: ${esc(book.name)}
      <span class="eq">${f.defence_active ? `<span class="badge warn">defence active</span>` : `<span class="badge ok">thresholds at baseline</span>`}</span></h2>`;

    html += `<div class="grid">
      ${statCard("w_ml", num(f.w_ml))}
      ${statCard("w_llm", num(f.w_llm))}
      ${statCard("long threshold (learned / baseline)", `${num(f.long_learned)} <span class="muted">/ ${num(f.long_baseline, 2)}</span>`)}
      ${statCard("short threshold (learned / baseline)", `${num(f.short_learned)} <span class="muted">/ ${num(f.short_baseline, 2)}</span>`)}
      ${statCard("rolling hit-rate", book.hitrate === null ? "n/a" :
        `${bar(book.hitrate, book.hitrate >= book.hitrate_floor ? "green" : "red")} ${(book.hitrate * 100).toFixed(1)}%`)}
      ${statCard("LLM verdicts", `${book.verdicts.total} total · ${book.verdicts.flagged} flagged ·
        ${book.verdicts.resolved} resolved · ${book.verdicts.pending} pending`)}
    </div>`;

    html += `<h2 style="margin-top:14px">per-ticker</h2>
      <table><thead><tr><th>Ticker</th><th>cache</th><th class="num">last bar</th>
      <th class="num">rows</th><th>model (latest val)</th><th>AUC trend</th><th>verdicts</th></tr></thead><tbody>`;
    for (const t of book.tickers) {
      const c = t.cache || {};
      const last = (t.model_runs || []).length ? t.model_runs[t.model_runs.length - 1] : null;
      const m = last ? last.metrics : null;
      const aucTrend = sparkline((t.model_runs || []).map(r => r.metrics ? r.metrics.auc : null).filter(v => v != null));
      html += `<tr><td><strong>${esc(t.ticker)}</strong> ${(t.themes || []).map(x => `<span class="tag">${esc(x)}</span>`).join("")}</td>
        <td class="muted mono" style="font-size:12px">${c.exists ? esc(String(c.mtime || "").slice(0, 16)) : "no cache"}
          ${t.stale ? ` <span class="badge warn">stale</span>` : ""}</td>
        <td class="num mono">${esc(c.last_date || "—")}</td>
        <td class="num mono">${c.rows || 0}</td>
        <td class="muted mono" style="font-size:12px">${m ? `auc ${num(m.auc)} · brier ${num(m.brier)} · hit ${(m.hitrate != null ? (m.hitrate * 100).toFixed(0) + "%" : "—")} · ${last.horizon_days}td` : `<span class="muted">not trained yet</span>`}</td>
        <td>${aucTrend || `<span class="muted">—</span>`}</td>
        <td class="muted mono" style="font-size:12px">${t.verdicts.total} (flag ${t.verdicts.flagged})</td></tr>`;
    }
    html += `</tbody></table></div>`;
  }
  root.innerHTML = html;
}

// ---------------- Setup ---------------- #

let setupData = null;

async function loadSetup() {
  setupData = await api("/api/setup");
  const root = $("#view-setup");
  let html = `<div class="toolbar"><button class="btn" onclick="loadSetup()">refresh</button>
    <span class="muted">universe + knobs write to <span class="mono">${esc(setupData.overrides_path)}</span>
    (overlay on top of config.yaml)</span></div>`;

  for (const book of setupData.books) {
    html += `<div class="card"><h2>book: ${esc(book.name)} <span class="eq muted">${esc(book.instrument)}</span></h2>`;

    // --- universe ---
    html += `<h2>universe</h2><table><thead><tr><th>Ticker</th><th>themes (comma-separated)</th><th></th></tr></thead><tbody>`;
    for (const e of book.universe) {
      html += `<tr><td class="mono"><strong>${esc(e.ticker)}</strong></td>
        <td><input size="40" id="themes-${esc(book.name)}-${esc(e.ticker)}" value="${esc((e.themes || []).join(", "))}"></td>
        <td><button class="btn danger" onclick="universeRemove('${esc(book.name)}','${esc(e.ticker)}')">remove</button></td></tr>`;
    }
    html += `</tbody></table>
      <div class="knob-row" style="margin-top:8px">
        <input id="new-ticker-${esc(book.name)}" placeholder="TICKER" size="10">
        <input id="new-themes-${esc(book.name)}" placeholder="themes, comma-separated" size="30">
        <button class="btn" onclick="universeAdd('${esc(book.name)}')">add ticker</button>
      </div>`;

    // --- knobs ---
    html += `<h2 style="margin-top:14px">knobs</h2>`;
    for (const [dotted, value] of Object.entries(book.knobs)) {
      const isBool = typeof value === "boolean";
      const inputId = `knob-${esc(book.name)}-${dotted.replace(/\./g, "__")}`;
      html += `<div class="knob-row"><label>${esc(dotted)}</label>`;
      if (isBool) {
        html += `<input type="checkbox" id="${inputId}" ${value ? "checked" : ""}>`;
      } else {
        const step = Number.isInteger(value) ? 1 : "any";
        html += `<input type="number" step="${step}" id="${inputId}" value="${esc(value ?? "")}">`;
      }
      html += `</div>`;
    }
    html += `<div class="knob-row"><button class="btn" onclick="saveKnobs('${esc(book.name)}')">save knobs</button>
      <span class="muted" style="font-size:12px">changes apply to the next pipeline run (overrides overlay)</span></div>`;

    html += `</div>`;
  }

  // --- hidden list ---
  html += `<div class="card"><h2>hidden tickers (owner)</h2>`;
  if (!(setupData.hidden || []).length) html += `<p class="muted">none</p>`;
  else html += `<div class="chips">` + setupData.hidden.map(t =>
    `<span class="chip">${esc(t)} <button onclick="unhideTicker('${esc(t)}')">✕</button></span>`).join("") + `</div>`;
  html += `</div>`;

  // --- notes ---
  html += `<div class="card"><h2>owner notes</h2>
    <div class="knob-row">
      <select id="note-book">${setupData.books.map(b => `<option>${esc(b.name)}</option>`).join("")}</select>
      <input id="note-ticker" placeholder="TICKER" size="10">
      <input id="note-text" placeholder="note…" size="60" onkeydown="if(event.key==='Enter')addNote()">
      <button class="btn" onclick="addNote()">add note</button>
    </div>
    <table><thead><tr><th>ts</th><th>book</th><th>ticker</th><th>note</th><th></th></tr></thead><tbody>`;
  for (const n of (setupData.notes || [])) {
    html += `<tr><td class="muted mono" style="font-size:12px">${esc(String(n.ts).slice(0, 16))}</td>
      <td>${esc(n.book || "—")}</td><td class="mono">${esc(n.ticker)}</td>
      <td>${esc(n.text)}</td>
      <td><button class="btn danger" onclick="deleteNote(${n.id})">delete</button></td></tr>`;
  }
  html += `</tbody></table></div>`;

  // --- raw overrides ---
  html += `<div class="card"><h2>overrides.yaml (machine-managed)</h2>
    <pre class="overrides">${esc(JSON.stringify(setupData.overrides, null, 2))}</pre></div>`;

  root.innerHTML = html;
}

async function universeAdd(bookName) {
  const ticker = $(`#new-ticker-${bookName}`).value.trim().toUpperCase();
  const themes = $(`#new-themes-${bookName}`).value.split(",").map(s => s.trim()).filter(Boolean);
  if (!ticker) { toast("enter a ticker first", true); return; }
  try {
    await api("/api/universe", {method: "POST", body: JSON.stringify({book: bookName, ticker, action: "add", themes})});
    toast(`added ${ticker} to book '${bookName}'`);
    loadSetup();
  } catch (e) { toast("universe update failed: " + e.message, true); }
}

async function universeRemove(bookName, ticker) {
  try {
    await api("/api/universe", {method: "POST", body: JSON.stringify({book: bookName, ticker, action: "remove"})});
    toast(`removed ${ticker} from book '${bookName}'`);
    loadSetup();
  } catch (e) { toast("universe update failed: " + e.message, true); }
}

async function saveKnobs(bookName) {
  const updates = {};
  for (const dotted of setupData.knob_allowlist) {
    const el = document.getElementById(`knob-${bookName}-${dotted.replace(/\./g, "__")}`);
    if (!el) continue;
    if (el.type === "checkbox") { updates[dotted] = el.checked; continue; }
    // Empty inputs are skipped, never sent as null — the server 400s them
    // (bounds check) and a blank field must not clobber a knob.
    if (el.value.trim() === "") continue;
    updates[dotted] = Number(el.value);
  }
  if (!Object.keys(updates).length) { toast("nothing to save", true); return; }
  try {
    await api("/api/book-config", {method: "POST", body: JSON.stringify({book: bookName, updates})});
    toast(`saved ${Object.keys(updates).length} knob(s) for book '${bookName}'`);
    loadSetup();
  } catch (e) { toast("save failed: " + e.message, true); }
}

async function addNote() {
  const book = $("#note-book").value;
  const ticker = $("#note-ticker").value.trim().toUpperCase();
  const text = $("#note-text").value.trim();
  if (!ticker || !text) { toast("ticker and note text are required", true); return; }
  try {
    await api("/api/notes", {method: "POST", body: JSON.stringify({book, ticker, text})});
    $("#note-text").value = "";
    toast("note saved");
    loadSetup();
  } catch (e) { toast("note failed: " + e.message, true); }
}

async function deleteNote(id) {
  try {
    await api(`/api/notes/${id}`, {method: "DELETE"});
    loadSetup();
  } catch (e) { toast("delete failed: " + e.message, true); }
}

// ---------------- boot ---------------- #
switchTab("today");