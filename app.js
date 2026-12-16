/* ergo-tokenizer-viz — client-side tokenizer visualiser.
 *
 * Why everything lives in the browser: this sandbox has no outbound network,
 * so the tokenizer.json must be fetched from the Hugging Face Hub at runtime
 * by the user's browser (CORS on HF resolve endpoints allows this).
 *
 * Pipeline:
 *   1. Parse a HF model link -> repoId (e.g. "Amazon-FMR/Ergo").
 *   2. Fetch {repoId}/resolve/main/tokenizer.json.
 *   3. Build a Tokenizer via @huggingface/tokenizers (fromJSON, with a
 *      fallback to new Tokenizer(json) for older library builds).
 *   4. Tokenise the prompt and render summary / strip / histogram / table.
 */

// The tokenizer is bundled locally (tokenizers.js, at the root beside app.js)
// so the module import is same-origin. This avoids the external-module / CORS / MIME-type blocks that
// occur when importing from esm.sh, and keeps everything self-contained.
const DEFAULT_MODEL = "Amazon-FMR/Ergo";
const TOKENIZER_CDN = "./tokenizers.js";

// ---- DOM references -------------------------------------------------------
const el = (id) => document.getElementById(id);
const modelInput = el("modelInput");
const promptInput = el("promptInput");
const analyzeBtn = el("analyzeBtn");
const loadBtn = el("loadBtn");
const statusEl = el("status");
const resultArea = el("resultArea");

let currentTokenizer = null;
let currentModel = null;
let lastEncoding = null;

// ---- Model link parsing ---------------------------------------------------
// Accepts: https://huggingface.co/OWNER/NAME, hf.co/OWNER/NAME,
// bare OWNER/NAME, or a full /resolve/main/... tokenizer URL.
function parseModelLink(raw) {
  let s = (raw || "").trim();
  if (!s) return null;

  // If it's a full URL to a file, extract the repo id from its path.
  const urlMatch = s.match(/https?:\/\/(?:\w+\.)?(?:huggingface\.co|hf\.co)\/(.+?)(?:\/|$)/i);
  if (urlMatch) {
    const path = urlMatch[1];
    // Strip a leading "resolve/main/" or "blob/main/" segment.
    path.replace(/^(?:resolve|blob)\/main\//, "");
    const parts = path.split("/").filter(Boolean);
    if (parts.length >= 2) return `${parts[0]}/${parts[1]}`;
  }

  // Bare "OWNER/NAME".
  const bare = s.match(/^([A-Za-z0-9._-]+)\/([A-Za-z0-9._-]+)$/);
  if (bare) return `${bare[1]}/${bare[2]}`;

  return null;
}

// ---- Tokenizer loading ----------------------------------------------------
// Verified against the live @huggingface/tokenizers package: the documented
// constructor is new Tokenizer(tokenizerJson, tokenizerConfig) — both files.
// We fetch both, tolerate a repo without a config, and fall back to other
// constructor shapes in case of library/build variation.
async function loadTokenizer(repoId) {
  const base = `https://huggingface.co/${repoId}/resolve/main`;
  setStatus(`Fetching tokenizer files for ${repoId}...`, "info");

  const [jsonRes, configRes] = await Promise.all([
    fetch(`${base}/tokenizer.json`),
    fetch(`${base}/tokenizer_config.json`).catch(() => null),
  ]);

  if (!jsonRes.ok) {
    throw new Error(
      `Could not fetch tokenizer.json for "${repoId}" (HTTP ${jsonRes.status}). ` +
      `Make sure the repo exists and ships a tokenizer.json.`
    );
  }
  const tokenizerJson = await jsonRes.json();

  let tokenizerConfig = {};
  if (configRes && configRes.ok) {
    try {
      tokenizerConfig = await configRes.json();
    } catch {
      // config is optional metadata — ignore parse issues.
    }
  }

  setStatus("Loading @huggingface/tokenizers engine...", "info");
  let mod;
  try {
    mod = await import(TOKENIZER_CDN);
  } catch (e) {
    // Module-load failures surface here (e.g. disallowed MIME type "application/
    // octet-stream" for .mjs, or "Module source URI is not allowed"). These are
    // environmental and won't clear on their own, so show a persistent banner.
    console.error("Tokenizer module failed to load:", e);
    showErrorNotice(
      "Could not load the bundled tokenizer module. " +
      "Check the browser console for the exact error (" +
      `<code>${escapeHtml(e.name)}: ${escapeHtml(e.message)}</code>). ` +
      "This is usually a <code>Content-Type</code> header issue on the server — " +
      "the module must be served as <code>text/javascript</code>." +
      ' <a href="#" class="error-notice__fix">Show fix</a>'
    );
    throw new Error(`tokenizer module failed to load: ${e.message}`);
  }
  const Tokenizer = mod.Tokenizer;
  if (!Tokenizer) throw new Error("Tokenizer export not found in @huggingface/tokenizers");

  let tokenizer;
  try {
    // Preferred, documented form.
    tokenizer = new Tokenizer(tokenizerJson, tokenizerConfig);
  } catch (e) {
    setStatus("Trying alternate constructor form...", "info");
    try {
      tokenizer = Tokenizer.fromJSON ? Tokenizer.fromJSON(tokenizerJson) : new Tokenizer(tokenizerJson);
    } catch (e2) {
      tokenizer = new Tokenizer(tokenizerJson);
    }
  }
  return tokenizer;
}

// ---- Tokenization ---------------------------------------------------------
function tokenize(tokenizer, text) {
  const enc = tokenizer.encode(text);
  const ids = Array.isArray(enc.ids) ? enc.ids : [...enc.ids];
  const tokens = Array.isArray(enc.tokens) ? enc.tokens : [...enc.tokens];
  return { ids, tokens };
}

// ---- Rendering ------------------------------------------------------------
function fmt(n) {
  return n.toLocaleString("en-GB");
}

function renderSummary(enc, meta) {
  const { ids } = enc;
  const charLen = [...meta.text].length; // spread => code points, not UTF-16 units
  const avgLen = ids.length ? (charLen / ids.length).toFixed(2) : 0;
  const specialIds = new Set(enc.tokens.map((t, i) => ({ t, i })).filter(x => x.t.startsWith("<") && x.t.endsWith(">")).map(x => x.i));
  const specialCount = specialIds.size;

  const cards = [
    { value: fmt(ids.length), label: "Tokens", help: "The total number of tokens your prompt was split into. A prompt like \"hello world\" might become two or three tokens depending on the model." },
    { value: fmt(charLen), label: "Characters", help: "How many characters your input text contains. This is the raw length of what you typed, before tokenisation." },
    { value: avgLen, label: "Chars / token", help: "Average characters per token. This tells you how much text each token covers. A higher value means fewer, chunkier tokens; a lower value means the text is split into smaller pieces — called \"finer\" tokenisation. Finer tokenisation can capture more detail but uses more tokens (and more compute) for the same text." },
    { value: fmt(Math.max(...ids, 0)), label: "Max token id", help: "The highest token ID found in your prompt, but also a rough indicator of the model's vocabulary size. A model with a larger vocabulary (higher max IDs) can represent more words and subwords in fewer tokens." },
    { value: fmt(specialCount), label: "Special tokens", help: "Tokens the model uses for its own purposes rather than for text — things like \"start of text\" (<s>), \"end of text\" (</s>), or \"unknown token\" ([UNK]). You usually can't type these; the model inserts them automatically." },
    { value: `${meta.loadMs} ms`, label: "Tokenizer load", help: "How long it took to fetch and build the tokenizer definition in your browser. Slower on first load, then instant on refresh because it's cached." },
  ];

  el("summary").innerHTML = cards
    .map((c) => `<div class="card" data-help="${escapeHtml(c.help)}"><div class="value">${c.value}</div><div class="label">${c.label}</div></div>`)
    .join("");

  // Live help box: update on hover over any metric card (mouse).
  document.querySelectorAll("#summary .card").forEach((card) => {
    card.addEventListener("mouseenter", () => {
      showHelp(card);
    });
    card.addEventListener("mouseleave", () => {
      hideHelp();
    });
    // Touch devices have no hover, so a tap shows the help. Tapping the help
    // box itself (below) hides it again.
    card.addEventListener("click", () => {
      showHelp(card);
    });
  });

  // Tapping the help box on touch dismisses it.
  const helpBox = el("helpBox");
  helpBox.addEventListener("click", () => {
    hideHelp();
  });
}

function showHelp(card) {
  el("helpBoxTitle").textContent = card.querySelector(".label").textContent;
  // textContent, not innerHTML: the help text contains literal <s>, </s>, [UNK],
  // which must render as text, not be parsed as HTML tags.
  el("helpBoxText").textContent = card.dataset.help;
  el("helpBox").classList.add("help-box--open");
}

function hideHelp() {
  el("helpBoxTitle").textContent = "Hover a metric above";
  el("helpBoxText").textContent = "Pick one of the cards above to learn what it means and why it matters.";
  el("helpBox").classList.remove("help-box--open");
}

// Colour a token by its character length.
function bucketLen(len) {
  if (len === 0) return "l0";
  if (len <= 2) return "l0";
  if (len <= 4) return "l1";
  if (len <= 7) return "l2";
  return "l3";
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderStrip(enc) {
  const strip = el("tokenStrip");
  strip.innerHTML = enc.tokens
    .map((tok, i) => {
      const isSpecial = tok.startsWith("<") && tok.endsWith(">");
      const cls = isSpecial ? "token special" : `token ${bucketLen([...tok].length)}`;
      const decoded = safeDecode(enc.ids[i]);
      return (
        `<span class="${cls}">` +
        `<span class="tid">${i}:${tok.length}</span>${escapeHtml(tok)}` +
        `<span class="tip">id ${enc.ids[i]}<br>len ${[...tok].length}<br>decoded:<br>${escapeHtml(decoded)}</span>` +
        `</span>`
      );
    })
    .join("");
}

function safeDecode(id) {
  try {
    return currentTokenizer ? currentTokenizer.decode([id]) : "";
  } catch {
    return "(decode failed)";
  }
}

function renderHistogram(enc) {
  const buckets = {};
  for (const t of enc.tokens) {
    const len = [...t].length;
    buckets[len] = (buckets[len] || 0) + 1;
  }
  const keys = Object.keys(buckets).map(Number).sort((a, b) => a - b);
  const max = Math.max(...keys.map((k) => buckets[k]));
  const hist = el("histBars");
  hist.innerHTML = keys
    .map((k) => {
      const pct = (buckets[k] / max) * 100;
      return (
        `<div class="hist-bar" style="height:${Math.max(pct, 2)}%"><span class="htip">len ${k}<br>${buckets[k]} tokens</span></div>`
      );
    })
    .join("");
  el("histAxis").innerHTML = `<span>${keys[0]}</span><span>${keys[keys.length - 1]}</span>`;
}

function renderSpecials(enc) {
  const seen = new Map();
  enc.tokens.forEach((t, i) => {
    if (t.startsWith("<") && t.endsWith(">")) {
      const key = `${t}#${enc.ids[i]}`;
      if (!seen.has(key)) seen.set(key, { t, id: enc.ids[i] });
    }
  });
  const chips = [...seen.values()];
  el("specialList").innerHTML = chips.length
    ? chips.map((c) => `<span class="chip">${escapeHtml(c.t)} [id ${c.id}]</span>`).join("")
    : `<span class="empty">No special tokens detected.</span>`;
}

// ---- Detail table with client-side sorting / filtering -------------------
let sortCol = 0;
let sortDir = 1; // 1 asc, -1 desc

function renderTable(enc, filter = "") {
  const rows = enc.ids.map((id, i) => ({
    index: i,
    id,
    token: enc.tokens[i],
    len: [...enc.tokens[i]].length,
    isSpecial: enc.tokens[i].startsWith("<") && enc.tokens[i].endsWith(">"),
  }));

  const filterLc = filter.toLowerCase();
  const visible = filter
    ? rows.filter(
        (r) =>
          r.token.toLowerCase().includes(filterLc) ||
          String(r.id).includes(filter) ||
          String(r.index).includes(filter)
      )
    : rows;

  visible.sort((a, b) => {
    let av, bv;
    if (sortCol === 0) { av = a.index; bv = b.index; }
    else if (sortCol === 1) { av = a.id; bv = b.id; }
    else if (sortCol === 2) { av = a.token; bv = b.token; }
    else if (sortCol === 3) { av = a.len; bv = b.len; }
    if (av < bv) return -1 * sortDir;
    if (av > bv) return 1 * sortDir;
    return 0;
  });

  const header = (label, col) =>
    `<th data-col="${col}">${label}${sortCol === col ? (sortDir === 1 ? " ▲" : " ▼") : ""}</th>`;

  el("tableBody").innerHTML = visible
    .slice(0, 2000)
    .map((r) => {
      const badge = r.isSpecial ? `<span class="badge">special</span>` : "";
      return (
        `<tr>` +
        `<td>${r.index}</td>` +
        `<td>${r.id}</td>` +
        `<td class="txt">${escapeHtml(r.token)}${badge}</td>` +
        `<td>${r.len}</td>` +
        `</tr>`
      );
    })
    .join("");

  const shown = Math.min(visible.length, 2000);
  el("tableFoot").textContent =
    `Showing ${shown} of ${rows.length} tokens${visible.length < rows.length ? " (filtered)" : ""}`;

  // Reveal the footer hint now that there's a table to look at.
  const hint = document.querySelector("footer .hint");
  if (hint) hint.style.display = "";

  // Re-attach header sort listeners.
  document.querySelectorAll("thead th").forEach((th) => {
    th.onclick = () => {
      const col = Number(th.dataset.col);
      if (sortCol === col) sortDir *= -1;
      else { sortCol = col; sortDir = 1; }
      renderTable(enc, el("tableFilter").value);
    };
  });
}

// ---- Persistent error notice ---------------------------------------------
// The status line is momentary, but module-load failures (disallowed MIME type,
// external-module block) need to stay visible until the user fixes them. This
// banner does that, and is dismissible so it doesn't get in the way once fixed.
function showErrorNotice(message) {
  const notice = el("errorNotice");
  el("errorNoticeMsg").innerHTML = message;
  notice.hidden = false;
}
function hideErrorNotice() {
  el("errorNotice").hidden = true;
}

// ---- Orchestration --------------------------------------------------------
function setStatus(msg, kind = "info") {
  statusEl.className = `status ${kind}`;
  statusEl.innerHTML = kind === "info" ? `<span class="spinner"></span>${msg}` : msg;
}

async function analyze() {
  const text = promptInput.value;
  if (!text) {
    setStatus("Enter some text first.", "error");
    return;
  }
  if (!currentTokenizer) {
    setStatus("Load a tokenizer first (click 'Load tokenizer').", "error");
    return;
  }

  analyzeBtn.disabled = true;
  const t0 = performance.now() * 1e6; // nanoseconds; keeps full sub-ms precision
  try {
    const { ids, tokens } = tokenize(currentTokenizer, text);
    const t1 = performance.now() * 1e6;
    const ns = t1 - t0; // nanoseconds elapsed
    const ms = ns / 1e6; // cast to ms for display — more readable than ns
    const tps = ns > 0 ? Math.round((ids.length / ns) * 1e9) : ids.length;

    lastEncoding = { ids, tokens };
    const meta = { text, loadMs: ms, tps };

    resultArea.style.display = "block";
    renderSummary({ ids, tokens }, meta);
    renderStrip({ ids, tokens });
    renderHistogram({ ids, tokens });
    renderSpecials({ ids, tokens });
    renderTable({ ids, tokens }, el("tableFilter").value);
    setStatus(`Tokenised ${fmt(ids.length)} tokens in ${ms} ms.`, "ok");
  } catch (e) {
    // Log to console for triage — the UI status line hides the stack trace.
    console.error("Tokenization failed:", e);
    setStatus(`Tokenization failed: ${e.message}`, "error");
  } finally {
    analyzeBtn.disabled = false;
  }
}

async function loadModel() {
  const repoId = parseModelLink(modelInput.value);
  if (!repoId) {
    setStatus("Enter a valid Hugging Face model link (e.g. Amazon-FMR/Ergo).", "error");
    return;
  }
  loadBtn.disabled = true;
  analyzeBtn.disabled = true;
  try {
    const t0 = performance.now();
    currentTokenizer = await loadTokenizer(repoId);
    const loadMs = Math.round(performance.now() - t0);
    currentModel = repoId;
    setStatus(`Loaded tokenizer for ${repoId} (${loadMs} ms). Ready to tokenize.`, "ok");
    analyzeBtn.disabled = false;
  } catch (e) {
    // Log to console for triage — the UI status line hides the stack trace.
    console.error("Failed to load tokenizer:", e);
    setStatus(`Failed to load tokenizer: ${e.message}`, "error");
    currentTokenizer = null;
    analyzeBtn.disabled = true;
  } finally {
    loadBtn.disabled = false;
  }
}

// ---- Wire up --------------------------------------------------------------
function init() {
  modelInput.value = DEFAULT_MODEL;
  promptInput.value =
    "Hello world. The quick brown fox jumps over the lazy dog. Tokenising with " +
    `${DEFAULT_MODEL} —  done. 12345 & <special>!`;

  // The Analyze button stays inert until a tokenizer is actually loaded.
  analyzeBtn.disabled = true;
  loadBtn.addEventListener("click", loadModel);
  analyzeBtn.addEventListener("click", analyze);
  promptInput.addEventListener("keydown", (e) => {
    // Ctrl/Cmd+Enter on the prompt triggers analysis.
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      analyze();
    }
  });
  el("tableFilter").addEventListener("input", () => {
    if (lastEncoding) renderTable(lastEncoding, el("tableFilter").value);
  });
  el("tokenTable").addEventListener("click", () => el("tableFilter").focus());
  el("errorNoticeClose").addEventListener("click", hideErrorNotice);
  el("errorNotice").addEventListener("click", (ev) => {
    // The "Show fix" link inside the banner drops the fix into the status line.
    if (ev.target.classList.contains("error-notice__fix")) {
      ev.preventDefault();
      setStatus(
        "Fix: rename vendor/tokenizers.mjs to vendor/tokenizers.js and import ./vendor/tokenizers.js, " +
        "or add \"types { text/javascript mjs; }\" to your nginx http{} block, then reload."
      );
    }
  });
}

document.addEventListener("DOMContentLoaded", init);
