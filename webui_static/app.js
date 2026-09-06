/* Quantix web UI.
 *
 * Plain ES modules-free JS on purpose: a local analysis tool shouldn't need a
 * node toolchain to render its own control panel.
 *
 * Job progress arrives over SSE (/api/job/stream) as whole snapshots rather
 * than deltas, so a late-joining or reconnecting browser is always correct
 * without replaying history. */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const PHASE_LABELS = {
  throughput: "Throughput",
  latency: "Latency",
  mmlu: "MMLU",
  gsm8k: "GSM8K",
};

// Columns worth showing in the results table, in reading order, with the
// formatting each one needs. Anything else in the CSV is appended raw.
const COLUMNS = [
  ["variant", "Variant", (v) => v],
  ["size_mb", "Size", (v) => fmt(v, 0) + " MB"],
  ["compression_ratio", "Ratio", (v) => fmt(v, 2) + "x"],
  ["pp128_tps", "pp128", (v) => fmt(v, 0)],
  ["pp512_tps", "pp512", (v) => fmt(v, 0)],
  ["pp2048_tps", "pp2048", (v) => fmt(v, 0)],
  ["tg128_tps", "tg128", (v) => fmt(v, 1)],
  ["ttft_median_ms", "TTFT p50", (v) => fmt(v, 0) + " ms"],
  ["ttft_p95_ms", "TTFT p95", (v) => fmt(v, 0) + " ms"],
  ["e2e_median_ms", "E2E p50", (v) => fmt(v, 0) + " ms"],
  ["peak_rss_mb", "Peak RSS", (v) => fmt(v, 0) + " MB"],
  ["mmlu_acc", "MMLU", (v) => pct(v)],
  ["gsm8k_em", "GSM8K", (v) => pct(v)],
  ["mmlu_retention", "MMLU ret.", (v) => pct(v)],
  ["gsm8k_retention", "GSM8K ret.", (v) => pct(v)],
];

let STATUS = null;
let MODELS = { hf: [], gguf: [] };
let CURRENT_JOB_ID = null;   // id of the job the dock is showing
let DISMISSED_JOB = null;    // id the user dismissed; hidden until a new job starts

/* ---------- formatting ---------- */

function fmt(value, digits) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function pct(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return (Number(value) * 100).toFixed(1) + "%";
}

function duration(seconds) {
  if (seconds === null || seconds === undefined) return "";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

function size(mb) {
  if (!mb) return "—";
  return mb >= 1000 ? `${(mb / 1000).toFixed(2)} GB` : `${Math.round(mb)} MB`;
}

/** Sort variants F16 first, then the precision ladder, unknowns last. */
function orderVariants(variants) {
  const ladder = ["F16", ...(STATUS?.defaults.quant_types || [])];
  return [...variants].sort((a, b) => {
    const ia = ladder.indexOf(a), ib = ladder.indexOf(b);
    if (ia === -1 && ib === -1) return a.localeCompare(b);
    if (ia === -1) return 1;
    if (ib === -1) return -1;
    return ia - ib;
  });
}

/* ---------- toasts ---------- */

function toast(message, kind = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  $("#toasts").append(el);
  setTimeout(() => el.remove(), kind === "error" ? 9000 : 4500);
}

/* ---------- API ---------- */

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body.detail) detail = body.detail;
    } catch (_) { /* non-JSON error body; keep the status line */ }
    throw new Error(detail);
  }
  return response.status === 204 ? null : response.json();
}

const postJSON = (path, body) =>
  api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });

/** Start a job and surface a refusal (e.g. one already running) as a toast. */
async function startJob(path, body) {
  try {
    DISMISSED_JOB = null;
    await postJSON(path, body);
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ---------- environment ---------- */

async function loadStatus() {
  STATUS = await api("/api/status");
  const { llama_cpp: llama, extras, counts } = STATUS;

  const chips = [
    ["llama.cpp built", llama.quantize && llama.bench && llama.server],
    ["hf CLI", extras.hf_cli],
    ["convert extra", extras.convert],
    ["eval extra", extras.eval],
    ["viz extra", extras.viz],
  ].map(([label, ok]) => `<span class="chip ${ok ? "ok" : "bad"}">${label}</span>`);

  chips.push(
    `<span class="chip">${counts.gguf_models} GGUF · ${counts.figures} figures</span>`,
  );
  $("#env-chips").innerHTML = chips.join("");

  const warnings = [];
  if (!llama.bench || !llama.server) {
    warnings.push("llama.cpp isn't built — build it before measuring (see the README).");
  }
  if (!extras.eval) warnings.push("The eval extra isn't installed, so MMLU/GSM8K will fail.");
  $("#run-warning").textContent = warnings.join(" ");
}

/* ---------- models ---------- */

async function loadModels() {
  MODELS = await api("/api/models");
  renderHFList();
  renderGGUFList();
  renderModelSelects();
}

function renderHFList() {
  const host = $("#hf-list");
  if (!MODELS.hf.length) {
    host.innerHTML = `<div class="empty">No checkouts in <code>models/hf</code> yet — download one above.</div>`;
    return;
  }
  const outtypes = (STATUS?.defaults.outtypes || ["f16"]).filter((t) => t !== "auto");
  host.innerHTML = MODELS.hf
    .map((model, i) => `
      <div class="item">
        <div class="item-main">
          <div class="item-name">${model.name}</div>
          <div class="item-meta">
            ${model.weight_files} weight file(s) · ${size(model.size_mb)}
            ${model.has_config ? "" : " · <strong>no config.json</strong>"}
          </div>
        </div>
        <label class="field">
          <span>Output type</span>
          <select data-convert-outtype="${i}">
            ${outtypes.map((t) => `<option value="${t}"${t === "f16" ? " selected" : ""}>${t.toUpperCase()}</option>`).join("")}
          </select>
        </label>
        <button class="btn" data-convert="${i}">Convert to GGUF</button>
      </div>`)
    .join("");

  $$("[data-convert]").forEach((button) => {
    button.addEventListener("click", () => {
      const index = button.dataset.convert;
      const model = MODELS.hf[index];
      const outtype = $(`[data-convert-outtype="${index}"]`).value;
      startJob("/api/jobs/convert", { model_dir: model.path, outtype });
    });
  });
}

function renderGGUFList() {
  const host = $("#gguf-list");
  if (!MODELS.gguf.length) {
    host.innerHTML = `<div class="empty">No GGUF files in <code>models/gguf</code> yet — convert a checkout first.</div>`;
    return;
  }
  const types = STATUS?.defaults.quant_types || [];
  host.innerHTML = MODELS.gguf
    .map((model, i) => `
      <div class="item">
        <span class="tag">${model.variant}</span>
        <div class="item-main">
          <div class="item-name">${model.name}</div>
          <div class="item-meta">${size(model.size_mb)}</div>
        </div>
        <label class="field">
          <span>Quantize to</span>
          <select data-quant-type="${i}">
            <option value="all">All ${types.length} types</option>
            ${types.map((t) => `<option value="${t}">${t}</option>`).join("")}
          </select>
        </label>
        <button class="btn" data-quantize="${i}">Quantize</button>
      </div>`)
    .join("");

  $$("[data-quantize]").forEach((button) => {
    button.addEventListener("click", () => {
      const index = button.dataset.quantize;
      const model = MODELS.gguf[index];
      const quantType = $(`[data-quant-type="${index}"]`).value;
      startJob("/api/jobs/quantize", { model: model.path, quant_type: quantType });
    });
  });
}

function renderModelSelects() {
  const options = MODELS.gguf
    .map((m) => `<option value="${m.path}">${m.variant} — ${m.name}</option>`)
    .join("");
  const empty = `<option value="">No GGUF models found</option>`;
  for (const sel of ["#bench-model", "#serve-model"]) {
    const node = $(sel);
    const previous = node.value;
    node.innerHTML = options || empty;
    if (previous) node.value = previous;
  }
}

/* ---------- results ---------- */

async function loadSummaries() {
  const { files } = await api("/api/summaries");
  const select = $("#summary-select");
  if (!files.length) {
    select.innerHTML = `<option value="">No CSVs in results/processed</option>`;
    $("#summary-table").innerHTML = "";
    $("#summary-meta").textContent =
      "Run the full pipeline, or upload a summary CSV from a previous run.";
    return;
  }
  const previous = select.value;
  select.innerHTML = files
    .map((f) => `<option value="${f.path}">${f.name}</option>`)
    .join("");
  select.value = files.some((f) => f.path === previous) ? previous : files[0].path;
  await loadSummary(select.value);
}

async function loadSummary(path) {
  if (!path) return;
  let data;
  try {
    data = await api(`/api/summary?path=${encodeURIComponent(path)}`);
  } catch (err) {
    toast(err.message, "error");
    return;
  }

  const extras = data.rows.length
    ? Object.keys(data.rows[0]).filter(
        (key) => !COLUMNS.some(([field]) => field === key))
    : [];
  const columns = [...COLUMNS, ...extras.map((key) => [key, key, (v) => fmt(v, 2)])];

  const head = `<thead><tr>${columns.map(([, label]) => `<th>${label}</th>`).join("")}</tr></thead>`;
  const body = data.rows
    .map((row) => {
      const cells = columns
        .map(([field, , format]) => `<td>${row[field] === undefined ? "—" : format(row[field])}</td>`)
        .join("");
      return `<tr class="${row.variant === "F16" ? "baseline" : ""}">${cells}</tr>`;
    })
    .join("");
  $("#summary-table").innerHTML = head + `<tbody>${body}</tbody>`;
  $("#summary-meta").textContent =
    `${data.rows.length} variant(s) from ${data.name}. F16 is the baseline for every ratio and retention figure.`;
}

async function loadFigures() {
  const { figures } = await api("/api/figures");
  const host = $("#figure-grid");
  if (!figures.length) {
    host.innerHTML = `<div class="card"><div class="empty">
      No figures yet — load a summary CSV on the Results tab and choose <strong>Generate figures</strong>.
    </div></div>`;
    return;
  }
  // Cache-bust on mtime so regenerated figures actually reload.
  host.innerHTML = figures
    .map((figure) => `
      <figure class="figure">
        <img src="${figure.png}&amp;v=${Math.round(figure.modified)}" alt="${figure.title}" loading="lazy">
        <div class="figure-foot">
          <strong>${figure.title}</strong>
          ${figure.pdf ? `<a href="${figure.pdf}" download>PDF</a>` : ""}
        </div>
      </figure>`)
    .join("");
}

/* ---------- serve ---------- */

async function loadServe() {
  const state = await api("/api/serve");
  const host = $("#serve-status");
  if (state.running) {
    const info = state.info;
    host.innerHTML = `<div class="serve-live">
      <strong>${info.variant}</strong> serving at
      <a href="${info.url}" target="_blank" rel="noreferrer">${info.url}</a>
      <span class="mono">pid ${info.pid}</span>
    </div>`;
  } else if (state.exit_code !== undefined && state.exit_code !== null) {
    host.innerHTML = `<p class="hint">Server exited with code ${state.exit_code}.</p>`;
  } else {
    host.innerHTML = `<p class="hint">No server running.</p>`;
  }
  $("#serve-start").disabled = !!state.running;
  $("#serve-stop").disabled = !state.running;
}

/* ---------- job dock ---------- */

function renderDock(job) {
  const dock = $("#dock");
  CURRENT_JOB_ID = job ? job.id : null;
  if (!job || job.id === DISMISSED_JOB) {
    dock.classList.add("is-hidden");
    return;
  }

  const running = job.status === "running";
  dock.classList.remove("is-hidden");
  dock.className = `dock state-${job.status}`;

  $("#dock-spinner").className = `spinner${running ? "" : " is-idle"}`;
  $("#dock-name").textContent = job.title;
  $("#dock-elapsed").textContent = duration(job.elapsed);
  $("#dock-cancel").hidden = !running;
  $("#dock-cancel").textContent = job.cancel_requested ? "Stopping…" : "Stop";
  $("#dock-cancel").disabled = !!job.cancel_requested;
  $("#dock-dismiss").hidden = running;

  const statusWord = {
    running: "Running", done: "Complete", failed: "Failed", cancelled: "Stopped",
  }[job.status];
  const unitNote = job.total_units
    ? ` · ${job.completed_units}/${job.total_units} steps`
    : "";
  const currentNote = job.current
    ? ` · ${job.current.variant ? `${job.current.variant} ${PHASE_LABELS[job.current.phase] || job.current.phase}` : job.current.label}`
    : "";
  $("#dock-sub").textContent = statusWord + unitNote + currentNote;

  // Progress bar: determinate when we know the unit count, marching otherwise.
  const bar = $("#dock-bar");
  if (job.total_units) {
    bar.className = "bar-fill";
    bar.style.width = `${(job.completed_units / job.total_units) * 100}%`;
  } else if (running) {
    bar.className = "bar-fill indeterminate";
    bar.style.width = "";
  } else {
    bar.className = "bar-fill";
    bar.style.width = job.status === "done" ? "100%" : "0";
  }

  $("#dock-body").innerHTML = dockBody(job);

  const recent = $("#dock-recent");
  $("#dock-recent-wrap").hidden = !job.recent.length;
  recent.innerHTML = job.recent.slice(-12).map((line) => `<li>${escapeHTML(line)}</li>`).join("");
}

function dockBody(job) {
  const parts = [];

  if (job.mode === "grid" && job.variants.length) {
    parts.push(phaseGrid(job));
  } else if (job.mode === "steps" && job.steps.length) {
    parts.push(`<div class="steps">${job.steps
      .map((step) => `<span class="step ${step.status}">
        <span class="dot"></span>${step.label}
        ${step.seconds ? `<span class="mono">${duration(step.seconds)}</span>` : ""}
      </span>`)
      .join("")}</div>`);
  }

  if (job.error) parts.push(`<div class="dock-error">${escapeHTML(job.error)}</div>`);
  else if (job.status === "done" && job.result) parts.push(resultBanner(job));

  return parts.join("");
}

function phaseGrid(job) {
  const phases = job.phases;
  const header = `<div class="phase-row head" style="--phases:${phases.length}">
    <span>Model</span>
    ${phases.map((p) => `<span>${PHASE_LABELS[p] || p}</span>`).join("")}
    <span>Latest</span>
  </div>`;

  // The pipeline walks models in filename order; show them in the canonical
  // precision ladder instead, so the grid matches the table and the figures.
  const rows = orderVariants(job.variants).map((variant) => {
    const cells = phases.map((phase) => {
      const cell = (job.cells[variant] || {})[phase] || { status: "pending" };
      const label = cell.status === "done" ? duration(cell.seconds)
        : cell.status === "running" ? "···" : "";
      return `<span class="cell ${cell.status}">${label}</span>`;
    });
    // Show the most recent finished phase's headline number for this model.
    const done = phases.map((p) => (job.cells[variant] || {})[p]).filter((c) => c?.detail);
    const note = done.length ? done[done.length - 1].detail : "";
    return `<div class="phase-row" style="--phases:${phases.length}">
      <span class="phase-variant">${variant}</span>
      ${cells.join("")}
      <span class="phase-note">${escapeHTML(note)}</span>
    </div>`;
  });

  return `<div class="phase-grid">${header}${rows.join("")}</div>`;
}

function resultBanner(job) {
  const result = job.result;
  if (job.kind === "run" && typeof result === "string") {
    return `<div class="dock-result">Wrote <code>${escapeHTML(result)}</code> —
      open the Results tab, then generate figures.</div>`;
  }
  if (job.kind === "plot") {
    return `<div class="dock-result">Figures written to
      <code>${escapeHTML(result.outdir || "results/figures")}</code> — see the Figures tab.</div>`;
  }
  const files = Array.isArray(result) ? result : [result];
  return `<div class="dock-result">Done: ${files
    .map((f) => `<code>${escapeHTML(String(f))}</code>`)
    .join(", ")}</div>`;
}

function escapeHTML(text) {
  const node = document.createElement("span");
  node.textContent = text ?? "";
  return node.innerHTML;
}

/* ---------- job stream ---------- */

let lastStatus = null;

function watchJobs() {
  const source = new EventSource("/api/job/stream");

  source.onmessage = (message) => {
    const job = JSON.parse(message.data);
    renderDock(job);

    // A finishing job changes what's on disk; refresh the affected views once.
    if (job && job.status !== "running" && job.status !== lastStatus) {
      onJobFinished(job);
    }
    lastStatus = job ? job.status : null;
  };

  // EventSource retries on its own; surface a hint if the server went away.
  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED) {
      toast("Lost the connection to the Quantix server. Is `quantix ui` still running?", "error");
    }
  };
}

async function onJobFinished(job) {
  if (job.status === "done") {
    toast(`${job.title} — complete in ${duration(job.elapsed)}.`, "ok");
  } else if (job.status === "failed") {
    toast(`${job.title} failed. ${job.error || ""}`, "error");
  }

  await loadStatus().catch(() => {});
  if (["download", "convert", "quantize"].includes(job.kind)) await loadModels().catch(() => {});
  if (["run", "benchmark"].includes(job.kind)) await loadSummaries().catch(() => {});
  if (job.kind === "plot") await loadFigures().catch(() => {});
}

/* ---------- wiring ---------- */

/** Show one tab and load whatever that panel needs. */
function showTab(name) {
  const tab = $(`.tab[data-tab="${name}"]`) || $(".tab");
  name = tab.dataset.tab;

  $$(".tab").forEach((t) => t.classList.toggle("is-active", t === tab));
  $$(".panel").forEach((panel) =>
    panel.classList.toggle("is-active", panel.dataset.panel === name));

  const loaders = { figures: loadFigures, serve: loadServe, results: loadSummaries };
  if (loaders[name]) loaders[name]().catch((e) => toast(e.message, "error"));
}

function initTabs() {
  // Hash routing keeps the current tab across a refresh and makes each panel
  // linkable (e.g. /#figures).
  $$(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      window.location.hash = tab.dataset.tab;
      showTab(tab.dataset.tab);
    });
  });
  window.addEventListener("hashchange", () => showTab(window.location.hash.slice(1)));
}

function initActions() {
  $("#dl-start").addEventListener("click", () => {
    const modelId = $("#dl-model-id").value.trim();
    if (!modelId) return toast("Enter a Hugging Face repo ID first.", "error");
    startJob("/api/jobs/download", {
      model_id: modelId,
      revision: $("#dl-revision").value.trim(),
    });
  });

  const benchBody = () => ({
    prompt_sizes: $("#bench-prompt-sizes").value
      .split(",").map((s) => parseInt(s.trim(), 10)).filter(Number.isFinite),
    gen_tokens: parseInt($("#bench-gen-tokens").value, 10),
    repetitions: parseInt($("#bench-reps").value, 10),
    ngl: parseInt($("#bench-ngl").value, 10),
  });

  $("#bench-one").addEventListener("click", () => {
    const model = $("#bench-model").value;
    if (!model) return toast("No GGUF model selected.", "error");
    startJob("/api/jobs/benchmark", { ...benchBody(), model });
  });

  $("#bench-all").addEventListener("click", () =>
    startJob("/api/jobs/benchmark", { ...benchBody(), all: true }));

  $("#run-start").addEventListener("click", () => {
    const limit = parseInt($("#run-limit").value, 10);
    startJob("/api/jobs/run", {
      latency_runs: parseInt($("#run-latency-runs").value, 10),
      limit: Number.isFinite(limit) ? limit : null,
    });
  });

  $("#plot-start").addEventListener("click", () => {
    const csv = $("#summary-select").value;
    if (!csv) return toast("No summary CSV to plot.", "error");
    startJob("/api/jobs/plot", { csv });
  });

  $("#summary-select").addEventListener("change", (event) => loadSummary(event.target.value));

  $("#summary-download").addEventListener("click", () => {
    const path = $("#summary-select").value;
    if (!path) return toast("No summary CSV to download.", "error");
    window.location = `/api/summaries/download?path=${encodeURIComponent(path)}`;
  });

  $("#summary-upload-input").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    try {
      const result = await api("/api/summaries/upload", { method: "POST", body: form });
      toast(`Uploaded ${result.name}.`, "ok");
      if (result.unknown_columns.length) {
        toast(`Ignoring unrecognized column(s): ${result.unknown_columns.join(", ")}.`);
      }
      await loadSummaries();
      $("#summary-select").value = result.path;
      await loadSummary(result.path);
    } catch (err) {
      toast(err.message, "error");
    } finally {
      event.target.value = "";   // let the same file be re-picked
    }
  });

  $("#figures-refresh").addEventListener("click", () =>
    loadFigures().catch((e) => toast(e.message, "error")));

  $("#dock-cancel").addEventListener("click", async () => {
    try {
      await postJSON("/api/job/cancel");
      toast("Stopping after the current step finishes.");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("#dock-dismiss").addEventListener("click", () => {
    DISMISSED_JOB = CURRENT_JOB_ID;
    $("#dock").classList.add("is-hidden");
  });

  $("#serve-start").addEventListener("click", async () => {
    const model = $("#serve-model").value;
    if (!model) return toast("No GGUF model selected.", "error");
    try {
      await postJSON("/api/serve/start", {
        model,
        host: $("#serve-host").value.trim(),
        port: parseInt($("#serve-port").value, 10),
        ctx_size: parseInt($("#serve-ctx").value, 10),
        parallel: parseInt($("#serve-parallel").value, 10),
        ngl: parseInt($("#serve-ngl").value, 10),
        cache_prompt: $("#serve-cache").checked,
      });
      toast("Model server starting — give it a moment to load the weights.", "ok");
      setTimeout(loadServe, 1200);
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("#serve-stop").addEventListener("click", async () => {
    try {
      await postJSON("/api/serve/stop");
      toast("Model server stopped.");
      await loadServe();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

async function init() {
  initTabs();
  initActions();
  try {
    await loadStatus();
    await loadModels();
    showTab(window.location.hash.slice(1) || "models");
  } catch (err) {
    toast(`Could not reach the Quantix server: ${err.message}`, "error");
  }
  watchJobs();
  setInterval(() => loadServe().catch(() => {}), 5000);
}

init();
