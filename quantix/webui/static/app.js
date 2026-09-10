/* Quantix web UI.
 *
 * Three surfaces: get models on disk, measure them, look at the results.
 * Everything here talks to the same API the CLI wraps, so anything you can do
 * with `quantix` you can do from this page.
 */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

/** Build an element. Attributes, then children; `on*` keys become listeners. */
function h(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid !== null && kid !== undefined && kid !== false) node.append(kid);
  }
  return node;
}
const fill = (host, ...kids) => host.replaceChildren(...kids.flat().filter(Boolean));

const mb = (n) => (n >= 1000 ? `${(n / 1000).toFixed(2)} GB` : `${n.toFixed(0)} MB`);
const bytes = (n) => (!n ? "0 MB" : n >= 1e8 ? `${(n / 1e9).toFixed(2)} GB` : `${(n / 1e6).toFixed(1)} MB`);
const secs = (s) => (s === null || s === undefined ? "" : s < 60 ? `${s.toFixed(1)}s` : `${(s / 60).toFixed(1)}m`);

let STATUS = null, MODELS = { hf: [], gguf: [], families: [] };
let RUNS = [], RUN = null, SUMMARY = [], JOB = null;
const EXCLUDED = new Set();

/* ------------------------------------------------------------------ api */

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { const body = await res.json(); if (body.detail) detail = body.detail; } catch (_) {}
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}
const postJSON = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

function toast(message, kind = "") {
  const node = h("div", { class: `toast ${kind}`, text: message });
  $("#toasts").append(node);
  setTimeout(() => node.remove(), kind === "err" ? 8000 : 4000);
}

/** Confirm a destructive action, naming what goes. */
function confirmDelete({ title, body, items = [], okLabel = "Delete" }) {
  $("#confirm-title").textContent = title;
  $("#confirm-body").textContent = body || "";
  fill($("#confirm-list"), ...items.map((t) => h("li", { text: t })));
  $("#confirm-yes").textContent = okLabel;
  $("#confirm").hidden = false;
  return new Promise((resolve) => {
    const done = (ok) => {
      $("#confirm").hidden = true;
      $("#confirm-yes").onclick = $("#confirm-no").onclick = null;
      document.removeEventListener("keydown", onKey);
      resolve(ok);
    };
    const onKey = (e) => { if (e.key === "Escape") done(false); };
    $("#confirm-yes").onclick = () => done(true);
    $("#confirm-no").onclick = () => done(false);
    document.addEventListener("keydown", onKey);
  });
}

/* --------------------------------------------------------------- status */

async function loadStatus() {
  STATUS = await api("/api/status");
  const built = Object.values(STATUS.llama_cpp).filter((v) => v === true).length;
  fill($("#env"),
    h("div", {}, h("b", { text: `${STATUS.counts.gguf_models} GGUF` })),
    h("div", {}, h("b", { text: `${STATUS.counts.hf_models} checkouts` })),
    h("div", { title: STATUS.llama_cpp.dir },
      h("b", { text: built === 4 ? "llama.cpp ready" : `llama.cpp ${built}/4` })));
}

/* --------------------------------------------------------------- models */

async function loadModels() {
  MODELS = await api("/api/models");
  renderFamilies();
  renderHF();
  renderServeSelect();
  renderPickers();
}

function renderFamilies() {
  if (!MODELS.gguf.length) {
    fill($("#families"), h("div", { class: "card empty" },
      "No GGUF files yet. Download a checkout above, convert it, then quantize."));
    return;
  }
  const byFamily = new Map();
  for (const model of MODELS.gguf) {
    if (!byFamily.has(model.family)) byFamily.set(model.family, []);
    byFamily.get(model.family).push(model);
  }
  const types = STATUS?.defaults.quant_types || [];

  fill($("#families"), ...[...byFamily].map(([family, members]) => {
    const ordered = [...members].sort((a, b) => QX.ladderIndex(a.variant) - QX.ladderIndex(b.variant));
    const biggest = Math.max(...ordered.map((m) => m.size_mb));
    const total = ordered.reduce((sum, m) => sum + m.size_mb, 0);
    const base = ordered.find((m) => m.is_base);
    const built = new Set(ordered.filter((m) => !m.is_base).map((m) => m.variant));
    const missing = types.filter((t) => !built.has(t));

    const select = base && h("select", {},
      h("option", { value: "all", text: `All ${types.length}` }),
      ...types.map((t) => h("option", { value: t, text: built.has(t) ? `${t} (rebuild)` : t })));

    return h("div", { class: "family" },
      h("div", { class: "family-head" },
        h("strong", { text: family }),
        h("span", { class: "meta", text: `${ordered.length} variants · ${mb(total)}` })),
      h("div", { class: "family-body" },
        ...ordered.map((model) => h("div", { class: "variant-row" },
          h("i", { class: "swatch", style: `background:${QX.hueFor(model.variant)}` }),
          h("span", { class: "name", text: model.variant }),
          h("span", { class: "base", text: model.is_baseline ? "BASE" : "" }),
          h("div", { class: "bar" }, h("i", {
            style: `width:${(model.size_mb / biggest * 100).toFixed(1)}%;background:${QX.hueFor(model.variant)}`,
          })),
          h("span", { class: "size", text: mb(model.size_mb) }),
          h("span", { class: "ratio", text: model.compression_ratio ? `${model.compression_ratio.toFixed(2)}x` : "" }),
          h("button", {
            class: "btn danger", title: "Delete this file",
            onclick: () => deleteModel(model),
          }, "×"))),
        base ? h("div", { class: "row" },
          h("span", { class: "meta", text: missing.length ? `Missing ${missing.join(", ")}` : "All variants built" }),
          h("span", { class: "spacer" }),
          select,
          h("button", {
            class: "btn primary",
            onclick: () => startJob("/api/jobs/quantize", { model: base.path, quant_type: select.value }),
          }, "Quantize")) : null));
  }));
}

function renderHF() {
  const outtypes = (STATUS?.defaults.outtypes || ["f16"]).filter((t) => t !== "auto");
  if (!MODELS.hf.length) {
    fill($("#hf-list"), h("div", { class: "empty", text: "No checkouts in models/hf yet." }));
    return;
  }
  fill($("#hf-list"), ...MODELS.hf.map((model) => {
    const select = h("select", {}, ...outtypes.map((t) =>
      h("option", { value: t, selected: t === "f16", text: t.toUpperCase() })));
    return h("div", { class: "item" },
      h("span", { class: "name", text: model.name }),
      h("span", { class: "meta", text: mb(model.size_mb) }),
      h("span", { class: "spacer" }),
      select,
      h("button", {
        class: "btn",
        onclick: () => startJob("/api/jobs/convert", { model_dir: model.path, outtype: select.value }),
      }, "Convert"),
      h("button", { class: "btn danger", onclick: () => deleteModel(model) }, "×"));
  }));
}

async function deleteModel(model) {
  const ok = await confirmDelete({
    title: `Delete ${model.name}?`,
    body: `${mb(model.size_mb)} on disk. Measurements already recorded for it stay in the database.`,
    items: [model.path],
  });
  if (!ok) return;
  try {
    const r = await api(`/api/models/file?path=${encodeURIComponent(model.path)}`, { method: "DELETE" });
    toast(`Deleted ${model.name} · freed ${bytes(r.freed_bytes)}`, "ok");
    await loadModels(); await loadStatus();
  } catch (e) { toast(e.message, "err"); }
}

/* ---------------------------------------------------------------- serve */

function renderServeSelect() {
  fill($("#serve-model"), ...MODELS.gguf.map((m) =>
    h("option", { value: m.path, text: `${m.family} · ${m.variant}` })));
}

async function loadServe() {
  const state = await api("/api/serve");
  $("#serve-start").hidden = state.running;
  $("#serve-stop").hidden = !state.running;
  fill($("#serve-state"), state.running
    ? h("span", { html: `Serving <b>${state.info.model}</b> at <b>${state.info.url}</b>` })
    : h("span", { class: "empty", text: "Nothing running." }));
}

/* -------------------------------------------------------------- measure */

const selectedPhases = () => $$("#phase-picker .chip.is-on").map((c) => c.dataset.phase);
const selectedFamilies = () => $$("#family-picker .chip.is-on").map((c) => c.dataset.family);
const allVariants = () => [...new Set(MODELS.gguf.map((m) => m.variant))]
  .sort((a, b) => QX.ladderIndex(a) - QX.ladderIndex(b));
const selectedVariants = () => allVariants().filter((v) => !EXCLUDED.has(v));

function renderPickers() {
  const metrics = STATUS?.defaults.phase_metrics || {};
  fill($("#phase-picker"), ...(STATUS?.defaults.phases || []).map((phase) =>
    h("button", {
      class: "chip is-on", "data-phase": phase, title: metrics[phase]?.summary || "",
      onclick: (e) => { e.currentTarget.classList.toggle("is-on"); updateScope(); },
    }, metrics[phase]?.label || phase, h("span", { class: "cost", text: metrics[phase]?.cost || "" }))));

  const families = MODELS.families.map((f) => f.name);
  fill($("#family-picker"), ...families.map((name) =>
    h("button", {
      class: "chip is-on", "data-family": name,
      onclick: (e) => { e.currentTarget.classList.toggle("is-on"); updateScope(); },
    }, name)));

  fill($("#variant-picker"), ...allVariants().map((variant) =>
    h("button", {
      class: `chip ${EXCLUDED.has(variant) ? "is-off" : ""}`, "data-variant": variant,
      onclick: (e) => {
        EXCLUDED.has(variant) ? EXCLUDED.delete(variant) : EXCLUDED.add(variant);
        e.currentTarget.classList.toggle("is-off");
        updateScope();
      },
    }, h("i", { class: "dot", style: `background:${QX.hueFor(variant)}` }), variant)));

  if (!$("#opts").children.length) renderOptions();
  updateScope();
}

/* Options grouped by the phase that reads them: a flat row of inputs gives no
   clue that "chunks" moves perplexity while "repetitions" moves throughput. */
const OPTION_GROUPS = [
  ["Throughput", "llama-bench", [
    ["run-prompt-sizes", "Prompt sizes", "text", "128,512,2048"],
    ["run-gen-tokens", "Generated tokens", "number", 128],
    ["run-repetitions", "Repetitions", "number", 10],
  ]],
  ["Latency & memory", "llama-server", [
    ["run-latency-runs", "Samples", "number", 10],
    ["run-latency-tokens", "Tokens/request", "number", 128],
  ]],
  ["Perplexity & KLD", "llama-perplexity", [
    ["run-ppl-chunks", "Chunks", "number", 32],
    ["run-ppl-ctx", "Tokens/chunk", "number", 512],
    ["run-corpus", "Corpus", "text", ""],
  ]],
  ["Task evals", "lm-eval", [
    ["run-limit", "Example limit", "number", ""],
  ]],
  ["Every phase", "shared", [
    ["run-ngl", "GPU layers", "number", 99],
    ["run-ctx-size", "Context size", "number", 4096],
    ["run-label", "Run label", "text", ""],
  ]],
];

function renderOptions() {
  fill($("#opts"), ...OPTION_GROUPS.map(([title, tool, fields]) =>
    h("div", { class: "opt-group" },
      h("h3", {}, title, h("em", { text: tool })),
      ...fields.map(([id, label, type, value]) => h("label", { class: "opt" },
        h("span", { text: label }),
        h("input", {
          id, type, value: value === "" ? null : value,
          placeholder: id === "run-corpus" ? "data/calibration.txt"
            : id === "run-limit" ? "full" : null,
          oninput: updateScope,
        }))))));
}

function updateScope() {
  const families = new Set(selectedFamilies());
  const variants = new Set(selectedVariants());
  const count = MODELS.gguf.filter((m) => families.has(m.family) && variants.has(m.variant)).length;
  const phases = selectedPhases();
  fill($("#scope"), h("span", {
    html: `<b>${count}</b> model${count === 1 ? "" : "s"} · <b>${phases.length}</b> phase${phases.length === 1 ? "" : "s"}`,
  }));
  $("#start").disabled = !count || !phases.length;
  const slow = phases.filter((p) => STATUS?.defaults.phase_metrics[p]?.cost === "slow");
  $("#opt-summary").textContent = slow.length ? `${slow.join(", ")} can take hours` : "";
}

const numberFrom = (id, fallback) => {
  const v = parseInt($(id).value, 10);
  return Number.isFinite(v) ? v : fallback;
};

function startRun() {
  const phases = selectedPhases();
  const families = MODELS.families.length > 1 ? selectedFamilies() : null;
  startJob("/api/jobs/run", {
    phases,
    families,
    variants: EXCLUDED.size ? selectedVariants() : null,
    limit: numberFrom("#run-limit", null),
    latency_runs: numberFrom("#run-latency-runs", 10),
    latency_tokens: numberFrom("#run-latency-tokens", 128),
    ppl_chunks: numberFrom("#run-ppl-chunks", 32),
    ppl_ctx_size: numberFrom("#run-ppl-ctx", 512),
    prompt_sizes: $("#run-prompt-sizes").value.split(",")
      .map((p) => parseInt(p, 10)).filter(Number.isFinite),
    gen_tokens: numberFrom("#run-gen-tokens", 128),
    repetitions: numberFrom("#run-repetitions", 10),
    ngl: numberFrom("#run-ngl", 99),
    ctx_size: numberFrom("#run-ctx-size", 4096),
    corpus: $("#run-corpus").value.trim() || null,
    label: $("#run-label").value.trim() || null,
  });
}

/* --------------------------------------------------------------- jobs */

async function startJob(path, body) {
  try {
    JOB = await postJSON(path, body);
    renderJob();
    if (path.endsWith("/run")) showTab("measure");
  } catch (e) { toast(e.message, "err"); }
}

function renderJob() {
  const pill = $("#job");
  const card = $("#progress-card");
  if (!JOB || JOB.status !== "running") {
    pill.hidden = true;
    if (JOB && JOB.kind === "run") $("#progress-sub").textContent = JOB.status;
    else card.hidden = true;
    return;
  }
  pill.hidden = false;
  pill.textContent = JOB.title;
  pill.onclick = () => showTab(JOB.kind === "run" ? "measure" : "models");

  if (JOB.mode !== "grid") { card.hidden = true; return; }
  card.hidden = false;
  $("#progress-sub").textContent =
    `${JOB.completed_units || 0}/${JOB.total_units || "?"} · ${JOB.title}`;

  const phases = JOB.phases || [];
  fill($("#progress"),
    h("div", { class: "pgrid" }, ...Object.entries(JOB.cells || {}).map(([key, cells]) =>
      h("div", { class: "prow" },
        h("span", { class: "pname", text: key.split("/").pop() }),
        h("div", { class: "pcells" }, ...phases.map((phase) => {
          const cell = cells[phase] || {};
          return h("span", {
            class: `pcell ${cell.status || ""}`,
            title: cell.detail || "",
            text: cell.status === "done" ? `${phase} ${secs(cell.seconds)}` : phase,
          });
        }))))),
    JOB.recent?.length ? h("div", { class: "ptail", text: JOB.recent.slice(-4).join("\n") }) : null);
}

function streamJob() {
  const source = new EventSource("/api/job/stream");
  let last = null;
  source.onmessage = (event) => {
    JOB = JSON.parse(event.data);
    renderJob();
    if (JOB && last === "running" && JOB.status !== "running") jobFinished(JOB);
    last = JOB ? JOB.status : null;
  };
  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED) {
      toast("Lost the connection to the Quantix server.", "err");
    }
  };
}

async function jobFinished(job) {
  if (job.status === "done") toast(`${job.title} — done`, "ok");
  else if (job.status === "failed") toast(`${job.title} failed. ${job.error || ""}`, "err");
  await loadStatus().catch(() => {});
  if (["download", "convert", "quantize"].includes(job.kind)) await loadModels().catch(() => {});
  if (job.kind === "run") { await loadRuns().catch(() => {}); showTab("results"); }
  if (job.kind === "plot") await loadFigures().catch(() => {});
}

/* -------------------------------------------------------------- results */

async function loadRuns() {
  const payload = await api("/api/runs");
  RUNS = payload.runs || [];
  fill($("#run-picker"), ...RUNS.map((r) => h("option", {
    value: r.id,
    text: `#${r.id} · ${(r.started_at || "").replace("T", " ").slice(0, 16)}` +
      (r.label ? ` · ${r.label}` : ""),
  })));
  await loadStorage().catch(() => {});
  if (RUNS.length) await selectRun(RUNS[0].id);
  else {
    fill($("#prov"), h("span", { class: "empty", text: "No runs recorded yet." }));
    fill($("#chart"), h("p", { class: "empty", text: "Measure something to see it here." }));
    fill($("#table"));
  }
}

async function selectRun(runId) {
  $("#run-picker").value = String(runId);
  RUN = await api(`/api/runs/${runId}`);
  const run = RUN.run;
  const machine = run.cpu_info && run.gpu_info && run.cpu_info.includes(run.gpu_info)
    ? run.cpu_info : [run.cpu_info, run.gpu_info].filter(Boolean).join(" / ");
  const corpus = RUN.params.corpus;

  const facts = [
    ["machine", machine], ["backend", run.backends],
    ["llama.cpp", run.llama_build_commit], ["quantix", run.quantix_version],
    ["models", RUN.families.join(", ")], ["phases", RUN.phases.join(", ")],
    ["measurements", RUN.measurement_count],
    ["corpus", corpus ? `${corpus.chunks}x${corpus.ctx_size} · ${corpus.sha256.slice(0, 8)}` : null],
    ["eval limit", RUN.params.limit],
  ];
  fill($("#prov"), ...facts.filter(([, v]) => v !== null && v !== undefined && v !== "")
    .map(([k, v]) => h("div", {}, h("span", { text: k }), h("b", { text: String(v) }))));

  fill($("#checks"), ...(RUN.checks || []).map((c) =>
    h("div", { class: `check ${c.status}`, text: c.detail || c.name })));

  SUMMARY = RUN.rows || [];
  renderAxisPickers();
  renderChart();
  renderTable();
  await loadFigures().catch(() => {});
}

function measuredKeys() {
  return Object.keys(QX.METRICS)
    .filter((key) => SUMMARY.some((row) => QX.valueOf(row, key) !== null));
}

function renderAxisPickers() {
  const keys = measuredKeys();
  const y = $("#axis-y"), x = $("#axis-x");
  const prevY = y.value, prevX = x.value;
  fill(y, ...keys.map((k) => h("option", { value: k, text: QX.meta(k).label })));
  fill(x, h("option", { value: "variant", text: "Variant (bars)" }),
    ...keys.map((k) => h("option", { value: k, text: QX.meta(k).label })));
  y.value = keys.includes(prevY) ? prevY
    : (keys.includes("kld_mean") ? "kld_mean" : keys.includes("tg128_tps") ? "tg128_tps" : keys[0]);
  x.value = prevX && (prevX === "variant" || keys.includes(prevX)) ? prevX : "variant";
  $("#log-y").checked = !!QX.meta(y.value).log;
}

function renderChart() {
  const y = $("#axis-y").value, x = $("#axis-x").value;
  if (!y) return;
  if (!$("#chart").clientWidth) { requestAnimationFrame(renderChart); return; }
  QX.chart($("#chart"), {
    rows: SUMMARY, x, y, logY: $("#log-y").checked,
    showFamily: RUN && RUN.families.length > 1,
  });
  fill($("#legend"), ...[...new Set(SUMMARY.map((r) => r.variant))]
    .sort((a, b) => QX.ladderIndex(a) - QX.ladderIndex(b))
    .map((v) => h("span", { html: `<i style="background:${QX.hueFor(v)}"></i>${v}` })));
  const meta = QX.meta(y);
  $("#chart-note").textContent = x === "variant"
    ? `${meta.label} per variant · ${meta.lower ? "lower" : "higher"} is better`
    : `${meta.label} against ${QX.meta(x).label} · each line is one model, ordered along the quantization ladder`;
}

function renderTable() {
  if (!SUMMARY.length) { fill($("#table")); return; }
  const keys = measuredKeys();
  const rows = [...SUMMARY].sort((a, b) =>
    String(a.family).localeCompare(String(b.family)) ||
    QX.ladderIndex(a.variant) - QX.ladderIndex(b.variant));
  const multi = RUN && RUN.families.length > 1;

  fill($("#table"),
    h("thead", {}, h("tr", {},
      h("th", { text: "Variant" }),
      multi ? h("th", { text: "Model" }) : null,
      ...keys.map((k) => h("th", { text: QX.meta(k).label })))),
    h("tbody", {}, ...rows.map((row) => h("tr", {},
      h("td", {}, h("i", {
        class: "swatch", style: `background:${QX.hueFor(row.variant)};display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px`,
      }), row.variant),
      multi ? h("td", { text: row.family }) : null,
      ...keys.map((k) => {
        const v = QX.valueOf(row, k);
        return h("td", { class: v === null ? "na" : "", text: v === null ? "—" : QX.format(v, k) });
      })))));
  $("#table-note").textContent = `${rows.length} rows · ${keys.length} metrics`;
}

/* -------------------------------------------------------------- figures */

async function loadFigures() {
  const payload = await api("/api/figures");
  const groups = payload.groups || [];
  const all = groups.flatMap((g) => g.figures.map((f) => ({ ...f, group: g.label })));
  $("#fig-count").textContent = all.length ? `${all.length}` : "none yet";
  fill($("#figures"), ...all.map((figure) => h("figure", {
    class: "fig", onclick: () => openFigure(figure),
  },
    h("img", { src: figure.png, loading: "lazy", alt: figure.title }),
    h("figcaption", { text: figure.title }))));
}

function openFigure(figure) {
  $("#lightbox-title").textContent = figure.title;
  $("#lightbox-img").src = figure.png;
  $("#lightbox").hidden = false;
}

/* -------------------------------------------------------------- storage */

async function loadStorage() {
  const payload = await api("/api/storage");
  const row = (label, path, files, size, action) => h("tr", {},
    h("td", { text: label }), h("td", { text: path }),
    h("td", { text: String(files) }), h("td", { text: bytes(size) }), h("td", {}, action));

  fill($("#storage"),
    h("thead", {}, h("tr", {}, ...["What", "Path", "Files", "Size", ""].map((t) => h("th", { text: t })))),
    h("tbody", {},
      ...payload.categories.map((cat) => row(cat.label, cat.path, cat.files, cat.bytes,
        cat.files
          ? h("button", { class: "btn danger", onclick: () => clearStorage(cat) }, "Clear")
          : h("span", { class: "na", text: "empty" }))),
      row("Database", payload.database.path, payload.database.exists ? 1 : 0,
        payload.database.bytes, h("span", { class: "na", text: "per-run only" }))));
}

async function clearStorage(cat) {
  const ok = await confirmDelete({
    title: `Clear ${cat.label.toLowerCase()}?`,
    body: `${cat.files} file(s), ${bytes(cat.bytes)}. Recorded measurements are not affected.`,
    items: [cat.path], okLabel: `Delete ${bytes(cat.bytes)}`,
  });
  if (!ok) return;
  try {
    const r = await api(`/api/storage/${cat.key}`, { method: "DELETE" });
    toast(`Cleared ${cat.label.toLowerCase()} · freed ${bytes(r.freed_bytes)}`, "ok");
    await Promise.all([loadStorage(), loadModels(), loadStatus(), loadFigures()].map((p) => p.catch(() => {})));
  } catch (e) { toast(e.message, "err"); }
}

/* ----------------------------------------------------------------- tabs */

function showTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("is-on", t.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("is-on", p.dataset.panel === name));
  location.hash = name;
  if (name === "results") { loadRuns().catch((e) => toast(e.message, "err")); renderChart(); }
  if (name === "models") loadServe().catch(() => {});
}

/* ----------------------------------------------------------------- wire */

function wire() {
  $$(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));

  $("#hub-download").addEventListener("click", () => {
    const id = $("#hub-id").value.trim();
    if (!id) return toast("Enter a Hugging Face repo id.", "err");
    startJob("/api/jobs/download", { model_id: id });
  });

  $("#serve-start").addEventListener("click", async () => {
    try {
      await postJSON("/api/serve/start", {
        model: $("#serve-model").value, port: parseInt($("#serve-port").value, 10),
      });
      await loadServe();
    } catch (e) { toast(e.message, "err"); }
  });
  $("#serve-stop").addEventListener("click", async () => {
    try { await postJSON("/api/serve/stop", {}); await loadServe(); }
    catch (e) { toast(e.message, "err"); }
  });

  $("#start").addEventListener("click", startRun);
  $("#cancel").addEventListener("click", () => postJSON("/api/job/cancel", {}).catch(() => {}));

  $("#run-picker").addEventListener("change", (e) =>
    selectRun(Number(e.target.value)).catch((err) => toast(err.message, "err")));
  $("#axis-y").addEventListener("change", () => {
    $("#log-y").checked = !!QX.meta($("#axis-y").value).log;
    renderChart();
  });
  $("#axis-x").addEventListener("change", renderChart);
  $("#log-y").addEventListener("change", renderChart);
  window.addEventListener("resize", () => { if ($("#chart").clientWidth) renderChart(); });

  $("#run-plot").addEventListener("click", () =>
    startJob("/api/jobs/plot", { run: RUN?.run.id }));
  $("#run-export").addEventListener("click", async () => {
    try {
      const r = await postJSON(`/api/runs/${RUN.run.id}/export`, {});
      toast(`Exported ${Object.keys(r.written).join(", ")}`, "ok");
      await selectRun(RUN.run.id);
    } catch (e) { toast(e.message, "err"); }
  });
  $("#run-delete").addEventListener("click", async () => {
    if (!RUN) return;
    const ok = await confirmDelete({
      title: `Delete run ${RUN.run.id}?`,
      body: `${RUN.measurement_count} measurements across ${RUN.families.join(", ")}.`,
      items: [`${RUN.run.started_at} ${RUN.run.label || ""}`.trim()],
    });
    if (!ok) return;
    try {
      await api(`/api/runs/${RUN.run.id}`, { method: "DELETE" });
      toast(`Deleted run ${RUN.run.id}`, "ok");
      RUN = null;
      await loadRuns();
    } catch (e) { toast(e.message, "err"); }
  });

  $("#lightbox-close").addEventListener("click", () => { $("#lightbox").hidden = true; });
  $("#lightbox").addEventListener("click", (e) => {
    if (e.target.id === "lightbox") $("#lightbox").hidden = true;
  });
}

async function main() {
  wire();
  await loadStatus().catch((e) => toast(e.message, "err"));
  await loadModels().catch((e) => toast(e.message, "err"));
  await loadServe().catch(() => {});
  streamJob();
  showTab((location.hash || "#models").slice(1));
}

document.addEventListener("DOMContentLoaded", main);
