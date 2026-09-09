/* Quantix web UI.
 *
 * Plain ES modules-free JS on purpose: a local analysis tool shouldn't need a
 * node toolchain to render its own control panel. Charts come from charts.js,
 * loaded just before this file.
 *
 * Job progress arrives over SSE (/api/job/stream) as whole snapshots rather
 * than deltas, so a late-joining or reconnecting browser is always correct
 * without replaying history. */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const PHASE_LABELS = {
  throughput: "Throughput",
  latency: "Latency",
  mmlu: "MMLU",
  gsm8k: "GSM8K",
};

// Columns worth showing in the results table, in reading order, with the
// formatting each one needs. Anything else in the CSV is appended raw.
// Written into every summary CSV by `quantix run` so a shared file still says
// what produced it. Shown in the run header, not as table columns.
const PROVENANCE_FIELDS = new Set([
  "run_id", "run_started_at", "host", "cpu_info", "gpu_info", "backends",
  "llama_build_commit", "quantix_version", "eval_limit",
]);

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
let MODELS = { hf: [], gguf: [], families: [] };
let SUMMARY = null;                 // { name, rows, path } of the loaded CSV
let HIDDEN = new Set();             // variants the reader filtered out
let CHARTS = new Map();             // chart id -> live QX chart instance
let CURRENT_JOB_ID = null;          // id of the job the dock is showing
let DISMISSED_JOB = null;           // id the user dismissed; hidden until a new job starts
let RESULTS_VIEW = "charts";

/* ---------- formatting ---------- */

const isNum = (v) => v !== null && v !== undefined && Number.isFinite(Number(v));

function fmt(value, digits) {
  if (!isNum(value)) return "—";
  return Number(value).toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function pct(value) {
  if (!isNum(value)) return "—";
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

function ago(epochSeconds) {
  if (!epochSeconds) return "—";
  return new Date(epochSeconds * 1000).toLocaleString(undefined, {
    dateStyle: "medium", timeStyle: "short",
  });
}

/** "a", "a and b", "a, b and c" — for naming a set of things in a sentence. */
function listPhrase(items) {
  if (items.length < 3) return items.join(" and ");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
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

/* ---------- tiny DOM builder ----------
 * Everything user-visible here is built from text nodes rather than HTML
 * strings: variant names, CSV headers and llama.cpp build strings all come
 * from files on disk and are treated as untrusted text. */

/** replaceChildren, but conditional `null` children are dropped rather than
 *  stringified into a literal "null" text node. */
function setChildren(node, ...children) {
  node.replaceChildren(...children.flat().filter(
    (child) => child !== null && child !== undefined && child !== false));
}

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value;      // literal markup only
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child);
  }
  return node;
}

/* ---------- toasts ---------- */

function toast(message, kind = "") {
  const el = h("div", { class: `toast ${kind}`, text: message });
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
  ].map(([label, ok]) => h("span", { class: `chip ${ok ? "ok" : "bad"}`, text: label }));

  chips.push(h("span", {
    class: "chip",
    text: `${counts.gguf_models} GGUF · ${counts.figures} figures`,
  }));
  $("#env-chips").replaceChildren(...chips);

  renderPhasePicker();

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
  renderGGUFLists();
  renderModelSelects();
  renderFamilyPicker();
  renderRunVariantFilter();
  updateRunScope();
}

function renderHFList() {
  const host = $("#hf-list");
  if (!MODELS.hf.length) {
    host.replaceChildren(h("div", { class: "empty" },
      "No checkouts in models/hf yet — download one above."));
    return;
  }
  const outtypes = (STATUS?.defaults.outtypes || ["f16"]).filter((t) => t !== "auto");

  host.replaceChildren(...MODELS.hf.map((model) => {
    const select = h("select", {},
      ...outtypes.map((t) => h("option", { value: t, selected: t === "f16", text: t.toUpperCase() })));
    return h("div", { class: "item" },
      h("div", { class: "item-main" },
        h("div", { class: "item-name", text: model.name }),
        h("div", { class: "item-meta" },
          `${model.weight_files} weight file(s) · ${size(model.size_mb)}`,
          model.has_config ? null : h("strong", { text: " · no config.json" }))),
      h("label", { class: "field" }, h("span", { text: "Output type" }), select),
      h("button", {
        class: "btn",
        onclick: () => startJob("/api/jobs/convert",
          { model_dir: model.path, outtype: select.value }),
      }, "Convert to GGUF"));
  }));
}

/**
 * Two lists: bases you can quantize, and the variants that came out of them.
 *
 * The split is the point — quantizing an already-quantized file compounds two
 * lossy passes, so the derived list carries no action at all rather than an
 * action that fails.
 */
function renderGGUFLists() {
  const bases = MODELS.gguf.filter((m) => m.is_base);
  const derived = MODELS.gguf.filter((m) => !m.is_base);
  const types = STATUS?.defaults.quant_types || [];

  const baseHost = $("#gguf-base-list");
  if (!bases.length) {
    baseHost.replaceChildren(h("div", { class: "empty" },
      "No full-precision GGUF yet — convert a Hugging Face checkout above, and it will appear here."));
  } else {
    baseHost.replaceChildren(...bases.map((model) => {
      const built = new Set(
        derived.filter((d) => d.model === model.model).map((d) => d.variant));
      const select = h("select", {},
        h("option", { value: "all", text: `All ${types.length} types` }),
        ...types.map((t) => h("option", {
          value: t,
          text: built.has(t) ? `${t} — rebuild` : t,
        })));
      const remaining = types.filter((t) => !built.has(t));
      return h("div", { class: "item is-base" },
        h("span", { class: "tag base", text: model.variant }),
        h("div", { class: "item-main" },
          h("div", { class: "item-name", text: model.name }),
          h("div", { class: "item-meta", text:
            `${size(model.size_mb)} · base model · ${built.size}/${types.length} variants built` +
            (remaining.length ? ` · missing ${remaining.join(", ")}` : "") })),
        h("label", { class: "field" }, h("span", { text: "Quantize to" }), select),
        h("button", {
          class: "btn filled",
          onclick: () => startJob("/api/jobs/quantize",
            { model: model.path, quant_type: select.value }),
        }, "Quantize"));
    }));
  }

  const derivedHost = $("#gguf-derived-list");
  if (!derived.length) {
    derivedHost.replaceChildren(h("div", { class: "empty" },
      "Nothing quantized yet. Pick a type above to build the first variant."));
    return;
  }
  derivedHost.replaceChildren(...derived.map((model) => h("div", { class: "item is-derived" },
    h("span", { class: "tag", text: model.variant, style: `--hue:${QX.hueFor(model.variant)}` }),
    h("div", { class: "item-main" },
      h("div", { class: "item-name", text: model.name }),
      h("div", { class: "item-meta", text:
        `${size(model.size_mb)}` +
        (model.compression_ratio ? ` · ${model.compression_ratio.toFixed(2)}× smaller than the base` : "") })),
    h("span", { class: "locked", title:
      "Quantized files can only be produced from the full-precision base." },
      "derived"))));
}

function renderModelSelects() {
  for (const sel of ["#bench-model", "#serve-model"]) {
    const node = $(sel);
    const previous = node.value;
    node.replaceChildren(...(MODELS.gguf.length
      ? MODELS.gguf.map((m) => h("option", { value: m.path, text: `${m.variant} — ${m.name}` }))
      : [h("option", { value: "", text: "No GGUF models found" })]));
    if (previous) node.value = previous;
  }
}

/* ---------- the metric picker ---------- */

/**
 * Checkbox per measurement phase, showing what each one actually produces so
 * the choice is informed rather than a list of opaque names.
 */
function renderPhasePicker() {
  const host = $("#phase-picker");
  const metrics = STATUS?.defaults.phase_metrics;
  if (!metrics) return;

  // Preserve the current selection across a status refresh; default to all.
  const previous = new Set($$("input[name=phase]:checked", host).map((i) => i.value));
  const legend = host.querySelector("legend");
  host.replaceChildren(legend);

  for (const phase of STATUS.defaults.phases) {
    const meta = metrics[phase];
    const input = h("input", {
      type: "checkbox", name: "phase", value: phase,
      checked: previous.size ? previous.has(phase) : true,
      onchange: updateRunScope,
    });
    host.append(h("label", { class: "metric" },
      input,
      h("span", { class: "metric-body" },
        h("span", { class: "metric-head" },
          h("strong", { text: meta.label }),
          h("span", { class: `cost ${meta.cost}`, text: meta.cost })),
        h("span", { class: "metric-sub", text: meta.summary }),
        h("span", { class: "metric-fields" },
          ...meta.metrics.map((m) => h("code", { text: m }))))));
  }
  updateRunScope();
}

const selectedPhases = () => $$("#phase-picker input[name=phase]:checked").map((i) => i.value);

/**
 * Checkbox per model family. Hidden entirely when only one model is on disk —
 * a chooser with a single option is noise, and the CLI default is "everything"
 * either way.
 */
function renderFamilyPicker() {
  const host = $("#family-picker");
  const families = (MODELS && MODELS.families) || [];
  if (families.length < 2) {
    host.hidden = true;
    setChildren(host, host.querySelector("legend"));
    return;
  }
  host.hidden = false;

  const previous = new Set($$("input[name=family]:checked", host).map((i) => i.value));
  const legend = host.querySelector("legend");
  setChildren(host, legend);

  for (const family of families) {
    host.append(h("label", { class: "metric" },
      h("input", {
        type: "checkbox", name: "family", value: family.name,
        checked: previous.size ? previous.has(family.name) : true,
        onchange: updateRunScope,
      }),
      h("span", { class: "metric-body" },
        h("span", { class: "metric-head" },
          h("strong", { text: family.name }),
          h("span", { class: "cost fast", text: `${family.variants.length} variants` })),
        h("span", { class: "metric-sub",
          text: `baseline ${family.baseline || "—"} · ${fmt(family.total_mb, 0)} MB on disk` }),
        h("span", { class: "metric-fields" },
          ...family.variants.map((v) => h("code", { text: v }))))));
  }
}

const selectedFamilies = () =>
  $$("#family-picker input[name=family]:checked").map((i) => i.value);

// Variants excluded from the next run. Held as an exclusion set so a newly
// quantized variant is measured by default rather than silently left out.
const EXCLUDED_VARIANTS = new Set();

/** Every variant present across all families, in ladder order. */
function allVariants() {
  return orderVariants([...new Set((MODELS.gguf || []).map((g) => g.variant))]);
}

function renderRunVariantFilter() {
  const host = $("#run-variant-filter");
  const variants = allVariants();
  if (variants.length < 2) {
    setChildren(host);
    return;
  }
  setChildren(host, ...variants.map((variant) => h("button", {
    class: `chip variant-chip${EXCLUDED_VARIANTS.has(variant) ? " is-off" : ""}`,
    onclick: () => {
      EXCLUDED_VARIANTS.has(variant)
        ? EXCLUDED_VARIANTS.delete(variant)
        : EXCLUDED_VARIANTS.add(variant);
      renderRunVariantFilter();
      updateRunScope();
    },
  }, variant)));
}

const selectedVariants = () => allVariants().filter((v) => !EXCLUDED_VARIANTS.has(v));

/** Restate the selection as "what this run will actually do". */
function updateRunScope() {
  const out = $("#run-scope");
  if (!out) return;
  const phases = selectedPhases();
  const families = (MODELS && MODELS.families) || [];
  const chosen = families.length > 1 ? new Set(selectedFamilies()) : null;
  const keptVariants = new Set(selectedVariants());
  const models = MODELS.gguf.filter(
    (g) => (!chosen || chosen.has(g.family)) && keptVariants.has(g.variant)).length;

  if (!phases.length) {
    out.textContent = "Select at least one measurement.";
    out.classList.add("is-warn");
  } else if (!models) {
    out.textContent = "Select at least one model.";
    out.classList.add("is-warn");
  } else {
    const slow = phases.filter((p) => STATUS?.defaults.phase_metrics[p]?.cost === "slow");
    const scope = chosen && chosen.size < families.length
      ? `${chosen.size} of ${families.length} models · ` : "";
    out.textContent = scope +
      `${models} variant${models === 1 ? "" : "s"} × ${phases.length} measurement` +
      `${phases.length === 1 ? "" : "s"} = ${models * phases.length} steps` +
      (slow.length ? ` · includes ${slow.length} slow eval${slow.length === 1 ? "" : "s"}` : "");
    out.classList.remove("is-warn");
  }
  $("#run-start").disabled = !phases.length || !models;
}

/* ---------- results: loading ---------- */

async function loadSummaries() {
  const { files } = await api("/api/summaries");
  const select = $("#summary-select");
  if (!files.length) {
    select.replaceChildren(h("option", { value: "", text: "No CSVs in results/processed" }));
    SUMMARY = null;
    renderResults();
    $("#summary-meta").textContent =
      "Run a measurement, or upload a summary CSV from a previous run.";
    return;
  }
  const previous = select.value;
  select.replaceChildren(...files.map((f) => h("option", { value: f.path, text: f.name })));
  select.value = files.some((f) => f.path === previous) ? previous : files[0].path;
  await loadSummary(select.value);
}

async function loadSummary(path) {
  if (!path) return;
  try {
    SUMMARY = await api(`/api/summary?path=${encodeURIComponent(path)}`);
  } catch (err) {
    toast(err.message, "error");
    return;
  }
  // A different file may describe different variants; drop stale filtering
  // rather than silently hiding rows the reader never hid.
  HIDDEN = new Set([...HIDDEN].filter(
    (v) => SUMMARY.rows.some((r) => r.variant === v)));
  renderResults();
}

/** Rows after the variant filter, in ladder order. */
function visibleRows() {
  if (!SUMMARY) return [];
  return SUMMARY.rows.filter((r) => !HIDDEN.has(r.variant));
}

/** Re-render everything the filter row scopes. */
function renderResults() {
  renderRunHeader();
  renderVariantFilter();
  renderStatTiles();
  renderCharts();
  renderTable();

  const meta = $("#summary-meta");
  if (!SUMMARY) {
    meta.textContent = "";
    return;
  }
  const missing = STATUS
    ? STATUS.defaults.phases.filter((phase) =>
        STATUS.defaults.phase_metrics[phase].fields.every(
          (field) => SUMMARY.rows.every((row) => !isNum(row[field]))))
    : [];
  const family = SUMMARY.provenance?.family;
  meta.textContent =
    `${SUMMARY.rows.length} variant(s) of ${family || SUMMARY.name}. ` +
    "Ratios and retention are measured against this model's own full-precision baseline." +
    (missing.length
      ? ` This run skipped ${listPhrase(
          missing.map((p) => STATUS.defaults.phase_metrics[p].label.toLowerCase()))}.`
      : "");
}

function renderVariantFilter() {
  const host = $("#variant-filter");
  if (!SUMMARY || !SUMMARY.rows.length) {
    host.replaceChildren(h("span", { class: "muted", text: "—" }));
    return;
  }
  host.replaceChildren(...SUMMARY.rows.map((row) => {
    const off = HIDDEN.has(row.variant);
    return h("button", {
      type: "button",
      class: `vchip${off ? " is-off" : ""}`,
      style: `--hue:${QX.hueFor(row.variant)}`,
      "aria-pressed": String(!off),
      onclick: () => {
        // Colour follows the variant, never its position, so hiding one never
        // repaints the rest.
        off ? HIDDEN.delete(row.variant) : HIDDEN.add(row.variant);
        renderResults();
      },
    }, h("span", { class: "swatch" }), h("span", { text: row.variant }));
  }));
}

/* ---------- results: stat tiles ---------- */

function renderStatTiles() {
  const host = $("#stat-tiles");
  const rows = visibleRows();
  if (!rows.length) {
    host.replaceChildren();
    return;
  }

  /** Best row by `field`, plus its value. */
  const best = (field, direction = "max") => {
    const candidates = rows.filter((r) => isNum(r[field]));
    if (!candidates.length) return null;
    return candidates.reduce((a, b) =>
      (direction === "max" ? b[field] > a[field] : b[field] < a[field]) ? b : a);
  };

  const smallest = best("size_mb", "min");
  const fastest = best("tg128_tps", "max");
  const leanest = best("peak_rss_mb", "min");
  const baseline = rows.find((r) => r.variant === "F16");

  const tiles = [
    {
      label: "Variants compared",
      value: String(rows.length),
      sub: baseline ? "F16 baseline included" : "no F16 baseline in this file",
    },
    {
      label: "Smallest on disk",
      value: smallest ? size(smallest.size_mb) : "—",
      sub: smallest
        ? `${smallest.variant}${isNum(smallest.compression_ratio) ? ` · ${smallest.compression_ratio.toFixed(2)}× smaller` : ""}`
        : "no sizes",
      variant: smallest?.variant,
    },
    {
      label: "Fastest decode",
      value: fastest ? `${fmt(fastest.tg128_tps, 0)} tok/s` : "—",
      sub: fastest
        ? `${fastest.variant}${baseline && isNum(baseline.tg128_tps) ? ` · ${(fastest.tg128_tps / baseline.tg128_tps).toFixed(2)}× F16` : ""}`
        : "throughput not measured",
      variant: fastest?.variant,
    },
    {
      label: "Lowest peak memory",
      value: leanest ? size(leanest.peak_rss_mb) : "—",
      sub: leanest ? `${leanest.variant} at peak RSS` : "latency not measured",
      variant: leanest?.variant,
    },
  ];

  host.replaceChildren(...tiles.map((tile) => h("div", { class: "tile" },
    h("span", { class: "tile-label", text: tile.label }),
    h("strong", { class: "tile-value", text: tile.value }),
    h("span", { class: "tile-sub" },
      tile.variant
        ? h("span", { class: "swatch", style: `--hue:${QX.hueFor(tile.variant)}` })
        : null,
      tile.sub))));
}

/* ---------- results: charts ---------- */

/**
 * The dashboard, declared rather than hand-built.
 *
 * `needs` names the measurement phase a chart depends on, so a run that
 * skipped it gets a card explaining what to measure instead of an empty frame.
 */
const CHART_DEFS = [
  {
    id: "size",
    title: "Model size",
    subtitle: "On-disk bytes per variant. Hover for the compression ratio against F16.",
    build: (rows) => ({
      data: rows.map((r) => ({
        key: r.variant,
        value: r.size_mb,
        note: isNum(r.compression_ratio)
          ? { label: "vs F16", value: `${r.compression_ratio.toFixed(2)}× smaller` } : null,
      })),
      yLabel: "Size (MB)",
      format: (v) => fmt(v, 0),
    }),
  },
  {
    id: "tg",
    title: "Decode throughput",
    subtitle: "Tokens generated per second (tg128) — what a reader actually waits on.",
    needs: "throughput",
    build: (rows) => ({
      data: rows.map((r) => ({ key: r.variant, value: r.tg128_tps })),
      yLabel: "tokens/s",
      format: (v) => fmt(v, 0),
    }),
  },
  {
    id: "pp",
    title: "Prompt throughput by prompt size",
    subtitle: "Prefill rate at 128, 512 and 2048 tokens. Click a variant in the legend to isolate it.",
    needs: "throughput",
    kind: "lines",
    build: (rows) => ({
      series: rows.map((r) => ({
        key: r.variant,
        points: [[128, r.pp128_tps], [512, r.pp512_tps], [2048, r.pp2048_tps]]
          .filter(([, y]) => isNum(y))
          .map(([x, y]) => ({ x, y })),
      })).filter((s) => s.points.length),
      xLabel: "Prompt tokens",
      yLabel: "tokens/s",
      xTickValues: [128, 512, 2048],
      xFormat: (v) => fmt(v, 0),
      format: (v) => fmt(v, 0),
    }),
  },
  {
    id: "ttft",
    title: "Time to first token",
    subtitle: "Median TTFT over the latency samples. Lower is better.",
    needs: "latency",
    build: (rows) => ({
      data: rows.map((r) => ({
        key: r.variant,
        value: r.ttft_median_ms,
        note: isNum(r.ttft_p95_ms) ? { label: "p95", value: `${fmt(r.ttft_p95_ms, 0)} ms` } : null,
      })),
      yLabel: "TTFT p50 (ms)",
      format: (v) => fmt(v, 0),
    }),
  },
  {
    id: "e2e",
    title: "End-to-end latency",
    subtitle: "Median wall time for a whole request. Lower is better.",
    needs: "latency",
    build: (rows) => ({
      data: rows.map((r) => ({ key: r.variant, value: r.e2e_median_ms })),
      yLabel: "E2E p50 (ms)",
      format: (v) => fmt(v, 0),
    }),
  },
  {
    id: "memory",
    title: "Peak memory",
    subtitle: "Peak resident set while serving — the number that decides what fits on a machine.",
    needs: "latency",
    build: (rows) => ({
      data: rows.map((r) => ({ key: r.variant, value: r.peak_rss_mb })),
      yLabel: "Peak RSS (MB)",
      format: (v) => fmt(v, 0),
    }),
  },
  {
    id: "mmlu",
    title: "MMLU accuracy",
    subtitle: "Multiple-choice knowledge. Hover for retention against the F16 baseline.",
    needs: "mmlu",
    build: (rows) => ({
      data: rows.map((r) => ({
        key: r.variant,
        value: isNum(r.mmlu_acc) ? r.mmlu_acc * 100 : null,
        note: isNum(r.mmlu_retention)
          ? { label: "of F16", value: pct(r.mmlu_retention) } : null,
      })),
      yLabel: "Accuracy (%)",
      format: (v) => fmt(v, 1),
    }),
  },
  {
    id: "gsm8k",
    title: "GSM8K exact match",
    subtitle: "Grade-school math. Hover for retention against the F16 baseline.",
    needs: "gsm8k",
    build: (rows) => ({
      data: rows.map((r) => ({
        key: r.variant,
        value: isNum(r.gsm8k_em) ? r.gsm8k_em * 100 : null,
        note: isNum(r.gsm8k_retention)
          ? { label: "of F16", value: pct(r.gsm8k_retention) } : null,
      })),
      yLabel: "Exact match (%)",
      format: (v) => fmt(v, 1),
    }),
  },
  {
    id: "pareto-size",
    title: "Size against accuracy",
    subtitle: "The trade-off the whole exercise is about. Scroll to zoom, drag to pan, double-click to reset.",
    needs: "mmlu",
    kind: "scatter",
    build: (rows) => ({
      points: rows
        .filter((r) => isNum(r.size_mb) && isNum(r.mmlu_acc))
        .map((r) => ({
          key: r.variant, x: r.size_mb, y: r.mmlu_acc * 100,
          rows: isNum(r.compression_ratio)
            ? [{ label: "Compression", value: `${r.compression_ratio.toFixed(2)}×` }] : [],
        })),
      connect: true,
      xLabel: "Size (MB)",
      yLabel: "MMLU accuracy (%)",
      xFormat: (v) => fmt(v, 0),
      yFormat: (v) => fmt(v, 1),
    }),
  },
  {
    id: "pareto-speed",
    title: "Decode speed against accuracy",
    subtitle: "Where the speed a quantization buys starts costing answers. Scroll to zoom, drag to pan.",
    needs: "mmlu",
    kind: "scatter",
    build: (rows) => ({
      points: rows
        .filter((r) => isNum(r.tg128_tps) && isNum(r.mmlu_acc))
        .map((r) => ({ key: r.variant, x: r.tg128_tps, y: r.mmlu_acc * 100 })),
      connect: true,
      xLabel: "Decode throughput (tokens/s)",
      yLabel: "MMLU accuracy (%)",
      xFormat: (v) => fmt(v, 0),
      yFormat: (v) => fmt(v, 1),
    }),
  },
];

function chartEmptyText(def) {
  if (!def.needs) return "No data in this summary.";
  const label = STATUS?.defaults.phase_metrics[def.needs]?.label || def.needs;
  return `Not measured — re-run with “${label}” selected.`;
}

/** Build one chart's QX spec from the visible rows. */
function chartSpec(def, rows) {
  return Object.assign(
    { height: 260, emptyText: chartEmptyText(def) },
    def.build(rows),
  );
}

function renderCharts() {
  const host = $("#chart-grid");
  const rows = visibleRows();

  if (!rows.length) {
    for (const chart of CHARTS.values()) chart.destroy();
    CHARTS.clear();
    host.replaceChildren(h("div", { class: "card" }, h("div", { class: "empty" },
      SUMMARY
        ? "Every variant is filtered out — turn one back on above."
        : "No summary loaded yet. Run a measurement, or upload a CSV from a previous run.")));
    return;
  }

  // Cards are built once and then updated in place, so a re-filter animates
  // the data instead of tearing down and rebuilding the whole grid.
  if (!host.children.length) {
    CHARTS.clear();
    host.replaceChildren(...CHART_DEFS.map((def) => {
      const mount = h("div", { class: "chart-mount" });
      return h("figure", { class: "card chart-card", dataset: { chart: def.id } },
        h("figcaption", { class: "chart-head" },
          h("div", {},
            h("h3", { text: def.title }),
            h("p", { class: "chart-sub", text: def.subtitle })),
          h("button", {
            class: "btn small ghost expand",
            title: "Open full-screen",
            onclick: () => openChartViewer(def),
          }, "Expand")),
        mount);
    }));
  }

  for (const def of CHART_DEFS) {
    const mount = $(`.chart-card[data-chart="${def.id}"] .chart-mount`, host);
    if (!mount) continue;
    const spec = chartSpec(def, rows);
    const existing = CHARTS.get(def.id);
    if (existing) {
      existing.update(spec);
    } else {
      CHARTS.set(def.id, QX[def.kind || "bars"](mount, spec));
    }
  }
}


/* ---------- results: run header (provenance) ---------- */

/** One labelled fact in the run header, skipped entirely when unknown. */
function fact(label, value, opts = {}) {
  if (value === null || value === undefined || value === "") return null;
  return h("div", { class: "fact" },
    h("span", { class: "fact-label" }, label),
    h("span", { class: opts.mono ? "fact-value mono" : "fact-value" }, String(value)));
}

function renderRunHeader() {
  const box = $("#run-header");
  const p = SUMMARY && SUMMARY.provenance;

  if (!SUMMARY) {
    setChildren(box);
    box.hidden = true;
    return;
  }
  box.hidden = false;

  if (!p) {
    // Deliberately explicit: a summary with no provenance cannot be reproduced,
    // and saying nothing would let it pass for one that can.
    setChildren(box,
      h("div", { class: "run-header-top" },
        h("h2", {}, "Run provenance"),
        h("span", { class: "smoke-badge muted" }, "not recorded")),
      h("p", { class: "hint compact" },
        `${SUMMARY.name} carries no provenance: the machine, backend, llama.cpp `
        + "build and run parameters behind these numbers are unknown. Re-run "
        + "`quantix run` to record them."));
    return;
  }

  const machine = p.cpu_info && p.gpu_info && p.cpu_info.includes(p.gpu_info)
    ? p.cpu_info
    : [p.cpu_info, p.gpu_info].filter(Boolean).join(" / ");

  const limited = p.limit !== null && p.limit !== undefined && p.limit !== "";
  const title = h("div", { class: "run-header-top" },
    h("h2", {}, p.family || (p.run_id ? `Run ${p.run_id}` : "Run provenance")),
    ...(p.family && p.run_id ? [h("span", { class: "tag" }, `run ${p.run_id}`)] : []),
    ...(p.label ? [h("span", { class: "tag" }, p.label)] : []),
    ...(limited
      ? [h("span", { class: "smoke-badge" }, `SMOKE TEST — evals capped at ${p.limit}`)]
      : []));

  const otherFamilies = Object.keys((p.params && p.params.families) || {})
    .filter((f) => f !== p.family);

  const facts = [
    fact("Machine", machine),
    fact("Backends", p.backends, { mono: true }),
    fact("Cores / RAM", p.cpu_cores
      ? `${p.cpu_cores}${p.ram_total_mb ? ` · ${(p.ram_total_mb / 1000).toFixed(1)} GB` : ""}`
      : null),
    fact("OS", p.os && p.arch ? `${p.os} ${p.arch}` : p.os),
    fact("llama.cpp", p.llama_build_commit
      ? `${p.llama_build_commit}${p.llama_build_number ? ` (build ${p.llama_build_number})` : ""}`
      : null, { mono: true }),
    fact("Quantix", p.quantix_version
      ? `${p.quantix_version}${p.quantix_git_sha ? ` · ${p.quantix_git_sha}` : ""}`
      : null, { mono: true }),
    fact("Host id", p.host, { mono: true }),
    fact("Started", p.started_at ? p.started_at.replace("T", " ").replace("+00:00", " UTC") : null),
    // Say plainly that the run measured other models, so this table is not
    // mistaken for the whole result.
    fact("Also in this run", otherFamilies.length ? otherFamilies.join(", ") : null),
  ].filter(Boolean);

  const children = [title, h("div", { class: "fact-grid" }, ...facts)];

  for (const check of p.checks || []) {
    children.push(h("p", { class: `run-check is-${check.status}` },
      h("strong", {}, check.status.toUpperCase()), " ", check.detail || check.name));
  }

  if (p.params && Object.keys(p.params).length) {
    children.push(h("details", { class: "run-params" },
      h("summary", {}, "Full run parameters"),
      h("pre", { class: "mono" }, JSON.stringify(p.params, null, 2))));
  }

  if (p.source === "csv") {
    children.push(h("p", { class: "hint compact" },
      "Read from the CSV's own provenance columns; the JSON sidecar with the full "
      + "parameter set is not alongside this file."));
  }

  setChildren(box, ...children);
}

/* ---------- results: table ---------- */

function renderTable() {
  const table = $("#summary-table");
  const rows = visibleRows();
  if (!rows.length) {
    table.replaceChildren();
    return;
  }

  const extras = Object.keys(rows[0]).filter(
    (key) => !COLUMNS.some(([field]) => field === key) && !PROVENANCE_FIELDS.has(key));
  const columns = [...COLUMNS, ...extras.map((key) => [key, key, (v) => fmt(v, 2)])];

  const cell = (row, field, format, index) => {
    if (index === 0) {
      return h("span", { class: "cell-variant" },
        h("span", { class: "swatch", style: `--hue:${QX.hueFor(row.variant)}` }),
        row.variant);
    }
    return isNum(row[field]) ? format(row[field]) : "—";
  };

  const head = h("tr", {}, ...columns.map(([, label]) => h("th", { text: label })));
  const body = rows.map((row) => h("tr",
    { class: row.variant === "F16" ? "baseline" : "" },
    ...columns.map(([field, , format], i) => h("td", {}, cell(row, field, format, i)))));

  table.replaceChildren(h("thead", {}, head), h("tbody", {}, ...body));
}

/* ---------- results: raw llama-bench JSON ---------- */

async function loadBenchmarks() {
  let data;
  try {
    data = await api("/api/benchmarks");
  } catch (err) {
    toast(err.message, "error");
    return;
  }

  const runsTable = $("#raw-runs-table");
  const testsTable = $("#raw-tests-table");
  const envHost = $("#raw-env");

  if (!data.runs.length) {
    envHost.replaceChildren();
    runsTable.replaceChildren();
    testsTable.replaceChildren();
    runsTable.append(h("caption", { class: "empty" },
      `No benchmark JSON in ${data.dir} yet — run a throughput benchmark first.`));
    return;
  }

  // The environment is identical across a normal sweep; say so once, and only
  // fall back to per-row detail when the files genuinely disagree.
  const unique = (key) => [...new Set(data.runs.map((r) => r[key]).filter(Boolean))];
  const machines = unique("gpu_info");
  const builds = unique("build_commit");
  setChildren(envHost,
    h("span", { class: "chip", text: machines.join(", ") || "unknown device" }),
    h("span", { class: "chip", text: `${unique("backends").join(", ")} backend` }),
    h("span", { class: "chip", text: `llama.cpp ${builds.join(", ")}` }),
    h("span", { class: "chip", text: `${data.runs.length} run(s) · ${data.dir}` }),
    builds.length > 1
      ? h("span", { class: "chip bad", text: "mixed builds — not directly comparable" })
      : null,
  );

  const runCols = [
    ["Variant", (r) => h("span", { class: "cell-variant" },
      h("span", { class: "swatch", style: `--hue:${QX.hueFor(r.variant)}` }), r.variant)],
    ["Model type", (r) => r.model_type || "—"],
    ["Size", (r) => size(r.model_size_mb)],
    ["Params", (r) => r.n_params ? `${(r.n_params / 1e9).toFixed(2)} B` : "—"],
    ["Bits/weight", (r) => isNum(r.bits_per_weight) ? r.bits_per_weight.toFixed(2) : "—"],
    ["Tests", (r) => String(r.tests.length)],
    ["Threads", (r) => String(r.n_threads ?? "—")],
    ["GPU layers", (r) => String(r.n_gpu_layers ?? "—")],
    ["Measured", (r) => r.test_time ? new Date(r.test_time).toLocaleString(undefined,
      { dateStyle: "medium", timeStyle: "short" }) : ago(r.modified)],
    ["JSON", (r) => h("a", {
      class: "link",
      href: `/api/benchmarks/file?name=${encodeURIComponent(r.file)}`,
      download: r.file,
    }, r.file)],
  ];
  runsTable.replaceChildren(
    h("thead", {}, h("tr", {}, ...runCols.map(([label]) => h("th", { text: label })))),
    h("tbody", {}, ...data.runs.map((run) =>
      h("tr", { class: run.variant === "F16" ? "baseline" : "" },
        ...runCols.map(([, cell]) => h("td", {}, cell(run)))))),
  );

  const testCols = [
    ["Variant", (r, t) => h("span", { class: "cell-variant" },
      h("span", { class: "swatch", style: `--hue:${QX.hueFor(r.variant)}` }), r.variant)],
    ["Test", (r, t) => t.label],
    ["Kind", (r, t) => t.kind === "tg" ? "generation" : "prefill"],
    ["Tokens", (r, t) => fmt(t.tokens, 0)],
    ["tok/s", (r, t) => fmt(t.avg_ts, 1)],
    ["± stddev", (r, t) => fmt(t.stddev_ts, 1)],
    ["CV", (r, t) => isNum(t.cv_pct)
      ? h("span", { class: t.cv_pct > 2 ? "flag-warn" : "" }, `${t.cv_pct.toFixed(2)}%`)
      : "—"],
    ["Range", (r, t) => isNum(t.min_ts) ? `${fmt(t.min_ts, 0)}–${fmt(t.max_ts, 0)}` : "—"],
    ["ms/pass", (r, t) => fmt(t.avg_ms, 2)],
    ["Samples", (r, t) => String(t.samples)],
  ];
  const flat = data.runs.flatMap((run) => run.tests.map((test) => [run, test]));
  testsTable.replaceChildren(
    h("thead", {}, h("tr", {}, ...testCols.map(([label]) => h("th", { text: label })))),
    h("tbody", {}, ...flat.map(([run, test]) =>
      h("tr", { class: run.variant === "F16" ? "baseline" : "" },
        ...testCols.map(([, cell]) => h("td", {}, cell(run, test)))))),
  );

  for (const error of data.errors) {
    toast(`Could not read ${error.file}: ${error.error}`, "error");
  }
}


/* ---------- runs: the measurement database ---------- */

let RUNS = [];
let SELECTED_RUN = null;

async function loadRuns() {
  const payload = await api("/api/runs");
  RUNS = payload.runs || [];
  renderRunsTable(payload);
  // Keep a selected run in view across a refresh; otherwise open the newest,
  // which is what someone arriving after a run wants to see.
  if (RUNS.length) await selectRun(RUNS.some((r) => r.id === SELECTED_RUN) ? SELECTED_RUN : RUNS[0].id);
  else setChildren($("#run-detail"));
}

function renderRunsTable(payload) {
  const table = $("#runs-table");
  if (!RUNS.length) {
    setChildren(table);
    setChildren($("#run-detail"), h("div", { class: "empty" },
      payload.exists
        ? "No runs recorded yet — start one on the Measure tab."
        : `No database yet at ${payload.db}. It is created by the first run.`));
    $("#run-detail").hidden = false;
    return;
  }

  const head = h("tr", {},
    ...["Run", "Started", "Status", "Label", "Machine", "llama.cpp"]
      .map((t) => h("th", { text: t })));
  const rows = RUNS.map((run) => h("tr", {
    class: `run-row${run.id === SELECTED_RUN ? " is-selected" : ""}`,
    onclick: () => selectRun(run.id),
  },
    h("td", { text: String(run.id) }),
    h("td", { text: (run.started_at || "").replace("T", " ").replace("+00:00", "") }),
    h("td", {}, h("span", { class: `run-status is-${run.status}`, text: run.status })),
    h("td", { text: run.label || "" }),
    h("td", { text: run.gpu_info || run.cpu_info || "" }),
    h("td", { class: "mono", text: run.llama_build_commit || "" })));

  setChildren(table, h("thead", {}, head), h("tbody", {}, ...rows));
}

async function selectRun(runId) {
  SELECTED_RUN = runId;
  $$(".run-row").forEach((row, i) =>
    row.classList.toggle("is-selected", RUNS[i] && RUNS[i].id === runId));

  let detail;
  try {
    detail = await api(`/api/runs/${runId}`);
  } catch (err) {
    return toast(err.message, "error");
  }
  renderRunDetail(detail);
}

function renderRunDetail(detail) {
  const box = $("#run-detail");
  const run = detail.run;
  const machine = run.cpu_info && run.gpu_info && run.cpu_info.includes(run.gpu_info)
    ? run.cpu_info
    : [run.cpu_info, run.gpu_info].filter(Boolean).join(" / ");
  const corpus = detail.params.corpus;

  const facts = [
    fact("Machine", machine),
    fact("Backends", run.backends, { mono: true }),
    fact("OS", run.os && run.arch ? `${run.os} ${run.arch}` : run.os),
    fact("Cores / RAM", run.cpu_cores
      ? `${run.cpu_cores}${run.ram_total_mb ? ` · ${(run.ram_total_mb / 1000).toFixed(1)} GB` : ""}`
      : null),
    fact("llama.cpp", run.llama_build_commit
      ? `${run.llama_build_commit}${run.llama_build_number ? ` (build ${run.llama_build_number})` : ""}`
      : null, { mono: true }),
    fact("Quantix", run.quantix_version
      ? `${run.quantix_version}${run.quantix_git_sha ? ` · ${run.quantix_git_sha}` : ""}`
      : null, { mono: true }),
    fact("Host id", run.host, { mono: true }),
    fact("Started", (run.started_at || "").replace("T", " ").replace("+00:00", " UTC")),
    fact("Finished", (run.finished_at || "").replace("T", " ").replace("+00:00", " UTC")),
    fact("Models", detail.families.join(", ")),
    fact("Variants", detail.variants.join(", ")),
    fact("Phases", detail.phases.join(", ")),
    fact("Measurements", detail.measurement_count),
    fact("Eval limit", detail.params.limit ?? null),
    fact("Corpus", corpus ? `${corpus.path} · ${corpus.chunks}×${corpus.ctx_size} tokens` : null),
    fact("Corpus sha256", corpus ? corpus.sha256.slice(0, 16) : null, { mono: true }),
  ].filter(Boolean);

  const children = [
    h("div", { class: "run-header-top" },
      h("h2", {}, `Run ${run.id}`),
      h("span", { class: `run-status is-${run.status}`, text: run.status }),
      ...(run.label ? [h("span", { class: "tag" }, run.label)] : [])),
    h("div", { class: "row" },
      h("button", { class: "btn filled", onclick: () => exportRun(run.id) },
        "Export CSVs"),
      h("button", { class: "btn", onclick: () => startJob("/api/jobs/plot", { run: run.id }) },
        "Generate figures"),
      h("button", { class: "btn", onclick: () => showTab("results") },
        "Open in Results")),
    h("div", { class: "fact-grid" }, ...facts),
  ];

  for (const check of detail.checks || []) {
    children.push(h("p", { class: `run-check is-${check.status}` },
      h("strong", {}, check.status.toUpperCase()), " ", check.detail || check.name));
  }

  if (detail.artifacts?.length) {
    children.push(h("details", { class: "run-params" },
      h("summary", {}, `Raw tool output kept (${detail.artifacts.length} files)`),
      h("pre", { class: "mono" },
        detail.artifacts.map((a) => `${a.kind.padEnd(12)} ${a.path}`).join("\n"))));
  }
  if (Object.keys(detail.params || {}).length) {
    children.push(h("details", { class: "run-params" },
      h("summary", {}, "Full run parameters"),
      h("pre", { class: "mono" }, JSON.stringify(detail.params, null, 2))));
  }
  if (run.notes) children.push(h("p", { class: "hint compact" }, run.notes));

  setChildren(box, ...children);
  box.hidden = false;
}

async function exportRun(runId) {
  try {
    const result = await api(`/api/runs/${runId}/export`, { method: "POST" });
    const names = Object.keys(result.written);
    toast(`Exported ${names.length} CSV${names.length === 1 ? "" : "s"}: ${names.join(", ")}.`, "ok");
    await loadSummaries().catch(() => {});
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ---------- figures ---------- */

let FIGURES = [];        // flat, in group order; the viewer indexes into this
let FIGURE_GROUPS = [];
let FIGURE_GROUP = null; // name of the group currently shown

async function loadFigures() {
  const payload = await api("/api/figures");
  FIGURE_GROUPS = payload.groups || [];
  FIGURES = payload.figures || [];

  // Keep the reader where they were across a refresh; otherwise open on the
  // comparison set, which is the reason a multi-model run was worth doing.
  const names = FIGURE_GROUPS.map((g) => g.name);
  if (!names.includes(FIGURE_GROUP)) {
    const comparison = FIGURE_GROUPS.find((g) => g.kind === "comparison");
    FIGURE_GROUP = comparison ? comparison.name : names[0] ?? null;
  }
  renderFigureGroups();
  renderFigureGrid();
}

function renderFigureGroups() {
  const host = $("#figure-groups");
  // One group is just "the figures"; a chooser would only add a click.
  if (FIGURE_GROUPS.length < 2) {
    host.hidden = true;
    setChildren(host);
    return;
  }
  host.hidden = false;
  setChildren(host, ...FIGURE_GROUPS.map((group) => h("button", {
    class: `chip figure-chip${group.name === FIGURE_GROUP ? " is-active" : ""}`
      + (group.kind === "comparison" ? " is-comparison" : ""),
    onclick: () => {
      FIGURE_GROUP = group.name;
      renderFigureGroups();
      renderFigureGrid();
    },
  }, `${group.label} (${group.figures.length})`)));
}

function renderFigureGrid() {
  const host = $("#figure-grid");
  const note = $("#figure-group-note");

  if (!FIGURES.length) {
    setChildren(note);
    setChildren(host, h("div", { class: "card" }, h("div", { class: "empty" },
      "No figures yet — run a measurement, then choose Generate figures on the Results tab.")));
    return;
  }

  const group = FIGURE_GROUPS.find((g) => g.name === FIGURE_GROUP) || FIGURE_GROUPS[0];
  note.textContent = group.kind === "comparison"
    ? "Every model on shared axes. Ratios are taken against each model's own "
      + "full-precision baseline, so the curves are comparable despite different absolute numbers."
    : group.kind === "family"
      ? `Quantization ladder for ${group.name}, measured against its own full-precision baseline.`
      : "";

  // The viewer walks the flat list, so each figure needs its index in it.
  const indexOf = new Map(FIGURES.map((f, i) => [f.path, i]));

  // Cache-bust on mtime so regenerated figures actually reload.
  setChildren(host, ...group.figures.map((figure) => h("figure", { class: "figure" },
    h("button", {
      class: "figure-open",
      title: "Open full-screen",
      onclick: () => openFigureViewer(indexOf.get(figure.path) ?? 0),
    }, h("img", {
      src: `${figure.png}&v=${Math.round(figure.modified)}`,
      alt: figure.title,
      loading: "lazy",
    })),
    h("figcaption", { class: "figure-foot" },
      h("strong", { text: figure.title }),
      figure.pdf ? h("a", { href: figure.pdf, download: "" }, "PDF") : null))));
}

/* ---------- the full-screen viewer ---------- */

let VIEWER = null;   // { close } for whatever is currently mounted

function openViewer(title, subtitle) {
  closeViewer();
  const node = $("#viewer");
  $("#viewer-title").textContent = title;
  $("#viewer-sub").textContent = subtitle || "";
  $("#viewer-download").hidden = true;
  $("#viewer-zoom").hidden = true;
  node.hidden = false;
  node.classList.remove("is-hidden");
  $("#viewer-close").focus();
  return $("#viewer-stage");
}

function closeViewer() {
  const node = $("#viewer");
  if (node.hidden) return;
  if (VIEWER?.close) VIEWER.close();
  VIEWER = null;
  $("#viewer-stage").replaceChildren();
  node.hidden = true;
  node.classList.add("is-hidden");
}

/** A live chart, redrawn at full-window size. */
function openChartViewer(def) {
  const rows = visibleRows();
  const stage = openViewer(def.title, def.subtitle);
  const mount = h("div", { class: "chart-mount viewer-chart" });
  stage.replaceChildren(mount);
  // Fill the stage: the spec's card height is a card decision, not the chart's.
  // The 80px is the stage's own padding plus the surface card's, so the x-axis
  // band lands inside the viewport instead of under it.
  const spec = Object.assign(chartSpec(def, rows), {
    height: Math.max(260, stage.clientHeight - 80),
  });
  const chart = QX[def.kind || "bars"](mount, spec);
  VIEWER = { close: () => chart.destroy() };
}

/**
 * A rendered figure, with wheel zoom and drag pan.
 *
 * The static PNGs are the publication artifact; the reason they were unusable
 * in the old UI is that a 400px-wide card shows none of the detail they were
 * rendered at, so this reads them at full resolution.
 */
function openFigureViewer(index) {
  const figure = FIGURES[index];
  const stage = openViewer(figure.title, figure.pdf ? "PNG shown · PDF available" : "PNG");

  const img = h("img", {
    class: "viewer-image",
    src: `${figure.png}&v=${Math.round(figure.modified)}`,
    alt: figure.title,
    draggable: "false",
  });
  stage.replaceChildren(img);

  const download = $("#viewer-download");
  download.hidden = !figure.pdf;
  if (figure.pdf) download.href = figure.pdf;

  const view = { scale: 1, x: 0, y: 0 };
  const apply = () => {
    img.style.transform =
      `translate(${view.x}px, ${view.y}px) scale(${view.scale})`;
    $("#viewer-scale").textContent = `${Math.round(view.scale * 100)}%`;
  };
  const zoomTo = (next, cx, cy) => {
    const clamped = Math.min(8, Math.max(0.25, next));
    if (cx !== undefined) {
      // Keep the point under the cursor fixed while the scale changes.
      const box = stage.getBoundingClientRect();
      const ox = cx - box.left - box.width / 2 - view.x;
      const oy = cy - box.top - box.height / 2 - view.y;
      const ratio = clamped / view.scale;
      view.x -= ox * (ratio - 1);
      view.y -= oy * (ratio - 1);
    }
    view.scale = clamped;
    apply();
  };

  const zoom = $("#viewer-zoom");
  zoom.hidden = false;
  const onZoomClick = (event) => {
    const action = event.target.dataset.zoom;
    if (!action) return;
    if (action === "in") zoomTo(view.scale * 1.25);
    else if (action === "out") zoomTo(view.scale / 1.25);
    else { view.scale = 1; view.x = 0; view.y = 0; apply(); }
  };
  zoom.addEventListener("click", onZoomClick);

  const onWheel = (event) => {
    event.preventDefault();
    zoomTo(view.scale * (event.deltaY > 0 ? 1 / 1.15 : 1.15), event.clientX, event.clientY);
  };
  stage.addEventListener("wheel", onWheel, { passive: false });

  let anchor = null;
  const onDown = (event) => {
    anchor = { x: event.clientX - view.x, y: event.clientY - view.y };
    stage.classList.add("is-panning");
    stage.setPointerCapture(event.pointerId);
  };
  const onMove = (event) => {
    if (!anchor) return;
    view.x = event.clientX - anchor.x;
    view.y = event.clientY - anchor.y;
    apply();
  };
  const onUp = (event) => {
    anchor = null;
    stage.classList.remove("is-panning");
    if (stage.hasPointerCapture?.(event.pointerId)) stage.releasePointerCapture(event.pointerId);
  };
  stage.addEventListener("pointerdown", onDown);
  stage.addEventListener("pointermove", onMove);
  stage.addEventListener("pointerup", onUp);
  stage.addEventListener("pointercancel", onUp);
  stage.addEventListener("dblclick", () => { view.scale = 1; view.x = 0; view.y = 0; apply(); });

  apply();
  VIEWER = {
    close() {
      zoom.removeEventListener("click", onZoomClick);
      stage.removeEventListener("wheel", onWheel);
      stage.removeEventListener("pointerdown", onDown);
      stage.removeEventListener("pointermove", onMove);
      stage.removeEventListener("pointerup", onUp);
      stage.removeEventListener("pointercancel", onUp);
      stage.classList.remove("is-panning");
    },
  };
}

/* ---------- serve ---------- */

async function loadServe() {
  const state = await api("/api/serve");
  const host = $("#serve-status");
  if (state.running) {
    const info = state.info;
    setChildren(host, h("div", { class: "serve-live" },
      h("strong", { text: info.variant }), " serving at ",
      h("a", { href: info.url, target: "_blank", rel: "noreferrer", text: info.url }),
      " ", h("span", { class: "mono", text: `pid ${info.pid}` })));
  } else if (state.exit_code !== undefined && state.exit_code !== null) {
    host.replaceChildren(h("p", { class: "hint", text: `Server exited with code ${state.exit_code}.` }));
  } else {
    host.replaceChildren(h("p", { class: "hint", text: "No server running." }));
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

  $("#dock-body").replaceChildren(...dockBody(job));

  const recent = $("#dock-recent");
  $("#dock-recent-wrap").hidden = !job.recent.length;
  recent.replaceChildren(...job.recent.slice(-12).map((line) => h("li", { text: line })));
}

function dockBody(job) {
  const parts = [];

  if (job.mode === "grid" && job.variants.length) {
    parts.push(phaseGrid(job));
  } else if (job.mode === "steps" && job.steps.length) {
    parts.push(h("div", { class: "steps" }, ...job.steps.map((step) =>
      h("span", { class: `step ${step.status}` },
        h("span", { class: "dot" }), step.label,
        step.seconds ? h("span", { class: "mono", text: duration(step.seconds) }) : null))));
  }

  if (job.error) parts.push(h("div", { class: "dock-error", text: job.error }));
  else if (job.status === "done" && job.result) parts.push(resultBanner(job));

  return parts;
}

/** Cell key for the live grid; families qualify it, since two models routinely
 *  share a variant name. Mirrors _cell_key() on the server. */
const cellKey = (family, variant) => (family ? `${family}/${variant}` : variant);

function phaseGrid(job) {
  const phases = job.phases;
  // Older runs (and the single-family case) report no families at all.
  const families = job.families && job.families.length
    ? job.families
    : [{ family: null, variants: job.variants, baseline: job.baseline }];

  const blocks = [];
  for (const group of families) {
    if (families.length > 1) {
      blocks.push(h("div", { class: "phase-family" },
        h("strong", { text: group.family }),
        group.baseline ? h("span", { class: "phase-family-base",
          text: `baseline ${group.baseline}` }) : null));
    }
    blocks.push(familyGrid(job, phases, group));
  }
  return h("div", { class: "phase-grids" }, ...blocks);
}

function familyGrid(job, phases, group) {
  const style = `--phases:${phases.length}`;
  const rows = [h("div", { class: "phase-row head", style },
    h("span", { text: "Model" }),
    ...phases.map((p) => h("span", { text: PHASE_LABELS[p] || p })),
    h("span", { text: "Latest" }))];

  // The pipeline walks models in filename order; show them in the canonical
  // precision ladder instead, so the grid matches the table and the figures.
  for (const variant of orderVariants(group.variants)) {
    const key = cellKey(group.family, variant);
    const cells = phases.map((phase) => {
      const cell = (job.cells[key] || {})[phase] || { status: "pending" };
      const label = cell.status === "done" ? duration(cell.seconds)
        : cell.status === "running" ? "···"
        : cell.status === "skipped" ? "—" : "";
      return h("span", { class: `cell ${cell.status}`, text: label });
    });
    // Show the most recent finished phase's headline number for this model.
    const done = phases.map((p) => (job.cells[key] || {})[p]).filter((c) => c?.detail);
    rows.push(h("div", { class: "phase-row", style },
      h("span", { class: "phase-variant", text: variant }),
      ...cells,
      h("span", { class: "phase-note", text: done.length ? done[done.length - 1].detail : "" })));
  }

  return h("div", { class: "phase-grid" }, ...rows);
}

function resultBanner(job) {
  const result = job.result;
  if (job.kind === "run") {
    const files = Array.isArray(result) ? result : [result];
    return h("div", { class: "dock-result" },
      files.length > 1 ? `Wrote ${files.length} summaries: ` : "Wrote ",
      ...files.map((f) => h("code", { text: String(f) })),
      " — open the Results tab.");
  }
  if (job.kind === "plot") {
    return h("div", { class: "dock-result" },
      "Figures written to ", h("code", { text: result.outdir || "results/figures" }),
      " — see the Figures tab.");
  }
  const files = Array.isArray(result) ? result : [result];
  return h("div", { class: "dock-result" }, "Done: ",
    ...files.map((f) => h("code", { text: String(f) })));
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
  if (["run", "benchmark"].includes(job.kind)) {
    await loadSummaries().catch(() => {});
    await loadBenchmarks().catch(() => {});
  }
  if (job.kind === "run") {
    SELECTED_RUN = null;   // show the run that just finished
    await loadRuns().catch(() => {});
  }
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

  const loaders = { figures: loadFigures, serve: loadServe, results: loadSummaries, runs: loadRuns };
  if (loaders[name]) loaders[name]().catch((e) => toast(e.message, "error"));
  if (name === "results" && RESULTS_VIEW === "raw") loadBenchmarks();
}

function showResultsView(view) {
  RESULTS_VIEW = view;
  $$(".subtab").forEach((t) => t.classList.toggle("is-active", t.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("is-active", v.dataset.view === view));
  if (view === "raw") loadBenchmarks();
  // The charts were mounted while hidden (clientWidth 0); nudge them now that
  // the view has a real width.
  if (view === "charts") for (const chart of CHARTS.values()) chart.redraw();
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

  $$(".subtab").forEach((tab) =>
    tab.addEventListener("click", () => showResultsView(tab.dataset.view)));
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
    const phases = selectedPhases();
    if (!phases.length) return toast("Select at least one measurement.", "error");
    const limit = parseInt($("#run-limit").value, 10);
    const families = (MODELS.families || []).length > 1 ? selectedFamilies() : null;
    if (families && !families.length) return toast("Select at least one model.", "error");
    startJob("/api/jobs/run", {
      latency_runs: parseInt($("#run-latency-runs").value, 10),
      limit: Number.isFinite(limit) ? limit : null,
      ppl_chunks: parseInt($("#run-ppl-chunks").value, 10),
      ppl_ctx_size: parseInt($("#run-ppl-ctx").value, 10),
      corpus: $("#run-corpus").value.trim() || null,
      label: $("#run-label").value.trim() || null,
      // Sent only when something is actually excluded, so the run records
      // "every variant" rather than a list that happens to be complete.
      variants: EXCLUDED_VARIANTS.size ? selectedVariants() : null,
      phases,
      // Omitted entirely when every family is selected, so the job records
      // "all models" rather than a list that happens to be complete today.
      families: families && families.length < MODELS.families.length ? families : null,
    });
  });

  $("#plot-start").addEventListener("click", () => {
    const csv = $("#summary-select").value;
    const run = SUMMARY?.provenance?.run_id ?? null;
    if (!csv && run === null) return toast("Nothing to plot yet.", "error");
    startJob("/api/jobs/plot", { csv, run });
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

  $("#runs-refresh").addEventListener("click", () =>
    loadRuns().catch((e) => toast(e.message, "error")));

  $("#runs-import-input").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    try {
      // Upload puts the CSV where the importer can reach it, then import reads
      // it into the database as a completed run.
      const uploaded = await api("/api/summaries/upload", { method: "POST", body: form });
      const result = await api("/api/runs/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csv: uploaded.path }),
      });
      toast(`Imported as run ${result.run_id} (${result.measurements} measurements).`, "ok");
      SELECTED_RUN = result.run_id;
      await loadRuns();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      event.target.value = "";
    }
  });

  $("#figures-refresh").addEventListener("click", () =>
    loadFigures().catch((e) => toast(e.message, "error")));
  $("#raw-refresh").addEventListener("click", () => loadBenchmarks());

  $("#viewer-close").addEventListener("click", closeViewer);
  $("#viewer").addEventListener("click", (event) => {
    if (event.target.id === "viewer") closeViewer();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeViewer();
  });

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
