/* Interactive SVG charts for the results view.
 *
 * One chart replaces the static figure set for exploration: pick any metric for
 * Y, and either the variant ladder (bar) or another metric (scatter) for X. The
 * generated PNGs remain the export path; this is the one you poke at.
 *
 * No dependencies and no build step, matching the rest of the frontend.
 */
const QX = (() => {

  /* Shared with quantix/plots/figures.py so a variant is the same colour on
     screen as in an exported figure. */
  const VARIANT_HUES = {
    F16: "#2A78D6", Q8_0: "#EB6834", Q6_K: "#1BAF7A", Q5_K_M: "#EDA100",
    Q4_K_M: "#E87BA4", Q3_K_M: "#008300", Q2_K: "#4A3AA7",
  };
  const FALLBACK_HUE = "#E34948";
  const hueFor = (variant) => VARIANT_HUES[variant] || FALLBACK_HUE;

  /* Ladder order: full precision first, then decreasing precision. */
  const LADDER = ["F16", "BF16", "F32", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"];
  const ladderIndex = (v) => {
    const i = LADDER.indexOf(v);
    return i < 0 ? LADDER.length : i;
  };

  /* Every plottable column: how to label it, how to format it, and which
     direction is better. `low` marks metrics that span orders of magnitude and
     therefore default to a log axis. */
  const METRICS = {
    size_mb:            { label: "Size",              unit: "MB",     lower: true },
    compression_ratio:  { label: "Compression",       unit: "x",      lower: false },
    pp128_tps:          { label: "Prompt 128",        unit: "tok/s",  lower: false },
    pp512_tps:          { label: "Prompt 512",        unit: "tok/s",  lower: false },
    pp2048_tps:         { label: "Prompt 2048",       unit: "tok/s",  lower: false },
    tg128_tps:          { label: "Decode",            unit: "tok/s",  lower: false },
    ttft_median_ms:     { label: "TTFT p50",          unit: "ms",     lower: true },
    ttft_p95_ms:        { label: "TTFT p95",          unit: "ms",     lower: true },
    e2e_median_ms:      { label: "End-to-end p50",    unit: "ms",     lower: true },
    peak_rss_mb:        { label: "Peak RSS",          unit: "MB",     lower: true },
    ppl:                { label: "Perplexity",        unit: "",       lower: true },
    ppl_ratio:          { label: "Perplexity ratio",  unit: "x",      lower: true },
    kld_mean:           { label: "Mean KLD",          unit: "nats",   lower: true, log: true },
    kld_median:         { label: "Median KLD",        unit: "nats",   lower: true, log: true },
    kld_p90:            { label: "KLD p90",           unit: "nats",   lower: true, log: true },
    kld_p95:            { label: "KLD p95",           unit: "nats",   lower: true, log: true },
    kld_p99:            { label: "KLD p99",           unit: "nats",   lower: true, log: true },
    kld_max:            { label: "KLD max",           unit: "nats",   lower: true, log: true },
    top1_agreement:     { label: "Top-1 agreement",   unit: "%",      lower: false, scale: 100 },
    delta_p_rms:        { label: "Δp RMS",            unit: "%",      lower: true,  scale: 100 },
    mmlu_acc:           { label: "MMLU",              unit: "%",      lower: false, scale: 100 },
    gsm8k_em:           { label: "GSM8K",             unit: "%",      lower: false, scale: 100 },
    mmlu_retention:     { label: "MMLU retention",    unit: "%",      lower: false, scale: 100 },
    gsm8k_retention:    { label: "GSM8K retention",   unit: "%",      lower: false, scale: 100 },
  };

  const meta = (key) => METRICS[key] || { label: key, unit: "", lower: false };
  const valueOf = (row, key) => {
    const raw = row[key];
    if (raw === null || raw === undefined || raw === "") return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n * (meta(key).scale || 1) : null;
  };

  function format(value, key) {
    if (value === null) return "—";
    const m = meta(key);
    const abs = Math.abs(value);
    let text;
    if (abs !== 0 && abs < 0.01) text = value.toPrecision(2);
    else if (abs < 10) text = value.toFixed(abs < 1 ? 3 : 2);
    else if (abs < 1000) text = value.toFixed(1);
    else text = value.toLocaleString(undefined, { maximumFractionDigits: 0 });
    return m.unit ? `${text} ${m.unit}` : text;
  }

  const el = (name, attrs = {}, ...kids) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, v);
    }
    for (const kid of kids) node.append(kid);
    return node;
  };

  /* Nice round tick values covering [lo, hi]. */
  function ticks(lo, hi, count = 5) {
    if (!(hi > lo)) return [lo];
    const raw = (hi - lo) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || mag * 10;
    const out = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) out.push(t);
    return out;
  }

  function logTicks(lo, hi) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      out.push(Math.pow(10, e));
    }
    return out.filter((t) => t >= lo * 0.9 && t <= hi * 1.1);
  }

  const shortTick = (v) => {
    const a = Math.abs(v);
    if (a >= 1e9) return `${(v / 1e9).toFixed(0)}B`;
    if (a >= 1e6) return `${(v / 1e6).toFixed(0)}M`;
    if (a >= 1e4) return `${(v / 1e3).toFixed(0)}k`;
    if (a >= 1) return String(+v.toFixed(a < 10 ? 1 : 0));
    if (a === 0) return "0";
    return v < 0.001 ? v.toExponential(0) : String(+v.toFixed(4));
  };

  /**
   * Draw a chart into `host`.
   *
   * @param {HTMLElement} host container, emptied first
   * @param {object} o  {rows, x, y, logY, onHover}
   *   rows: [{variant, family, ...metrics}]
   *   x:    "variant" for bars, or a metric key for a scatter
   *   y:    metric key
   */
  function chart(host, o) {
    host.replaceChildren();
    const rows = o.rows.filter((r) => valueOf(r, o.y) !== null &&
      (o.x === "variant" || valueOf(r, o.x) !== null));
    if (!rows.length) {
      const p = document.createElement("p");
      p.className = "empty";
      p.textContent = `Nothing measured for ${meta(o.y).label}` +
        (o.x !== "variant" ? ` and ${meta(o.x).label}` : "") + " in this run.";
      host.append(p);
      return;
    }

    const W = Math.max(host.clientWidth || 760, 360);
    const H = 340;
    const M = { t: 14, r: 16, b: 44, l: 62 };
    const iw = W - M.l - M.r;
    const ih = H - M.t - M.b;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
    const plot = el("g", { transform: `translate(${M.l},${M.t})` });

    /* --- y scale ------------------------------------------------------- */
    const ys = rows.map((r) => valueOf(r, o.y));
    const useLog = o.logY && ys.every((v) => v > 0);
    let yLo = Math.min(...ys), yHi = Math.max(...ys);
    if (useLog) {
      yLo = Math.min(...ys) * 0.6;
      yHi = Math.max(...ys) * 1.6;
    } else {
      yLo = Math.min(0, yLo);
      yHi = yHi + (yHi - yLo) * 0.12 || 1;
    }
    const yPos = (v) => useLog
      ? ih - (Math.log10(v) - Math.log10(yLo)) / (Math.log10(yHi) - Math.log10(yLo)) * ih
      : ih - (v - yLo) / (yHi - yLo || 1) * ih;

    for (const t of (useLog ? logTicks(yLo, yHi) : ticks(yLo, yHi))) {
      const y = yPos(t);
      if (!Number.isFinite(y)) continue;
      plot.append(el("line", { x1: 0, x2: iw, y1: y, y2: y, stroke: "#E8E4DC" }));
      plot.append(Object.assign(el("text", {
        x: -10, y: y + 4, "text-anchor": "end", fill: "#8B8880", "font-size": 10.5,
        "font-family": "ui-monospace, Menlo, monospace",
      }), { textContent: shortTick(t) }));
    }
    plot.append(Object.assign(el("text", {
      x: -M.l + 4, y: -2, fill: "#55534D", "font-size": 11, "font-weight": 600,
    }), { textContent: `${meta(o.y).label}${meta(o.y).unit ? ` (${meta(o.y).unit})` : ""}` +
        (useLog ? " · log" : "") }));

    const tip = document.createElement("div");
    tip.className = "chart-tip";
    tip.hidden = true;
    host.append(tip);

    const showTip = (evt, row) => {
      const parts = [`<b>${row.variant}</b>`];
      if (row.family) parts.push(`<span>${row.family}</span>`);
      parts.push(`${meta(o.y).label}: ${format(valueOf(row, o.y), o.y)}`);
      if (o.x !== "variant") parts.push(`${meta(o.x).label}: ${format(valueOf(row, o.x), o.x)}`);
      tip.innerHTML = parts.join("<br>");
      tip.hidden = false;
      const box = host.getBoundingClientRect();
      tip.style.left = `${Math.min(evt.clientX - box.left + 12, box.width - 150)}px`;
      tip.style.top = `${evt.clientY - box.top - 8}px`;
    };
    const hideTip = () => { tip.hidden = true; };

    if (o.x === "variant") {
      /* --- bars ------------------------------------------------------- */
      const ordered = [...rows].sort((a, b) =>
        ladderIndex(a.variant) - ladderIndex(b.variant) ||
        String(a.family).localeCompare(String(b.family)));
      const band = iw / ordered.length;
      const bw = Math.min(band * 0.62, 52);

      ordered.forEach((row, i) => {
        const v = valueOf(row, o.y);
        const cx = band * (i + 0.5);
        const y = yPos(v);
        const zero = useLog ? ih : yPos(Math.max(0, yLo));
        const rect = el("rect", {
          x: cx - bw / 2, y: Math.min(y, zero), width: bw,
          height: Math.max(2, Math.abs(zero - y)), rx: 4, fill: hueFor(row.variant),
        });
        rect.addEventListener("mousemove", (e) => showTip(e, row));
        rect.addEventListener("mouseleave", hideTip);
        plot.append(rect);
        plot.append(Object.assign(el("text", {
          x: cx, y: Math.min(y, zero) - 6, "text-anchor": "middle",
          fill: "#55534D", "font-size": 10,
          "font-family": "ui-monospace, Menlo, monospace",
        }), { textContent: shortTick(v) }));
        plot.append(Object.assign(el("text", {
          x: cx, y: ih + 16, "text-anchor": "middle", fill: "#55534D", "font-size": 10.5,
          "font-family": "ui-monospace, Menlo, monospace",
        }), { textContent: row.variant }));
        if (row.family && o.showFamily) {
          plot.append(Object.assign(el("text", {
            x: cx, y: ih + 29, "text-anchor": "middle", fill: "#8B8880", "font-size": 9.5,
          }), { textContent: row.family }));
        }
      });
    } else {
      /* --- scatter ---------------------------------------------------- */
      const xs = rows.map((r) => valueOf(r, o.x));
      const xLo = Math.min(...xs) * 0.94;
      const xHi = Math.max(...xs) * 1.06;
      const xPos = (v) => (v - xLo) / (xHi - xLo || 1) * iw;

      for (const t of ticks(xLo, xHi)) {
        const x = xPos(t);
        plot.append(el("line", { x1: x, x2: x, y1: 0, y2: ih, stroke: "#F2EFE9" }));
        plot.append(Object.assign(el("text", {
          x, y: ih + 17, "text-anchor": "middle", fill: "#8B8880", "font-size": 10.5,
          "font-family": "ui-monospace, Menlo, monospace",
        }), { textContent: shortTick(t) }));
      }
      plot.append(Object.assign(el("text", {
        x: iw, y: ih + 36, "text-anchor": "end", fill: "#55534D",
        "font-size": 11, "font-weight": 600,
      }), { textContent: `${meta(o.x).label}${meta(o.x).unit ? ` (${meta(o.x).unit})` : ""}` }));

      /* Join each family's points along the ladder, so the shape of the
         trade-off is visible and several models can be compared at once. */
      const families = [...new Set(rows.map((r) => r.family || ""))];
      for (const family of families) {
        const pts = rows.filter((r) => (r.family || "") === family)
          .sort((a, b) => ladderIndex(a.variant) - ladderIndex(b.variant));
        if (pts.length > 1) {
          plot.append(el("polyline", {
            points: pts.map((r) => `${xPos(valueOf(r, o.x))},${yPos(valueOf(r, o.y))}`).join(" "),
            fill: "none", stroke: "#C3C2BB", "stroke-width": 1.2,
          }));
        }
        for (const row of pts) {
          const cx = xPos(valueOf(row, o.x));
          const cy = yPos(valueOf(row, o.y));
          const dot = el("circle", {
            cx, cy, r: 7, fill: hueFor(row.variant), stroke: "#fff", "stroke-width": 2,
          });
          dot.addEventListener("mousemove", (e) => showTip(e, row));
          dot.addEventListener("mouseleave", hideTip);
          plot.append(dot);
        }
        if (families.length > 1 && pts.length) {
          const last = pts[pts.length - 1];
          plot.append(Object.assign(el("text", {
            x: xPos(valueOf(last, o.x)) + 11, y: yPos(valueOf(last, o.y)) + 4,
            fill: "#8B8880", "font-size": 10,
          }), { textContent: family }));
        }
      }
    }

    svg.append(plot);
    host.append(svg);
  }

  return { chart, METRICS, meta, format, valueOf, hueFor, ladderIndex, VARIANT_HUES };
})();
