/* Quantix interactive charts.
 *
 * Hand-rolled SVG rather than a charting library, for the same reason the rest
 * of the frontend is plain JS: this is a local analysis tool that has to work
 * offline, straight off disk, with no node toolchain and no CDN. The surface
 * area we actually need — bars, lines, scatter, hover, zoom — is small.
 *
 * Every chart here follows the same contract:
 *
 *   const chart = QX.bars(hostElement, spec);
 *   chart.update(nextSpec);   // re-render with new data, keeping the viewport
 *   chart.destroy();          // detach the resize observer
 *
 * Charts size themselves to their host and redraw on resize, so the same spec
 * renders correctly in a dashboard card and blown up in the expand overlay.
 *
 * Colour is *identity*: a variant keeps its hue everywhere, including in the
 * matplotlib figures (the palette below is the one scripts/plot_results.py
 * renders with), so a reader who learns "Q4_K_M is pink" is never re-taught.
 * Text never wears a series colour — a swatch beside it carries identity.
 */

(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  /* Material-3-adjacent chrome, matching style.css. */
  const INK = "#1D1B20";
  const INK_SECONDARY = "#49454F";
  const INK_MUTED = "#79747E";
  const GRID = "#E7E0EC";
  const AXIS = "#CAC4D0";
  const SURFACE = "#FFFBFE";

  /* Variant identity hues — kept in step with VARIANT_HUES in
   * scripts/plot_results.py. Validated as a categorical palette: adjacent
   * pairs clear the CVD separation floor. */
  const VARIANT_HUES = {
    F16: "#2A78D6",
    Q8_0: "#EB6834",
    Q6_K: "#1BAF7A",
    Q5_K_M: "#EDA100",
    Q4_K_M: "#E87BA4",
    Q3_K_M: "#008300",
    Q2_K: "#4A3AA7",
  };
  const FALLBACK_HUE = "#E34948";

  const hueFor = (variant) => VARIANT_HUES[variant] || FALLBACK_HUE;

  /* ---------------------------------------------------------------- utils */

  function el(name, attrs, parent) {
    const node = document.createElementNS(SVG_NS, name);
    for (const key in attrs) {
      if (attrs[key] !== null && attrs[key] !== undefined) {
        node.setAttribute(key, attrs[key]);
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  /** Axis ticks on round numbers (1/2/5 × 10^n) covering [min, max]. */
  function niceTicks(min, max, count) {
    if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
    if (min === max) {
      const pad = Math.abs(min) || 1;
      min -= pad / 2;
      max += pad / 2;
    }
    const raw = (max - min) / Math.max(1, count);
    const magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude)
      .find((s) => s >= raw) || 10 * magnitude;
    const ticks = [];
    for (let t = Math.ceil(min / step) * step; t <= max + step / 1e6; t += step) {
      ticks.push(Math.abs(t) < step / 1e6 ? 0 : t);
    }
    return ticks;
  }

  /** Compact, locale-aware default formatting. */
  function autoFormat(value) {
    if (value === null || value === undefined || !Number.isFinite(value)) return "—";
    const abs = Math.abs(value);
    if (abs >= 10000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (abs >= 100) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (abs >= 1) return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
    return value.toLocaleString(undefined, { maximumFractionDigits: 3 });
  }

  /** A rect with the two data-end corners rounded (square at the baseline). */
  function barPath(x, y, w, h, r) {
    const radius = Math.max(0, Math.min(r, w / 2, h));
    return `M${x} ${y + h} L${x} ${y + radius} Q${x} ${y} ${x + radius} ${y} ` +
      `L${x + w - radius} ${y} Q${x + w} ${y} ${x + w} ${y + radius} ` +
      `L${x + w} ${y + h} Z`;
  }

  /* -------------------------------------------------------------- tooltip */

  /** One tooltip per chart, positioned inside the host and clamped to it. */
  function makeTooltip(host) {
    const node = document.createElement("div");
    node.className = "qx-tip";
    node.hidden = true;
    host.appendChild(node);

    return {
      node,
      hide() { node.hidden = true; },
      /** rows: [{color, label, value}]; title is the category or x position. */
      show(x, y, title, rows) {
        node.replaceChildren();
        const head = document.createElement("div");
        head.className = "qx-tip-title";
        head.textContent = title;
        node.appendChild(head);

        for (const row of rows) {
          const line = document.createElement("div");
          line.className = "qx-tip-row";
          if (row.color) {
            const key = document.createElement("span");
            key.className = "qx-tip-key";
            key.style.background = row.color;
            line.appendChild(key);
          }
          const label = document.createElement("span");
          label.className = "qx-tip-label";
          label.textContent = row.label;
          const value = document.createElement("strong");
          value.textContent = row.value;
          line.append(label, value);
          node.appendChild(line);
        }

        node.hidden = false;
        // Measure after content lands so the clamp uses the real box.
        const box = node.getBoundingClientRect();
        const bounds = host.getBoundingClientRect();
        const left = Math.max(6, Math.min(x + 14, bounds.width - box.width - 6));
        const top = Math.max(6, Math.min(y - box.height - 12, bounds.height - box.height - 6));
        node.style.transform = `translate(${left}px, ${top}px)`;
      },
    };
  }

  /* --------------------------------------------------------------- legend */

  /** Legend as real DOM (not SVG) so it wraps; `shape` mirrors the mark. */
  function renderLegend(host, entries, shape, onToggle, hidden) {
    let box = host.querySelector(".qx-legend");
    if (!entries || entries.length < 2) {
      if (box) box.remove();
      return;
    }
    if (!box) {
      box = document.createElement("div");
      box.className = "qx-legend";
      host.appendChild(box);
    }
    box.replaceChildren();
    for (const entry of entries) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "qx-legend-item";
      item.classList.toggle("is-off", hidden.has(entry.key));
      item.title = onToggle ? `Show or hide ${entry.key}` : entry.key;
      if (!onToggle) item.disabled = true;

      const mark = document.createElement("span");
      mark.className = shape === "line" ? "qx-key-line" : "qx-key-rect";
      mark.style.background = entry.color;
      const text = document.createElement("span");
      text.textContent = entry.key;
      item.append(mark, text);

      if (onToggle) item.addEventListener("click", () => onToggle(entry.key));
      box.appendChild(item);
    }
  }

  /* ----------------------------------------------------------- base chart */

  /**
   * Shared scaffolding: sizing, resize handling, the SVG surface, a tooltip,
   * and the plot frame (grid, axes, axis titles). `draw` gets a context with
   * the scales already built and returns nothing.
   */
  function baseChart(host, spec, draw) {
    host.classList.add("qx-chart");
    host.replaceChildren();

    const surface = document.createElement("div");
    surface.className = "qx-surface";
    host.appendChild(surface);

    const svg = el("svg", { class: "qx-svg" }, surface);
    const tooltip = makeTooltip(surface);
    const state = { spec, hidden: new Set(), view: null };

    function render() {
      const width = Math.max(240, surface.clientWidth);
      const height = Math.max(160, state.spec.height ||
        Math.round(Math.min(420, Math.max(220, width * 0.52))));
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.setAttribute("width", width);
      svg.setAttribute("height", height);
      svg.replaceChildren();
      tooltip.hide();

      const margin = Object.assign(
        { top: 16, right: 20, bottom: 38, left: 62 },
        state.spec.margin,
      );
      const plot = {
        x: margin.left,
        y: margin.top,
        w: Math.max(10, width - margin.left - margin.right),
        h: Math.max(10, height - margin.top - margin.bottom),
      };

      draw({ svg, plot, width, height, tooltip, state, render });
    }

    // ResizeObserver keeps a chart correct inside a card, a modal, or a tab
    // that was hidden when the data first arrived (clientWidth 0 until shown).
    const observer = new ResizeObserver(() => render());
    observer.observe(surface);
    render();

    return {
      element: host,
      update(next) {
        state.spec = next;
        state.view = null;
        render();
      },
      redraw: render,
      destroy() {
        observer.disconnect();
        host.replaceChildren();
      },
    };
  }

  /** Grid, axis rules and axis titles, shared by every cartesian chart. */
  function drawFrame(ctx, opts) {
    const { svg, plot } = ctx;
    const { yTicks, yScale, format, yLabel, xLabel } = opts;

    for (const tick of yTicks) {
      const y = yScale(tick);
      if (y < plot.y - 0.5 || y > plot.y + plot.h + 0.5) continue;
      el("line", {
        x1: plot.x, x2: plot.x + plot.w, y1: y, y2: y,
        stroke: GRID, "stroke-width": 1, "shape-rendering": "crispEdges",
      }, svg);
      const label = el("text", {
        x: plot.x - 9, y: y + 4, "text-anchor": "end",
        class: "qx-tick", fill: INK_MUTED,
      }, svg);
      label.textContent = format(tick);
    }

    el("line", {
      x1: plot.x, x2: plot.x + plot.w,
      y1: plot.y + plot.h, y2: plot.y + plot.h,
      stroke: AXIS, "stroke-width": 1, "shape-rendering": "crispEdges",
    }, svg);

    if (yLabel) {
      const node = el("text", {
        class: "qx-axis-title", fill: INK_SECONDARY,
        transform: `translate(14 ${plot.y + plot.h / 2}) rotate(-90)`,
        "text-anchor": "middle",
      }, svg);
      node.textContent = yLabel;
    }
    if (xLabel) {
      const node = el("text", {
        class: "qx-axis-title", fill: INK_SECONDARY,
        x: plot.x + plot.w / 2, y: ctx.height - 4, "text-anchor": "middle",
      }, svg);
      node.textContent = xLabel;
    }
  }

  /* ----------------------------------------------------------------- bars */

  /**
   * Column chart over categories (one bar per variant).
   *
   * spec: {
   *   data: [{key, value, color?}], yLabel?, format?, height?,
   *   baseline?: key drawn with a reference rule, note?: string
   * }
   */
  function bars(host, spec) {
    return baseChart(host, spec, (ctx) => {
      const { svg, plot, tooltip, state } = ctx;
      const data = (state.spec.data || []).filter((d) => Number.isFinite(d.value));
      const format = state.spec.format || autoFormat;

      if (!data.length) return drawEmpty(ctx, state.spec.emptyText);

      // Columns are read against zero; a bar that doesn't start there lies.
      const maxValue = Math.max(...data.map((d) => d.value), 0);
      const ticks = niceTicks(0, maxValue, 5);
      // Headroom above the tallest bar for its cap label. Gridlines still sit
      // on the round tick values; only the top of the scale is padded.
      const top = Math.max(...ticks, maxValue) * 1.08 || 1;
      const yScale = (v) => plot.y + plot.h - (v / top) * plot.h;

      drawFrame(ctx, {
        yTicks: ticks, yScale, format: state.spec.tickFormat || format,
        yLabel: state.spec.yLabel,
      });

      const band = plot.w / data.length;
      // Cap the mark: the band's leftover is deliberate air, not padding to fill.
      const barW = Math.min(24, band * 0.62);

      data.forEach((d, i) => {
        const color = d.color || hueFor(d.key);
        const cx = plot.x + band * (i + 0.5);
        const y = yScale(d.value);
        const h = plot.y + plot.h - y;

        el("path", {
          d: barPath(cx - barW / 2, y, barW, h, 4),
          fill: color, class: "qx-bar",
        }, svg);

        // Value on the cap: with one bar per category this is the direct label
        // the axis can't give, and it keeps every value readable without hover.
        const cap = el("text", {
          x: cx, y: y - 8, "text-anchor": "middle",
          class: "qx-value", fill: INK,
        }, svg);
        cap.textContent = format(d.value);

        const tick = el("text", {
          x: cx, y: plot.y + plot.h + 16, "text-anchor": "middle",
          class: "qx-cat", fill: INK_SECONDARY,
        }, svg);
        tick.textContent = d.key;

        // Hit target spans the whole band, so the pointer never has to find a
        // 24px column.
        const hit = el("rect", {
          x: plot.x + band * i, y: plot.y, width: band, height: plot.h,
          fill: "transparent", class: "qx-hit", tabindex: "0",
          role: "img", "aria-label": `${d.key}: ${format(d.value)}`,
        }, svg);

        const rows = [{ color, label: state.spec.yLabel || "Value", value: format(d.value) }];
        if (d.note) rows.push({ label: d.note.label, value: d.note.value });
        const show = (event) => {
          const box = svg.getBoundingClientRect();
          const px = event.clientX !== undefined ? event.clientX - box.left : cx;
          tooltip.show(px, y, d.key, rows);
        };
        hit.addEventListener("pointermove", show);
        hit.addEventListener("focus", () => tooltip.show(cx, y, d.key, rows));
        hit.addEventListener("pointerleave", tooltip.hide);
        hit.addEventListener("blur", tooltip.hide);
      });

      renderLegend(host, null);
    });
  }

  /* ---------------------------------------------------------------- lines */

  /**
   * Multi-series line chart over a numeric x (prompt size, sample index).
   *
   * spec: { series: [{key, color?, points:[{x,y}]}], xLabel?, yLabel?,
   *         format?, xFormat?, xTickValues?, height? }
   *
   * Interaction: a crosshair snaps to the nearest x and the tooltip lists
   * every visible series there, so no value needs a direct hit.
   */
  function lines(host, spec) {
    return baseChart(host, spec, (ctx) => {
      const { svg, plot, tooltip, state, render } = ctx;
      const format = state.spec.format || autoFormat;
      const xFormat = state.spec.xFormat || autoFormat;
      const all = state.spec.series || [];
      const series = all.filter((s) => !state.hidden.has(s.key) && s.points.length);

      renderLegend(
        host,
        all.map((s) => ({ key: s.key, color: s.color || hueFor(s.key) })),
        "line",
        (key) => {
          // Hiding a series must never repaint the survivors: hues are bound
          // to the variant, not to its position in the visible list.
          state.hidden.has(key) ? state.hidden.delete(key) : state.hidden.add(key);
          render();
        },
        state.hidden,
      );

      if (!series.length) return drawEmpty(ctx, state.spec.emptyText);

      const xs = series.flatMap((s) => s.points.map((p) => p.x));
      const ys = series.flatMap((s) => s.points.map((p) => p.y));
      const yTicks = niceTicks(0, Math.max(...ys), 5);
      const yTop = Math.max(...yTicks, ...ys) * 1.05 || 1;

      // The x values are the handful of sizes that were actually measured, so
      // they get equal slots. On a linear axis 128 and 512 would collapse
      // against 2048 and hide the comparison the chart exists for.
      const slots = state.spec.xTickValues || [...new Set(xs)].sort((a, b) => a - b);
      const step = plot.w / Math.max(1, slots.length);
      const xScale = (v) => {
        const i = slots.indexOf(v);
        return plot.x + (i < 0 ? plot.w / 2 : step * (i + 0.5));
      };
      const yScale = (v) => plot.y + plot.h - (v / yTop) * plot.h;

      drawFrame(ctx, {
        yTicks, yScale, format: state.spec.tickFormat || format,
        yLabel: state.spec.yLabel, xLabel: state.spec.xLabel,
      });

      const xValues = slots;
      for (const x of xValues) {
        const label = el("text", {
          x: xScale(x), y: plot.y + plot.h + 16, "text-anchor": "middle",
          class: "qx-cat", fill: INK_SECONDARY,
        }, svg);
        label.textContent = xFormat(x);
      }

      for (const s of series) {
        const color = s.color || hueFor(s.key);
        const points = [...s.points].sort((a, b) => a.x - b.x);
        el("path", {
          d: points.map((p, i) => `${i ? "L" : "M"}${xScale(p.x)} ${yScale(p.y)}`).join(" "),
          fill: "none", stroke: color, "stroke-width": 2,
          "stroke-linejoin": "round", "stroke-linecap": "round",
        }, svg);
        for (const p of points) {
          // 2px surface ring keeps a marker legible where series cross.
          el("circle", {
            cx: xScale(p.x), cy: yScale(p.y), r: 4,
            fill: color, stroke: SURFACE, "stroke-width": 2,
          }, svg);
        }
      }

      const crosshair = el("line", {
        y1: plot.y, y2: plot.y + plot.h, stroke: AXIS,
        "stroke-width": 1, visibility: "hidden",
      }, svg);

      const overlay = el("rect", {
        x: plot.x, y: plot.y, width: plot.w, height: plot.h,
        fill: "transparent", class: "qx-hit",
      }, svg);

      overlay.addEventListener("pointermove", (event) => {
        const box = svg.getBoundingClientRect();
        const px = event.clientX - box.left;
        // Snap to the nearest measured x, so the reader aims at a prompt size
        // rather than at a 2px line.
        const nearest = xValues.reduce((best, x) =>
          Math.abs(xScale(x) - px) < Math.abs(xScale(best) - px) ? x : best, xValues[0]);
        crosshair.setAttribute("x1", xScale(nearest));
        crosshair.setAttribute("x2", xScale(nearest));
        crosshair.setAttribute("visibility", "visible");

        const rows = series
          .map((s) => ({ s, point: s.points.find((p) => p.x === nearest) }))
          .filter((r) => r.point)
          .sort((a, b) => b.point.y - a.point.y)
          .map((r) => ({
            color: r.s.color || hueFor(r.s.key),
            label: r.s.key,
            value: format(r.point.y),
          }));
        tooltip.show(xScale(nearest), event.clientY - box.top, xFormat(nearest), rows);
      });
      overlay.addEventListener("pointerleave", () => {
        crosshair.setAttribute("visibility", "hidden");
        tooltip.hide();
      });
    });
  }

  /* -------------------------------------------------------------- scatter */

  /**
   * Scatter with wheel zoom and drag pan — the trade-off plots (size vs
   * quality, throughput vs accuracy) where the interesting structure is a
   * cluster you want to open up.
   *
   * spec: { points:[{x,y,key,color?}], xLabel?, yLabel?, xFormat?, yFormat?,
   *         connect?: bool (draw the frontier in ladder order), height? }
   */
  function scatter(host, spec) {
    return baseChart(host, spec, (ctx) => {
      const { svg, plot, tooltip, state, render } = ctx;
      const points = (state.spec.points || [])
        .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
      const xFormat = state.spec.xFormat || autoFormat;
      const yFormat = state.spec.yFormat || autoFormat;

      if (!points.length) return drawEmpty(ctx, state.spec.emptyText);

      // The view is the zoom/pan state; it survives redraws (resize, tab
      // switch) but resets when the data changes.
      if (!state.view) {
        const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
        const padX = (Math.max(...xs) - Math.min(...xs) || Math.abs(xs[0]) || 1) * 0.12;
        const padY = (Math.max(...ys) - Math.min(...ys) || Math.abs(ys[0]) || 1) * 0.16;
        state.view = {
          x0: Math.min(...xs) - padX, x1: Math.max(...xs) + padX,
          y0: Math.min(...ys) - padY, y1: Math.max(...ys) + padY,
        };
        state.home = { ...state.view };
      }
      const view = state.view;

      const xScale = (v) => plot.x + ((v - view.x0) / (view.x1 - view.x0)) * plot.w;
      const yScale = (v) => plot.y + plot.h - ((v - view.y0) / (view.y1 - view.y0)) * plot.h;
      const xInvert = (px) => view.x0 + ((px - plot.x) / plot.w) * (view.x1 - view.x0);
      const yInvert = (py) => view.y0 + ((plot.y + plot.h - py) / plot.h) * (view.y1 - view.y0);

      const yTicks = niceTicks(view.y0, view.y1, 5);
      drawFrame(ctx, {
        yTicks, yScale, format: state.spec.yTickFormat || yFormat,
        yLabel: state.spec.yLabel, xLabel: state.spec.xLabel,
      });

      // Vertical gridlines too: with two continuous axes, position is the value.
      for (const tick of niceTicks(view.x0, view.x1, 5)) {
        const x = xScale(tick);
        if (x < plot.x || x > plot.x + plot.w) continue;
        el("line", {
          x1: x, x2: x, y1: plot.y, y2: plot.y + plot.h,
          stroke: GRID, "stroke-width": 1, "shape-rendering": "crispEdges",
        }, svg);
        const label = el("text", {
          x, y: plot.y + plot.h + 16, "text-anchor": "middle",
          class: "qx-tick", fill: INK_MUTED,
        }, svg);
        label.textContent = (state.spec.xTickFormat || xFormat)(tick);
      }

      // Clip so a panned point never escapes the plot frame.
      const clipId = `qx-clip-${Math.random().toString(36).slice(2)}`;
      const clip = el("clipPath", { id: clipId }, svg);
      el("rect", { x: plot.x, y: plot.y, width: plot.w, height: plot.h }, clip);
      const layer = el("g", { "clip-path": `url(#${clipId})` }, svg);

      if (state.spec.connect && points.length > 1) {
        el("path", {
          d: points.map((p, i) => `${i ? "L" : "M"}${xScale(p.x)} ${yScale(p.y)}`).join(" "),
          fill: "none", stroke: AXIS, "stroke-width": 2,
          "stroke-linejoin": "round", "stroke-dasharray": null,
        }, layer);
      }

      // Labels are placed above by default, flipped below when that would
      // overprint an already-placed one, and dropped when neither side is
      // free — an unreadable overlap is worse than a label the tooltip and
      // the table still carry.
      const placed = [];
      const collides = (box) => placed.some((other) =>
        Math.abs(box.cx - other.cx) < (box.w + other.w) / 2 + 5 &&
        Math.abs(box.cy - other.cy) < 13);

      for (const p of points) {
        const color = p.color || hueFor(p.key);
        const cx = xScale(p.x), cy = yScale(p.y);
        el("circle", {
          cx, cy, r: 6, fill: color, stroke: SURFACE, "stroke-width": 2,
        }, layer);

        const label = el("text", {
          x: cx, y: cy - 12, "text-anchor": "middle",
          class: "qx-point-label", fill: INK_SECONDARY,
        }, layer);
        label.textContent = p.key;

        // Measure what was actually rendered rather than estimating: at this
        // density a few px of error is the difference between a clean label
        // and two keys printed on top of each other.
        const box = { cx, cy: cy - 12, w: label.getComputedTextLength() };
        if (collides(box)) {
          box.cy = cy + 20;
          label.setAttribute("y", box.cy);
        }
        if (collides(box)) {
          // Neither side is free. The key stays reachable on hover and in the
          // table; an unreadable overlap helps nobody.
          label.remove();
          continue;
        }
        placed.push(box);
      }

      // Nearest-point hover: the pointer only has to be closest, never on the
      // 12px dot.
      const overlay = el("rect", {
        x: plot.x, y: plot.y, width: plot.w, height: plot.h,
        fill: "transparent", class: "qx-hit qx-zoomable",
      }, svg);

      overlay.addEventListener("pointermove", (event) => {
        if (overlay.dataset.panning === "1") return;
        const box = svg.getBoundingClientRect();
        const px = event.clientX - box.left, py = event.clientY - box.top;
        let best = null, bestDistance = Infinity;
        for (const p of points) {
          const d = Math.hypot(xScale(p.x) - px, yScale(p.y) - py);
          if (d < bestDistance) { best = p; bestDistance = d; }
        }
        if (!best || bestDistance > 90) return tooltip.hide();
        tooltip.show(xScale(best.x), yScale(best.y), best.key, [
          { color: best.color || hueFor(best.key), label: state.spec.xLabel || "x", value: xFormat(best.x) },
          { label: state.spec.yLabel || "y", value: yFormat(best.y) },
          ...(best.rows || []),
        ]);
      });
      overlay.addEventListener("pointerleave", tooltip.hide);

      overlay.addEventListener("wheel", (event) => {
        event.preventDefault();
        const box = svg.getBoundingClientRect();
        const ax = xInvert(event.clientX - box.left);
        const ay = yInvert(event.clientY - box.top);
        // Zoom about the cursor: the point under the pointer stays put.
        const k = event.deltaY > 0 ? 1.15 : 1 / 1.15;
        state.view = {
          x0: ax + (view.x0 - ax) * k, x1: ax + (view.x1 - ax) * k,
          y0: ay + (view.y0 - ay) * k, y1: ay + (view.y1 - ay) * k,
        };
        render();
      }, { passive: false });

      let anchor = null;
      overlay.addEventListener("pointerdown", (event) => {
        anchor = { px: event.clientX, py: event.clientY, view: { ...view } };
        overlay.dataset.panning = "1";
        overlay.setPointerCapture(event.pointerId);
        tooltip.hide();
      });
      overlay.addEventListener("pointermove", (event) => {
        if (!anchor) return;
        const dx = (event.clientX - anchor.px) / plot.w * (anchor.view.x1 - anchor.view.x0);
        const dy = (event.clientY - anchor.py) / plot.h * (anchor.view.y1 - anchor.view.y0);
        state.view = {
          x0: anchor.view.x0 - dx, x1: anchor.view.x1 - dx,
          y0: anchor.view.y0 + dy, y1: anchor.view.y1 + dy,
        };
        render();
      });
      const release = (event) => {
        if (!anchor) return;
        anchor = null;
        delete overlay.dataset.panning;
        if (event.pointerId !== undefined && overlay.hasPointerCapture(event.pointerId)) {
          overlay.releasePointerCapture(event.pointerId);
        }
      };
      overlay.addEventListener("pointerup", release);
      overlay.addEventListener("pointercancel", release);
      overlay.addEventListener("dblclick", () => {
        state.view = { ...state.home };
        render();
      });

      // Only advertise the reset once the reader has actually moved the view.
      const moved = state.home && ["x0", "x1", "y0", "y1"]
        .some((k) => Math.abs(view[k] - state.home[k]) > 1e-9);
      let reset = host.querySelector(".qx-reset");
      if (moved && !reset) {
        reset = document.createElement("button");
        reset.type = "button";
        reset.className = "qx-reset";
        reset.textContent = "Reset zoom";
        reset.addEventListener("click", () => {
          state.view = { ...state.home };
          render();
        });
        host.querySelector(".qx-surface").appendChild(reset);
      } else if (!moved && reset) {
        reset.remove();
      }

      renderLegend(host, null);
    });
  }

  /* ---------------------------------------------------------------- empty */

  function drawEmpty(ctx, text) {
    const node = el("text", {
      x: ctx.width / 2, y: ctx.height / 2, "text-anchor": "middle",
      class: "qx-empty-text", fill: INK_MUTED,
    }, ctx.svg);
    node.textContent = text || "No data for this metric yet.";
  }

  global.QX = { bars, lines, scatter, hueFor, VARIANT_HUES, autoFormat, niceTicks };
})(window);
