"""Plot the benchmark/quality summary produced by `quantix run`.

Reads results/processed/summary.csv (see quantix.export's SUMMARY_CSV_FIELDS) and
writes the figure set (PNG + PDF) to results/figures/:

  1. GGUF model size                      7. MMLU accuracy
  2. Peak unified-memory / RSS usage      8. GSM8K exact match
  3. Prompt-processing throughput         9. MMLU vs. size Pareto frontier
  4. Decode throughput                   10. GSM8K vs. size Pareto frontier
  5. TTFT median + P95                   11. MMLU vs. decode speed Pareto frontier
  6. End-to-end latency                  12. Trade-off heatmap vs. the F16 baseline

A summary written by a partial run (`quantix run --phases throughput`, say) has
empty columns for the phases that were skipped; the figures that depend on them
are skipped rather than drawn empty.

Figure definitions and the shared chart style. Orchestration -- which
families to draw, and where -- lives in `render.py`.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter

from ..config import DEFAULT_FIGURES_DIR, DEFAULT_PROCESSED_DIR

# Kept as aliases for callers that imported them from here; render.py owns
# the defaults now, and both resolve against the working directory.
DEFAULT_CSV = DEFAULT_PROCESSED_DIR / "summary.csv"
DEFAULT_OUTDIR = DEFAULT_FIGURES_DIR

# Mirrors quantix.config's display order: GGUFOutType.f16 followed by QuantType's
# real types, from least to most aggressive quantization.
CANONICAL_ORDER = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
# Chart chrome and ink. Deliberately neutral: the only saturated colour on a
# figure is the data itself.
SURFACE = "#FFFFFF"
INK = "#0B0B0B"                   # primary text
INK_SECONDARY = "#52514E"         # axis labels, subtitles
INK_MUTED = "#898781"             # footnotes, tick text
GRID = "#E7E5DF"                  # hairline gridlines, solid
AXIS = "#C3C2BB"                  # baseline / axis rule

# One categorical hue per quantization variant, assigned by the variant's own
# position in CANONICAL_ORDER so a colour always means the same variant - a CSV
# missing a variant leaves every other variant's colour untouched.
#
# Validated as a 7-slot categorical palette on a white surface (OKLab dE x100):
# lightness band PASS, chroma floor PASS, worst adjacent CVD dE 9.1 (protan),
# worst adjacent normal-vision dE 19.6. Aqua/yellow/magenta land below 3:1
# against white, so every mark that wears them is also directly labelled with
# its variant name - identity is never carried by colour alone here.
VARIANT_HUES = {
    "F16":    "#2A78D6",   # blue
    "Q8_0":   "#EB6834",   # orange
    "Q6_K":   "#1BAF7A",   # aqua
    "Q5_K_M": "#EDA100",   # yellow
    "Q4_K_M": "#E87BA4",   # magenta
    "Q3_K_M": "#008300",   # green
    "Q2_K":   "#4A3AA7",   # violet
}
FALLBACK_HUE = "#E34948"           # slot 8 (red), for a variant off the ladder
ALERT = "#B3261E"                   # provenance warnings stamped on a figure

# Diverging pair for the trade-off heatmap: warm/cool poles either side of a
# neutral grey, so the midpoint reads as "no change from baseline".
DIVERGING = ["#184F95", "#2A78D6", "#86B6EF", "#F0EFEC", "#F0A9A9", "#D03B3B", "#8E2020"]

FIG_SIZE = (7.6, 4.8)
BAR_AXES = (0.135, 0.165, 0.805, 0.605)
BAR_AXES_NARROW = (0.135, 0.165, 0.660, 0.605)   # leaves a right column for deltas
LINE_AXES = (0.098, 0.165, 0.700, 0.605)
PARETO_AXES = (0.098, 0.165, 0.865, 0.605)
HEATMAP_AXES = (0.150, 0.215, 0.755, 0.560)

BAR_HEIGHT = 0.60                  # in category units; ~22px tall at this figure size
BAR_ROUNDING_PT = 3.0              # rounded data-end, square at the baseline

# Offsets (in points) a scatter label may take, tried in order until one clears
# every already-placed label, marker and the frontier line.
LABEL_OFFSETS = [(0, 13), (0, -15), (14, 0), (-14, 0),
                 (12, 10), (-12, 10), (12, -12), (-12, -12)]

SOURCE_NOTE = "Source: results/processed/summary.csv"


def set_chart_style() -> None:
    """Configure matplotlib rcParams: system sans, hairline chrome, no dashes."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Roboto", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.labelsize": 9,
        "axes.edgecolor": AXIS,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_SECONDARY,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "legend.labelcolor": INK_SECONDARY,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "grid.color": GRID,
        "grid.linewidth": 0.9,
        "grid.linestyle": "-",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


# ---------------------------------------------------------------------------
# Figure scaffolding
# ---------------------------------------------------------------------------

def _new_figure(title: str, subtitle: str, axes_rect: tuple):
    """Build a figure with a title block and one axes carrying standard chrome."""
    fig = plt.figure(figsize=FIG_SIZE, facecolor=SURFACE)
    fig.text(0.040, 0.945, title, ha="left", va="top", fontsize=13.5,
             fontweight="bold", color=INK)
    fig.text(0.040, 0.878, subtitle, ha="left", va="top", fontsize=8.8,
             color=INK_SECONDARY)

    ax = fig.add_axes(axes_rect)
    ax.set_facecolor(SURFACE)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    return fig, ax


def _standard_spines(ax, *, left: bool = True, bottom: bool = True) -> None:
    """Keep only the axis rules a reader needs; both are hairlines."""
    for name, keep in (("left", left), ("bottom", bottom), ("top", False), ("right", False)):
        ax.spines[name].set_visible(keep)
        if keep:
            ax.spines[name].set_linewidth(1.0)
            ax.spines[name].set_color(AXIS)


# Provenance stamped on every figure, set by main() from the run that produced
# the CSV. A figure gets screenshotted and pasted into a message with no
# surrounding context, so it has to carry its own answer to "measured on what,
# with which build, and was this a smoke test?".
_PROVENANCE_NOTE = ""
_LIMIT_NOTE = ""


def _save(fig, outdir: Path, stem: str, footnote: str) -> None:
    fig.text(0.040, 0.048, footnote, ha="left", va="center", fontsize=7.2, color=INK_MUTED)
    if _PROVENANCE_NOTE:
        fig.text(0.040, 0.020, _PROVENANCE_NOTE, ha="left", va="center",
                 fontsize=6.4, color=INK_MUTED)
    if _LIMIT_NOTE:
        # Deliberately loud: a figure drawn from a capped evaluation must not be
        # mistaken for a full one.
        fig.text(0.960, 0.020, _LIMIT_NOTE, ha="right", va="center",
                 fontsize=6.8, color=ALERT, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)


def _provenance_notes(csv_path: Path) -> tuple[str, str]:
    """Build the provenance stamp for a CSV, from its sidecar or its own columns.

    Prefers the JSON sidecar written alongside the CSV; falls back to the
    provenance columns in the CSV itself, so a summary someone emailed on its
    own still identifies itself. Returns ("", "") for a legacy CSV that carries
    neither, rather than inventing anything.

    Returns:
        (provenance line, limit warning). Either may be empty.
    """
    from ..provenance import read_sidecar

    fields = {}
    sidecar = read_sidecar(csv_path)
    if sidecar:
        run = sidecar.get("run", {})
        params = sidecar.get("params", {})
        fields = {
            "cpu_info": run.get("cpu_info"), "gpu_info": run.get("gpu_info"),
            "backends": run.get("backends"), "commit": run.get("llama_build_commit"),
            "date": (run.get("started_at") or "")[:10],
            "version": run.get("quantix_version"), "limit": params.get("limit"),
        }
    else:
        try:
            with open(csv_path, newline="") as f:
                first = next(csv.DictReader(f), {}) or {}
        except OSError:
            first = {}
        fields = {
            "cpu_info": first.get("cpu_info"), "gpu_info": first.get("gpu_info"),
            "backends": first.get("backends"), "commit": first.get("llama_build_commit"),
            "date": (first.get("run_started_at") or "")[:10],
            "version": first.get("quantix_version"),
            "limit": first.get("eval_limit") or None,
        }

    return _provenance_notes_from_fields(fields)


def _provenance_notes_from_fields(fields: dict) -> tuple[str, str]:
    """Format a provenance stamp from already-extracted fields.

    Shared by the CSV reader above and by render.py, which has the run row from
    the database and needs the identical stamp.
    """
    # llama-bench reports cpu_info as "Accelerate, Apple M5 Pro" and gpu_info as
    # "Apple M5 Pro" on unified-memory Macs, so plain de-duplication would still
    # print the chip twice.
    cpu, gpu = fields.get("cpu_info"), fields.get("gpu_info")
    if cpu and gpu and gpu in cpu:
        machine = cpu
    else:
        machine = " / ".join(dict.fromkeys(part for part in (cpu, gpu) if part))
    parts = []
    if machine:
        parts.append(machine + (f" ({fields['backends']})" if fields["backends"] else ""))
    if fields.get("commit"):
        parts.append(f"llama.cpp {fields['commit']}")
    if fields.get("version"):
        parts.append(f"quantix {fields['version']}")
    if fields.get("date"):
        parts.append(fields["date"])

    limit_note = ""
    if fields.get("limit") not in (None, "", "None"):
        limit_note = f"SMOKE TEST — evals capped at {fields['limit']} example(s)"

    return " · ".join(parts), limit_note


def _units_per_point(fig, axes_rect: tuple, ax) -> tuple[float, float]:
    """Data units spanned by one typographic point, on each axis."""
    width_in, height_in = fig.get_size_inches()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_units = (x1 - x0) / (axes_rect[2] * width_in * 72.0)
    y_units = abs(y1 - y0) / (axes_rect[3] * height_in * 72.0)
    return x_units, y_units


def _rounded_bar(ax, y: float, value: float, height: float, color: str,
                 rx: float, ry: float) -> None:
    """A horizontal bar: square where it meets the baseline, rounded at the tip.

    Drawn as an explicit path rather than a round-capped line so the mark starts
    exactly at zero - a round cap would push ink to the wrong side of the axis.
    """
    top, bottom = y + height / 2.0, y - height / 2.0
    rx = min(rx, abs(value) / 2.0) if value else 0.0
    ry = min(ry, height / 2.0)
    tip = value

    if rx <= 0 or ry <= 0:
        ax.add_patch(Rectangle((0, bottom), value, height, facecolor=color,
                               edgecolor="none", zorder=3))
        return

    vertices = [
        (0, bottom),
        (tip - rx, bottom),
        (tip, bottom), (tip, bottom + ry),     # quadratic corner
        (tip, top - ry),
        (tip, top), (tip - rx, top),           # quadratic corner
        (0, top),
        (0, bottom),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color,
                           edgecolor="none", zorder=3))


def _overlap_area(a, b) -> float:
    dx = min(a.x1, b.x1) - max(a.x0, b.x0)
    dy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return dx * dy if dx > 0 and dy > 0 else 0.0


def _apply_offset(text, dx: float, dy: float) -> None:
    text.xyann = (dx, dy)
    text.set_ha("center" if dx == 0 else ("left" if dx > 0 else "right"))
    text.set_va("center" if dy == 0 else ("bottom" if dy > 0 else "top"))


def _place_point_labels(fig, ax, xs, ys, labels) -> None:
    """Label each point at the first offset that clears everything placed so far.

    Points on a tight frontier collide if every label takes the same fixed
    offset, so each one tries LABEL_OFFSETS in turn and keeps the first that
    overlaps nothing - or, if none is clear, the one that overlaps least.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    placed = []

    for x, y, label in zip(xs, ys, labels):
        text = ax.annotate(label, (x, y), xytext=LABEL_OFFSETS[0],
                           textcoords="offset points", fontsize=8.2,
                           color=INK_SECONDARY, zorder=6)
        best = None
        for dx, dy in LABEL_OFFSETS:
            _apply_offset(text, dx, dy)
            box = text.get_window_extent(renderer).expanded(1.15, 1.45)
            penalty = sum(_overlap_area(box, other) for other in placed)
            inside = (axes_box.containsx(box.x0) and axes_box.containsx(box.x1)
                      and axes_box.containsy(box.y0) and axes_box.containsy(box.y1))
            if not inside:
                penalty += 10_000.0
            if best is None or penalty < best[0]:
                best = (penalty, (dx, dy), box)
            if penalty == 0:
                break
        _apply_offset(text, *best[1])
        placed.append(best[2])


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _load_summary(csv_path: Path) -> list[dict]:
    """Load summary.csv, coercing every field but `variant` to float or None."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            if key == "variant":
                continue
            try:
                number = float(value) if value not in (None, "") else None
            except ValueError:
                number = None
            # A skipped phase leaves the cell empty; an undefined ratio can be
            # written as nan. Both mean "no measurement", so normalize to None.
            row[key] = None if number is None or np.isnan(number) else number
    return rows


def _ordered_rows(rows: list[dict]) -> list[dict]:
    """Order rows by CANONICAL_ORDER, appending any unrecognized variants."""
    by_variant = {row["variant"]: row for row in rows}
    order = [v for v in CANONICAL_ORDER if v in by_variant]
    order += sorted(v for v in by_variant if v not in CANONICAL_ORDER)
    return [by_variant[v] for v in order]


def _variant_colors(variants: list[str]) -> dict[str, str]:
    """Map each variant onto its own fixed hue.

    Keyed by variant name rather than by row order, so hiding or adding a
    variant never repaints the others: F16 is blue in every figure, always.
    """
    return {v: VARIANT_HUES.get(v, FALLBACK_HUE) for v in variants}


def _baseline_row(rows: list[dict]) -> dict:
    return next((row for row in rows if row["variant"] == "F16"), rows[0])


def _with(rows: list[dict], *keys: str) -> list[dict]:
    """The rows that carry a measurement for every one of `keys`."""
    return [row for row in rows if all(row.get(key) is not None for key in keys)]


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def _bar_panel(
    rows: list[dict],
    colors: dict,
    *,
    key: str,
    title: str,
    subtitle: str,
    xlabel: str,
    fmt,
    outdir: Path,
    stem: str,
    footnote: str,
    scale: float = 1.0,
    deltas: list[str] | None = None,
    baseline: float | None = None,
    baseline_label: str = "",
) -> None:
    """Horizontal bars, one per variant, with tip values and an optional baseline."""
    variants = [row["variant"] for row in rows]
    values = [row[key] * scale for row in rows]

    # Deltas live in their own column outside the plot, so the value axis stays
    # tight to the data instead of being padded out to make room for them.
    axes_rect = BAR_AXES_NARROW if deltas else BAR_AXES
    fig, ax = _new_figure(title, subtitle, axes_rect)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_ylim(len(values) - 0.5, -1.15 if baseline is not None else -0.5)

    x_unit, y_unit = _units_per_point(fig, axes_rect, ax)
    for i, (value, variant) in enumerate(zip(values, variants)):
        _rounded_bar(ax, i, value, BAR_HEIGHT, colors[variant],
                     BAR_ROUNDING_PT * x_unit, BAR_ROUNDING_PT * y_unit)
        ax.text(value + 7 * x_unit, i, fmt(value), va="center", ha="left", zorder=5,
                fontsize=9, fontweight="bold", color=INK)
    if deltas:
        for i, delta in enumerate(deltas):
            ax.text(1.035, i, delta, transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=8.2, color=INK_SECONDARY)

    if baseline is not None:
        ax.axvline(baseline, color=INK_MUTED, lw=1.0, zorder=4)
        ax.text(baseline, -0.85, baseline_label, ha="center", va="center", fontsize=7.6,
                color=INK_SECONDARY)

    ax.set_yticks(range(len(variants)), variants)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True, axis="x")
    _standard_spines(ax, left=True, bottom=True)
    _save(fig, outdir, stem, footnote)


def _pareto_frontier_indices(xs, ys, maximize_x: bool, maximize_y: bool) -> list[int]:
    """Indices of the non-dominated (Pareto-optimal) points in (xs, ys)."""
    indices = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        dominated = False
        for j, (x2, y2) in enumerate(zip(xs, ys)):
            if j == i:
                continue
            x_better = x2 >= x if maximize_x else x2 <= x
            y_better = y2 >= y if maximize_y else y2 <= y
            if x_better and y_better and (x2, y2) != (x, y):
                dominated = True
                break
        if not dominated:
            indices.append(i)
    return indices


def _pareto_panel(
    rows: list[dict],
    colors: dict,
    *,
    xkey: str,
    ykey: str,
    xlabel: str,
    ylabel: str,
    title: str,
    subtitle: str,
    outdir: Path,
    stem: str,
    footnote: str,
    maximize_x: bool,
    maximize_y: bool,
) -> None:
    """Scatter of a quality/cost trade-off with its Pareto frontier drawn in.

    Every point is annotated with its variant name, so the seven hues are a
    secondary channel here rather than the only way to tell points apart.
    """
    variants = [row["variant"] for row in rows]
    xs = [row[xkey] for row in rows]
    ys = [row[ykey] * 100 for row in rows]

    fig, ax = _new_figure(title, subtitle, PARETO_AXES)
    x_pad = (max(xs) - min(xs) or max(xs) or 1.0) * 0.14
    y_pad = (max(ys) - min(ys) or max(ys) or 1.0) * 0.18
    ax.set_xlim(min(xs) - x_pad, max(xs) + x_pad * 1.5)
    ax.set_ylim(min(ys) - y_pad, max(ys) + y_pad)

    frontier = set(_pareto_frontier_indices(xs, ys, maximize_x, maximize_y))
    frontier_points = sorted(((xs[i], ys[i]) for i in frontier), key=lambda p: p[0])
    ax.plot(*zip(*frontier_points), color=AXIS, lw=1.5, zorder=2)

    for i, (x, y, variant) in enumerate(zip(xs, ys, variants)):
        if i in frontier:
            ax.plot(x, y, "o", ms=11, color=colors[variant], mec=SURFACE, mew=2, zorder=4)
        else:
            ax.plot(x, y, "o", ms=9, color=SURFACE, mec=colors[variant], mew=2.2, zorder=4)

    handles = [
        Line2D([], [], marker="o", ls="", ms=9, color=INK_MUTED, mec=SURFACE, mew=2,
               label="Pareto-optimal"),
        Line2D([], [], marker="o", ls="", ms=8, color=SURFACE, mec=INK_MUTED, mew=2.2,
               label="Dominated"),
    ]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.4, borderpad=0.2)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True)
    _standard_spines(ax)
    _place_point_labels(fig, ax, xs, ys, variants)
    _save(fig, outdir, stem, footnote)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig01_model_size(rows, colors, outdir):
    data = _with(rows, "size_mb")
    if not data:
        return None
    deltas = ([f"{row['compression_ratio']:.2f}x smaller" for row in data]
              if all(row.get("compression_ratio") for row in data) else None)
    _bar_panel(data, colors, key="size_mb",
               title="GGUF model size",
               subtitle="On-disk size of each quantized model · lower is better",
               xlabel="Model size (MB)", fmt=lambda v: f"{v:,.0f} MB",
               outdir=outdir, stem="fig01_model_size", deltas=deltas,
               footnote=f"{SOURCE_NOTE} · compression ratio is relative to F16")
    return "fig01_model_size"


def fig02_peak_memory(rows, colors, outdir):
    data = _with(rows, "peak_rss_mb")
    if not data:
        return None
    _bar_panel(data, colors, key="peak_rss_mb",
               title="Peak memory usage",
               subtitle="Peak resident set size of llama-server while serving · lower is better",
               xlabel="Peak RSS (MB)", fmt=lambda v: f"{v:,.0f} MB",
               outdir=outdir, stem="fig02_peak_memory",
               footnote=f"{SOURCE_NOTE} · sampled at 10 Hz across the latency run")
    return "fig02_peak_memory"


def fig03_prompt_throughput(rows, colors, outdir):
    prompt_sizes = [128, 512, 2048]
    keys = ["pp128_tps", "pp512_tps", "pp2048_tps"]
    data = _with(rows, *keys)
    if not data:
        return None

    fig, ax = _new_figure(
        "Prompt-processing throughput",
        "Prefill speed at each tested prompt length · higher is better",
        LINE_AXES,
    )
    series = []
    for row in data:
        values = [row[key] for key in keys]
        line, = ax.plot(prompt_sizes, values, marker="o", ms=8, mec=SURFACE, mew=2,
                        color=colors[row["variant"]], label=row["variant"], zorder=3)
        series.append((values[-1], line))

    # Legend ordered like the lines themselves, so matching needs no hunting.
    ordered = [line for _, line in sorted(series, key=lambda s: s[0], reverse=True)]
    ax.legend(handles=ordered, loc="center left", bbox_to_anchor=(1.02, 0.5),
              handletextpad=0.6, labelspacing=0.7)

    ax.set_xscale("log", base=2)
    ax.set_xticks(prompt_sizes, [f"{s:,}" for s in prompt_sizes])
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Throughput (tokens/s)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True)
    _standard_spines(ax)
    _save(fig, outdir, "fig03_prompt_throughput",
          f"{SOURCE_NOTE} · llama-bench, {len(data)} variants, 10 repetitions per point")
    return "fig03_prompt_throughput"


def fig04_decode_throughput(rows, colors, outdir):
    data = _with(rows, "tg128_tps")
    if not data:
        return None
    baseline = _baseline_row(data)["tg128_tps"]
    deltas = [f"{row['tg128_tps'] / baseline:.2f}x faster" if row["variant"] != "F16"
              else "baseline" for row in data]
    _bar_panel(data, colors, key="tg128_tps",
               title="Decode throughput",
               subtitle="Token generation speed at 128 output tokens · higher is better",
               xlabel="Throughput (tokens/s)", fmt=lambda v: f"{v:,.1f} tok/s",
               outdir=outdir, stem="fig04_decode_throughput", deltas=deltas,
               footnote=f"{SOURCE_NOTE} · llama-bench -n 128")
    return "fig04_decode_throughput"


def fig05_ttft_latency(rows, colors, outdir):
    data = _with(rows, "ttft_median_ms", "ttft_p95_ms")
    if not data:
        return None
    variants = [row["variant"] for row in data]
    medians = [row["ttft_median_ms"] for row in data]
    p95s = [row["ttft_p95_ms"] for row in data]

    fig, ax = _new_figure(
        "Time to first token",
        "Median to P95 spread per variant · lower and tighter is better",
        BAR_AXES,
    )
    ax.set_xlim(0, max(p95s) * 1.24)
    ax.set_ylim(len(variants) - 0.5, -0.6)
    x_unit, _ = _units_per_point(fig, BAR_AXES, ax)

    for i, (variant, median, p95) in enumerate(zip(variants, medians, p95s)):
        color = colors[variant]
        ax.plot([median, p95], [i, i], color=color, lw=4, alpha=0.35,
                solid_capstyle="round", zorder=2)
        ax.plot(median, i, "o", ms=10, color=color, mec=SURFACE, mew=2, zorder=4)
        ax.plot(p95, i, "o", ms=10, color=SURFACE, mec=color, mew=2.4, zorder=4)
        ax.text(median - 9 * x_unit, i, f"{median:,.0f}", va="center", ha="right",
                fontsize=8.2, color=INK_SECONDARY)
        ax.text(p95 + 9 * x_unit, i, f"{p95:,.0f} ms", va="center", ha="left",
                fontsize=9, fontweight="bold", color=INK)

    handles = [
        Line2D([], [], marker="o", ls="", ms=9, color=INK_MUTED, mec=SURFACE, mew=2,
               label="Median"),
        Line2D([], [], marker="o", ls="", ms=9, color=SURFACE, mec=INK_MUTED, mew=2.4,
               label="P95"),
    ]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.4, borderpad=0.2)

    ax.set_yticks(range(len(variants)), variants)
    ax.set_xlabel("Time to first token (ms)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True, axis="x")
    _standard_spines(ax)
    _save(fig, outdir, "fig05_ttft_latency",
          f"{SOURCE_NOTE} · streaming /completion, 128 output tokens")
    return "fig05_ttft_latency"


def fig06_e2e_latency(rows, colors, outdir):
    data = _with(rows, "e2e_median_ms")
    if not data:
        return None
    _bar_panel(data, colors, key="e2e_median_ms",
               title="End-to-end latency",
               subtitle="Median wall-clock time for a full 128-token completion · lower is better",
               xlabel="End-to-end latency (ms)", fmt=lambda v: f"{v:,.0f} ms",
               outdir=outdir, stem="fig06_e2e_latency",
               footnote=f"{SOURCE_NOTE} · median over the latency run")
    return "fig06_e2e_latency"


def fig07_mmlu_accuracy(rows, colors, outdir):
    data = _with(rows, "mmlu_acc")
    if not data:
        return None
    baseline = _baseline_row(data)["mmlu_acc"] * 100
    deltas = [f"{(row['mmlu_acc'] * 100) - baseline:+.1f} pts" if row["variant"] != "F16"
              else "baseline" for row in data]
    _bar_panel(data, colors, key="mmlu_acc", scale=100,
               title="MMLU accuracy",
               subtitle="Generative MMLU across all 57 subjects · higher is better",
               xlabel="Accuracy (%)", fmt=lambda v: f"{v:.1f}%",
               outdir=outdir, stem="fig07_mmlu_accuracy", deltas=deltas,
               baseline=baseline, baseline_label=f"F16 baseline · {baseline:.1f}%",
               footnote=f"{SOURCE_NOTE} · lm-evaluation-harness mmlu_generative, exact match")
    return "fig07_mmlu_accuracy"


def fig08_gsm8k_exact_match(rows, colors, outdir):
    data = _with(rows, "gsm8k_em")
    if not data or max(row["gsm8k_em"] for row in data) == 0:
        return None
    baseline = _baseline_row(data)["gsm8k_em"] * 100
    deltas = [f"{(row['gsm8k_em'] * 100) - baseline:+.1f} pts" if row["variant"] != "F16"
              else "baseline" for row in data]
    _bar_panel(data, colors, key="gsm8k_em", scale=100,
               title="GSM8K exact match",
               subtitle="5-shot grade-school math, flexible-extract scoring · higher is better",
               xlabel="Exact match (%)", fmt=lambda v: f"{v:.1f}%",
               outdir=outdir, stem="fig08_gsm8k_exact_match", deltas=deltas,
               baseline=baseline, baseline_label=f"F16 baseline · {baseline:.1f}%",
               footnote=f"{SOURCE_NOTE} · lm-evaluation-harness gsm8k")
    return "fig08_gsm8k_exact_match"


def fig09_pareto_mmlu_vs_size(rows, colors, outdir):
    data = _with(rows, "size_mb", "mmlu_acc")
    if len(data) < 2:
        return None
    _pareto_panel(data, colors, xkey="size_mb", ykey="mmlu_acc",
                  xlabel="Model size (MB)", ylabel="MMLU accuracy (%)",
                  title="MMLU accuracy vs. model size",
                  subtitle="Quality per megabyte · up and to the left is better",
                  outdir=outdir, stem="fig09_pareto_mmlu_vs_size",
                  maximize_x=False, maximize_y=True,
                  footnote=f"{SOURCE_NOTE} · frontier joins the non-dominated variants")
    return "fig09_pareto_mmlu_vs_size"


def fig10_pareto_gsm8k_vs_size(rows, colors, outdir):
    data = _with(rows, "size_mb", "gsm8k_em")
    if len(data) < 2 or max(row["gsm8k_em"] for row in data) == 0:
        return None
    _pareto_panel(data, colors, xkey="size_mb", ykey="gsm8k_em",
                  xlabel="Model size (MB)", ylabel="GSM8K exact match (%)",
                  title="GSM8K exact match vs. model size",
                  subtitle="Reasoning quality per megabyte · up and to the left is better",
                  outdir=outdir, stem="fig10_pareto_gsm8k_vs_size",
                  maximize_x=False, maximize_y=True,
                  footnote=f"{SOURCE_NOTE} · frontier joins the non-dominated variants")
    return "fig10_pareto_gsm8k_vs_size"


def fig11_pareto_mmlu_vs_decode_speed(rows, colors, outdir):
    data = _with(rows, "tg128_tps", "mmlu_acc")
    if len(data) < 2:
        return None
    _pareto_panel(data, colors, xkey="tg128_tps", ykey="mmlu_acc",
                  xlabel="Decode throughput (tokens/s)", ylabel="MMLU accuracy (%)",
                  title="MMLU accuracy vs. decode speed",
                  subtitle="Quality per token per second · up and to the right is better",
                  outdir=outdir, stem="fig11_pareto_mmlu_vs_decode_speed",
                  maximize_x=True, maximize_y=True,
                  footnote=f"{SOURCE_NOTE} · frontier joins the non-dominated variants")
    return "fig11_pareto_mmlu_vs_decode_speed"


# (column, label, higher_is_better) for the trade-off heatmap, cost first.
HEATMAP_METRICS = [
    ("size_mb", "Size", False),
    ("peak_rss_mb", "Peak RSS", False),
    ("ttft_median_ms", "TTFT p50", False),
    ("e2e_median_ms", "E2E p50", False),
    ("pp512_tps", "Prefill", True),
    ("tg128_tps", "Decode", True),
    ("mmlu_acc", "MMLU", True),
    ("gsm8k_em", "GSM8K", True),
]


def fig12_tradeoff_heatmap(rows, colors, outdir):
    """Every metric at once, as percent change from F16, signed so blue = better.

    The eleven other figures each answer one question; this one is the overview
    a reader wants first - which variant gives up the least for what it saves.
    """
    baseline = _baseline_row(rows)
    data = [row for row in rows if row["variant"] != baseline["variant"]]
    metrics = [
        (key, label, higher_better)
        for key, label, higher_better in HEATMAP_METRICS
        if baseline.get(key) and any(row.get(key) is not None for row in data)
    ]
    if not data or not metrics:
        return None

    # Percent change from the baseline, flipped where lower is better, so a
    # positive number always means "this variant did better here".
    matrix = np.full((len(data), len(metrics)), np.nan)
    for i, row in enumerate(data):
        for j, (key, _label, higher_better) in enumerate(metrics):
            if row.get(key) is None:
                continue
            change = (row[key] - baseline[key]) / baseline[key] * 100.0
            matrix[i, j] = change if higher_better else -change

    # One outlier (decode speed more than doubles) would flatten every other
    # cell to near-white on a full-range scale, so the ramp saturates at the
    # 80th percentile instead. Nothing is hidden: each cell prints its number.
    magnitudes = np.abs(matrix[~np.isnan(matrix)])
    limit = float(np.percentile(magnitudes, 80)) if magnitudes.size else 1.0
    limit = max(limit, 5.0)
    ramp = LinearSegmentedColormap.from_list("quantix_div", list(reversed(DIVERGING)))
    ramp.set_bad(SURFACE)

    fig, ax = _new_figure(
        "Trade-off vs. the F16 baseline",
        "Percent change per metric, signed so positive always means better",
        HEATMAP_AXES,
    )
    image = ax.imshow(matrix, cmap=ramp, vmin=-limit, vmax=limit, aspect="auto")

    for i in range(len(data)):
        for j in range(len(metrics)):
            if np.isnan(matrix[i, j]):
                continue
            # Ink inside a filled cell is chosen by the fill's luminance, the one
            # place text is allowed to sit on a data colour.
            position = np.clip((matrix[i, j] + limit) / (2 * limit), 0.0, 1.0)
            red, green, blue = to_rgb(ramp(position))
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            ax.text(j, i, f"{matrix[i, j]:+.0f}%", ha="center", va="center", fontsize=8.4,
                    color=INK if luminance > 0.55 else SURFACE)

    ax.set_xticks(range(len(metrics)), [label for _key, label, _hb in metrics])
    ax.set_yticks(range(len(data)), [row["variant"] for row in data])
    ax.set_xticks(np.arange(len(metrics) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(data) + 1) - 0.5, minor=True)
    # A 2px surface gap does the separating between cells; no cell borders.
    ax.grid(which="minor", color=SURFACE, linewidth=2.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    _standard_spines(ax, left=False, bottom=False)

    bar = fig.colorbar(image, ax=ax, fraction=0.032, pad=0.025, extend="both")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8, colors=INK_MUTED)
    bar.ax.set_title("better", fontsize=7.6, color=INK_SECONDARY, pad=6)
    bar.ax.set_xlabel("worse", fontsize=7.6, color=INK_SECONDARY, labelpad=6)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))

    _save(fig, outdir, "fig12_tradeoff_heatmap",
          f"{SOURCE_NOTE} · baseline {baseline['variant']} · colour saturates beyond "
          f"±{limit:.0f}%; every cell prints its own value")
    return "fig12_tradeoff_heatmap"



def fig13_perplexity(rows, colors, outdir):
    """Perplexity on the calibration corpus — the direct measure of damage."""
    data = _with(rows, "ppl")
    if not data:
        return None
    baseline = _baseline_row(data)["ppl"]
    deltas = [f"{(row['ppl'] / baseline - 1) * 100:+.1f}%" if row["variant"] != "F16"
              else "baseline" for row in data]
    _bar_panel(data, colors, key="ppl",
               title="Perplexity",
               subtitle="Loss on the calibration corpus · lower is better",
               xlabel="Perplexity", fmt=lambda v: f"{v:.3f}",
               outdir=outdir, stem="fig13_perplexity", deltas=deltas,
               baseline=baseline, baseline_label=f"F16 baseline · {baseline:.3f}",
               footnote=f"{SOURCE_NOTE} · llama-perplexity on a fixed corpus; "
                        "comparable only across runs using the same text")
    return "fig13_perplexity"


def fig14_kl_divergence(rows, colors, outdir):
    """Mean KL divergence per variant, with the tail of the distribution drawn in.

    The mean alone hides the failure mode that matters: a variant can be
    faithful on most tokens and badly wrong on a few. The whisker spans the
    median to the 99th percentile, and the caret marks the maximum.
    """
    data = _with(rows, "kld_mean")
    if not data:
        return None

    variants = [row["variant"] for row in data]

    fig, ax = _new_figure(
        "KL divergence from the full-precision baseline",
        "Mean divergence per token, with median-to-99th-percentile spread · lower is better",
        BAR_AXES,
    )

    # Divergence spans several orders of magnitude between a Q8_0 and a Q2_K, so
    # a linear axis would collapse everything but the worst variant onto zero.
    # The lower bound is a floor rather than the smallest value, because a
    # near-lossless variant's median can be arbitrarily close to it.
    spread = [row[key] for row in data
              for key in ("kld_median", "kld_mean", "kld_p99", "kld_max")
              if row.get(key) is not None and row[key] > 0]
    ax.set_xscale("log")
    ax.set_xlim(min(spread) * 0.35, max(spread) * 3.2)
    # Match _bar_panel's row geometry so this reads as part of the same set.
    ax.set_ylim(len(data) - 0.5, -0.5)

    for i, row in enumerate(data):
        low, high = row.get("kld_median"), row.get("kld_p99")
        if low is not None and high is not None and low > 0:
            ax.plot([low, high], [i, i], color=AXIS, lw=1.4, zorder=2,
                    solid_capstyle="butt")
        peak = row.get("kld_max")
        if peak is not None and peak > 0:
            ax.plot(peak, i, marker="|", ms=9, color=INK_MUTED, zorder=3)
        ax.plot(row["kld_mean"], i, "o", ms=10, color=colors[row["variant"]],
                mec=SURFACE, mew=2, zorder=4)
        ax.text(row["kld_mean"], i - 0.30, f"{row['kld_mean']:.4f}", ha="center",
                va="bottom", fontsize=8.4, fontweight="bold", color=INK)

    ax.set_yticks(range(len(variants)), variants)
    ax.set_xlabel("KL divergence (nats, log scale)")
    ax.grid(True, axis="x")
    _standard_spines(ax, left=True, bottom=True)

    handles = [
        Line2D([], [], marker="o", ls="", ms=8, color=INK_MUTED, mec=SURFACE, mew=2,
               label="mean"),
        Line2D([], [], color=AXIS, lw=1.4, label="median to 99th pct"),
        Line2D([], [], marker="|", ls="", ms=9, color=INK_MUTED, label="maximum"),
    ]
    # Above the plot rather than inside it: with few variants the rows are far
    # apart and any in-axes corner lands on top of one.
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.005),
              ncol=3, frameon=False, fontsize=8.2, labelcolor=INK,
              handlelength=1.4, columnspacing=1.6)

    _save(fig, outdir, "fig14_kl_divergence",
          f"{SOURCE_NOTE} · llama-perplexity --kl-divergence against this model's own baseline")
    return "fig14_kl_divergence"


def fig15_top1_agreement(rows, colors, outdir):
    """How often the quantized model still picks the baseline's top token."""
    data = _with(rows, "top1_agreement")
    if not data:
        return None
    _bar_panel(data, colors, key="top1_agreement", scale=100,
               title="Top-1 token agreement",
               subtitle="Share of tokens where the variant's most likely token matches "
                        "the baseline's · higher is better",
               xlabel="Agreement (%)", fmt=lambda v: f"{v:.1f}%",
               outdir=outdir, stem="fig15_top1_agreement",
               baseline=100.0, baseline_label="perfect agreement",
               footnote=f"{SOURCE_NOTE} · llama-perplexity 'Same top p'")
    return "fig15_top1_agreement"


def fig16_pareto_kld_vs_size(rows, colors, outdir):
    """Divergence against file size — the trade with a sensitive quality axis.

    The same shape as the MMLU Pareto, but KL divergence resolves differences
    between adjacent quantizations that a task score cannot.
    """
    data = _with(rows, "kld_mean", "size_mb")
    if len(data) < 2:
        return None
    _pareto_panel(data, colors, xkey="size_mb", ykey="kld_mean",
                  xlabel="GGUF size (MB)", ylabel="Mean KL divergence (nats)",
                  title="Divergence vs. size",
                  subtitle="Lower and further left is better; the frontier is what to pick from.",
                  outdir=outdir, stem="fig16_pareto_kld_vs_size",
                  footnote=f"{SOURCE_NOTE} · filled markers are Pareto-optimal",
                  maximize_x=False, maximize_y=False)
    return "fig16_pareto_kld_vs_size"


FIGURES = [
    fig01_model_size,
    fig02_peak_memory,
    fig03_prompt_throughput,
    fig04_decode_throughput,
    fig05_ttft_latency,
    fig06_e2e_latency,
    fig07_mmlu_accuracy,
    fig08_gsm8k_exact_match,
    fig09_pareto_mmlu_vs_size,
    fig10_pareto_gsm8k_vs_size,
    fig11_pareto_mmlu_vs_decode_speed,
    fig12_tradeoff_heatmap,
    fig13_perplexity,
    fig14_kl_divergence,
    fig15_top1_agreement,
    fig16_pareto_kld_vs_size,
]


def render_family(rows: list[dict], outdir: Path) -> list[str]:
    """Draw the per-family figure set for one model's summary rows.

    Args:
        rows: Exported summary rows for a single family, any order.
        outdir: Directory to write into; created if missing.

    Returns:
        The stems written. A figure whose columns are all empty (a phase the
        run skipped) is skipped rather than drawn blank.
    """
    ordered = _ordered_rows(rows)
    colors = _variant_colors([row["variant"] for row in ordered])
    outdir.mkdir(parents=True, exist_ok=True)
    set_chart_style()
    drawn = [stem for stem in (make(ordered, colors, outdir) for make in FIGURES) if stem]

    # Remove figures this run cannot support but an earlier one left behind.
    # Without this, a throughput-only run leaves last week's MMLU chart sitting
    # in the same directory looking current — the provenance stamp would say
    # otherwise, but only to someone who reads it.
    _discard_stale(outdir, keep=set(drawn))
    return drawn


def _discard_stale(outdir: Path, keep: set[str]) -> None:
    """Delete figures Quantix produces whose data is absent from this render.

    Scoped to the stems in FIGURES, so nothing the user put in the directory is
    touched. Each figure function is named for the stem it writes, which is what
    makes a *skipped* figure's filename knowable at all.
    """
    for make in FIGURES:
        stem = make.__name__
        if stem in keep:
            continue
        for suffix in (".png", ".pdf"):
            outdir.joinpath(stem + suffix).unlink(missing_ok=True)


