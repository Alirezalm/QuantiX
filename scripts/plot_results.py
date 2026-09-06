"""Plot the benchmark/quality summary produced by `quantix run`.

Reads results/processed/summary.csv (see quantix.py's SUMMARY_CSV_FIELDS) and
writes eleven Material 3 styled figures (PNG + PDF) to results/figures/:

  1. GGUF model size                      7. MMLU accuracy
  2. Peak unified-memory / RSS usage      8. GSM8K exact match
  3. Prompt-processing throughput         9. MMLU vs. size Pareto frontier
  4. Decode throughput                   10. GSM8K vs. size Pareto frontier
  5. TTFT median + P95                   11. MMLU vs. decode speed Pareto frontier
  6. End-to-end latency

Usage:
    python scripts/plot_results.py [--csv PATH] [--outdir DIR]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CSV = PROJECT_ROOT / "results" / "processed" / "summary.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "results" / "figures"

# Mirrors quantix.py's display order: GGUFOutType.f16 followed by QuantType's
# real types, from least to most aggressive quantization.
CANONICAL_ORDER = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]

# Material 3 baseline light scheme; role names are the M3 spec's own.
PAGE = "#F1ECF5"                  # surfaceContainer
CARD = "#FFFBFE"                  # surface
ON_SURFACE = "#1D1B20"
ON_SURFACE_VARIANT = "#49454F"
OUTLINE = "#79747E"
GRID = "#E7E0EC"                  # surfaceContainerHigh, used as the hairline grid
PRIMARY = "#6750A4"
PRIMARY_CONTAINER = "#EADDFF"
ON_PRIMARY_CONTAINER = "#21005D"

# Quantization tiers are ordered (16-bit down to 2-bit), so they take a one-hue
# ordinal ramp rather than categorical hues: Material 3's primary tonal palette,
# tones 10 through 70. Validated as an ordinal ramp against the CARD surface -
# monotone lightness, adjacent dL >= 0.06, light end 2.23:1, 10 deg hue spread.
VARIANT_RAMP = ["#21005D", "#381E72", "#4F378B", "#6750A4", "#7F67BE", "#9A82DB", "#B69DF8"]

FIG_SIZE = (7.2, 4.8)
CARD_INSET = 0.13                 # inches of page showing around the card
BAR_AXES = (0.150, 0.150, 0.790, 0.630)
BAR_AXES_NARROW = (0.150, 0.150, 0.655, 0.630)   # leaves a right column for deltas
LINE_AXES = (0.100, 0.150, 0.700, 0.630)
PARETO_AXES = (0.098, 0.150, 0.870, 0.630)
BAR_THICKNESS_PT = 15.0

# Offsets (in points) a scatter label may take, tried in order until one clears
# every already-placed label, marker and the frontier line.
LABEL_OFFSETS = [(0, 13), (0, -15), (14, 0), (-14, 0),
                 (12, 10), (-12, 10), (12, -12), (-12, -12)]

SOURCE_NOTE = "Source: results/processed/summary.csv"


def set_material_style() -> None:
    """Configure matplotlib rcParams to Material 3 typography and chrome."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Roboto", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": ON_SURFACE,
        "axes.labelcolor": ON_SURFACE_VARIANT,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
        "xtick.color": ON_SURFACE_VARIANT,
        "ytick.color": ON_SURFACE_VARIANT,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "legend.labelcolor": ON_SURFACE_VARIANT,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "standard",
        "pdf.fonttype": 42,
    })


def _new_figure(title: str, subtitle: str, axes_rect: tuple):
    """Build a Material card figure with a title block and one bare axes."""
    fig = plt.figure(figsize=FIG_SIZE, facecolor=PAGE)
    width, height = FIG_SIZE
    card = FancyBboxPatch(
        (CARD_INSET, CARD_INSET),
        width - 2 * CARD_INSET,
        height - 2 * CARD_INSET,
        boxstyle="round,pad=0,rounding_size=0.17",
        transform=fig.dpi_scale_trans,
        facecolor=CARD,
        edgecolor="none",
        zorder=0,
    )
    card.set_path_effects([
        path_effects.withSimplePatchShadow(offset=(1.4, -1.8), shadow_rgbFace=ON_SURFACE,
                                           alpha=0.13, rho=1.0)
    ])
    fig.add_artist(card)

    fig.text(0.062, 0.943, title, ha="left", va="top", fontsize=13.5,
             fontweight="semibold", color=ON_SURFACE)
    fig.text(0.062, 0.878, subtitle, ha="left", va="top", fontsize=8.8,
             color=ON_SURFACE_VARIANT)

    ax = fig.add_axes(axes_rect)
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, outdir: Path, stem: str, footnote: str) -> None:
    fig.text(0.062, 0.055, footnote, ha="left", va="center", fontsize=7.2, color=OUTLINE)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", facecolor=fig.get_facecolor())
    plt.close(fig)


def _data_units_per_point(fig, axes_rect: tuple, ax) -> float:
    """Horizontal data units spanned by one typographic point on this axes."""
    x0, x1 = ax.get_xlim()
    axes_width_pt = axes_rect[2] * fig.get_size_inches()[0] * 72.0
    return (x1 - x0) / axes_width_pt


def _halo(width: float = 2.8) -> list:
    """A surface-colored stroke that keeps a label readable over marks and rules."""
    return [path_effects.withStroke(linewidth=width, foreground=CARD)]


def _overlap_area(a: Bbox, b: Bbox) -> float:
    dx = min(a.x1, b.x1) - max(a.x0, b.x0)
    dy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return dx * dy if dx > 0 and dy > 0 else 0.0


def _apply_offset(text, dx: float, dy: float) -> None:
    text.xyann = (dx, dy)
    text.set_ha("center" if dx == 0 else ("left" if dx > 0 else "right"))
    text.set_va("center" if dy == 0 else ("bottom" if dy > 0 else "top"))


def _place_point_labels(fig, ax, xs, ys, labels, obstacles: list) -> None:
    """Label each point at the first offset that clears everything placed so far.

    Points on a tight frontier collide if every label takes the same fixed
    offset, so each one tries LABEL_OFFSETS in turn and keeps the first that
    overlaps nothing - or, if none is clear, the one that overlaps least.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    placed = list(obstacles)

    for x, y, label in zip(xs, ys, labels):
        text = ax.annotate(label, (x, y), textcoords="offset points", fontsize=8.2,
                           color=ON_SURFACE_VARIANT, zorder=6)
        text.set_path_effects(_halo())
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


def _load_summary(csv_path: Path) -> list[dict]:
    """Load summary.csv, coercing every field but `variant` to float."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            if key != "variant":
                row[key] = float(value) if value not in (None, "") else None
    return rows


def _ordered_rows(rows: list[dict]) -> list[dict]:
    """Order rows by CANONICAL_ORDER, appending any unrecognized variants."""
    by_variant = {row["variant"]: row for row in rows}
    order = [v for v in CANONICAL_ORDER if v in by_variant]
    order += sorted(v for v in by_variant if v not in CANONICAL_ORDER)
    return [by_variant[v] for v in order]


def _variant_colors(variants: list[str]) -> dict[str, tuple]:
    """Map each variant onto the ordinal ramp, densest precision darkest.

    One consistent color per variant across all eleven figures lets a reader
    track a quantization level from one plot to the next.
    """
    ramp = LinearSegmentedColormap.from_list("m3_tonal", VARIANT_RAMP)
    steps = np.linspace(0, 1, len(variants)) if len(variants) > 1 else [0.0]
    return {v: ramp(step) for v, step in zip(variants, steps)}


def _baseline_row(rows: list[dict]) -> dict:
    return next((row for row in rows if row["variant"] == "F16"), rows[0])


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
    """Horizontal bars with rounded data-ends, tip values and an optional baseline."""
    variants = [row["variant"] for row in rows]
    values = [row[key] * scale for row in rows]

    # Deltas live in their own column outside the plot, so the value axis stays
    # tight to the data instead of being padded out to make room for them.
    axes_rect = BAR_AXES_NARROW if deltas else BAR_AXES
    fig, ax = _new_figure(title, subtitle, axes_rect)
    ax.set_xlim(0, max(values) * 1.20)
    ax.set_ylim(len(values) - 0.45, -1.25 if baseline is not None else -0.65)

    unit = _data_units_per_point(fig, axes_rect, ax)
    cap = (BAR_THICKNESS_PT / 2.0) * unit
    for i, (value, variant) in enumerate(zip(values, variants)):
        ax.plot([0.0, max(value - cap, 0.0)], [i, i], color=colors[variant],
                lw=BAR_THICKNESS_PT, solid_capstyle="round", zorder=3)
        ax.text(value + 9 * unit, i, fmt(value), va="center", ha="left", zorder=5,
                fontsize=9, fontweight="bold", color=ON_SURFACE, path_effects=_halo())
    if deltas:
        for i, delta in enumerate(deltas):
            ax.text(1.035, i, delta, transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=8.2, color=ON_SURFACE_VARIANT)

    if baseline is not None:
        ax.axvline(baseline, color=PRIMARY, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.text(baseline, -0.92, baseline_label, ha="center", va="center", fontsize=7.6,
                color=ON_PRIMARY_CONTAINER,
                bbox=dict(boxstyle="round,pad=0.45", facecolor=PRIMARY_CONTAINER,
                          edgecolor="none"))

    ax.set_yticks(range(len(variants)), variants)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True, axis="x", color=GRID, lw=0.9)
    ax.axvline(0, color=GRID, lw=1.2, zorder=2)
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
    """Scatter of a quality/cost trade-off with its Pareto frontier drawn in."""
    variants = [row["variant"] for row in rows]
    xs = [row[xkey] for row in rows]
    ys = [row[ykey] * 100 for row in rows]

    fig, ax = _new_figure(title, subtitle, PARETO_AXES)
    x_pad = (max(xs) - min(xs)) * 0.14
    y_pad = (max(ys) - min(ys)) * 0.16
    ax.set_xlim(min(xs) - x_pad, max(xs) + x_pad * 1.5)
    ax.set_ylim(min(ys) - y_pad, max(ys) + y_pad)

    frontier = set(_pareto_frontier_indices(xs, ys, maximize_x, maximize_y))
    frontier_points = sorted(((xs[i], ys[i]) for i in frontier), key=lambda p: p[0])
    ax.plot(*zip(*frontier_points), color=OUTLINE, lw=1.5, alpha=0.5, zorder=2)

    for i, (x, y, variant) in enumerate(zip(xs, ys, variants)):
        if i in frontier:
            ax.plot(x, y, "o", ms=11, color=colors[variant], mec=CARD, mew=2, zorder=4)
        else:
            ax.plot(x, y, "o", ms=9, color=CARD, mec=colors[variant], mew=2.2, zorder=4)
        ax.annotate(variant, (x, y), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8.2, color=ON_SURFACE_VARIANT, zorder=5)

    handles = [
        Line2D([], [], marker="o", ls="", ms=9, color=OUTLINE, mec=CARD, mew=2,
               label="Pareto-optimal"),
        Line2D([], [], marker="o", ls="", ms=8, color=CARD, mec=OUTLINE, mew=2.2,
               label="Dominated"),
    ]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.4, borderpad=0.2)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True, color=GRID, lw=0.9)
    _save(fig, outdir, stem, footnote)


def fig01_model_size(rows, colors, outdir):
    _bar_panel(rows, colors, key="size_mb",
               title="GGUF model size",
               subtitle="On-disk size of each quantized model · lower is better",
               xlabel="Model size (MB)", fmt=lambda v: f"{v:,.0f} MB",
               outdir=outdir, stem="fig01_model_size",
               deltas=[f"{row['compression_ratio']:.2f}x smaller" for row in rows],
               footnote=f"{SOURCE_NOTE} · compression ratio is relative to F16")


def fig02_peak_memory(rows, colors, outdir):
    _bar_panel(rows, colors, key="peak_rss_mb",
               title="Peak memory usage",
               subtitle="Peak resident set size of llama-server while serving · lower is better",
               xlabel="Peak RSS (MB)", fmt=lambda v: f"{v:,.0f} MB",
               outdir=outdir, stem="fig02_peak_memory",
               footnote=f"{SOURCE_NOTE} · sampled at 10 Hz across the latency run")


def fig03_prompt_throughput(rows, colors, outdir):
    prompt_sizes = [128, 512, 2048]
    keys = ["pp128_tps", "pp512_tps", "pp2048_tps"]

    fig, ax = _new_figure(
        "Prompt-processing throughput",
        "Prefill speed at each tested prompt length · higher is better",
        LINE_AXES,
    )
    series = []
    for row in rows:
        values = [row[key] for key in keys]
        line, = ax.plot(prompt_sizes, values, marker="o", ms=7, mec=CARD, mew=2,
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
    ax.grid(True, color=GRID, lw=0.9)
    _save(fig, outdir, "fig03_prompt_throughput",
          f"{SOURCE_NOTE} · llama-bench, {len(rows)} variants, 10 repetitions per point")


def fig04_decode_throughput(rows, colors, outdir):
    _bar_panel(rows, colors, key="tg128_tps",
               title="Decode throughput",
               subtitle="Token generation speed at 128 output tokens · higher is better",
               xlabel="Throughput (tokens/s)", fmt=lambda v: f"{v:,.1f} tok/s",
               outdir=outdir, stem="fig04_decode_throughput",
               footnote=f"{SOURCE_NOTE} · llama-bench -n 128")


def fig05_ttft(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    medians = [row["ttft_median_ms"] for row in rows]
    p95s = [row["ttft_p95_ms"] for row in rows]

    fig, ax = _new_figure(
        "Time to first token",
        "Median to P95 spread per variant · lower and tighter is better",
        BAR_AXES,
    )
    ax.set_xlim(0, max(p95s) * 1.30)
    ax.set_ylim(len(variants) - 0.45, -0.75)
    unit = _data_units_per_point(fig, BAR_AXES, ax)

    for i, (variant, median, p95) in enumerate(zip(variants, medians, p95s)):
        color = colors[variant]
        ax.plot([median, p95], [i, i], color=color, lw=5, alpha=0.35,
                solid_capstyle="round", zorder=2)
        ax.plot(median, i, "o", ms=10, color=color, mec=CARD, mew=2, zorder=4)
        ax.plot(p95, i, "o", ms=10, color=CARD, mec=color, mew=2.4, zorder=4)
        ax.text(median - 10 * unit, i, f"{median:,.0f}", va="center", ha="right",
                fontsize=8.2, color=ON_SURFACE_VARIANT)
        ax.text(p95 + 10 * unit, i, f"{p95:,.0f} ms", va="center", ha="left",
                fontsize=9, fontweight="semibold", color=ON_SURFACE)

    handles = [
        Line2D([], [], marker="o", ls="", ms=9, color=OUTLINE, mec=CARD, mew=2, label="Median"),
        Line2D([], [], marker="o", ls="", ms=9, color=CARD, mec=OUTLINE, mew=2.4, label="P95"),
    ]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.4, borderpad=0.2)

    ax.set_yticks(range(len(variants)), variants)
    ax.set_xlabel("Time to first token (ms)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True, axis="x", color=GRID, lw=0.9)
    _save(fig, outdir, "fig05_ttft_latency",
          f"{SOURCE_NOTE} · streaming /completion, 128 output tokens")


def fig06_e2e_latency(rows, colors, outdir):
    _bar_panel(rows, colors, key="e2e_median_ms",
               title="End-to-end latency",
               subtitle="Median wall-clock time for a full 128-token completion · lower is better",
               xlabel="End-to-end latency (ms)", fmt=lambda v: f"{v:,.0f} ms",
               outdir=outdir, stem="fig06_e2e_latency",
               footnote=f"{SOURCE_NOTE} · median over the latency run")


def fig07_mmlu_accuracy(rows, colors, outdir):
    baseline = _baseline_row(rows)["mmlu_acc"] * 100
    deltas = [f"{(row['mmlu_acc'] * 100) - baseline:+.1f} pts" if row["variant"] != "F16"
              else "baseline" for row in rows]
    _bar_panel(rows, colors, key="mmlu_acc", scale=100,
               title="MMLU accuracy",
               subtitle="Generative MMLU across all 57 subjects · higher is better",
               xlabel="Accuracy (%)", fmt=lambda v: f"{v:.1f}%",
               outdir=outdir, stem="fig07_mmlu_accuracy", deltas=deltas,
               baseline=baseline, baseline_label=f"F16 baseline · {baseline:.1f}%",
               footnote=f"{SOURCE_NOTE} · lm-evaluation-harness mmlu_generative, exact match")


def fig08_gsm8k_exact_match(rows, colors, outdir):
    baseline = _baseline_row(rows)["gsm8k_em"] * 100
    deltas = [f"{(row['gsm8k_em'] * 100) - baseline:+.1f} pts" if row["variant"] != "F16"
              else "baseline" for row in rows]
    _bar_panel(rows, colors, key="gsm8k_em", scale=100,
               title="GSM8K exact match",
               subtitle="5-shot grade-school math, flexible-extract scoring · higher is better",
               xlabel="Exact match (%)", fmt=lambda v: f"{v:.1f}%",
               outdir=outdir, stem="fig08_gsm8k_exact_match", deltas=deltas,
               baseline=baseline, baseline_label=f"F16 baseline · {baseline:.1f}%",
               footnote=f"{SOURCE_NOTE} · lm-evaluation-harness gsm8k")


def fig09_pareto_mmlu_vs_size(rows, colors, outdir):
    _pareto_panel(rows, colors, xkey="size_mb", ykey="mmlu_acc",
                  xlabel="Model size (MB)", ylabel="MMLU accuracy (%)",
                  title="MMLU accuracy vs. model size",
                  subtitle="Quality per megabyte · up and to the left is better",
                  outdir=outdir, stem="fig09_pareto_mmlu_vs_size",
                  maximize_x=False, maximize_y=True,
                  footnote=f"{SOURCE_NOTE} · frontier joins the non-dominated variants")


def fig10_pareto_gsm8k_vs_size(rows, colors, outdir):
    _pareto_panel(rows, colors, xkey="size_mb", ykey="gsm8k_em",
                  xlabel="Model size (MB)", ylabel="GSM8K exact match (%)",
                  title="GSM8K exact match vs. model size",
                  subtitle="Reasoning quality per megabyte · up and to the left is better",
                  outdir=outdir, stem="fig10_pareto_gsm8k_vs_size",
                  maximize_x=False, maximize_y=True,
                  footnote=f"{SOURCE_NOTE} · frontier joins the non-dominated variants")


def fig11_pareto_mmlu_vs_decode(rows, colors, outdir):
    _pareto_panel(rows, colors, xkey="tg128_tps", ykey="mmlu_acc",
                  xlabel="Decode throughput (tokens/s)", ylabel="MMLU accuracy (%)",
                  title="MMLU accuracy vs. decode speed",
                  subtitle="Quality per token per second · up and to the right is better",
                  outdir=outdir, stem="fig11_pareto_mmlu_vs_decode_speed",
                  maximize_x=True, maximize_y=True,
                  footnote=f"{SOURCE_NOTE} · frontier joins the non-dominated variants")


FIGURES = [
    fig01_model_size,
    fig02_peak_memory,
    fig03_prompt_throughput,
    fig04_decode_throughput,
    fig05_ttft,
    fig06_e2e_latency,
    fig07_mmlu_accuracy,
    fig08_gsm8k_exact_match,
    fig09_pareto_mmlu_vs_size,
    fig10_pareto_gsm8k_vs_size,
    fig11_pareto_mmlu_vs_decode,
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="Summary CSV produced by `quantix run` (default: results/processed/summary.csv).")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help="Directory to write figures to (default: results/figures).")
    args = parser.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"{args.csv} not found. Run `quantix run` first to generate it.")

    rows = _ordered_rows(_load_summary(args.csv))
    if not rows:
        raise SystemExit(f"{args.csv} has no rows.")

    variants = [row["variant"] for row in rows]
    colors = _variant_colors(variants)
    print(f"Loaded {len(rows)} model variant(s) from {args.csv}: {', '.join(variants)}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    set_material_style()
    for make_figure in FIGURES:
        make_figure(rows, colors, args.outdir)

    print(f"Saved {len(FIGURES)} figures (PNG + PDF) to {args.outdir}")


if __name__ == "__main__":
    main()
