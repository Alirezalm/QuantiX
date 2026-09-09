"""Figures that compare several model families against each other.

The per-family figures in `figures.py` answer "which quantization of *this*
model should I use?". These answer the question you can only ask once more than
one model has been measured: **does quantization cost the same for a small
model as for a large one, and at a fixed memory budget which model+quant wins?**

Two conventions make families comparable despite their different absolute
numbers:

* ratios are always taken against *each family's own* baseline, never a global
  one — a Q4_K_M of a 1B and a Q4_K_M of an 8B share a name and nothing else;
* a family is drawn only where it actually has data, so a run that measured
  throughput for one model and everything for another still produces honest
  figures rather than implying missing points are zero.

Colour identifies the family here (variants are the x-axis), which is the
opposite of the per-family figures. Every series is also labelled directly, so
colour is never the only channel carrying identity.
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .figures import (
    AXIS,
    FALLBACK_HUE,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    LINE_AXES,
    SURFACE,
    VARIANT_HUES,
    _new_figure,
    _pareto_frontier_indices,
    _place_point_labels,
    _save,
    _standard_spines,
)

# Families reuse the variant palette's hues by position. It is validated as a
# 7-slot categorical set on white, and a run rarely compares more than a
# handful of models; beyond that the sequence repeats and the direct labels
# carry identity on their own.
FAMILY_HUES = list(VARIANT_HUES.values())

# The per-family Pareto figure labels points by variant and needs no legend, so
# it can run nearly full width. Here colour carries the family, so the legend is
# load-bearing and the plot area gives up room for it.
COMPARISON_PARETO_AXES = (0.098, 0.165, 0.680, 0.605)


def family_colors(families: list[str]) -> dict[str, str]:
    """Assign a stable colour per family, in the order given."""
    return {
        family: FAMILY_HUES[i % len(FAMILY_HUES)] if i < len(FAMILY_HUES) else FALLBACK_HUE
        for i, family in enumerate(families)
    }


def _short(family: str) -> str:
    """Shorten a family name for a legend without losing what identifies it."""
    return family if len(family) <= 22 else f"{family[:10]}…{family[-11:]}"


def _variant_axis(by_family: dict[str, list[dict]]) -> list[str]:
    """The union of every family's variants, in ladder order.

    Taken from the per-family row order, which the exporter already sorts
    F16-first, so the axis reads high precision to low without this module
    needing to know the ladder.
    """
    axis: list[str] = []
    for rows in by_family.values():
        for row in rows:
            if row["variant"] not in axis:
                axis.append(row["variant"])
    return axis


def _baseline(rows: list[dict], key: str) -> Optional[float]:
    """The baseline row's value for `key`, or None when it wasn't measured.

    The baseline is the first row: the exporter orders every family F16-first.
    """
    return rows[0].get(key) if rows else None


def _series(rows: list[dict], key: str, axis: list[str]) -> tuple[list[int], list[float]]:
    """Positions and values for one family along the shared variant axis.

    Variants a family lacks, or measurements it skipped, are simply absent
    rather than plotted as zero.
    """
    positions, values = [], []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        positions.append(axis.index(row["variant"]))
        values.append(value)
    return positions, values


def _line_panel(
    by_family: dict[str, list[dict]],
    colors: dict[str, str],
    *,
    key: str,
    title: str,
    subtitle: str,
    ylabel: str,
    footnote: str,
    outdir: Path,
    stem: str,
    scale: float = 1.0,
    baseline_rule: Optional[float] = None,
    y_format: Optional[str] = None,
    log_y: bool = False,
) -> Optional[str]:
    """One line per family across the shared variant axis.

    Args:
        scale: Multiplier applied to every value, e.g. 100 to show a ratio as a
            percentage.
        baseline_rule: Draw a horizontal reference line at this y value, used
            to mark "same as the full-precision baseline".
        y_format: "percent" to suffix tick labels with %.
        log_y: Use a log y-axis. KL divergence spans several orders of
            magnitude across the ladder, and a linear axis flattens everything
            but the worst variant into the baseline.

    Returns:
        The stem written, or None if no family had this measurement.
    """
    axis = _variant_axis(by_family)
    drawn = {
        family: _series(rows, key, axis)
        for family, rows in by_family.items()
    }
    drawn = {family: series for family, series in drawn.items() if series[1]}
    if not drawn:
        return None

    fig, ax = _new_figure(title, subtitle, LINE_AXES)

    if baseline_rule is not None:
        ax.axhline(baseline_rule, color=AXIS, lw=1.2, zorder=1)

    for family, (positions, values) in drawn.items():
        ax.plot(positions, [v * scale for v in values], "-o", ms=6, lw=2.0,
                color=colors[family], mec=SURFACE, mew=1.6, zorder=3,
                label=_short(family))

    ax.set_xticks(range(len(axis)))
    ax.set_xticklabels(axis, fontsize=8.4, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_SECONDARY, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_xlim(-0.35, len(axis) - 0.65)
    _standard_spines(ax, left=False)
    ax.tick_params(labelsize=8.4, colors=INK_MUTED)

    if log_y:
        ax.set_yscale("log")
    if y_format == "percent":
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}%"))

    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
              fontsize=8.4, labelcolor=INK, handlelength=1.6)

    _save(fig, outdir, stem, footnote)
    return stem


def cross01_decode_throughput(by_family, colors, outdir):
    """Absolute generation speed, so model sizes can be ranked against each other."""
    return _line_panel(
        by_family, colors, key="tg128_tps",
        title="Decode throughput across models",
        subtitle="Tokens generated per second at each quantization, one line per model.",
        ylabel="tokens / second", outdir=outdir, stem="cross01_decode_throughput",
        footnote="Source: quantix measurement database · llama-bench -n 128",
    )


def cross02_decode_speedup(by_family, colors, outdir):
    """Speed relative to each model's *own* baseline.

    The absolute chart is dominated by model size; normalising removes that and
    exposes the actual question — whether a small model gains as much from
    quantization as a large one.
    """
    normalised = {}
    for family, rows in by_family.items():
        base = _baseline(rows, "tg128_tps")
        if not base:
            continue
        normalised[family] = [
            {**row, "speedup": row["tg128_tps"] / base}
            for row in rows if row.get("tg128_tps") is not None
        ]
    if not normalised:
        return None

    return _line_panel(
        normalised, colors, key="speedup",
        title="Decode speedup from quantization",
        subtitle="Generation throughput as a multiple of each model's own full-precision baseline.",
        ylabel="× baseline", outdir=outdir, stem="cross02_decode_speedup",
        footnote="Source: quantix measurement database · each family normalised to its own baseline",
        baseline_rule=1.0,
    )


def cross03_quality_retention(by_family, colors, outdir):
    """How much MMLU accuracy each model keeps as precision drops."""
    return _line_panel(
        by_family, colors, key="mmlu_retention",
        title="Quality retention across models",
        subtitle="MMLU accuracy as a share of each model's own full-precision score.",
        ylabel="retention", outdir=outdir, stem="cross03_quality_retention",
        footnote="Source: quantix measurement database · 100% = no measured loss vs. baseline",
        scale=100.0, baseline_rule=100.0, y_format="percent",
    )


def cross04_memory(by_family, colors, outdir):
    """Peak resident memory, the constraint that usually decides deployment."""
    return _line_panel(
        by_family, colors, key="peak_rss_mb",
        title="Peak memory across models",
        subtitle="Peak resident memory of the server process while serving each variant.",
        ylabel="peak RSS (MB)", outdir=outdir, stem="cross04_peak_memory",
        footnote="Source: quantix measurement database · host RSS sampled during the latency run",
    )


def cross05_quality_vs_size(by_family, colors, outdir):
    """Accuracy against file size for every model and quantization together.

    This is the figure a deployment decision is actually made from: given a
    memory budget, it shows which model *and* which quantization to pick, and
    the frontier is drawn across all families rather than within one — a
    smaller model at higher precision routinely beats a larger one squeezed
    harder, and that trade only becomes visible when they share an axis.
    """
    points = []
    for family, rows in by_family.items():
        for row in rows:
            if row.get("size_mb") is not None and row.get("mmlu_acc") is not None:
                points.append((family, row["variant"], row["size_mb"], row["mmlu_acc"] * 100))
    if len(points) < 2:
        return None

    fig, ax = _new_figure(
        "Quality vs. size across every model",
        "MMLU accuracy against GGUF file size. The frontier spans all models: "
        "anything right of it is larger for no more accuracy.",
        COMPARISON_PARETO_AXES,
    )

    xs = [p[2] for p in points]
    ys = [p[3] for p in points]
    frontier = set(_pareto_frontier_indices(xs, ys, maximize_x=False, maximize_y=True))
    frontier_points = sorted(((xs[i], ys[i]) for i in frontier), key=lambda p: p[0])
    if len(frontier_points) > 1:
        ax.plot(*zip(*frontier_points), color=AXIS, lw=1.5, zorder=2)

    for i, (family, variant, x, y) in enumerate(points):
        colour = colors[family]
        if i in frontier:
            ax.plot(x, y, "o", ms=11, color=colour, mec=SURFACE, mew=2, zorder=4)
        else:
            ax.plot(x, y, "o", ms=9, color=SURFACE, mec=colour, mew=2.2, zorder=4)

    _place_point_labels(fig, ax, xs, ys, [p[1] for p in points])

    ax.set_xscale("log")
    ax.set_xlabel("GGUF size (MB, log scale)", fontsize=9, color=INK_SECONDARY, labelpad=8)
    ax.set_ylabel("MMLU accuracy", fontsize=9, color=INK_SECONDARY, labelpad=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}%"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(color=GRID, lw=0.9)
    _standard_spines(ax, left=False)
    ax.tick_params(labelsize=8.4, colors=INK_MUTED)

    handles = [
        Line2D([], [], marker="o", ls="", ms=8, color=colors[f], mec=SURFACE, mew=1.6,
               label=_short(f))
        for f in by_family
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=8.4, labelcolor=INK, handlelength=1.2)

    _save(fig, outdir, "cross05_quality_vs_size",
          "Source: quantix measurement database · filled markers are Pareto-optimal across all models")
    return "cross05_quality_vs_size"


def cross06_kl_divergence(by_family, colors, outdir):
    """Divergence per variant, one line per model.

    The direct test of whether low-bit quantization hurts small models more:
    the same quantization applied to different models, measured against each
    model's own full-precision distribution.
    """
    return _line_panel(
        by_family, colors, key="kld_mean",
        title="KL divergence across models",
        subtitle="Mean divergence from each model's own full-precision baseline · lower is better.",
        ylabel="mean KLD (nats)", outdir=outdir, stem="cross06_kl_divergence",
        footnote="Source: quantix measurement database · same corpus for every model in the run",
        log_y=True,
    )


def cross07_top1_agreement(by_family, colors, outdir):
    """Top-1 token agreement per variant, one line per model."""
    return _line_panel(
        by_family, colors, key="top1_agreement",
        title="Top-1 token agreement across models",
        subtitle="How often each variant still picks its baseline's most likely token.",
        ylabel="agreement", outdir=outdir, stem="cross07_top1_agreement",
        footnote="Source: quantix measurement database · 100% = identical top-1 choices",
        scale=100.0, baseline_rule=100.0, y_format="percent",
    )


COMPARISON_FIGURES = [
    cross01_decode_throughput,
    cross02_decode_speedup,
    cross03_quality_retention,
    cross04_memory,
    cross05_quality_vs_size,
    cross06_kl_divergence,
    cross07_top1_agreement,
]


def render_comparison(by_family: dict[str, list[dict]], outdir: Path) -> list[str]:
    """Draw every cross-family figure the data supports.

    Args:
        by_family: {family: exported summary rows}, each already in ladder order.
        outdir: Directory to write into; created if missing.

    Returns:
        The stems actually written. Figures with nothing to plot are skipped.
    """
    if len(by_family) < 2:
        return []

    outdir.mkdir(parents=True, exist_ok=True)
    colors = family_colors(list(by_family))
    return [
        stem for stem in (make(by_family, colors, outdir) for make in COMPARISON_FIGURES)
        if stem
    ]
