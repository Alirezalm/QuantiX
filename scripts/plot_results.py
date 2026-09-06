"""Plot the benchmark/quality summary produced by `quantix run`.

Reads results/processed/summary.csv (see quantix.py's SUMMARY_CSV_FIELDS)
and writes eleven NeurIPS-style figures (PNG + PDF) to results/figures/:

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
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CSV = PROJECT_ROOT / "results" / "processed" / "summary.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "results" / "figures"

# Mirrors quantix.py's display order: GGUFOutType.f16 followed by QuantType's
# real types, from least to most aggressive quantization.
CANONICAL_ORDER = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]

FIGSIZE_STANDARD = (4.4, 2.8)
FIGSIZE_WIDE = (4.2, 2.8)


def set_neurips_style() -> None:
    """Configure matplotlib rcParams for compact, paper-style figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "legend.frameon": False,
    })


def _style_axes(ax, grid_axis: str = "y") -> None:
    """Strip top/right spines and add a light grid, NeurIPS-figure style."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, color="#B0B0B0", linewidth=0.5, alpha=0.5)


def _save_figure(fig, outdir: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}")
    plt.close(fig)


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
    """Assign each variant a color along the cividis colormap, in display order.

    Using one consistent, ordinal color per variant (rather than arbitrary
    per-figure palettes) lets a reader track a given quantization level
    across all eleven figures.
    """
    cmap = matplotlib.colormaps["cividis"]
    n = max(len(variants) - 1, 1)
    return {v: cmap(i / n) for i, v in enumerate(variants)}


def _bar_chart(
    variants: list[str],
    values: list[float],
    colors: dict[str, tuple],
    *,
    ylabel: str,
    title: str,
    fname_stem: str,
    outdir: Path,
    value_fmt: str = "{:.1f}",
    baseline: float | None = None,
    baseline_label: str = "F16 baseline",
    figsize=FIGSIZE_STANDARD,
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    xs = np.arange(len(variants))
    bars = ax.bar(xs, values, width=0.65, color=[colors[v] for v in variants],
                   edgecolor="black", linewidth=0.5, zorder=2)
    if baseline is not None:
        ax.axhline(baseline, color="#444444", linestyle="--", linewidth=0.9,
                   zorder=1, label=baseline_label)
        ax.legend(loc="lower right")

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 value_fmt.format(value), ha="center", va="bottom", fontsize=7)

    ax.set_xticks(xs)
    ax.set_xticklabels(variants, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=6)
    ax.margins(y=0.15)
    _style_axes(ax)
    fig.tight_layout()
    _save_figure(fig, outdir, fname_stem)


def _pareto_frontier_indices(xs: list[float], ys: list[float], maximize_x: bool, maximize_y: bool) -> list[int]:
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


def _pareto_plot(
    rows: list[dict],
    colors: dict[str, tuple],
    *,
    xkey: str,
    ykey: str,
    xlabel: str,
    ylabel: str,
    title: str,
    fname_stem: str,
    outdir: Path,
    maximize_x: bool,
    maximize_y: bool,
    y_scale: float = 1.0,
) -> None:
    variants = [row["variant"] for row in rows]
    xs = [row[xkey] for row in rows]
    ys = [row[ykey] * y_scale for row in rows]

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    frontier = set(_pareto_frontier_indices(xs, ys, maximize_x, maximize_y))
    for i, (x, y, variant) in enumerate(zip(xs, ys, variants)):
        on_frontier = i in frontier
        ax.scatter(x, y, s=70 if on_frontier else 45, color=colors[variant],
                   edgecolor="black" if on_frontier else "none",
                   linewidth=1.0, zorder=3)
        ax.annotate(variant, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7)

    frontier_points = sorted(((xs[i], ys[i]) for i in frontier), key=lambda p: p[0])
    fx, fy = zip(*frontier_points)
    ax.plot(fx, fy, linestyle="--", color="#555555", linewidth=1.0, zorder=2,
             label="Pareto frontier")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=6)
    ax.legend(loc="best")
    _style_axes(ax, grid_axis="both")
    fig.tight_layout()
    _save_figure(fig, outdir, fname_stem)


def fig01_model_size(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    values = [row["size_mb"] for row in rows]
    _bar_chart(variants, values, colors, ylabel="Model size (MB)",
               title="Figure 1: GGUF Model Size", fname_stem="fig01_model_size",
               outdir=outdir, value_fmt="{:.0f}")


def fig02_peak_memory(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    values = [row["peak_rss_mb"] for row in rows]
    _bar_chart(variants, values, colors, ylabel="Peak RSS (MB)",
               title="Figure 2: Peak Unified-Memory / RSS Usage",
               fname_stem="fig02_peak_memory", outdir=outdir, value_fmt="{:.0f}")


def fig03_prompt_throughput(rows, colors, outdir):
    prompt_sizes = [128, 512, 2048]
    keys = ["pp128_tps", "pp512_tps", "pp2048_tps"]

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    for row in rows:
        values = [row[key] for key in keys]
        ax.plot(prompt_sizes, values, marker="o", color=colors[row["variant"]],
                 label=row["variant"], zorder=2)

    ax.set_xscale("log", base=2)
    ax.set_xticks(prompt_sizes)
    ax.set_xticklabels([str(s) for s in prompt_sizes])
    ax.set_xlabel("Prompt size (tokens)")
    ax.set_ylabel("Prompt-processing throughput (tok/s)")
    ax.set_title("Figure 3: Prompt-Processing Throughput", pad=6)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    _style_axes(ax, grid_axis="both")
    fig.tight_layout()
    _save_figure(fig, outdir, "fig03_prompt_throughput")


def fig04_decode_throughput(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    values = [row["tg128_tps"] for row in rows]
    _bar_chart(variants, values, colors, ylabel="Decode throughput (tok/s)",
               title="Figure 4: Decode Throughput", fname_stem="fig04_decode_throughput",
               outdir=outdir, value_fmt="{:.1f}")


def fig05_ttft(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    medians = [row["ttft_median_ms"] for row in rows]
    p95s = [row["ttft_p95_ms"] for row in rows]

    fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
    xs = np.arange(len(variants))
    width = 0.35
    bar_colors = [colors[v] for v in variants]
    ax.bar(xs - width / 2, medians, width, color=bar_colors, edgecolor="black",
           linewidth=0.5, zorder=2)
    ax.bar(xs + width / 2, p95s, width, color=bar_colors, edgecolor="black",
           linewidth=0.5, alpha=0.55, hatch="//", zorder=2)

    ax.set_xticks(xs)
    ax.set_xticklabels(variants, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("Figure 5: Time to First Token (Median + P95)", pad=6)
    legend_handles = [
        Patch(facecolor="white", edgecolor="black", label="Median"),
        Patch(facecolor="white", edgecolor="black", hatch="//", label="P95"),
    ]
    ax.legend(handles=legend_handles, loc="upper left")
    _style_axes(ax)
    fig.tight_layout()
    _save_figure(fig, outdir, "fig05_ttft_latency")


def fig06_e2e_latency(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    values = [row["e2e_median_ms"] for row in rows]
    _bar_chart(variants, values, colors, ylabel="End-to-end latency (ms)",
               title="Figure 6: End-to-End Latency (Median)",
               fname_stem="fig06_e2e_latency", outdir=outdir, value_fmt="{:.0f}")


def fig07_mmlu_accuracy(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    values = [row["mmlu_acc"] * 100 for row in rows]
    baseline_row = next((row for row in rows if row["variant"] == "F16"), rows[0])
    _bar_chart(variants, values, colors, ylabel="MMLU accuracy (%)",
               title="Figure 7: MMLU Accuracy", fname_stem="fig07_mmlu_accuracy",
               outdir=outdir, value_fmt="{:.1f}", baseline=baseline_row["mmlu_acc"] * 100)


def fig08_gsm8k_exact_match(rows, colors, outdir):
    variants = [row["variant"] for row in rows]
    values = [row["gsm8k_em"] * 100 for row in rows]
    baseline_row = next((row for row in rows if row["variant"] == "F16"), rows[0])
    _bar_chart(variants, values, colors, ylabel="GSM8K exact match (%)",
               title="Figure 8: GSM8K Exact Match", fname_stem="fig08_gsm8k_exact_match",
               outdir=outdir, value_fmt="{:.1f}", baseline=baseline_row["gsm8k_em"] * 100)


def fig09_pareto_mmlu_vs_size(rows, colors, outdir):
    _pareto_plot(rows, colors, xkey="size_mb", ykey="mmlu_acc",
                 xlabel="Model size (MB)", ylabel="MMLU accuracy (%)",
                 title="Figure 9: MMLU vs. Model Size", fname_stem="fig09_pareto_mmlu_vs_size",
                 outdir=outdir, maximize_x=False, maximize_y=True, y_scale=100)


def fig10_pareto_gsm8k_vs_size(rows, colors, outdir):
    _pareto_plot(rows, colors, xkey="size_mb", ykey="gsm8k_em",
                 xlabel="Model size (MB)", ylabel="GSM8K exact match (%)",
                 title="Figure 10: GSM8K vs. Model Size", fname_stem="fig10_pareto_gsm8k_vs_size",
                 outdir=outdir, maximize_x=False, maximize_y=True, y_scale=100)


def fig11_pareto_mmlu_vs_decode(rows, colors, outdir):
    _pareto_plot(rows, colors, xkey="tg128_tps", ykey="mmlu_acc",
                 xlabel="Decode throughput (tok/s)", ylabel="MMLU accuracy (%)",
                 title="Figure 11: MMLU vs. Decode Speed",
                 fname_stem="fig11_pareto_mmlu_vs_decode_speed",
                 outdir=outdir, maximize_x=True, maximize_y=True, y_scale=100)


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
    set_neurips_style()
    for make_figure in FIGURES:
        make_figure(rows, colors, args.outdir)

    print(f"Saved {len(FIGURES)} figures (PNG + PDF) to {args.outdir}")


if __name__ == "__main__":
    main()
