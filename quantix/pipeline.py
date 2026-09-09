"""Run orchestration: which models, which phases, in what order.

This layer sequences measurements and reports progress. It never invokes a
binary itself — that is `engine/`'s job — and it never formats a figure or a
web response. Its output is a summary CSV today; from Phase 1 it also writes
to the measurement database.
"""

import csv
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import console
from .config import (
    DEFAULT_GEN_TOKENS,
    DEFAULT_GGUF_DIR,
    DEFAULT_NGL,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPETITIONS,
    QUANT_TYPES,
    model_variant,
    order_variants,
)
from .engine.llamacpp import benchmark_model, quantize_model
from .errors import PipelineCancelled, QuantixError
from .measure import latency as latency_measure
from .measure import quality, size, throughput

# A progress sink: receives one structured event dict per pipeline milestone.
# The CLI leaves it unset — its own console output *is* the progress display —
# while `quantix ui` passes one in to drive the web progress view.
ProgressFn = Optional[Callable[[dict], None]]

# Polled between steps so a caller (the web UI) can stop a long pipeline.
CancelFn = Optional[Callable[[], bool]]

# Column order for the summary CSV `run` writes.
SUMMARY_CSV_FIELDS = [
    "variant",
    "size_mb",
    "compression_ratio",
    "pp128_tps",
    "pp512_tps",
    "pp2048_tps",
    "tg128_tps",
    "ttft_median_ms",
    "ttft_p95_ms",
    "e2e_median_ms",
    "peak_rss_mb",
    "mmlu_acc",
    "gsm8k_em",
    "mmlu_retention",
    "gsm8k_retention",
]

# The measurement phases `run_all` can put a model through, in run order.
# Published in its pipeline_start event so a progress view can lay out a grid
# before any results land.
RUN_PHASES = ["throughput", "latency", "mmlu", "gsm8k"]

# What each phase costs and which summary columns it fills. Callers that let a
# user pick phases (the web UI) render this directly, and run_all uses `fields`
# to blank the columns of any phase that was skipped, so a partial run still
# writes the full SUMMARY_CSV_FIELDS header and stays loadable by every reader.
PHASE_METRICS = {
    "throughput": {
        "label": "Throughput",
        "summary": "Prompt-processing and token-generation rates from llama-bench.",
        "metrics": ["pp128", "pp512", "pp2048", "tg128"],
        "fields": ["pp128_tps", "pp512_tps", "pp2048_tps", "tg128_tps"],
        "cost": "fast",
    },
    "latency": {
        "label": "Latency & memory",
        "summary": "Time-to-first-token, end-to-end latency, and peak resident memory.",
        "metrics": ["TTFT p50", "TTFT p95", "E2E p50", "peak RSS"],
        "fields": ["ttft_median_ms", "ttft_p95_ms", "e2e_median_ms", "peak_rss_mb"],
        "cost": "fast",
    },
    "mmlu": {
        "label": "MMLU accuracy",
        "summary": "Multiple-choice knowledge accuracy, and its retention against the baseline.",
        "metrics": ["MMLU accuracy", "MMLU retention"],
        "fields": ["mmlu_acc", "mmlu_retention"],
        "cost": "slow",
    },
    "gsm8k": {
        "label": "GSM8K exact match",
        "summary": "Grade-school math exact match, and its retention against the baseline.",
        "metrics": ["GSM8K exact match", "GSM8K retention"],
        "fields": ["gsm8k_em", "gsm8k_retention"],
        "cost": "slow",
    },
}

# Columns every run fills regardless of the phases chosen: both come from the
# file on disk, so they cost a stat() rather than a measurement.
ALWAYS_MEASURED_FIELDS = ["variant", "size_mb", "compression_ratio"]


def _emit(on_progress: ProgressFn, event: str, **fields) -> None:
    """Send one structured progress event, if a sink is attached."""
    if on_progress is not None:
        on_progress({"event": event, **fields})


def _check_cancelled(should_cancel: CancelFn) -> None:
    """Raise PipelineCancelled if the caller has asked us to stop.

    Cancellation is cooperative and only lands between steps: a step already
    inside llama-bench or an lm-eval task runs to completion first.
    """
    if should_cancel is not None and should_cancel():
        raise PipelineCancelled


def resolve_phases(phases: Optional[Sequence[str]]) -> list[str]:
    """Normalize a requested phase selection into RUN_PHASES order.

    Args:
        phases: Phase names to run, in any order, or None for all of them.

    Returns:
        The selected phases in the canonical run order.

    Raises:
        QuantixError: If a name isn't a phase, or the selection is empty.
    """
    if phases is None:
        return list(RUN_PHASES)

    requested = list(dict.fromkeys(phases))
    unknown = [p for p in requested if p not in RUN_PHASES]
    if unknown:
        raise QuantixError(
            f"Unknown phase(s): {', '.join(unknown)}. Choose from: {', '.join(RUN_PHASES)}."
        )
    selected = [p for p in RUN_PHASES if p in requested]
    if not selected:
        raise QuantixError(
            f"Select at least one phase to measure ({', '.join(RUN_PHASES)})."
        )
    return selected


def _retention(score: float, baseline: float) -> Optional[float]:
    """Fraction of the baseline's score a variant keeps, or None if undefined.

    A baseline of zero has no meaningful retention to express — it happens
    when `--limit` is small enough that the F16 model scores 0 on a smoke
    test — so the column is left empty rather than dividing by zero.
    """
    if not baseline:
        return None
    return score / baseline


def quantize_all(
    base_gguf: Path,
    on_progress: ProgressFn = None,
    should_cancel: CancelFn = None,
) -> list[Path]:
    """Quantize a GGUF file to every type in QUANT_TYPES.

    Args:
        base_gguf: Source GGUF file to quantize.
        on_progress: Optional structured-progress sink (see ProgressFn).
        should_cancel: Optional cancellation sink, polled between types.

    Returns:
        The output paths, one per entry in QUANT_TYPES, in order.
    """
    total = len(QUANT_TYPES)
    _emit(on_progress, "start", total=total, items=list(QUANT_TYPES))

    outfiles = []
    for i, quant_type in enumerate(QUANT_TYPES, start=1):
        _check_cancelled(should_cancel)
        _emit(on_progress, "item_start", index=i, total=total, label=quant_type)
        step_start = time.monotonic()
        outfile = quantize_model(base_gguf, quant_type)
        outfiles.append(outfile)
        _emit(
            on_progress, "item_done", index=i, total=total, label=quant_type,
            seconds=time.monotonic() - step_start,
            detail=f"{outfile.stat().st_size / 1_000_000:,.0f} MB",
        )

    _emit(on_progress, "done", total=total)
    return outfiles


def benchmark_all(
    prompt_sizes: Optional[list[int]] = None,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    repetitions: int = DEFAULT_REPETITIONS,
    ngl: int = DEFAULT_NGL,
    on_progress: ProgressFn = None,
    should_cancel: CancelFn = None,
) -> list[Path]:
    """Benchmark every GGUF file in models/gguf.

    Args:
        prompt_sizes: Prompt sizes to test, applied to every model.
        gen_tokens: Tokens to generate per test, applied to every model.
        repetitions: Repetitions per test, applied to every model.
        ngl: Number of layers to offload to the GPU, applied to every model.
        on_progress: Optional structured-progress sink (see ProgressFn).
        should_cancel: Optional cancellation sink, polled between models.

    Returns:
        The result file paths, one per .gguf file found, in sorted order.
    """
    gguf_files = sorted(DEFAULT_GGUF_DIR.glob("*.gguf"))
    total = len(gguf_files)
    _emit(on_progress, "start", total=total, items=[model_variant(f) for f in gguf_files])

    outfiles = []
    for i, gguf_file in enumerate(gguf_files, start=1):
        _check_cancelled(should_cancel)
        variant = model_variant(gguf_file)
        _emit(on_progress, "item_start", index=i, total=total, label=variant)
        step_start = time.monotonic()
        outfile = benchmark_model(
            gguf_file, prompt_sizes=prompt_sizes, gen_tokens=gen_tokens,
            repetitions=repetitions, ngl=ngl,
        )
        outfiles.append(outfile)
        tg = throughput.generation_throughput(str(outfile))
        _emit(
            on_progress, "item_done", index=i, total=total, label=variant,
            seconds=time.monotonic() - step_start,
            detail=f"tg{gen_tokens} {tg.get(gen_tokens, float('nan')):,.1f} tok/s",
        )

    _emit(on_progress, "done", total=total)
    return outfiles


def run_all(
    latency_runs: int = DEFAULT_REPETITIONS,
    limit: Optional[int] = None,
    outfile: Optional[Path] = None,
    phases: Optional[Sequence[str]] = None,
    on_progress: ProgressFn = None,
    should_cancel: CancelFn = None,
) -> Path:
    """Run the selected measurement phases over every GGUF model and write a summary CSV.

    For each .gguf file in models/gguf, this reuses benchmark_model() (via
    llama-bench) for throughput, measure_latency_stats() for latency and peak
    memory, and mmlu_accuracy()/gsm8k_accuracy() for quality, then derives
    compression_ratio and per-metric retention against the F16 file.

    Args:
        latency_runs: Number of latency samples per model (see
            measure_latency_stats()'s n_runs). Ignored unless the "latency"
            phase is selected.
        limit: Optional cap on MMLU/GSM8K examples per subject/task (for
            quick smoke tests; the full runs can take a long time).
        outfile: Path to write the summary CSV to. Defaults to
            results/processed/summary.csv.
        phases: Which of RUN_PHASES to measure, or None for all of them. The
            columns of a skipped phase are written empty, so the CSV keeps its
            full header either way.
        on_progress: Optional structured-progress sink (see ProgressFn).
        should_cancel: Optional cancellation sink, polled between phases.

    Returns:
        The path the summary CSV was written to.

    Raises:
        QuantixError: If models/gguf has no .gguf files, or `phases` names a
            phase that doesn't exist.
        PipelineCancelled: If should_cancel asks the pipeline to stop.
    """
    selected = resolve_phases(phases)

    gguf_files = sorted(DEFAULT_GGUF_DIR.glob("*.gguf"))
    if not gguf_files:
        raise QuantixError(f"No .gguf files found in {DEFAULT_GGUF_DIR}.")

    # F16 is the uncompressed baseline every ratio/retention is measured against.
    base_file = next((f for f in gguf_files if model_variant(f) == "F16"), gguf_files[0])

    total = len(gguf_files)
    console.banner(
        f"\nRunning {len(selected)} phase{'s' if len(selected) != 1 else ''} "
        f"({', '.join(selected)}) on {total} model{'s' if total != 1 else ''} "
        f"from {DEFAULT_GGUF_DIR} (baseline: {model_variant(base_file)})"
    )
    if limit is not None and {"mmlu", "gsm8k"} & set(selected):
        console.notice(f"Quality evals capped at {limit} example(s)/subject (smoke-test mode).")

    pipeline_start = time.monotonic()
    _emit(
        on_progress, "pipeline_start", total=total,
        variants=[model_variant(f) for f in gguf_files],
        phases=selected, baseline=model_variant(base_file),
        limit=limit, latency_runs=latency_runs,
    )

    rows = {}
    for i, gguf_file in enumerate(gguf_files, start=1):
        variant = model_variant(gguf_file)
        model_start = time.monotonic()
        console.heading(f"\n[{i}/{total}] === {variant} ({gguf_file.name}) ===")
        _check_cancelled(should_cancel)
        _emit(on_progress, "model_start", index=i, total=total, variant=variant,
              file=gguf_file.name, phases=selected)

        # Every column a skipped phase would have filled stays None, so the row
        # is shaped the same whichever phases ran.
        row = {
            "variant": variant,
            "size_mb": size.size_mb(str(gguf_file)),
            "compression_ratio": size.compression_ratio(str(gguf_file), str(base_file)),
        }
        for phase in RUN_PHASES:
            row.update({field: None for field in PHASE_METRICS[phase]["fields"]})

        if "throughput" in selected:
            console.step("  -> throughput benchmark (llama-bench)...")
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="throughput")
            step_start = time.monotonic()
            bench_file = benchmark_model(gguf_file)
            pp = throughput.prompt_throughput(str(bench_file))
            tg = throughput.generation_throughput(str(bench_file))
            row.update(
                pp128_tps=pp.get(128), pp512_tps=pp.get(512),
                pp2048_tps=pp.get(2048), tg128_tps=tg.get(128),
            )
            console.detail(
                f"     done in {time.monotonic() - step_start:.1f}s "
                f"(pp512 {pp.get(512, float('nan')):.1f} tok/s, tg128 {tg.get(128, float('nan')):.1f} tok/s)"
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="throughput",
                seconds=time.monotonic() - step_start,
                detail=f"pp512 {pp.get(512, float('nan')):,.0f} · tg128 {tg.get(128, float('nan')):,.1f} tok/s",
            )
            _check_cancelled(should_cancel)

        if "latency" in selected:
            console.step(f"  -> latency/memory profile ({latency_runs} requests)...")
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="latency")
            step_start = time.monotonic()
            latency = latency_measure.measure_latency_stats(str(gguf_file), n_runs=latency_runs)
            row.update(
                ttft_median_ms=latency["ttft_median_ms"],
                ttft_p95_ms=latency["ttft_p95_ms"],
                e2e_median_ms=latency["e2e_median_ms"],
                peak_rss_mb=latency["peak_rss_mb"],
            )
            console.detail(
                f"     done in {time.monotonic() - step_start:.1f}s "
                f"(TTFT median {latency['ttft_median_ms']:.0f}ms, peak RSS {latency['peak_rss_mb']:.0f}MB)"
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="latency",
                seconds=time.monotonic() - step_start,
                detail=f"TTFT {latency['ttft_median_ms']:,.0f} ms · {latency['peak_rss_mb']:,.0f} MB peak",
            )
            _check_cancelled(should_cancel)

        if "mmlu" in selected:
            console.step("  -> MMLU eval...")
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="mmlu")
            step_start = time.monotonic()
            mmlu = quality.mmlu_accuracy(str(gguf_file), limit=limit)
            row["mmlu_acc"] = mmlu
            console.detail(
                f"     done in {time.monotonic() - step_start:.1f}s (accuracy {mmlu:.1%})"
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="mmlu",
                seconds=time.monotonic() - step_start, detail=f"{mmlu:.1%} accuracy",
            )
            _check_cancelled(should_cancel)

        if "gsm8k" in selected:
            console.step("  -> GSM8K eval...")
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="gsm8k")
            step_start = time.monotonic()
            gsm8k = quality.gsm8k_accuracy(str(gguf_file), limit=limit)
            row["gsm8k_em"] = gsm8k
            console.detail(
                f"     done in {time.monotonic() - step_start:.1f}s (exact match {gsm8k:.1%})"
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="gsm8k",
                seconds=time.monotonic() - step_start, detail=f"{gsm8k:.1%} exact match",
            )

        rows[variant] = row

        console.success(
            f"[{i}/{total}] {variant} complete in {time.monotonic() - model_start:.1f}s "
            f"({total - i} model{'s' if total - i != 1 else ''} remaining)"
        )
        _emit(
            on_progress, "model_done", index=i, total=total, variant=variant,
            seconds=time.monotonic() - model_start, row=rows[variant],
        )

    base_row = rows[model_variant(base_file)]
    if "mmlu" in selected:
        for row in rows.values():
            row["mmlu_retention"] = _retention(row["mmlu_acc"], base_row["mmlu_acc"])
    if "gsm8k" in selected:
        for row in rows.values():
            row["gsm8k_retention"] = _retention(row["gsm8k_em"], base_row["gsm8k_em"])

    if outfile is None:
        outfile = DEFAULT_PROCESSED_DIR / "summary.csv"
    outfile.parent.mkdir(parents=True, exist_ok=True)

    ordered_variants = order_variants(rows)

    with open(outfile, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        for variant in ordered_variants:
            writer.writerow(rows[variant])

    elapsed_total = time.monotonic() - pipeline_start
    console.banner(f"\nAll {total} models evaluated in {elapsed_total / 60:.1f} min.")
    _print_summary_table(rows, ordered_variants)
    console.success(f"\nDone: {outfile}")

    _emit(
        on_progress, "pipeline_done", outfile=str(outfile), seconds=elapsed_total,
        rows=[rows[v] for v in ordered_variants], phases=selected,
    )
    return outfile


def _print_summary_table(rows: dict, ordered_variants: Sequence[str]) -> None:
    """Print the end-of-run comparison table."""

    def cell(value: Optional[float], width: int, spec: str) -> str:
        """Right-align a measurement, or "n/a" when its phase didn't run."""
        return f"{value:>{width}{spec}}" if value is not None else f"{'n/a':>{width}}"

    console.table_header(
        f"{'variant':<10} {'size (MB)':>10} {'ratio':>7} {'pp512':>9} {'tg128':>9} "
        f"{'mmlu ret.':>10} {'gsm8k ret.':>11}"
    )
    for variant in ordered_variants:
        row = rows[variant]
        console.plain(
            f"{variant:<10} {row['size_mb']:>10.1f} {row['compression_ratio']:>6.2f}x "
            f"{cell(row['pp512_tps'], 9, '.1f')} {cell(row['tg128_tps'], 9, '.1f')} "
            f"{cell(row['mmlu_retention'], 9, '.1%')} {cell(row['gsm8k_retention'], 10, '.1%')}"
        )
