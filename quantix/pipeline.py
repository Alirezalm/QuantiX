"""Run orchestration: which models, which phases, in what order.

This layer sequences measurements and reports progress. It never invokes a
binary itself — that is `engine/`'s job — and it never formats a figure or a
web response. Its output is a summary CSV today; from Phase 1 it also writes
to the measurement database.
"""

import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import console, provenance
from .config import (
    DEFAULT_CTX_SIZE,
    DEFAULT_DB_PATH,
    DEFAULT_GEN_TOKENS,
    DEFAULT_GGUF_DIR,
    DEFAULT_NGL,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_PROMPT_SIZES,
    DEFAULT_RESULTS_DIR,
    DEFAULT_REPETITIONS,
    QUANT_TYPES,
    model_family,
    model_variant,
    order_variants,
)
from .catalog import ModelFile, baseline_for, discover_models, group_by_family
from .db.store import Store
from .engine.llamacpp import benchmark_model, quantize_model
from .errors import PipelineCancelled, QuantixError
from .export import SUMMARY_CSV_FIELDS, export_run_csv, rows_for_run
from .measure import latency as latency_measure
from .measure import quality, size, throughput

# A progress sink: receives one structured event dict per pipeline milestone.
# The CLI leaves it unset — its own console output *is* the progress display —
# while `quantix ui` passes one in to drive the web progress view.
ProgressFn = Optional[Callable[[dict], None]]

# Polled between steps so a caller (the web UI) can stop a long pipeline.
CancelFn = Optional[Callable[[], bool]]

# SUMMARY_CSV_FIELDS is imported from export.py, which owns the CSV format;
# callers reaching for pipeline.SUMMARY_CSV_FIELDS still resolve it here.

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
    families: Optional[Sequence[str]] = None,
) -> list[Path]:
    """Benchmark every GGUF file in models/gguf.

    Args:
        prompt_sizes: Prompt sizes to test, applied to every model.
        gen_tokens: Tokens to generate per test, applied to every model.
        repetitions: Repetitions per test, applied to every model.
        ngl: Number of layers to offload to the GPU, applied to every model.
        on_progress: Optional structured-progress sink (see ProgressFn).
        should_cancel: Optional cancellation sink, polled between models.
        families: Restrict to these model families. None means all of them.

    Returns:
        The result file paths, one per .gguf file benchmarked, in family then
        ladder order.
    """
    grouped = _select_families(group_by_family(discover_models(DEFAULT_GGUF_DIR)), families)
    models = [model for members in grouped.values() for model in members]
    total = len(models)
    multi = len(grouped) > 1
    _emit(
        on_progress, "start", total=total,
        items=[f"{m.family}/{m.variant}" if multi else m.variant for m in models],
    )

    outfiles = []
    for i, model in enumerate(models, start=1):
        _check_cancelled(should_cancel)
        gguf_file, variant = model.path, model.variant
        label = f"{model.family}/{variant}" if multi else variant
        _emit(on_progress, "item_start", index=i, total=total, label=label)
        step_start = time.monotonic()
        outfile = benchmark_model(
            gguf_file, prompt_sizes=prompt_sizes, gen_tokens=gen_tokens,
            repetitions=repetitions, ngl=ngl,
            outfile=DEFAULT_RESULTS_DIR / f"{model.family}_{variant}_bench.json",
        )
        outfiles.append(outfile)
        _, tg = _throughput_by_size(throughput.parse_bench_file(str(outfile)))
        _emit(
            on_progress, "item_done", index=i, total=total, label=label,
            seconds=time.monotonic() - step_start,
            detail=f"tg{gen_tokens} {tg.get(gen_tokens, float('nan')):,.1f} tok/s",
        )

    _emit(on_progress, "done", total=total)
    return outfiles


def _throughput_by_size(records: list[dict]) -> tuple[dict[int, float], dict[int, float]]:
    """Split parsed llama-bench records into prompt and generation throughput maps.

    Both use llama-bench's own `avg_ts` — the mean of the per-repetition
    throughputs — rather than deriving a figure from the mean elapsed time.
    They differ by up to ~0.3%, and `avg_ts` is the mean that `stddev_ts`
    actually describes, so pairing any other value with that uncertainty would
    be incoherent.
    """
    prompt = {r["size"]: r["throughput"] for r in records if r["kind"] == "prompt"}
    generation = {r["size"]: r["throughput"] for r in records if r["kind"] == "generation"}
    return prompt, generation


def _run_parameters(
    selected: Sequence[str],
    latency_runs: int,
    limit: Optional[int],
    grouped: dict[str, list[ModelFile]],
    baselines: dict[str, ModelFile],
) -> dict:
    """Every setting this run will use, for `runs.params_json`.

    run_all drives benchmark_model() and the measure helpers at their defaults,
    so those defaults *are* this run's parameters and are recorded explicitly.
    What llama-bench then resolves for itself (thread count, batch sizes) is
    added under "realized" once the first benchmark reports it.
    """
    return {
        "phases": list(selected),
        "limit": limit,
        "latency_runs": latency_runs,
        "families": {
            family: {
                "variants": [m.variant for m in members],
                "baseline": baselines[family].variant,
            }
            for family, members in grouped.items()
        },
        "benchmark": {
            "prompt_sizes": list(DEFAULT_PROMPT_SIZES),
            "gen_tokens": DEFAULT_GEN_TOKENS,
            "repetitions": DEFAULT_REPETITIONS,
            "ngl": DEFAULT_NGL,
        },
        "latency": {
            "n_runs": latency_runs,
            "n_predict": latency_measure.DEFAULT_N_PREDICT,
            "prompt": latency_measure.DEFAULT_PROMPT,
            "ctx_size": DEFAULT_CTX_SIZE,
            "ngl": DEFAULT_NGL,
        },
        "eval": {"limit": limit, "ctx_size": DEFAULT_CTX_SIZE, "ngl": DEFAULT_NGL},
    }


def _select_families(
    grouped: dict[str, list[ModelFile]],
    families: Optional[Sequence[str]],
    variants: Optional[Sequence[str]] = None,
) -> dict[str, list[ModelFile]]:
    """Narrow the discovered models to the requested families and variants.

    Raises:
        QuantixError: If a named family doesn't exist, or the variant filter
            leaves nothing to measure.
    """
    if families:
        unknown = [f for f in families if f not in grouped]
        if unknown:
            raise QuantixError(
                f"Unknown model famil{'y' if len(unknown) == 1 else 'ies'}: "
                f"{', '.join(unknown)}. Found: {', '.join(grouped)}."
            )
        grouped = {f: grouped[f] for f in grouped if f in set(families)}

    if variants:
        wanted = {v.upper() for v in variants}
        grouped = {
            family: kept
            for family, members in grouped.items()
            if (kept := [m for m in members if m.variant.upper() in wanted])
        }
        if not grouped:
            raise QuantixError(
                f"No models match variant filter: {', '.join(variants)}."
            )

    return grouped


def _csv_targets(
    grouped: dict[str, list[ModelFile]], outfile: Optional[Path]
) -> dict[str, Path]:
    """Decide where each family's summary CSV goes.

    The flat CSV format has no family column, so a run covering several
    families writes one file each rather than interleaving them into a summary
    that no existing reader could take apart.
    """
    if len(grouped) == 1:
        family = next(iter(grouped))
        return {family: outfile or DEFAULT_PROCESSED_DIR / "summary.csv"}

    if outfile is not None:
        raise QuantixError(
            f"--outfile can't be used with {len(grouped)} model families "
            f"({', '.join(grouped)}), since each one gets its own CSV. "
            "Narrow the run with --family, or drop --outfile to write "
            "results/processed/<family>.csv."
        )
    return {family: DEFAULT_PROCESSED_DIR / f"{family}.csv" for family in grouped}


def run_all(
    latency_runs: int = DEFAULT_REPETITIONS,
    limit: Optional[int] = None,
    outfile: Optional[Path] = None,
    phases: Optional[Sequence[str]] = None,
    on_progress: ProgressFn = None,
    should_cancel: CancelFn = None,
    db_path: Optional[Path] = None,
    label: Optional[str] = None,
    families: Optional[Sequence[str]] = None,
    variants: Optional[Sequence[str]] = None,
) -> list[Path]:
    """Measure every variant of every model family, writing one CSV per family.

    Each measurement is written to the database together with the environment
    that produced it, and the CSVs are then exported from those rows — so a CSV
    is a view of the store rather than a second source of truth.

    Compression ratios and retention are scoped per family: a Q4_K_M of a 1B
    model and a Q4_K_M of an 8B model share a name and nothing else, so each
    family is measured against its own full-precision baseline.

    Args:
        latency_runs: Number of latency samples per model.
        limit: Optional cap on MMLU/GSM8K examples per subject/task.
        outfile: CSV path. Only valid when the run covers a single family.
        phases: Which of RUN_PHASES to measure, or None for all of them.
        on_progress: Optional structured-progress sink (see ProgressFn).
        should_cancel: Optional cancellation sink, polled between phases.
        db_path: Measurement database. Defaults to DEFAULT_DB_PATH.
        label: Optional human name for this run.
        families: Restrict the run to these families. None means all of them.
        variants: Restrict the run to these quantization types (e.g. Q4_K_M).

    Returns:
        The CSV paths written, one per family, in family order.

    Raises:
        QuantixError: If no GGUF files were found, a named family or phase
            does not exist, or --outfile was given for a multi-family run.
        PipelineCancelled: If should_cancel asks the pipeline to stop.
    """
    selected = resolve_phases(phases)

    discovered = discover_models(DEFAULT_GGUF_DIR)
    if not discovered:
        raise QuantixError(f"No .gguf files found in {DEFAULT_GGUF_DIR}.")

    grouped = _select_families(group_by_family(discovered), families, variants)
    baselines = {family: baseline_for(members) for family, members in grouped.items()}
    targets = _csv_targets(grouped, outfile)
    total = sum(len(members) for members in grouped.values())

    console.banner(
        f"\nRunning {len(selected)} phase{'s' if len(selected) != 1 else ''} "
        f"({', '.join(selected)}) on {total} model{'s' if total != 1 else ''} "
        f"across {len(grouped)} famil{'y' if len(grouped) == 1 else 'ies'} "
        f"from {DEFAULT_GGUF_DIR}"
    )
    for family, members in grouped.items():
        console.detail(
            f"     {family}: {len(members)} variant(s), baseline {baselines[family].variant}"
        )
    if limit is not None and {"mmlu", "gsm8k"} & set(selected):
        console.notice(f"Quality evals capped at {limit} example(s)/subject (smoke-test mode).")

    environment = provenance.capture(_version())
    console.detail(f"     {environment.summary()}")

    pipeline_start = time.monotonic()
    _emit(
        on_progress, "pipeline_start", total=total,
        # Flat variant list kept for readers that predate multi-family runs.
        variants=list(dict.fromkeys(m.variant for m in discovered)),
        families=[
            {
                "family": family,
                "variants": [m.variant for m in members],
                "baseline": baselines[family].variant,
            }
            for family, members in grouped.items()
        ],
        phases=selected,
        baseline=baselines[next(iter(grouped))].variant,
        limit=limit, latency_runs=latency_runs,
        provenance=environment.summary(),
    )

    params = _run_parameters(selected, latency_runs, limit, grouped, baselines)

    with Store.open(db_path or DEFAULT_DB_PATH) as store:
        run_id = store.create_run(**environment.as_columns(), params=params, label=label)
        if limit is not None and {"mmlu", "gsm8k"} & set(selected):
            store.add_check(
                run_id, "eval_limit", "warn",
                f"MMLU/GSM8K capped at {limit} example(s) per subject/task. Accuracy "
                "from a sample this small is not comparable to a full evaluation.",
            )

        try:
            _measure_families(
                store, run_id, grouped, baselines, selected, latency_runs, limit,
                params, on_progress, should_cancel,
            )
        except PipelineCancelled:
            store.finish_run(run_id, "cancelled")
            raise
        except BaseException:
            store.finish_run(run_id, "failed")
            raise

        store.finish_run(run_id, "completed")

        run_row = store.get_run(run_id)
        checks = store.checks_for_run(run_id)
        outfiles = []
        exported = {}
        for family, target in targets.items():
            export_run_csv(store, run_id, target, family=family)
            provenance.write_sidecar(target, run_row, checks, family=family)
            exported[family] = {
                row["variant"]: row for row in rows_for_run(store, run_id, family=family)
            }
            outfiles.append(target)

    elapsed_total = time.monotonic() - pipeline_start
    console.banner(f"\nAll {total} models evaluated in {elapsed_total / 60:.1f} min.")
    for family, rows in exported.items():
        if len(exported) > 1:
            console.heading(f"\n{family}  (baseline {baselines[family].variant})")
        _print_summary_table(rows, order_variants(rows))

    console.success(f"\nDone: {', '.join(str(f) for f in outfiles)}")
    console.detail(f"     run {run_id} in {db_path or DEFAULT_DB_PATH}")

    _emit(
        on_progress, "pipeline_done",
        outfile=str(outfiles[0]) if outfiles else None,
        outfiles=[str(f) for f in outfiles],
        seconds=elapsed_total,
        rows=[row for rows in exported.values() for row in rows.values()],
        phases=selected, run_id=run_id,
        families=list(exported),
    )
    return outfiles


def _version() -> str:
    """Return the running Quantix version.

    Imported lazily: `quantix/__init__.py` imports this module, so a top-level
    import here would be circular.
    """
    from . import __version__

    return __version__


def _measure_families(
    store: Store,
    run_id: int,
    grouped: dict[str, list[ModelFile]],
    baselines: dict[str, ModelFile],
    selected: Sequence[str],
    latency_runs: int,
    limit: Optional[int],
    params: dict,
    on_progress: ProgressFn,
    should_cancel: CancelFn,
) -> None:
    """Measure every variant of every family, writing each value as it lands.

    Families are measured one after another rather than interleaved: a run is
    already ordered, and mixing families would make the eventual thermal-drift
    analysis (Phase 3) harder to read, not easier.
    """
    total = sum(len(members) for members in grouped.values())
    index = 0
    state = {"seq": 0, "provenance_recorded": False}

    for family, members in grouped.items():
        baseline = baselines[family]
        for model in members:
            index += 1
            _measure_one_model(
                store, run_id, model, baseline, family, index, total, selected,
                latency_runs, limit, params, state, on_progress, should_cancel,
            )


def _measure_one_model(
    store: Store,
    run_id: int,
    model: ModelFile,
    baseline: ModelFile,
    family: str,
    index: int,
    total: int,
    selected: Sequence[str],
    latency_runs: int,
    limit: Optional[int],
    params: dict,
    state: dict,
    on_progress: ProgressFn,
    should_cancel: CancelFn,
) -> None:
    """Put one GGUF through the selected phases, recording every result.

    `state` carries the run-wide measurement counter and whether llama-bench
    provenance has been folded into the run row yet, both of which have to
    survive across models.
    """
    variant = model.variant
    gguf_file = model.path
    model_start = time.monotonic()

    console.heading(f"\n[{index}/{total}] === {family} / {variant} ({gguf_file.name}) ===")
    _check_cancelled(should_cancel)
    _emit(on_progress, "model_start", index=index, total=total, variant=variant,
          family=family, file=gguf_file.name, phases=selected)

    model_id = store.upsert_model(
        family=family,
        variant=variant,
        path=str(gguf_file),
        size_bytes=gguf_file.stat().st_size,
        is_baseline=(gguf_file == baseline.path),
    )

    if "throughput" in selected:
        console.step("  -> throughput benchmark (llama-bench)...")
        _emit(on_progress, "phase_start", index=index, variant=variant,
              family=family, phase="throughput")
        step_start = time.monotonic()
        # Name the output per family so two models' benchmarks cannot collide
        # on a shared variant tag.
        bench_file = benchmark_model(
            gguf_file, outfile=DEFAULT_RESULTS_DIR / f"{family}_{variant}_bench.json"
        )
        records = throughput.parse_bench_file(str(bench_file))
        store.add_artifact(run_id, "bench_json", str(bench_file), model_id)

        if records:
            raw = records[0]["raw"]
            # llama-bench knows the parameter count and architecture; recording
            # them on the model is what lets cross-family figures plot quality
            # against model size.
            store.upsert_model(
                family=family, variant=variant, path=str(gguf_file),
                size_bytes=gguf_file.stat().st_size,
                n_params=raw.get("model_n_params"), model_type=raw.get("model_type"),
                is_baseline=(gguf_file == baseline.path),
            )
            # Only llama-bench names the GPU and the active backends, and it
            # describes the build that actually ran rather than whatever is on
            # disk now — so it supersedes what we captured at startup, once.
            if not state["provenance_recorded"]:
                store.update_run(run_id, **provenance.from_bench_record(raw))
                params["realized"] = provenance.realized_bench_params(raw)
                store.set_run_params(run_id, params)
                state["provenance_recorded"] = True

        for record in records:
            is_prompt = record["kind"] == "prompt"
            state["seq"] += 1
            store.add_measurement(
                run_id=run_id, model_id=model_id, phase="throughput",
                metric="prompt_throughput" if is_prompt else "gen_throughput",
                value=record["throughput"], stderr=record["stderr"], n=record["n"],
                unit="tok/s",
                params={("n_prompt" if is_prompt else "n_gen"): record["size"]},
                seq=state["seq"],
            )

        pp, tg = _throughput_by_size(records)
        console.detail(
            f"     done in {time.monotonic() - step_start:.1f}s "
            f"(pp512 {pp.get(512, float('nan')):.1f} tok/s, tg128 {tg.get(128, float('nan')):.1f} tok/s)"
        )
        _emit(
            on_progress, "phase_done", index=index, variant=variant, family=family,
            phase="throughput", seconds=time.monotonic() - step_start,
            detail=f"pp512 {pp.get(512, float('nan')):,.0f} · tg128 {tg.get(128, float('nan')):,.1f} tok/s",
        )
        _check_cancelled(should_cancel)

    if "latency" in selected:
        console.step(f"  -> latency/memory profile ({latency_runs} requests)...")
        _emit(on_progress, "phase_start", index=index, variant=variant,
              family=family, phase="latency")
        step_start = time.monotonic()
        latency = latency_measure.measure_latency_stats(str(gguf_file), n_runs=latency_runs)
        for metric, key, unit in (
            ("ttft_p50", "ttft_median_ms", "ms"),
            ("ttft_p95", "ttft_p95_ms", "ms"),
            ("e2e_p50", "e2e_median_ms", "ms"),
            ("peak_rss", "peak_rss_mb", "MiB"),
        ):
            state["seq"] += 1
            store.add_measurement(
                run_id=run_id, model_id=model_id, phase="latency", metric=metric,
                value=latency[key], n=latency_runs, unit=unit, seq=state["seq"],
            )
        console.detail(
            f"     done in {time.monotonic() - step_start:.1f}s "
            f"(TTFT median {latency['ttft_median_ms']:.0f}ms, peak RSS {latency['peak_rss_mb']:.0f}MB)"
        )
        _emit(
            on_progress, "phase_done", index=index, variant=variant, family=family,
            phase="latency", seconds=time.monotonic() - step_start,
            detail=f"TTFT {latency['ttft_median_ms']:,.0f} ms · {latency['peak_rss_mb']:,.0f} MB peak",
        )
        _check_cancelled(should_cancel)

    for phase, metric, measure_fn, noun in (
        ("mmlu", "mmlu_acc", quality.mmlu_accuracy, "accuracy"),
        ("gsm8k", "gsm8k_em", quality.gsm8k_accuracy, "exact match"),
    ):
        if phase not in selected:
            continue
        console.step(f"  -> {phase.upper()} eval...")
        _emit(on_progress, "phase_start", index=index, variant=variant,
              family=family, phase=phase)
        step_start = time.monotonic()
        score = measure_fn(str(gguf_file), limit=limit)
        state["seq"] += 1
        store.add_measurement(
            run_id=run_id, model_id=model_id, phase=phase, metric=metric,
            value=score, unit="ratio", params={"limit": limit}, seq=state["seq"],
        )
        console.detail(
            f"     done in {time.monotonic() - step_start:.1f}s ({noun} {score:.1%})"
        )
        _emit(
            on_progress, "phase_done", index=index, variant=variant, family=family,
            phase=phase, seconds=time.monotonic() - step_start,
            detail=f"{score:.1%} {noun}",
        )
        if phase != "gsm8k":
            _check_cancelled(should_cancel)

    console.success(
        f"[{index}/{total}] {family} / {variant} complete in "
        f"{time.monotonic() - model_start:.1f}s "
        f"({total - index} model{'s' if total - index != 1 else ''} remaining)"
    )
    _emit(
        on_progress, "model_done", index=index, total=total, variant=variant,
        family=family, seconds=time.monotonic() - model_start,
    )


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
