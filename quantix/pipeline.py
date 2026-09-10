"""Run orchestration: which models, which phases, in what order.

This layer sequences measurements and reports progress. It never invokes a
binary itself — that is `engine/`'s job — and it never formats a figure or a
web response. Every measurement it takes is written to the measurement
database, and the summary CSVs are exported from those rows.
"""

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import console, provenance
from .config import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_CTX_SIZE,
    DEFAULT_DB_PATH,
    DEFAULT_GEN_TOKENS,
    DEFAULT_GGUF_DIR,
    DEFAULT_LOGITS_DIR,
    DEFAULT_NGL,
    DEFAULT_PPL_CHUNKS,
    DEFAULT_PPL_CTX_SIZE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_PROMPT_SIZES,
    DEFAULT_RESULTS_DIR,
    DEFAULT_REPETITIONS,
    DEFAULT_SEED,
    QUANT_TYPES,
    order_variants,
)
from .catalog import ModelFile, baseline_for, discover_models, group_by_family
from .db.store import Store
from .engine.llamacpp import benchmark_model, quantize_model
from .errors import PipelineCancelled, QuantixError
from .export import _LEGACY_PROMPT_SIZES, export_run_csv, rows_for_run
from .measure import latency as latency_measure
from .measure import divergence, quality, throughput

# A progress sink: receives one structured event dict per pipeline milestone.
# The CLI leaves it unset — its own console output *is* the progress display —
# while `quantix ui` passes one in to drive the web progress view.
ProgressFn = Optional[Callable[[dict], None]]

# Polled between steps so a caller (the web UI) can stop a long pipeline.
CancelFn = Optional[Callable[[], bool]]

# The measurement phases `run_all` can put a model through, in run order.
# Published in its pipeline_start event so a progress view can lay out a grid
# before any results land.
# Ordered cheapest first, so a run that is going to fail does so early and a
# cancelled one leaves the most useful partial result.
RUN_PHASES = ["throughput", "latency", "perplexity", "kld", "mmlu", "gsm8k"]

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
    "perplexity": {
        "label": "Perplexity",
        "summary": "Loss on a fixed calibration corpus — the standard measure of "
                   "what quantization costs, and far more sensitive than a task score.",
        "metrics": ["PPL"],
        "fields": ["ppl"],
        "cost": "medium",
    },
    "kld": {
        "label": "KL divergence",
        "summary": "How far each variant's output distribution moved from its own "
                   "full-precision baseline, token by token over the same corpus.",
        "metrics": ["mean KLD", "median KLD", "99% KLD", "top-1 agreement"],
        "fields": ["ppl_ratio", "kld_mean", "kld_median", "kld_p90", "kld_p95",
                   "kld_p99", "kld_max", "top1_agreement", "delta_p_rms"],
        "cost": "medium",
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


# Phases that cannot run without a calibration corpus.
CORPUS_PHASES = ("perplexity", "kld")


@dataclass
class CorpusSpec:
    """The calibration text a perplexity or KLD run is scored against.

    Recorded in full because perplexity is only comparable between models
    measured on the *same* text: two runs with different corpora produce
    numbers that look alike and mean different things.
    """

    path: Path
    size_bytes: int
    sha256: str
    ctx_size: int = DEFAULT_PPL_CTX_SIZE
    chunks: int = DEFAULT_PPL_CHUNKS
    seed: int = DEFAULT_SEED

    def as_params(self) -> dict:
        return {
            "path": str(self.path),
            "bytes": self.size_bytes,
            "sha256": self.sha256,
            "ctx_size": self.ctx_size,
            "chunks": self.chunks,
            "seed": self.seed,
        }


def load_corpus(
    path: Path,
    ctx_size: int = DEFAULT_PPL_CTX_SIZE,
    chunks: int = DEFAULT_PPL_CHUNKS,
    seed: int = DEFAULT_SEED,
) -> CorpusSpec:
    """Read a calibration corpus and fingerprint it.

    Raises:
        QuantixError: If the file is missing or empty.
    """
    if not path.is_file():
        raise QuantixError(
            f"Calibration corpus {path} not found. Perplexity and KL-divergence "
            "score a model against a fixed body of text, and the numbers only "
            "compare across models measured on the same one — so Quantix does not "
            "invent it. Point --corpus at any plain-text file (the wikitext-2 raw "
            "test set is the usual choice), or drop one at "
            f"{DEFAULT_CORPUS_PATH}."
        )
    data = path.read_bytes()
    if not data.strip():
        raise QuantixError(f"Calibration corpus {path} is empty.")
    return CorpusSpec(
        path=path,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        ctx_size=ctx_size,
        chunks=chunks,
        seed=seed,
    )


@dataclass
class MeasurementOptions:
    """Every knob the measurement phases take, in one place.

    `run` used to drive each tool at its default and record those defaults as
    though they had been chosen, which made the recorded parameters a claim
    about configurability that did not exist. They are real settings now, and
    what is recorded is what ran.

    Grouped by the phase that reads them; `ngl` and `ctx_size` are shared
    because the same values go to llama-bench, llama-server and
    llama-perplexity, and letting them drift between phases within one run
    would make the phases incomparable.
    """

    # throughput (llama-bench)
    prompt_sizes: list[int] = field(default_factory=lambda: list(DEFAULT_PROMPT_SIZES))
    gen_tokens: int = DEFAULT_GEN_TOKENS
    repetitions: int = DEFAULT_REPETITIONS

    # latency (llama-server, over HTTP)
    latency_runs: int = DEFAULT_REPETITIONS
    latency_tokens: int = latency_measure.DEFAULT_N_PREDICT

    # perplexity / KL divergence (llama-perplexity)
    corpus: Optional[CorpusSpec] = None

    # task evaluations (lm-evaluation-harness)
    limit: Optional[int] = None

    # shared across every phase that loads a model
    ngl: int = DEFAULT_NGL
    ctx_size: int = DEFAULT_CTX_SIZE

    def as_params(self) -> dict:
        """The settings this run used, for `runs.params_json`."""
        params = {
            "throughput": {
                "prompt_sizes": list(self.prompt_sizes),
                "gen_tokens": self.gen_tokens,
                "repetitions": self.repetitions,
                "ngl": self.ngl,
            },
            "latency": {
                "n_runs": self.latency_runs,
                "n_predict": self.latency_tokens,
                "prompt": latency_measure.DEFAULT_PROMPT,
                "ctx_size": self.ctx_size,
                "ngl": self.ngl,
            },
            "eval": {"limit": self.limit, "ctx_size": self.ctx_size, "ngl": self.ngl},
        }
        if self.corpus is not None:
            params["corpus"] = self.corpus.as_params()
        return params


@dataclass
class KldContext:
    """Saved baseline logits that one family's variants are compared against.

    Scoped to a single family by construction. A KL divergence is only
    meaningful against the *same model's* full-precision distribution, so these
    logits are never shared across families — a different family gets its own
    file, generated from its own baseline.
    """

    family: str
    baseline_variant: str
    baseline_path: Path
    logits_file: Path

    def cleanup(self) -> None:
        """Delete the logits file.

        They are roughly 60 MB per chunk for a 128k-vocabulary model, so a
        default run leaves several gigabytes behind if this is skipped.
        """
        self.logits_file.unlink(missing_ok=True)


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


def _resolve_corpus_phases(
    selected: list[str],
    *,
    requested_explicitly: bool,
    corpus: Path,
    ctx_size: int,
    chunks: int,
) -> tuple[list[str], Optional[CorpusSpec], Optional[str]]:
    """Decide whether the corpus-backed phases can run, and load the corpus.

    A missing corpus is an error when the user asked for these phases by name,
    and a skip-with-notice when they came from the default "measure everything"
    — otherwise adding these phases would break every existing `quantix run`.

    Selecting both `perplexity` and `kld` is redundant: a divergence pass
    reports the variant's own perplexity in the same pass, and the baseline's
    comes from generating its logits. The standalone phase is dropped so the
    work is not done twice.

    Returns:
        (phases to run, the corpus if loaded, a note to print).
    """
    wanted = [p for p in CORPUS_PHASES if p in selected]
    if not wanted:
        return selected, None, None

    try:
        spec = load_corpus(corpus, ctx_size=ctx_size, chunks=chunks)
    except QuantixError:
        if requested_explicitly:
            raise
        remaining = [p for p in selected if p not in CORPUS_PHASES]
        return remaining, None, (
            f"No calibration corpus at {corpus}: skipping "
            f"{' and '.join(wanted)}. Pass --corpus to measure them."
        )

    note = None
    if "kld" in selected and "perplexity" in selected:
        selected = [p for p in selected if p != "perplexity"]
        note = ("Perplexity is measured as part of the KL-divergence pass; "
                "skipping the separate perplexity run.")
    return selected, spec, note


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


def _run_parameters(
    selected: Sequence[str],
    options: MeasurementOptions,
    grouped: dict[str, list[ModelFile]],
    baselines: dict[str, ModelFile],
) -> dict:
    """Everything this run was invoked with, for `runs.params_json`.

    The per-phase settings come from `options`, so what is recorded is what the
    tools were actually given rather than the defaults they happen to have.
    """
    return {
        "phases": list(selected),
        "limit": options.limit,
        "latency_runs": options.latency_runs,
        "families": {
            family: {
                "baseline": baselines[family].variant,
                "variants": [m.variant for m in members],
            }
            for family, members in grouped.items()
        },
        **options.as_params(),
    }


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
    corpus: Optional[Path] = None,
    ppl_chunks: int = DEFAULT_PPL_CHUNKS,
    ppl_ctx_size: int = DEFAULT_PPL_CTX_SIZE,
    prompt_sizes: Optional[Sequence[int]] = None,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    repetitions: int = DEFAULT_REPETITIONS,
    latency_tokens: int = latency_measure.DEFAULT_N_PREDICT,
    ngl: int = DEFAULT_NGL,
    ctx_size: int = DEFAULT_CTX_SIZE,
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
        corpus: Calibration text for the perplexity and KL-divergence phases.
            Defaults to data/calibration.txt.
        ppl_chunks: Chunks of the corpus to score.
        ppl_ctx_size: Tokens per chunk.
        prompt_sizes: Prompt lengths for the throughput phase (llama-bench -p).
        gen_tokens: Tokens generated per throughput test (-n).
        repetitions: Repetitions per throughput test (-r).
        latency_tokens: Tokens generated per latency sample.
        ngl: Layers offloaded to the GPU, for every phase that loads a model.
        ctx_size: Context size for the latency, MMLU and GSM8K phases.

    Returns:
        The CSV paths written, one per family, in family order.

    Raises:
        QuantixError: If no GGUF files were found, a named family or phase
            does not exist, or --outfile was given for a multi-family run.
        PipelineCancelled: If should_cancel asks the pipeline to stop.
    """
    selected = resolve_phases(phases)
    selected, corpus_spec, corpus_note = _resolve_corpus_phases(
        selected,
        requested_explicitly=phases is not None,
        corpus=corpus or DEFAULT_CORPUS_PATH,
        ctx_size=ppl_ctx_size,
        chunks=ppl_chunks,
    )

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
    if corpus_note:
        console.notice(corpus_note)
    if corpus_spec is not None:
        console.detail(
            f"     corpus {corpus_spec.path} · {corpus_spec.chunks} chunks of "
            f"{corpus_spec.ctx_size} tokens · sha256 {corpus_spec.sha256[:12]}"
        )
    if limit is not None and {"mmlu", "gsm8k"} & set(selected):
        console.notice(f"Quality evals capped at {limit} example(s)/subject (smoke-test mode).")

    # The flat CSV has columns only for the conventional sizes. Everything
    # measured reaches the database either way, but a reader looking at the CSV
    # would otherwise just see empty throughput columns and assume a failure.
    if "throughput" in selected:
        orphaned = [p for p in (prompt_sizes or DEFAULT_PROMPT_SIZES)
                    if p not in _LEGACY_PROMPT_SIZES]
        if orphaned or gen_tokens != DEFAULT_GEN_TOKENS:
            console.notice(
                "Non-standard throughput sizes: the CSV has columns only for "
                f"pp{'/pp'.join(str(p) for p in _LEGACY_PROMPT_SIZES)} and "
                f"tg{DEFAULT_GEN_TOKENS}. Everything measured is in the database; "
                "query it or use `quantix db show` for the rest."
            )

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

    options = MeasurementOptions(
        prompt_sizes=list(prompt_sizes) if prompt_sizes else list(DEFAULT_PROMPT_SIZES),
        gen_tokens=gen_tokens,
        repetitions=repetitions,
        latency_runs=latency_runs,
        latency_tokens=latency_tokens,
        corpus=corpus_spec,
        limit=limit,
        ngl=ngl,
        ctx_size=ctx_size,
    )
    params = _run_parameters(selected, options, grouped, baselines)

    with Store.open(db_path or DEFAULT_DB_PATH) as store:
        run_id = store.create_run(**environment.as_columns(), params=params, label=label)
        if corpus_spec is not None:
            # Perplexity is corpus-relative, so a reader comparing two runs has
            # to be able to see whether they used the same text.
            store.add_check(
                run_id, "corpus", "pass",
                f"Perplexity/KLD scored on {corpus_spec.path} "
                f"({corpus_spec.chunks} chunks of {corpus_spec.ctx_size} tokens, "
                f"sha256 {corpus_spec.sha256[:16]}). Only comparable with runs "
                "using the same corpus.",
            )
        if limit is not None and {"mmlu", "gsm8k"} & set(selected):
            store.add_check(
                run_id, "eval_limit", "warn",
                f"MMLU/GSM8K capped at {limit} example(s) per subject/task. Accuracy "
                "from a sample this small is not comparable to a full evaluation.",
            )

        try:
            _measure_families(
                store, run_id, grouped, baselines, selected, options,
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
    options: MeasurementOptions,
    params: dict,
    on_progress: ProgressFn,
    should_cancel: CancelFn,
) -> None:
    """Measure every variant of every family, writing each value as it lands.

    Families are measured one after another rather than interleaved: a run is
    already ordered, and mixing families would put a family's variants in
    different thermal states from each other for no benefit.

    When the KLD phase is selected, each family first has its baseline's logits
    written to disk; every variant of that family is then compared against them
    and the file is deleted before moving on. The logits are per family by
    construction — a divergence against another model's distribution would be a
    number with no meaning.
    """
    total = sum(len(members) for members in grouped.values())
    index = 0
    state = {"seq": 0, "provenance_recorded": False}

    for family, members in grouped.items():
        baseline = baselines[family]
        kld = None
        if "kld" in selected and options.corpus is not None:
            kld = _prepare_family_logits(
                store, run_id, family, baseline, members, options, state,
            )
        try:
            for model in members:
                index += 1
                _measure_one_model(
                    store, run_id, model, baseline, family, index, total, selected,
                    options, params, state, on_progress, should_cancel, kld,
                )
        finally:
            if kld is not None:
                kld.cleanup()


def _prepare_family_logits(
    store: Store,
    run_id: int,
    family: str,
    baseline: ModelFile,
    members: Sequence[ModelFile],
    options: MeasurementOptions,
    state: dict,
) -> Optional[KldContext]:
    """Write the family baseline's logits, and record its perplexity.

    Returns None when the family has nothing to compare — a single-variant
    family would pay for gigabytes of logits that no later pass reads.
    """
    if len(members) < 2:
        console.detail(
            f"     {family} has only {baseline.variant}; nothing to diverge from, "
            "skipping logits"
        )
        return None

    logits_file = DEFAULT_LOGITS_DIR / f"{family}.logits"
    logfile = DEFAULT_RESULTS_DIR / f"{family}_{baseline.variant}_ppl.log"
    console.step(f"  -> saving {family} baseline logits ({baseline.variant})...")
    step_start = time.monotonic()

    corpus = options.corpus
    metrics = divergence.save_base_logits(
        str(baseline.path), corpus.path, logits_file, logfile,
        ctx_size=corpus.ctx_size, chunks=corpus.chunks, seed=corpus.seed,
        ngl=options.ngl,
    )

    model_id = store.upsert_model(
        family=family, variant=baseline.variant, path=str(baseline.path),
        size_bytes=baseline.size_bytes, is_baseline=True,
    )
    store.add_artifact(run_id, "ppl_log", str(logfile), model_id)
    # The baseline's perplexity comes out of this pass whether or not the
    # perplexity phase was selected. It was measured, so it is recorded.
    _store_metrics(store, run_id, model_id, {"ppl": metrics.get("ppl")},
                   phase="perplexity", state=state, corpus=corpus)

    size_gb = logits_file.stat().st_size / 1e9 if logits_file.exists() else 0.0
    console.detail(
        f"     done in {time.monotonic() - step_start:.1f}s "
        f"(baseline PPL {metrics['ppl'].value:.4f}, {size_gb:.1f} GB of logits)"
        if metrics.get("ppl") else
        f"     done in {time.monotonic() - step_start:.1f}s ({size_gb:.1f} GB of logits)"
    )
    return KldContext(
        family=family, baseline_variant=baseline.variant,
        baseline_path=baseline.path, logits_file=logits_file,
    )


def _store_metrics(
    store: Store,
    run_id: int,
    model_id: int,
    metrics: dict,
    *,
    phase: str,
    state: dict,
    corpus: CorpusSpec,
) -> None:
    """Write a parsed metric set, skipping anything the tool did not report."""
    for name, metric in metrics.items():
        if metric is None:
            continue
        state["seq"] += 1
        store.add_measurement(
            run_id=run_id, model_id=model_id, phase=phase, metric=name,
            value=metric.value, stderr=metric.stderr, n=corpus.chunks,
            unit=metric.unit,
            params={"corpus_sha256": corpus.sha256, "chunks": corpus.chunks,
                    "ctx_size": corpus.ctx_size},
            seq=state["seq"],
        )


def _rss_text(latency: dict) -> str:
    """Describe peak memory, or say it could not be sampled.

    None here means the OS stopped letting us read the server's task info
    mid-run — see measure_latency_stats. Printing "0 MB" would read as a
    measurement.
    """
    peak = latency.get("peak_rss_mb")
    return f"peak RSS {peak:,.0f} MB" if peak is not None else "peak RSS unavailable"


def _measure_one_model(
    store: Store,
    run_id: int,
    model: ModelFile,
    baseline: ModelFile,
    family: str,
    index: int,
    total: int,
    selected: Sequence[str],
    options: MeasurementOptions,
    params: dict,
    state: dict,
    on_progress: ProgressFn,
    should_cancel: CancelFn,
    kld: Optional[KldContext] = None,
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
            gguf_file,
            prompt_sizes=options.prompt_sizes,
            gen_tokens=options.gen_tokens,
            repetitions=options.repetitions,
            ngl=options.ngl,
            outfile=DEFAULT_RESULTS_DIR / f"{family}_{variant}_bench.json",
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
        console.step(f"  -> latency/memory profile ({options.latency_runs} requests)...")
        _emit(on_progress, "phase_start", index=index, variant=variant,
              family=family, phase="latency")
        step_start = time.monotonic()
        latency = latency_measure.measure_latency_stats(
            str(gguf_file), n_runs=options.latency_runs,
            n_predict=options.latency_tokens, ctx_size=options.ctx_size, ngl=options.ngl,
        )
        for metric, key, unit in (
            ("ttft_p50", "ttft_median_ms", "ms"),
            ("ttft_p95", "ttft_p95_ms", "ms"),
            ("e2e_p50", "e2e_median_ms", "ms"),
            ("peak_rss", "peak_rss_mb", "MiB"),
        ):
            state["seq"] += 1
            store.add_measurement(
                run_id=run_id, model_id=model_id, phase="latency", metric=metric,
                value=latency[key], n=options.latency_runs, unit=unit, seq=state["seq"],
            )
        console.detail(
            f"     done in {time.monotonic() - step_start:.1f}s "
            f"(TTFT median {latency['ttft_median_ms']:.0f}ms, {_rss_text(latency)})"
        )
        _emit(
            on_progress, "phase_done", index=index, variant=variant, family=family,
            phase="latency", seconds=time.monotonic() - step_start,
            detail=f"TTFT {latency['ttft_median_ms']:,.0f} ms · {_rss_text(latency)}",
        )
        _check_cancelled(should_cancel)

    corpus = options.corpus
    if "perplexity" in selected and corpus is not None:
        console.step("  -> perplexity...")
        _emit(on_progress, "phase_start", index=index, variant=variant,
              family=family, phase="perplexity")
        step_start = time.monotonic()
        logfile = DEFAULT_RESULTS_DIR / f"{family}_{variant}_ppl.log"
        metrics = divergence.measure_perplexity(
            str(gguf_file), corpus.path, logfile,
            ctx_size=corpus.ctx_size, chunks=corpus.chunks, seed=corpus.seed,
            ngl=options.ngl,
        )
        store.add_artifact(run_id, "ppl_log", str(logfile), model_id)
        _store_metrics(store, run_id, model_id, metrics,
                       phase="perplexity", state=state, corpus=corpus)
        ppl = metrics.get("ppl")
        detail = f"PPL {ppl.value:.4f} ± {ppl.stderr:.4f}" if ppl else "no estimate"
        console.detail(f"     done in {time.monotonic() - step_start:.1f}s ({detail})")
        _emit(on_progress, "phase_done", index=index, variant=variant, family=family,
              phase="perplexity", seconds=time.monotonic() - step_start, detail=detail)
        _check_cancelled(should_cancel)

    if "kld" in selected and (corpus is None or kld is None):
        _emit(on_progress, "phase_skipped", index=index, variant=variant,
              family=family, phase="kld", detail="no baseline to compare against")

    if "kld" in selected and corpus is not None and kld is not None:
        is_baseline = gguf_file == kld.baseline_path
        console.step(
            "  -> KL divergence"
            + (" (baseline: 0 by definition, skipped)" if is_baseline else
               f" vs {kld.baseline_variant}...")
        )
        if is_baseline:
            # The baseline's divergence from itself is zero by construction, so
            # nothing is measured — but the grid cell has to resolve, or it
            # reads as a step that hung.
            _emit(on_progress, "phase_skipped", index=index, variant=variant,
                  family=family, phase="kld", detail="baseline · 0 by definition")
        else:
            _emit(on_progress, "phase_start", index=index, variant=variant,
                  family=family, phase="kld")
            step_start = time.monotonic()
            logfile = DEFAULT_RESULTS_DIR / f"{family}_{variant}_kld.log"
            metrics = divergence.measure_divergence(
                str(gguf_file), corpus.path, kld.logits_file, logfile,
                ctx_size=corpus.ctx_size, chunks=corpus.chunks, seed=corpus.seed,
                ngl=options.ngl,
            )
            store.add_artifact(run_id, "kld_log", str(logfile), model_id)
            # Perplexity falls out of the same pass, so it is stored under the
            # phase it belongs to rather than being remeasured.
            ppl = metrics.pop("ppl", None)
            if ppl is not None:
                _store_metrics(store, run_id, model_id, {"ppl": ppl},
                               phase="perplexity", state=state, corpus=corpus)
            _store_metrics(store, run_id, model_id, metrics,
                           phase="kld", state=state, corpus=corpus)

            mean = metrics.get("kld_mean")
            top1 = metrics.get("top1_agreement")
            detail = " · ".join(part for part in (
                f"KLD {mean.value:.4f} ± {mean.stderr:.4f}" if mean else None,
                f"top-1 {top1.value:.1%}" if top1 else None,
            ) if part) or "no statistics"
            console.detail(f"     done in {time.monotonic() - step_start:.1f}s ({detail})")
            _emit(on_progress, "phase_done", index=index, variant=variant, family=family,
                  phase="kld", seconds=time.monotonic() - step_start, detail=detail)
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
        score = measure_fn(
            str(gguf_file), limit=options.limit,
            ctx_size=options.ctx_size, ngl=options.ngl,
        )
        state["seq"] += 1
        store.add_measurement(
            run_id=run_id, model_id=model_id, phase=phase, metric=metric,
            value=score, unit="ratio", params={"limit": options.limit},
            seq=state["seq"],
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


# Columns the end-of-run table can show, in order: (field, heading, width, format).
# A column is printed only when some row has a value for it, so a run that
# measured only divergence prints divergence rather than a grid of "n/a".
_TABLE_COLUMNS = [
    ("size_mb", "size (MB)", 10, ".1f"),
    ("compression_ratio", "ratio", 7, ".2f"),
    ("pp512_tps", "pp512", 9, ".1f"),
    ("tg128_tps", "tg128", 9, ".1f"),
    ("ttft_median_ms", "TTFT ms", 9, ".0f"),
    ("ppl", "PPL", 9, ".3f"),
    ("kld_mean", "mean KLD", 9, ".4f"),
    ("top1_agreement", "top-1", 8, ".1%"),
    ("mmlu_retention", "mmlu ret.", 10, ".1%"),
    ("gsm8k_retention", "gsm8k ret.", 11, ".1%"),
]


def _print_summary_table(rows: dict, ordered_variants: Sequence[str]) -> None:
    """Print the end-of-run comparison table over whatever was measured."""
    columns = [
        column for column in _TABLE_COLUMNS
        if any(rows[v].get(column[0]) is not None for v in ordered_variants)
    ]

    def cell(value: Optional[float], width: int, spec: str) -> str:
        """Right-align a measurement, or "n/a" when its phase didn't run."""
        return f"{value:>{width}{spec}}" if value is not None else f"{'n/a':>{width}}"

    console.table_header(
        f"{'variant':<10} " + " ".join(f"{head:>{width}}" for _f, head, width, _s in columns)
    )
    for variant in ordered_variants:
        row = rows[variant]
        console.plain(
            f"{variant:<10} "
            + " ".join(cell(row.get(field), width, spec) for field, _h, width, spec in columns)
        )
