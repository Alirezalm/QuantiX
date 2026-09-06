"""Quantix CLI: download and quantize LLMs."""

import csv
import enum
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import typer

import utils

app = typer.Typer(help="Quantix: download and quantize LLMs.")

# Default root for models pulled from the Hugging Face Hub.
DEFAULT_MODELS_DIR = Path("models/hf")

# Default root for converted GGUF files.
DEFAULT_GGUF_DIR = Path("models/gguf")

# Default root for benchmark results.
DEFAULT_RESULTS_DIR = Path("results/raw")

# Default root for the summary CSV produced by `run`.
DEFAULT_PROCESSED_DIR = Path("results/processed")

# llama.cpp is cloned and built into the project root (see README); anchored
# to this file's own location rather than the caller's cwd so these resolve
# correctly regardless of where quantix is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parent
LLAMA_CPP_DIR = PROJECT_ROOT / "llama.cpp"
CONVERT_SCRIPT = LLAMA_CPP_DIR / "convert_hf_to_gguf.py"
QUANTIZE_BIN = LLAMA_CPP_DIR / "build/bin/llama-quantize"
BENCH_BIN = LLAMA_CPP_DIR / "build/bin/llama-bench"
SERVER_BIN = LLAMA_CPP_DIR / "build/bin/llama-server"

# llama-bench defaults, matching the project's standard benchmark invocation.
DEFAULT_PROMPT_SIZES = [128, 512, 2048]
DEFAULT_GEN_TOKENS = 128
DEFAULT_REPETITIONS = 10
DEFAULT_NGL = 99

# llama-server defaults, matching the project's standard serve invocation.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_CTX_SIZE = 4096
DEFAULT_PARALLEL = 1


class GGUFOutType(str, enum.Enum):
    """Output tensor types convert_hf_to_gguf.py accepts (its own --outtype choices)."""

    f32 = "f32"
    f16 = "f16"
    bf16 = "bf16"
    q8_0 = "q8_0"
    tq1_0 = "tq1_0"
    tq2_0 = "tq2_0"
    auto = "auto"


# Kept as a plain list for validating outtype when convert_to_gguf() is
# called directly (i.e. outside the CLI, where Typer enforces this itself).
GGUF_OUTTYPES = [t.value for t in GGUFOutType]


class QuantType(str, enum.Enum):
    """Quantization types this command supports (llama-quantize's own type names)."""

    q8_0 = "Q8_0"
    q6_k = "Q6_K"
    q5_k_m = "Q5_K_M"
    q4_k_m = "Q4_K_M"
    q3_k_m = "Q3_K_M"
    q2_k = "Q2_K"
    all = "all"


# All real quantization types (excludes the CLI-only "all" sentinel).
QUANT_TYPES = [t.value for t in QuantType if t is not QuantType.all]

# Outtypes that leave the weights at full precision, and so are the only
# legitimate *source* for llama-quantize. Quantizing an already-quantized file
# compounds the error of both passes, and the second pass has no original
# weights left to choose its scales from, so the result is strictly worse than
# quantizing the base file directly. "q8_0"/"tq*_0" are in GGUF_OUTTYPES
# because convert_hf_to_gguf.py can emit them, but they are quantized already.
BASE_OUTTYPES = ["f32", "f16", "bf16"]

# A progress sink: receives one structured event dict per pipeline milestone.
# The CLI leaves it unset — its own typer output *is* the progress display —
# while `quantix ui` passes one in to drive the web progress view.
ProgressFn = Optional[Callable[[dict], None]]

# Polled between steps so a caller (the web UI) can stop a long pipeline.
CancelFn = Optional[Callable[[], bool]]


class PipelineCancelled(Exception):
    """Raised when a `should_cancel` sink asks a pipeline to stop."""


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


@app.callback()
def callback():
    """Quantix: download and quantize LLMs."""
    # Typer collapses a single-command app to the top level (e.g. `quantix
    # MODEL_ID` instead of `quantix download MODEL_ID`). Registering this
    # callback keeps `download` addressable as an explicit subcommand as
    # more commands (e.g. `quantize`) are added.


def download_model(
    model_id: str,
    local_dir: Optional[Path] = None,
    revision: Optional[str] = None,
) -> Path:
    """Download a model repo from the Hugging Face Hub.

    Shells out to the `hf` CLI (from the huggingface_hub package) instead of
    calling its Python API directly, so downloads get the same resumable,
    multi-threaded transfer and live progress bars as running the command
    by hand.

    Args:
        model_id: Hugging Face repo id, e.g. "meta-llama/Llama-3.2-1B-Instruct".
        local_dir: Destination directory. Defaults to models/hf/<repo-name>.
        revision: Optional branch, tag, or commit SHA to download.

    Returns:
        The local directory the model was downloaded into.

    Raises:
        typer.Exit: If the `hf` CLI is missing or the download fails.
    """
    if shutil.which("hf") is None:
        typer.secho(
            "The `hf` CLI was not found. Install it with `pip install -U huggingface_hub`.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if local_dir is None:
        # e.g. "meta-llama/Llama-3.2-1B-Instruct" -> "models/hf/Llama-3.2-1B-Instruct"
        local_dir = DEFAULT_MODELS_DIR / model_id.split("/")[-1]

    command = ["hf", "download", model_id, "--local-dir", str(local_dir)]
    if revision is not None:
        command += ["--revision", revision]

    typer.secho(f"Downloading {model_id} -> {local_dir}", fg=typer.colors.CYAN)
    # Stream straight to the terminal so `hf`'s own progress bars render
    # live instead of being buffered and dumped once the process exits.
    result = subprocess.run(command)
    if result.returncode != 0:
        typer.secho(
            f"Download failed (exit code {result.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=result.returncode)

    typer.secho(f"Done: {local_dir}", fg=typer.colors.GREEN)
    return local_dir


def convert_to_gguf(
    model_dir: Path,
    outfile: Optional[Path] = None,
    outtype: str = "f16",
) -> Path:
    """Convert a local Hugging Face model directory to a GGUF file.

    Runs llama.cpp's convert_hf_to_gguf.py in-process (via sys.executable)
    so it shares this interpreter's venv, which is where its dependencies
    (torch, transformers, sentencepiece, ...) are installed.

    Args:
        model_dir: Path to a local Hugging Face model directory, e.g. the
            output of download_model(), such as models/hf/Llama-3.2-1B-Instruct.
        outfile: Path to write the GGUF file to. Defaults to
            models/gguf/<model-name>-<OUTTYPE>.gguf.
        outtype: Output tensor type. One of GGUF_OUTTYPES.

    Returns:
        The path the GGUF file was written to.

    Raises:
        typer.Exit: If outtype is invalid, llama.cpp isn't checked out, or
            the conversion fails.
    """
    if outtype not in GGUF_OUTTYPES:
        typer.secho(
            f"Invalid outtype '{outtype}'. Choose from: {', '.join(GGUF_OUTTYPES)}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if not CONVERT_SCRIPT.exists():
        typer.secho(
            f"{CONVERT_SCRIPT} not found. Clone llama.cpp into the project root (see README).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if outfile is None:
        # e.g. "Llama-3.2-1B-Instruct" + "f16" -> "llama-3.2-1b-instruct-F16.gguf"
        outfile = DEFAULT_GGUF_DIR / f"{model_dir.name.lower()}-{outtype.upper()}.gguf"

    # convert_hf_to_gguf.py opens --outfile directly; it won't create
    # missing parent directories itself.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(CONVERT_SCRIPT),
        str(model_dir),
        "--outfile",
        str(outfile),
        "--outtype",
        outtype,
    ]

    typer.secho(f"Converting {model_dir} -> {outfile}", fg=typer.colors.CYAN)
    # Stream straight to the terminal so the script's own progress output
    # renders live instead of being buffered and dumped once it exits.
    result = subprocess.run(command)
    if result.returncode != 0:
        typer.secho(
            f"Conversion failed (exit code {result.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=result.returncode)

    typer.secho(f"Done: {outfile}", fg=typer.colors.GREEN)
    return outfile


def _model_name(gguf_file: Path) -> str:
    """Strip a trailing type tag (e.g. "-F16", "-Q4_K_M") off a GGUF filename stem."""
    stem = gguf_file.stem
    for suffix in GGUF_OUTTYPES + QUANT_TYPES:
        if stem.upper().endswith(f"-{suffix.upper()}"):
            return stem[: -(len(suffix) + 1)]
    return stem


def _model_tag(gguf_file: Path) -> str:
    """Return a GGUF file's trailing type tag (e.g. "F16", "Q4_K_M"), or its full stem if none matches."""
    stem = gguf_file.stem
    for suffix in GGUF_OUTTYPES + QUANT_TYPES:
        if stem.upper().endswith(f"-{suffix.upper()}"):
            return stem[-len(suffix):]
    return stem


def is_base_gguf(gguf_file: Path) -> bool:
    """True if this GGUF still holds full-precision weights, so it can be quantized.

    Everything else in models/gguf is an *output* of quantization. Re-quantizing
    one stacks a second lossy pass on weights that already lost information, so
    the callers that offer quantization (the web UI, `quantize --all`) use this
    to keep the base file as the only source.
    """
    return _model_tag(gguf_file).lower() in BASE_OUTTYPES


def quantize_model(
    base_gguf: Path,
    quant_type: str,
    outfile: Optional[Path] = None,
) -> Path:
    """Quantize a GGUF file to a lower-precision format via llama-quantize.

    Args:
        base_gguf: Source GGUF file, typically an F16/F32 file produced by
            convert_to_gguf().
        quant_type: One of QUANT_TYPES, e.g. "Q4_K_M".
        outfile: Path to write the quantized file to. Defaults to
            models/gguf/<model-name>-<quant_type>.gguf, where <model-name>
            is base_gguf's name with its own type tag stripped.

    Returns:
        The path the quantized GGUF file was written to.

    Raises:
        typer.Exit: If quant_type is invalid, llama-quantize hasn't been
            built, or quantization fails.
    """
    if quant_type not in QUANT_TYPES:
        typer.secho(
            f"Invalid quantization type '{quant_type}'. Choose from: {', '.join(QUANT_TYPES)}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if not is_base_gguf(base_gguf):
        # Not fatal on the CLI — requantizing is occasionally a deliberate
        # experiment — but it is never what someone comparing variants wants.
        typer.secho(
            f"Warning: {base_gguf.name} is already quantized ({_model_tag(base_gguf)}); "
            f"{quant_type} would be a second lossy pass over lossy weights. "
            "Quantize the full-precision base file for a comparable result.",
            fg=typer.colors.YELLOW,
            err=True,
        )

    if not QUANTIZE_BIN.exists():
        typer.secho(
            f"{QUANTIZE_BIN} not found. Build llama.cpp first (see README).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if outfile is None:
        outfile = DEFAULT_GGUF_DIR / f"{_model_name(base_gguf)}-{quant_type}.gguf"

    # llama-quantize opens its output path directly; it won't create
    # missing parent directories itself.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    command = [str(QUANTIZE_BIN), str(base_gguf), str(outfile), quant_type]

    typer.secho(f"Quantizing {base_gguf} -> {outfile} ({quant_type})", fg=typer.colors.CYAN)
    # Stream straight to the terminal so llama-quantize's own progress
    # output renders live instead of being buffered and dumped once it exits.
    result = subprocess.run(command)
    if result.returncode != 0:
        typer.secho(
            f"Quantization failed (exit code {result.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=result.returncode)

    typer.secho(f"Done: {outfile}", fg=typer.colors.GREEN)
    return outfile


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


def benchmark_model(
    model: Path,
    prompt_sizes: Optional[list[int]] = None,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    repetitions: int = DEFAULT_REPETITIONS,
    ngl: int = DEFAULT_NGL,
    outfile: Optional[Path] = None,
) -> Path:
    """Benchmark a GGUF model with llama.cpp's llama-bench.

    Args:
        model: Path to the GGUF file to benchmark.
        prompt_sizes: Prompt sizes to test (llama-bench's -p). Defaults to
            DEFAULT_PROMPT_SIZES.
        gen_tokens: Tokens to generate per test (-n).
        repetitions: Repetitions per test (-r).
        ngl: Number of layers to offload to the GPU (-ngl).
        outfile: Path to write the JSON results to. Defaults to
            results/raw/<model-tag>_bench.json, where <model-tag> is the
            file's own trailing type tag, e.g. "Q4_K_M".

    Returns:
        The path the JSON results were written to.

    Raises:
        typer.Exit: If llama-bench hasn't been built or the run fails.
    """
    if prompt_sizes is None:
        prompt_sizes = DEFAULT_PROMPT_SIZES

    if not BENCH_BIN.exists():
        typer.secho(
            f"{BENCH_BIN} not found. Build llama.cpp first (see README).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if outfile is None:
        outfile = DEFAULT_RESULTS_DIR / f"{_model_tag(model)}_bench.json"

    # llama-bench's JSON output goes to stdout; we redirect that to outfile
    # ourselves (same as the project's `> results/raw/...` convention) while
    # leaving its progress logging on stderr to reach the terminal.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    command = [
        str(BENCH_BIN),
        "-m",
        str(model),
        "-p",
        ",".join(str(p) for p in prompt_sizes),
        "-n",
        str(gen_tokens),
        "-r",
        str(repetitions),
        "-ngl",
        str(ngl),
        "-o",
        "json",
    ]

    typer.secho(f"Benchmarking {model} -> {outfile}", fg=typer.colors.CYAN)
    with open(outfile, "wb") as f:
        result = subprocess.run(command, stdout=f)
    if result.returncode != 0:
        typer.secho(
            f"Benchmark failed (exit code {result.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=result.returncode)

    typer.secho(f"Done: {outfile}", fg=typer.colors.GREEN)
    return outfile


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
    _emit(on_progress, "start", total=total, items=[_model_tag(f) for f in gguf_files])

    outfiles = []
    for i, gguf_file in enumerate(gguf_files, start=1):
        _check_cancelled(should_cancel)
        variant = _model_tag(gguf_file)
        _emit(on_progress, "item_start", index=i, total=total, label=variant)
        step_start = time.monotonic()
        outfile = benchmark_model(
            gguf_file, prompt_sizes=prompt_sizes, gen_tokens=gen_tokens,
            repetitions=repetitions, ngl=ngl,
        )
        outfiles.append(outfile)
        tg = utils.generation_throughput(str(outfile))
        _emit(
            on_progress, "item_done", index=i, total=total, label=variant,
            seconds=time.monotonic() - step_start,
            detail=f"tg{gen_tokens} {tg.get(gen_tokens, float('nan')):,.1f} tok/s",
        )

    _emit(on_progress, "done", total=total)
    return outfiles


def serve_command(
    model: Path,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    parallel: int = DEFAULT_PARALLEL,
    ngl: int = DEFAULT_NGL,
    cache_prompt: bool = False,
) -> list[str]:
    """Build the llama-server argv for serving `model`.

    Shared by serve_model() (which runs it in the foreground) and the web UI
    (which runs it as a managed background process), so both launch a server
    configured identically.

    Raises:
        typer.Exit: If llama-server hasn't been built.
    """
    if not SERVER_BIN.exists():
        typer.secho(
            f"{SERVER_BIN} not found. Build llama.cpp first (see README).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    command = [
        str(SERVER_BIN),
        "-m",
        str(model),
        "-ngl",
        str(ngl),
        "-c",
        str(ctx_size),
        "--parallel",
        str(parallel),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if not cache_prompt:
        command.append("--no-cache-prompt")
    return command


def serve_model(
    model: Path,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    parallel: int = DEFAULT_PARALLEL,
    ngl: int = DEFAULT_NGL,
    cache_prompt: bool = False,
) -> int:
    """Serve a GGUF model over HTTP with llama.cpp's llama-server.

    Runs llama-server in the foreground; this call blocks until the server
    process exits (e.g. via Ctrl+C).

    Args:
        model: Path to the GGUF file to serve.
        host: Address to bind to.
        port: Port to listen on.
        ctx_size: Prompt context size (-c).
        parallel: Number of server slots (--parallel).
        ngl: Number of layers to offload to the GPU (-ngl).
        cache_prompt: Whether to enable prompt caching. Off by default,
            matching the project's standard invocation (--no-cache-prompt).

    Returns:
        The server process's exit code.

    Raises:
        typer.Exit: If llama-server hasn't been built.
    """
    command = serve_command(
        model, host=host, port=port, ctx_size=ctx_size, parallel=parallel,
        ngl=ngl, cache_prompt=cache_prompt,
    )

    typer.secho(f"Serving {model} on http://{host}:{port}", fg=typer.colors.CYAN)
    # Stream straight to the terminal so llama-server's own request logging
    # renders live; this blocks until the server exits (e.g. Ctrl+C).
    result = subprocess.run(command)
    return result.returncode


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


def resolve_phases(phases: Optional[Sequence[str]]) -> list[str]:
    """Normalize a requested phase selection into RUN_PHASES order.

    Args:
        phases: Phase names to run, in any order, or None for all of them.

    Returns:
        The selected phases in the canonical run order.

    Raises:
        typer.Exit: If a name isn't a phase, or the selection is empty.
    """
    if phases is None:
        return list(RUN_PHASES)

    requested = list(dict.fromkeys(phases))
    unknown = [p for p in requested if p not in RUN_PHASES]
    if unknown:
        typer.secho(
            f"Unknown phase(s): {', '.join(unknown)}. Choose from: {', '.join(RUN_PHASES)}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    selected = [p for p in RUN_PHASES if p in requested]
    if not selected:
        typer.secho(
            f"Select at least one phase to measure ({', '.join(RUN_PHASES)}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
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
    llama-bench) for throughput, utils.measure_latency_stats() for latency
    and peak memory, and utils.mmlu_accuracy()/utils.gsm8k_accuracy() for
    quality, then derives compression_ratio and per-metric retention against
    the F16 file.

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
        typer.Exit: If models/gguf has no .gguf files, or `phases` names a
            phase that doesn't exist.
        PipelineCancelled: If should_cancel asks the pipeline to stop.
    """
    selected = resolve_phases(phases)

    gguf_files = sorted(DEFAULT_GGUF_DIR.glob("*.gguf"))
    if not gguf_files:
        typer.secho(f"No .gguf files found in {DEFAULT_GGUF_DIR}.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # F16 is the uncompressed baseline every ratio/retention is measured against.
    base_file = next((f for f in gguf_files if _model_tag(f) == "F16"), gguf_files[0])

    total = len(gguf_files)
    typer.secho(
        f"\nRunning {len(selected)} phase{'s' if len(selected) != 1 else ''} "
        f"({', '.join(selected)}) on {total} model{'s' if total != 1 else ''} "
        f"from {DEFAULT_GGUF_DIR} (baseline: {_model_tag(base_file)})",
        fg=typer.colors.MAGENTA,
        bold=True,
    )
    if limit is not None and {"mmlu", "gsm8k"} & set(selected):
        typer.secho(
            f"Quality evals capped at {limit} example(s)/subject (smoke-test mode).",
            fg=typer.colors.YELLOW,
        )
    pipeline_start = time.monotonic()
    _emit(
        on_progress, "pipeline_start", total=total,
        variants=[_model_tag(f) for f in gguf_files],
        phases=selected, baseline=_model_tag(base_file),
        limit=limit, latency_runs=latency_runs,
    )

    rows = {}
    for i, gguf_file in enumerate(gguf_files, start=1):
        variant = _model_tag(gguf_file)
        model_start = time.monotonic()
        typer.secho(f"\n[{i}/{total}] === {variant} ({gguf_file.name}) ===", fg=typer.colors.CYAN, bold=True)
        _check_cancelled(should_cancel)
        _emit(on_progress, "model_start", index=i, total=total, variant=variant,
              file=gguf_file.name, phases=selected)

        # Every column a skipped phase would have filled stays None, so the row
        # is shaped the same whichever phases ran.
        row = {
            "variant": variant,
            "size_mb": gguf_file.stat().st_size / 1_000_000,
            "compression_ratio": utils.compression_ratio(str(gguf_file), str(base_file)),
        }
        for phase in RUN_PHASES:
            row.update({field: None for field in PHASE_METRICS[phase]["fields"]})

        if "throughput" in selected:
            typer.secho("  -> throughput benchmark (llama-bench)...", fg=typer.colors.WHITE)
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="throughput")
            step_start = time.monotonic()
            bench_file = benchmark_model(gguf_file)
            pp = utils.prompt_throughput(str(bench_file))
            tg = utils.generation_throughput(str(bench_file))
            row.update(
                pp128_tps=pp.get(128), pp512_tps=pp.get(512),
                pp2048_tps=pp.get(2048), tg128_tps=tg.get(128),
            )
            typer.secho(
                f"     done in {time.monotonic() - step_start:.1f}s "
                f"(pp512 {pp.get(512, float('nan')):.1f} tok/s, tg128 {tg.get(128, float('nan')):.1f} tok/s)",
                fg=typer.colors.BRIGHT_BLACK,
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="throughput",
                seconds=time.monotonic() - step_start,
                detail=f"pp512 {pp.get(512, float('nan')):,.0f} · tg128 {tg.get(128, float('nan')):,.1f} tok/s",
            )
            _check_cancelled(should_cancel)

        if "latency" in selected:
            typer.secho(f"  -> latency/memory profile ({latency_runs} requests)...", fg=typer.colors.WHITE)
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="latency")
            step_start = time.monotonic()
            latency = utils.measure_latency_stats(str(gguf_file), n_runs=latency_runs)
            row.update(
                ttft_median_ms=latency["ttft_median_ms"],
                ttft_p95_ms=latency["ttft_p95_ms"],
                e2e_median_ms=latency["e2e_median_ms"],
                peak_rss_mb=latency["peak_rss_mb"],
            )
            typer.secho(
                f"     done in {time.monotonic() - step_start:.1f}s "
                f"(TTFT median {latency['ttft_median_ms']:.0f}ms, peak RSS {latency['peak_rss_mb']:.0f}MB)",
                fg=typer.colors.BRIGHT_BLACK,
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="latency",
                seconds=time.monotonic() - step_start,
                detail=f"TTFT {latency['ttft_median_ms']:,.0f} ms · {latency['peak_rss_mb']:,.0f} MB peak",
            )
            _check_cancelled(should_cancel)

        if "mmlu" in selected:
            typer.secho("  -> MMLU eval...", fg=typer.colors.WHITE)
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="mmlu")
            step_start = time.monotonic()
            mmlu = utils.mmlu_accuracy(str(gguf_file), limit=limit)
            row["mmlu_acc"] = mmlu
            typer.secho(
                f"     done in {time.monotonic() - step_start:.1f}s (accuracy {mmlu:.1%})",
                fg=typer.colors.BRIGHT_BLACK,
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="mmlu",
                seconds=time.monotonic() - step_start, detail=f"{mmlu:.1%} accuracy",
            )
            _check_cancelled(should_cancel)

        if "gsm8k" in selected:
            typer.secho("  -> GSM8K eval...", fg=typer.colors.WHITE)
            _emit(on_progress, "phase_start", index=i, variant=variant, phase="gsm8k")
            step_start = time.monotonic()
            gsm8k = utils.gsm8k_accuracy(str(gguf_file), limit=limit)
            row["gsm8k_em"] = gsm8k
            typer.secho(
                f"     done in {time.monotonic() - step_start:.1f}s (exact match {gsm8k:.1%})",
                fg=typer.colors.BRIGHT_BLACK,
            )
            _emit(
                on_progress, "phase_done", index=i, variant=variant, phase="gsm8k",
                seconds=time.monotonic() - step_start, detail=f"{gsm8k:.1%} exact match",
            )

        rows[variant] = row

        typer.secho(
            f"[{i}/{total}] {variant} complete in {time.monotonic() - model_start:.1f}s "
            f"({total - i} model{'s' if total - i != 1 else ''} remaining)",
            fg=typer.colors.GREEN,
        )
        _emit(
            on_progress, "model_done", index=i, total=total, variant=variant,
            seconds=time.monotonic() - model_start, row=rows[variant],
        )

    base_row = rows[_model_tag(base_file)]
    if "mmlu" in selected:
        for row in rows.values():
            row["mmlu_retention"] = _retention(row["mmlu_acc"], base_row["mmlu_acc"])
    if "gsm8k" in selected:
        for row in rows.values():
            row["gsm8k_retention"] = _retention(row["gsm8k_em"], base_row["gsm8k_em"])

    if outfile is None:
        outfile = DEFAULT_PROCESSED_DIR / "summary.csv"
    outfile.parent.mkdir(parents=True, exist_ok=True)

    # F16 first, then the standard quantization order; anything unrecognized
    # (a custom outfile name) is appended at the end rather than dropped.
    order = ["F16", *QUANT_TYPES]
    ordered_variants = [v for v in order if v in rows] + [v for v in rows if v not in order]

    with open(outfile, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        for variant in ordered_variants:
            writer.writerow(rows[variant])

    elapsed_total = time.monotonic() - pipeline_start
    typer.secho(
        f"\nAll {total} models evaluated in {elapsed_total / 60:.1f} min.",
        fg=typer.colors.MAGENTA,
        bold=True,
    )

    def _cell(value: Optional[float], width: int, spec: str) -> str:
        """Right-align a measurement, or "n/a" when its phase didn't run."""
        return f"{value:>{width}{spec}}" if value is not None else f"{'n/a':>{width}}"

    typer.secho(
        f"{'variant':<10} {'size (MB)':>10} {'ratio':>7} {'pp512':>9} {'tg128':>9} "
        f"{'mmlu ret.':>10} {'gsm8k ret.':>11}",
        fg=typer.colors.WHITE,
        bold=True,
    )
    for variant in ordered_variants:
        row = rows[variant]
        typer.secho(
            f"{variant:<10} {row['size_mb']:>10.1f} {row['compression_ratio']:>6.2f}x "
            f"{_cell(row['pp512_tps'], 9, '.1f')} {_cell(row['tg128_tps'], 9, '.1f')} "
            f"{_cell(row['mmlu_retention'], 9, '.1%')} {_cell(row['gsm8k_retention'], 10, '.1%')}",
        )

    typer.secho(f"\nDone: {outfile}", fg=typer.colors.GREEN)
    _emit(
        on_progress, "pipeline_done", outfile=str(outfile), seconds=elapsed_total,
        rows=[rows[v] for v in ordered_variants], phases=selected,
    )
    return outfile


@app.command()
def quantize(
    model: Path = typer.Argument(
        ...,
        help="Base GGUF file to quantize, e.g. models/gguf/llama-3.2-1b-instruct-F16.gguf",
    ),
    quant_type: QuantType = typer.Option(
        QuantType.q4_k_m,
        "--type",
        "-t",
        help="Quantization type, or 'all' to produce every supported type.",
    ),
    outfile: Optional[Path] = typer.Option(
        None,
        "--outfile",
        "-o",
        help=(
            "Path to write the quantized file to (default: "
            "models/gguf/<model-name>-<TYPE>.gguf). Not valid with --type all."
        ),
    ),
):
    """Quantize a GGUF file to one (or all) lower-precision formats."""
    if quant_type is QuantType.all:
        if outfile is not None:
            typer.secho(
                "--outfile can't be used with --type all, since it produces multiple files.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        quantize_all(model)
    else:
        quantize_model(model, quant_type.value, outfile=outfile)


@app.command()
def benchmark(
    model: Optional[Path] = typer.Argument(
        None,
        help="GGUF file to benchmark, e.g. models/gguf/llama-3.2-1b-instruct-Q4_K_M.gguf. Omit with --all.",
    ),
    all_models: bool = typer.Option(
        False, "--all", help="Benchmark every GGUF file in models/gguf instead of a single model."
    ),
    prompt_sizes: str = typer.Option(
        ",".join(str(p) for p in DEFAULT_PROMPT_SIZES),
        "--prompt-sizes",
        "-p",
        help="Comma-separated prompt sizes to test.",
    ),
    gen_tokens: int = typer.Option(
        DEFAULT_GEN_TOKENS, "--gen-tokens", "-n", help="Tokens to generate per test."
    ),
    repetitions: int = typer.Option(
        DEFAULT_REPETITIONS, "--repetitions", "-r", help="Repetitions per test."
    ),
    ngl: int = typer.Option(
        DEFAULT_NGL, "--ngl", help="Number of layers to offload to the GPU."
    ),
    outfile: Optional[Path] = typer.Option(
        None,
        "--outfile",
        "-o",
        help=(
            "Path to write the JSON results to (default: "
            "results/raw/<model-tag>_bench.json). Not valid with --all."
        ),
    ),
):
    """Benchmark a GGUF model (or every GGUF model) with llama-bench."""
    sizes = [int(p) for p in prompt_sizes.split(",")]

    if all_models:
        if model is not None:
            typer.secho("Pass either MODEL or --all, not both.", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        if outfile is not None:
            typer.secho(
                "--outfile can't be used with --all, since it produces multiple files.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        benchmark_all(prompt_sizes=sizes, gen_tokens=gen_tokens, repetitions=repetitions, ngl=ngl)
    else:
        if model is None:
            typer.secho("MODEL is required unless --all is given.", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        benchmark_model(
            model, prompt_sizes=sizes, gen_tokens=gen_tokens, repetitions=repetitions, ngl=ngl, outfile=outfile
        )


@app.command()
def serve(
    model: Path = typer.Argument(
        ..., help="GGUF file to serve, e.g. models/gguf/llama-3.2-1b-instruct-Q4_K_M.gguf"
    ),
    host: str = typer.Option(DEFAULT_HOST, "--host", help="Address to bind to."),
    port: int = typer.Option(DEFAULT_PORT, "--port", help="Port to listen on."),
    ctx_size: int = typer.Option(
        DEFAULT_CTX_SIZE, "--ctx-size", "-c", help="Prompt context size."
    ),
    parallel: int = typer.Option(
        DEFAULT_PARALLEL, "--parallel", help="Number of server slots."
    ),
    ngl: int = typer.Option(DEFAULT_NGL, "--ngl", help="Number of layers to offload to the GPU."),
    cache_prompt: bool = typer.Option(
        False, "--cache-prompt", help="Enable prompt caching (default: disabled)."
    ),
):
    """Serve a GGUF model over HTTP with llama-server."""
    serve_model(
        model, host=host, port=port, ctx_size=ctx_size, parallel=parallel, ngl=ngl, cache_prompt=cache_prompt
    )


@app.command(name="run")
def run_command(
    latency_runs: int = typer.Option(
        DEFAULT_REPETITIONS, "--latency-runs", help="Number of latency samples per model."
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        help="Cap MMLU/GSM8K examples per subject/task (for a quick smoke test; full runs are slow).",
    ),
    outfile: Optional[Path] = typer.Option(
        None,
        "--outfile",
        "-o",
        help="Path to write the summary CSV to (default: results/processed/summary.csv).",
    ),
    phase: Optional[List[str]] = typer.Option(
        None,
        "--phase",
        "-p",
        help=(
            "Measurement phase to run; repeat to pick several. "
            f"Choices: {', '.join(RUN_PHASES)}. Default: all of them."
        ),
    ),
):
    """Benchmark, latency-test, and evaluate every GGUF model, writing one summary CSV.

    Pass --phase to measure only part of the set: the columns of a skipped
    phase are written empty, and the CSV keeps its full header either way.
    """
    run_all(latency_runs=latency_runs, limit=limit, outfile=outfile, phases=phase or None)


@app.command()
def convert(
    model_dir: Path = typer.Argument(
        ...,
        help="Local Hugging Face model directory to convert, e.g. models/hf/Llama-3.2-1B-Instruct",
    ),
    outfile: Optional[Path] = typer.Option(
        None,
        "--outfile",
        "-o",
        help="Path to write the GGUF file to (default: models/gguf/<model-name>-<OUTTYPE>.gguf).",
    ),
    outtype: GGUFOutType = typer.Option(
        GGUFOutType.f16, "--outtype", "-t", help="Output tensor type."
    ),
):
    """Convert a local Hugging Face model directory to a GGUF file."""
    convert_to_gguf(model_dir, outfile=outfile, outtype=outtype.value)


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Address to bind the UI to."),
    port: int = typer.Option(8000, "--port", help="Port to serve the UI on."),
    open_browser: bool = typer.Option(
        True, "--open/--no-open", help="Open a browser window on startup."
    ),
):
    """Launch the local web UI for driving Quantix from a browser."""
    try:
        import webui
    except ImportError as exc:
        typer.secho(
            f"The web UI needs the `ui` extra: pip install -e '.[ui]'  ({exc})",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    typer.secho(f"Quantix UI on http://{host}:{port}", fg=typer.colors.CYAN, bold=True)
    typer.secho(
        "Verbose llama.cpp output stays here; the browser shows phase progress. "
        "Ctrl+C stops the UI and any job it is running.",
        fg=typer.colors.BRIGHT_BLACK,
    )
    webui.serve_ui(host=host, port=port, open_browser=open_browser)


@app.command()
def download(
    model_id: str = typer.Argument(
        ..., help="Hugging Face repo id, e.g. meta-llama/Llama-3.2-1B-Instruct"
    ),
    local_dir: Optional[Path] = typer.Option(
        None,
        "--local-dir",
        "-d",
        help="Destination directory (default: models/hf/<repo-name>).",
    ),
    revision: Optional[str] = typer.Option(
        None, "--revision", "-r", help="Branch, tag, or commit SHA to download."
    ),
):
    """Download a model from the Hugging Face Hub into the local models directory."""
    download_model(model_id, local_dir=local_dir, revision=revision)


def main():
    app()


if __name__ == "__main__":
    main()
