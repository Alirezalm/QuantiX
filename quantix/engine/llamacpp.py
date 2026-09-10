"""Wrappers around the llama.cpp binaries.

Every `subprocess` call to a llama.cpp tool lives here. Nothing in this module
knows about the CLI, the database, or the web UI: failures are raised as
QuantixError and progress is written through `console`, so the same functions
serve all three callers.

Each wrapper streams the tool's own stdout/stderr straight to the terminal
rather than capturing it. llama.cpp's progress bars and load logs are useful
while a multi-hour run is in flight, and capturing them would buffer the
output until the process exited.
"""

import contextlib
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

from .. import console
from ..config import (
    BENCH_BIN,
    CONVERT_SCRIPT,
    DEFAULT_PPL_CHUNKS,
    DEFAULT_PPL_CTX_SIZE,
    DEFAULT_SEED,
    DEFAULT_CTX_SIZE,
    DEFAULT_GEN_TOKENS,
    DEFAULT_GGUF_DIR,
    DEFAULT_HOST,
    DEFAULT_NGL,
    DEFAULT_PARALLEL,
    DEFAULT_PORT,
    DEFAULT_PROMPT_SIZES,
    DEFAULT_REPETITIONS,
    DEFAULT_RESULTS_DIR,
    GGUF_OUTTYPES,
    PERPLEXITY_BIN,
    QUANT_TYPES,
    QUANTIZE_BIN,
    SERVER_BIN,
    is_base_gguf,
    model_family,
    model_variant,
)
from ..errors import QuantixError


def _require(binary: Path, how_to_fix: str) -> None:
    """Raise a QuantixError naming `binary` unless it exists."""
    if not binary.exists():
        raise QuantixError(f"{binary} not found. {how_to_fix}")


def _run_streaming(command: list[str], what: str) -> None:
    """Run `command`, letting its output reach the terminal, and check the result.

    Args:
        command: argv to execute.
        what: Capitalised operation name for the failure message, e.g. "Quantization".

    Raises:
        QuantixError: If the process exits non-zero. The tool's own exit code
            is passed through so shell callers see what llama.cpp reported.
    """
    result = subprocess.run(command)
    if result.returncode != 0:
        raise QuantixError(
            f"{what} failed (exit code {result.returncode}).", exit_code=result.returncode
        )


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
        QuantixError: If outtype is invalid, llama.cpp isn't checked out, or
            the conversion fails.
    """
    if outtype not in GGUF_OUTTYPES:
        raise QuantixError(
            f"Invalid outtype '{outtype}'. Choose from: {', '.join(GGUF_OUTTYPES)}."
        )

    _require(CONVERT_SCRIPT, "Clone llama.cpp into the project root (see README).")

    if outfile is None:
        # e.g. "Llama-3.2-1B-Instruct" + "f16" -> "llama-3.2-1b-instruct-F16.gguf"
        outfile = DEFAULT_GGUF_DIR / f"{model_dir.name.lower()}-{outtype.upper()}.gguf"

    # convert_hf_to_gguf.py opens --outfile directly; it won't create
    # missing parent directories itself.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    console.info(f"Converting {model_dir} -> {outfile}")
    _run_streaming(
        [
            sys.executable,
            str(CONVERT_SCRIPT),
            str(model_dir),
            "--outfile",
            str(outfile),
            "--outtype",
            outtype,
        ],
        "Conversion",
    )
    console.success(f"Done: {outfile}")
    return outfile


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
        QuantixError: If quant_type is invalid, llama-quantize hasn't been
            built, or quantization fails.
    """
    if quant_type not in QUANT_TYPES:
        raise QuantixError(
            f"Invalid quantization type '{quant_type}'. Choose from: {', '.join(QUANT_TYPES)}."
        )

    if not is_base_gguf(base_gguf):
        # Not fatal on the CLI — requantizing is occasionally a deliberate
        # experiment — but it is never what someone comparing variants wants.
        console.warn(
            f"Warning: {base_gguf.name} is already quantized ({model_variant(base_gguf)}); "
            f"{quant_type} would be a second lossy pass over lossy weights. "
            "Quantize the full-precision base file for a comparable result."
        )

    _require(QUANTIZE_BIN, "Build llama.cpp first (see README).")

    if outfile is None:
        outfile = DEFAULT_GGUF_DIR / f"{model_family(base_gguf)}-{quant_type}.gguf"

    # llama-quantize opens its output path directly; it won't create
    # missing parent directories itself.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    console.info(f"Quantizing {base_gguf} -> {outfile} ({quant_type})")
    _run_streaming([str(QUANTIZE_BIN), str(base_gguf), str(outfile), quant_type], "Quantization")
    console.success(f"Done: {outfile}")
    return outfile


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
            results/raw/<variant>_bench.json, where <variant> is the file's
            own trailing type tag, e.g. "Q4_K_M".

    Returns:
        The path the JSON results were written to.

    Raises:
        QuantixError: If llama-bench hasn't been built or the run fails.
    """
    if prompt_sizes is None:
        prompt_sizes = DEFAULT_PROMPT_SIZES

    _require(BENCH_BIN, "Build llama.cpp first (see README).")

    if outfile is None:
        outfile = DEFAULT_RESULTS_DIR / f"{model_variant(model)}_bench.json"

    # llama-bench's JSON output goes to stdout; we redirect that to outfile
    # ourselves (same as the project's `> results/raw/...` convention) while
    # leaving its progress logging on stderr to reach the terminal.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    command = [
        str(BENCH_BIN),
        "-m", str(model),
        "-p", ",".join(str(p) for p in prompt_sizes),
        "-n", str(gen_tokens),
        "-r", str(repetitions),
        "-ngl", str(ngl),
        "-o", "json",
    ]

    console.info(f"Benchmarking {model} -> {outfile}")
    with open(outfile, "wb") as f:
        result = subprocess.run(command, stdout=f)
    if result.returncode != 0:
        raise QuantixError(
            f"Benchmark failed (exit code {result.returncode}).", exit_code=result.returncode
        )

    console.success(f"Done: {outfile}")
    return outfile


def perplexity(
    model: Path,
    corpus: Path,
    logfile: Path,
    *,
    ctx_size: int = DEFAULT_PPL_CTX_SIZE,
    chunks: int = DEFAULT_PPL_CHUNKS,
    ngl: int = DEFAULT_NGL,
    seed: int = DEFAULT_SEED,
    logits_file: Optional[Path] = None,
    compare_to_logits: bool = False,
) -> str:
    """Score `model` on `corpus` with llama-perplexity, in one of three modes.

    The single flag `--kl-divergence-base` both *writes* the logits file and
    *reads* it; `--kl-divergence` is what switches it from writing to reading.
    So the three modes are:

    * plain perplexity — neither argument;
    * save base logits — `logits_file` only, which also reports the base
      model's own perplexity;
    * compare — `logits_file` plus `compare_to_logits`, which reports the KL
      divergence of this model against those logits.

    llama-perplexity splits its output across both streams: the running
    per-chunk table and the statistics block go to stdout, while
    "Final estimate: PPL = ..." goes to stderr. Both are captured to `logfile`
    and returned, so a parser never has to guess which stream a number was on.

    Args:
        model: GGUF to score.
        corpus: Plain-text calibration file.
        logfile: Where to write the combined output; parents are created.
        ctx_size: Tokens per chunk (-c).
        chunks: How many chunks to score (--chunks).
        ngl: Layers to offload to the GPU.
        seed: RNG seed, pinned so a re-run is comparable.
        logits_file: Path for `--kl-divergence-base`.
        compare_to_logits: Add `--kl-divergence`, reading `logits_file`.

    Returns:
        The combined stdout+stderr text.

    Raises:
        QuantixError: If llama-perplexity hasn't been built, the corpus is
            missing, or the run fails.
    """
    _require(PERPLEXITY_BIN, "Build llama.cpp first (see README).")
    if not corpus.is_file():
        raise QuantixError(f"Calibration corpus {corpus} not found.")
    if compare_to_logits and logits_file is None:
        raise QuantixError("compare_to_logits needs a logits_file to read.")

    command = [
        str(PERPLEXITY_BIN),
        "-m", str(model),
        "-f", str(corpus),
        "-c", str(ctx_size),
        "--chunks", str(chunks),
        "-ngl", str(ngl),
        "-s", str(seed),
    ]
    if logits_file is not None:
        logits_file.parent.mkdir(parents=True, exist_ok=True)
        command += ["--kl-divergence-base", str(logits_file)]
    if compare_to_logits:
        command.append("--kl-divergence")

    logfile.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, capture_output=True, text=True)
    output = f"{result.stdout}\n{result.stderr}"
    logfile.write_text(output)

    if result.returncode != 0:
        raise QuantixError(
            f"Perplexity run failed (exit code {result.returncode}). See {logfile}.",
            exit_code=result.returncode,
        )
    return output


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
        QuantixError: If llama-server hasn't been built.
    """
    _require(SERVER_BIN, "Build llama.cpp first (see README).")

    command = [
        str(SERVER_BIN),
        "-m", str(model),
        "-ngl", str(ngl),
        "-c", str(ctx_size),
        "--parallel", str(parallel),
        "--host", host,
        "--port", str(port),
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
        QuantixError: If llama-server hasn't been built.
    """
    command = serve_command(
        model, host=host, port=port, ctx_size=ctx_size, parallel=parallel,
        ngl=ngl, cache_prompt=cache_prompt,
    )

    console.info(f"Serving {model} on http://{host}:{port}")
    # Blocks until the server exits (e.g. Ctrl+C), streaming its request
    # logging to the terminal as it goes.
    return subprocess.run(command).returncode


def _port_is_open(host: str, port: int) -> bool:
    """True if something is already accepting connections on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.4)
        return probe.connect_ex((host, port)) == 0


def _wait_for_server(
    host: str, port: int, process: subprocess.Popen, timeout: float = 60.0
) -> None:
    """Poll llama-server's /health until it responds, or our process dies.

    Watching the process matters as much as the endpoint. If the port is taken,
    llama-server exits immediately — and a health check would then be answered
    by whatever *else* is listening, so the caller would happily measure a
    different model and never know. Dying is the signal; the endpoint alone is
    not proof the server is ours.

    Raises:
        QuantixError: If the server process exited before becoming ready.
        TimeoutError: If it never answered within `timeout`.
    """
    url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            raise QuantixError(
                f"llama-server exited with code {exit_code} before becoming ready on "
                f"{host}:{port}. The usual cause is that the port is already in use — "
                f"check for a leftover server with `lsof -i :{port}`.",
                exit_code=exit_code or 1,
            )
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become ready within {timeout}s")


@contextlib.contextmanager
def running_server(
    model: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    ngl: int = DEFAULT_NGL,
    extra_args: tuple[str, ...] = (),
):
    """Run a temporary llama-server for `model`, tearing it down afterward.

    Output is discarded rather than streamed: this server exists to be
    measured against, and its per-request logging would bury the progress of
    the pipeline driving it.

    Yields:
        The `subprocess.Popen` handle, so callers can watch the process (e.g.
        sample its RSS) while requests are in flight.

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    if not SERVER_BIN.exists():
        raise FileNotFoundError(f"{SERVER_BIN} not found. Build llama.cpp first.")

    # Refuse before spawning rather than after: a server we did not start will
    # answer /health perfectly well, and every number taken against it would
    # describe the wrong model.
    if _port_is_open(host, port):
        raise QuantixError(
            f"Something is already listening on {host}:{port}. Measuring against it "
            f"would report another model's numbers. Stop it (`lsof -i :{port}`) or "
            "pick a different port."
        )

    server = subprocess.Popen(
        [
            str(SERVER_BIN),
            "-m", model,
            "-ngl", str(ngl),
            "-c", str(ctx_size),
            "--host", host,
            "--port", str(port),
            *extra_args,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_server(host, port, server)
        yield server
    finally:
        server.terminate()
        server.wait(timeout=10)
