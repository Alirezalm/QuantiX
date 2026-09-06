"""Shared utility helpers for Quantix."""

import contextlib
import json
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import psutil

# Anchored to this file's own location (not the caller's cwd) so it resolves
# correctly whether called from the project root or a notebook under it.
PROJECT_ROOT = Path(__file__).resolve().parent
SERVER_BIN = PROJECT_ROOT / "llama.cpp/build/bin/llama-server"


def _import_lm_eval():
    """Import lm-evaluation-harness, the [eval] extra, on first use."""
    try:
        import lm_eval
    except ImportError as e:
        raise ImportError(
            "MMLU/GSM8K evaluation requires lm-evaluation-harness. "
            "Install it with: pip install 'quantix[eval]'"
        ) from e
    return lm_eval


def _load_bench(bench_file: str) -> list[dict]:
    """Load a raw llama-bench JSON results file (a list of per-test result objects)."""
    return json.loads(Path(bench_file).read_text())


def prompt_throughput(bench_file: str) -> dict[int, float]:
    """Compute prompt-processing throughput from a llama-bench JSON file.

    Args:
        bench_file: Path to a raw llama-bench JSON results file (e.g.
            results/raw/F16_bench.json), as written by quantix's
            `benchmark` command.

    Returns:
        A mapping of each tested prompt size (n_prompt) to its throughput
        in tokens/second: n_prompt / prompt-processing seconds.
    """
    return {
        entry["n_prompt"]: entry["n_prompt"] / (entry["avg_ns"] / 1e9)
        for entry in _load_bench(bench_file)
        if entry["n_prompt"] > 0
    }


def generation_throughput(bench_file: str) -> dict[int, float]:
    """Compute text-generation throughput from a llama-bench JSON file.

    Args:
        bench_file: Path to a raw llama-bench JSON results file.

    Returns:
        A mapping of each tested generation length (n_gen) to its
        throughput in tokens/second: n_gen / generation seconds.
    """
    return {
        entry["n_gen"]: entry["n_gen"] / (entry["avg_ns"] / 1e9)
        for entry in _load_bench(bench_file)
        if entry["n_gen"] > 0
    }


def relative_speedup(quant_bench_file: str, base_bench_file: str) -> dict[str, dict[int, float]]:
    """Compute a quantization's throughput speedup relative to a base (e.g. F16) run.

    Args:
        quant_bench_file: Path to the quantized model's llama-bench JSON file.
        base_bench_file: Path to the base model's llama-bench JSON file.

    Returns:
        {"prompt": {n_prompt: TPS_q / TPS_base, ...},
         "generation": {n_gen: TPS_q / TPS_base, ...}}, restricted to the
        sizes tested in both files.
    """
    quant_pp, base_pp = prompt_throughput(quant_bench_file), prompt_throughput(base_bench_file)
    quant_tg, base_tg = generation_throughput(quant_bench_file), generation_throughput(base_bench_file)

    return {
        "prompt": {n: quant_pp[n] / base_pp[n] for n in quant_pp if n in base_pp},
        "generation": {n: quant_tg[n] / base_tg[n] for n in quant_tg if n in base_tg},
    }


def compression_ratio(quantized_gguf: str, base_gguf: str) -> float:
    """Compute how much smaller a quantized GGUF file is than its base.

    Args:
        quantized_gguf: Path to the quantized GGUF file.
        base_gguf: Path to the original (typically F16) GGUF file it was
            quantized from.

    Returns:
        base_gguf's size divided by quantized_gguf's size, e.g. 3.0 means
        the quantized file is a third of the base file's size.
    """
    return Path(base_gguf).stat().st_size / Path(quantized_gguf).stat().st_size


def _wait_for_server(host: str, port: int, timeout: float = 60.0) -> None:
    """Poll llama-server's /health endpoint until it responds or timeout."""
    url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become ready within {timeout}s")


@contextlib.contextmanager
def _running_server(
    model: str,
    host: str,
    port: int,
    ctx_size: int,
    ngl: int,
    extra_args: tuple[str, ...] = (),
):
    """Run a temporary llama-server for `model`, tearing it down afterward.

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    if not SERVER_BIN.exists():
        raise FileNotFoundError(f"{SERVER_BIN} not found. Build llama.cpp first.")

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
        _wait_for_server(host, port)
        yield server
    finally:
        server.terminate()
        server.wait(timeout=10)


def _single_request_latency(host: str, port: int, prompt: str, n_predict: int) -> dict:
    """Send one streaming /completion request to a running llama-server and time it.

    TTFT and end-to-end latency are timed on the client side (streaming is
    what makes TTFT observable); the rest come from llama-server's own
    reported timings.
    """
    url = f"http://{host}:{port}/completion"
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "stream": True}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})

    ttft_ms = None
    final_chunk = None
    start = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start) * 1000
            chunk = json.loads(line[len("data: "):])
            if chunk.get("stop"):
                final_chunk = chunk
    e2e_latency_ms = (time.perf_counter() - start) * 1000

    timings = final_chunk["timings"]
    return {
        "ttft_ms": ttft_ms,
        "e2e_latency_ms": e2e_latency_ms,
        "prompt_tokens": timings["prompt_n"],
        "output_tokens": timings["predicted_n"],
        "prompt_ms": timings["prompt_ms"],
        "prompt_tokens_per_sec": timings["prompt_per_second"],
        "decode_ms": timings["predicted_ms"],
        "decode_tokens_per_sec": timings["predicted_per_second"],
        "ms_per_output_token": timings["predicted_per_token_ms"],
    }


def measure_latency(
    model: str,
    prompt: str = "Write a short story about a robot learning to paint.",
    n_predict: int = 128,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 4096,
    ngl: int = 99,
) -> dict:
    """Measure single-request latency for a GGUF model via llama-server.

    Starts a temporary llama-server on the given model, sends one streaming
    completion request, and tears the server down afterward.

    Args:
        model: Path to the GGUF file to measure.
        prompt: Prompt to send.
        n_predict: Number of tokens to generate.
        host: Address to bind the temporary server to.
        port: Port to bind the temporary server to.
        ctx_size: Prompt context size.
        ngl: Number of layers to offload to the GPU.

    Returns:
        A dict with ttft_ms, e2e_latency_ms, prompt_tokens, output_tokens,
        prompt_ms, prompt_tokens_per_sec, decode_ms, decode_tokens_per_sec,
        and ms_per_output_token.

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    with _running_server(model, host, port, ctx_size, ngl, extra_args=("--no-cache-prompt",)):
        return _single_request_latency(host, port, prompt, n_predict)


def measure_latency_stats(
    model: str,
    n_runs: int = 10,
    prompt: str = "Write a short story about a robot learning to paint.",
    n_predict: int = 128,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 4096,
    ngl: int = 99,
) -> dict:
    """Measure latency and peak memory over several requests to one server instance.

    Starts a single temporary llama-server, sends `n_runs` sequential
    streaming completion requests to it while a background thread polls the
    server process's RSS, then tears the server down. Reusing one server
    instance (rather than calling measure_latency() in a loop) avoids paying
    model-load time on every sample and lets peak RSS be tracked across the
    whole run.

    Args:
        model: Path to the GGUF file to measure.
        n_runs: Number of requests to sample.
        prompt: Prompt to send on each request.
        n_predict: Number of tokens to generate per request.
        host: Address to bind the temporary server to.
        port: Port to bind the temporary server to.
        ctx_size: Prompt context size.
        ngl: Number of layers to offload to the GPU.

    Returns:
        A dict with ttft_median_ms, ttft_p95_ms, e2e_median_ms, and
        peak_rss_mb (peak resident memory of the server process, in MB).

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    ttft_samples = []
    e2e_samples = []
    peak_rss = 0
    stop_watching = threading.Event()

    def _watch_rss(pid: int) -> None:
        nonlocal peak_rss
        try:
            proc = psutil.Process(pid)
            while not stop_watching.is_set():
                peak_rss = max(peak_rss, proc.memory_info().rss)
                stop_watching.wait(0.1)
        except psutil.NoSuchProcess:
            pass

    with _running_server(
        model, host, port, ctx_size, ngl, extra_args=("--no-cache-prompt",)
    ) as server:
        watcher = threading.Thread(target=_watch_rss, args=(server.pid,), daemon=True)
        watcher.start()
        try:
            for _ in range(n_runs):
                result = _single_request_latency(host, port, prompt, n_predict)
                ttft_samples.append(result["ttft_ms"])
                e2e_samples.append(result["e2e_latency_ms"])
        finally:
            stop_watching.set()
            watcher.join(timeout=2)

    return {
        "ttft_median_ms": statistics.median(ttft_samples),
        "ttft_p95_ms": float(np.percentile(ttft_samples, 95)),
        "e2e_median_ms": statistics.median(e2e_samples),
        "peak_rss_mb": peak_rss / (1024 * 1024),
    }


def mmlu_accuracy(
    model: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 4096,
    ngl: int = 99,
    limit: int | float | None = None,
) -> float:
    """Evaluate a GGUF model on MMLU and return its overall accuracy.

    Starts a temporary llama-server for `model`, points lm-evaluation-harness's
    `gguf` backend (which talks to the server's OpenAI-compatible
    /v1/completions endpoint) at it, runs the `mmlu_generative` task group
    over all 57 subjects, and tears the server down afterward.

    Uses the generative MMLU variant (the model writes out the answer letter,
    scored by exact match) rather than the default loglikelihood variant:
    llama-server's /v1/completions only returns logprobs for newly generated
    tokens, not for echoed prompt/continuation tokens, so the loglikelihood
    scoring lm-evaluation-harness's HTTP backends rely on can't work against
    it.

    Args:
        model: Path to the GGUF file to evaluate.
        host: Address to bind the temporary server to.
        port: Port to bind the temporary server to.
        ctx_size: Prompt context size.
        ngl: Number of layers to offload to the GPU.
        limit: Optional cap on examples per subject (for quick smoke tests).

    Returns:
        Overall MMLU accuracy: correct answers / number of questions,
        aggregated across all subjects.

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    lm_eval = _import_lm_eval()

    with _running_server(model, host, port, ctx_size, ngl):
        results = lm_eval.simple_evaluate(
            model="gguf",
            model_args={"base_url": f"http://{host}:{port}"},
            tasks=["mmlu_generative"],
            limit=limit,
        )

    return results["results"]["mmlu_generative"]["exact_match,get_response"]


def gsm8k_accuracy(
    model: str,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 4096,
    ngl: int = 99,
    limit: int | float | None = None,
) -> float:
    """Evaluate a GGUF model on GSM8K and return its accuracy.

    Starts a temporary llama-server for `model`, points lm-evaluation-harness's
    `gguf` backend at it, runs the `gsm8k` task (5-shot, generate_until: the
    model writes out its reasoning and a final numeric answer), and tears the
    server down afterward. Unlike MMLU's default scoring, GSM8K is already
    generate_until-based, so it works against llama-server's /v1/completions
    without needing the generative-variant workaround `mmlu_accuracy` uses.

    Args:
        model: Path to the GGUF file to evaluate.
        host: Address to bind the temporary server to.
        port: Port to bind the temporary server to.
        ctx_size: Prompt context size.
        ngl: Number of layers to offload to the GPU.
        limit: Optional cap on the number of test examples (for quick smoke tests).

    Returns:
        GSM8K accuracy under the "flexible-extract" filter (the last
        number-like token in the model's response): correct answers / number
        of questions.

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    lm_eval = _import_lm_eval()

    with _running_server(model, host, port, ctx_size, ngl):
        results = lm_eval.simple_evaluate(
            model="gguf",
            model_args={"base_url": f"http://{host}:{port}"},
            tasks=["gsm8k"],
            limit=limit,
        )

    return results["results"]["gsm8k"]["exact_match,flexible-extract"]
