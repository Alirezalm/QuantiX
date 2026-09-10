"""Client-side latency and server-side peak memory.

Measured over HTTP against a temporary llama-server rather than through
llama-bench, because time-to-first-token only exists from a streaming client's
point of view.
"""

import json
import statistics
import threading
import time
import urllib.request

import numpy as np
import psutil

from ..config import (
    DEFAULT_CTX_SIZE,
    DEFAULT_HOST,
    DEFAULT_LATENCY_TOKENS,
    DEFAULT_NGL,
    DEFAULT_PORT,
    DEFAULT_REPETITIONS,
)
from ..engine.llamacpp import running_server

# The default workload for a latency sample. Fixed rather than configurable so
# numbers stay comparable across variants and runs; the prompt's content does
# not matter, only that every variant is asked to do the same work.
DEFAULT_PROMPT = "Write a short story about a robot learning to paint."
DEFAULT_N_PREDICT = DEFAULT_LATENCY_TOKENS

# How often the RSS watcher thread samples the server process. Fast enough to
# catch the peak during model load, cheap enough not to perturb the
# measurement it is observing.
RSS_POLL_SECONDS = 0.1

BYTES_PER_MIB = 1024 * 1024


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
    prompt: str = DEFAULT_PROMPT,
    n_predict: int = DEFAULT_N_PREDICT,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    ngl: int = DEFAULT_NGL,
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
    with running_server(model, host, port, ctx_size, ngl, extra_args=("--no-cache-prompt",)):
        return _single_request_latency(host, port, prompt, n_predict)


def measure_latency_stats(
    model: str,
    n_runs: int = DEFAULT_REPETITIONS,
    prompt: str = DEFAULT_PROMPT,
    n_predict: int = DEFAULT_N_PREDICT,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    ngl: int = DEFAULT_NGL,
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
        peak_rss_mb (peak resident memory of the server process, in MiB, or
        None if the process could not be sampled for the whole run).

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    ttft_samples = []
    e2e_samples = []
    peak_rss = 0
    sampled = 0
    watcher_alive = True
    stop_watching = threading.Event()

    def _watch_rss(pid: int) -> None:
        """Track the server's peak RSS until asked to stop.

        A failure to sample is *not* treated as "keep the peak so far": psutil
        raises ZombieProcess (a NoSuchProcess subclass) on macOS for a live
        process whose task info it cannot read, and swallowing that used to
        leave the pre-load reading — about 1 MB — standing as the peak of a
        multi-gigabyte server. Losing the ability to sample invalidates the
        measurement, so it is reported as unmeasured rather than as a number
        that looks plausible and is wrong.
        """
        nonlocal peak_rss, sampled, watcher_alive
        try:
            proc = psutil.Process(pid)
        except psutil.Error:
            watcher_alive = False
            return

        while not stop_watching.is_set():
            try:
                peak_rss = max(peak_rss, proc.memory_info().rss)
                sampled += 1
            except psutil.Error:
                watcher_alive = False
                return
            stop_watching.wait(RSS_POLL_SECONDS)

    with running_server(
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

    # A peak is only meaningful if we were still watching when the last request
    # finished; otherwise it is the high-water mark of however long we lasted.
    peak_rss_mb = peak_rss / BYTES_PER_MIB if (watcher_alive and sampled) else None

    return {
        "ttft_median_ms": statistics.median(ttft_samples),
        "ttft_p95_ms": float(np.percentile(ttft_samples, 95)),
        "e2e_median_ms": statistics.median(e2e_samples),
        "peak_rss_mb": peak_rss_mb,
    }
