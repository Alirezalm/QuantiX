"""Shared utility helpers for Quantix."""

import json
from pathlib import Path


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
