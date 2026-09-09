"""Throughput derived from llama-bench's JSON output.

llama-bench writes one object per test with ~40 fields. These readers
currently surface the averages the summary CSV needs; the raw file is kept on
disk (and, from Phase 1, registered in the database) so the fields not read
here — `stddev_ts`, `samples_ts`, `build_commit`, the device and threading
parameters — remain recoverable without re-running the benchmark.
"""

import json
from pathlib import Path


def _load_bench(bench_file: str) -> list[dict]:
    """Load a raw llama-bench JSON results file (a list of per-test result objects)."""
    return json.loads(Path(bench_file).read_text())


def parse_bench_file(bench_file: str) -> list[dict]:
    """Read a llama-bench JSON file into one record per test.

    llama-bench reports each test as `avg_ts` +/- `stddev_ts` over `samples_ts`
    repetitions, alongside the build and device that produced them. The older
    helpers below recompute throughput from `avg_ns`; this one keeps what the
    tool actually measured, including the uncertainty, so none of it is thrown
    away at the parse step.

    Args:
        bench_file: Path to a raw llama-bench JSON results file.

    Returns:
        One dict per test with `kind` ("prompt" or "generation"), `size` (the
        n_prompt or n_gen it was run at), `throughput` and `stderr` in tok/s,
        `n` repetitions, `samples`, and `raw` (the untouched record, which
        carries the provenance fields).
    """
    records = []
    for entry in _load_bench(bench_file):
        is_prompt = entry["n_prompt"] > 0
        samples = entry.get("samples_ts") or []
        records.append({
            "kind": "prompt" if is_prompt else "generation",
            "size": entry["n_prompt"] if is_prompt else entry["n_gen"],
            # avg_ts is llama-bench's own tokens/second; the legacy helpers
            # below derive the same figure from avg_ns.
            "throughput": entry.get("avg_ts"),
            "stderr": entry.get("stddev_ts"),
            "n": len(samples) or None,
            "samples": samples,
            "raw": entry,
        })
    return records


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
