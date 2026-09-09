"""Perplexity and KL-divergence, via llama-perplexity.

These are the instruments that can actually see quantization damage. MMLU and
GSM8K are task scores: on a small model they sit near chance, so the difference
between a Q6_K and a Q3_K_M disappears into sampling noise. Perplexity measures
the model's loss on held-out text directly, and KL divergence measures how far
the quantized model's *output distribution* has moved from the full-precision
one — token by token, over the same corpus, which makes it both sensitive and
low-variance.

llama-perplexity reports its own uncertainty for nearly everything here,
including a covariance-corrected interval on the perplexity difference (the two
models are scored on the same text, so their errors are correlated and a naive
combination would overstate the spread). None of that is recomputed; it is
parsed and stored as given.
"""

import re
from pathlib import Path
from typing import NamedTuple, Optional

from ..config import DEFAULT_NGL, DEFAULT_PPL_CHUNKS, DEFAULT_PPL_CTX_SIZE, DEFAULT_SEED
from ..engine.llamacpp import perplexity as run_perplexity


class Metric(NamedTuple):
    """One measured value with the uncertainty and unit the tool reported."""

    value: float
    stderr: Optional[float] = None
    unit: Optional[str] = None


# "Final estimate: PPL = 27.2650 +/- 3.20706" — stderr, from a plain or
# save-logits run.
_FINAL_PPL = re.compile(r"Final estimate:\s*PPL\s*=\s*([\d.eE+-]+)\s*\+/-\s*([\d.eE+-]+)")

# The running per-chunk table a --kl-divergence run prints to stdout. Its last
# row carries the cumulative perplexity of the model under test, which is why a
# divergence run does not need a second pass to also report PPL.
_CHUNK_ROW = re.compile(r"^\s*\d+\s+([\d.eE+-]+)\s*±\s*([\d.eE+-]+)\s+", re.MULTILINE)

# Statistics block lines that carry a value and an uncertainty, e.g.
#   "Mean    KLD:   1.139641 ±   0.043286"
#   "Same top p: 61.863 ± 1.522 %"
#   "Mean PPL(Q)/PPL(base)         :   2.827140 ±   0.167645"
_LABELLED_PAIR = r"{label}\s*:?\s*([\d.eE+-]+)\s*±\s*([\d.eE+-]+)"

# Lines carrying a bare value, e.g. "Maximum KLD:  11.210195".
_LABELLED_VALUE = r"{label}\s*:?\s*([\d.eE+-]+)"

# Percentages are stored as ratios, matching how accuracy is stored elsewhere,
# so nothing downstream has to remember which metrics are already scaled.
_PERCENT = 100.0

# (metric name, regex label, unit, scale) for the ± statistics.
_PAIR_METRICS = [
    ("kld_mean", r"Mean\s+KLD", "nats", 1.0),
    ("ppl_ratio", r"Mean PPL\(Q\)/PPL\(base\)", "ratio", 1.0),
    ("ppl_diff", r"Mean PPL\(Q\)-PPL\(base\)", "ppl", 1.0),
    ("top1_agreement", r"Same top p", "ratio", _PERCENT),
    ("delta_p_rms", r"RMS\s+Δp", "ratio", _PERCENT),
    ("delta_p_mean", r"Mean\s+Δp", "ratio", _PERCENT),
]

# (metric name, regex label) for the KLD distribution, which has no per-value
# uncertainty. The tails are the interesting part: a low mean KLD with a heavy
# 99th percentile means the model is usually fine and occasionally very wrong.
_KLD_PERCENTILES = [
    ("kld_max", r"Maximum KLD"),
    ("kld_p999", r"99\.9%\s+KLD"),
    ("kld_p99", r"99\.0%\s+KLD"),
    ("kld_p95", r"95\.0%\s+KLD"),
    ("kld_p90", r"90\.0%\s+KLD"),
    ("kld_median", r"Median\s+KLD"),
    ("kld_min", r"Minimum KLD"),
]


def _search_pair(output: str, label: str) -> Optional[tuple[float, float]]:
    match = re.search(_LABELLED_PAIR.format(label=label), output)
    return (float(match.group(1)), float(match.group(2))) if match else None


def _search_value(output: str, label: str) -> Optional[float]:
    match = re.search(_LABELLED_VALUE.format(label=label), output)
    return float(match.group(1)) if match else None


def parse_perplexity(output: str) -> Optional[Metric]:
    """Extract the perplexity a run settled on, with its uncertainty.

    Prefers llama-perplexity's own "Final estimate" line. A `--kl-divergence`
    run does not print one, so the last row of its per-chunk table — the
    cumulative figure over every chunk — is used instead; the two agree to the
    digits both print.

    Returns:
        The perplexity, or None if the output carries neither form.
    """
    final = _FINAL_PPL.search(output)
    if final:
        return Metric(float(final.group(1)), float(final.group(2)), "ppl")

    rows = _CHUNK_ROW.findall(output)
    if rows:
        value, stderr = rows[-1]
        return Metric(float(value), float(stderr), "ppl")
    return None


def parse_divergence(output: str) -> dict[str, Metric]:
    """Extract every KL-divergence statistic present in a comparison run.

    Returns:
        {metric name: Metric}. Absent statistics are simply missing rather
        than filled with a placeholder, so a caller writes NULL for what the
        tool did not report.
    """
    metrics: dict[str, Metric] = {}

    for name, label, unit, scale in _PAIR_METRICS:
        found = _search_pair(output, label)
        if found is not None:
            value, stderr = found
            metrics[name] = Metric(value / scale, stderr / scale, unit)

    for name, label in _KLD_PERCENTILES:
        value = _search_value(output, label)
        if value is not None:
            metrics[name] = Metric(value, None, "nats")

    return metrics


def measure_perplexity(
    model: str,
    corpus: Path,
    logfile: Path,
    *,
    ctx_size: int = DEFAULT_PPL_CTX_SIZE,
    chunks: int = DEFAULT_PPL_CHUNKS,
    ngl: int = DEFAULT_NGL,
    seed: int = DEFAULT_SEED,
) -> dict[str, Metric]:
    """Score one model's perplexity on `corpus`.

    Returns:
        {"ppl": Metric}, or {} if the run produced no parseable estimate.
    """
    output = run_perplexity(
        Path(model), corpus, logfile,
        ctx_size=ctx_size, chunks=chunks, ngl=ngl, seed=seed,
    )
    ppl = parse_perplexity(output)
    return {"ppl": ppl} if ppl else {}


def save_base_logits(
    model: str,
    corpus: Path,
    logits_file: Path,
    logfile: Path,
    *,
    ctx_size: int = DEFAULT_PPL_CTX_SIZE,
    chunks: int = DEFAULT_PPL_CHUNKS,
    ngl: int = DEFAULT_NGL,
    seed: int = DEFAULT_SEED,
) -> dict[str, Metric]:
    """Write the baseline's per-token logits, and report its own perplexity.

    Every variant in the family is later scored against this one file, so it
    must be produced from that family's baseline with exactly the corpus,
    context size and chunk count the variants will use.

    Returns:
        {"ppl": Metric} for the baseline, or {} if unparseable.
    """
    output = run_perplexity(
        Path(model), corpus, logfile,
        ctx_size=ctx_size, chunks=chunks, ngl=ngl, seed=seed,
        logits_file=logits_file,
    )
    ppl = parse_perplexity(output)
    return {"ppl": ppl} if ppl else {}


def measure_divergence(
    model: str,
    corpus: Path,
    logits_file: Path,
    logfile: Path,
    *,
    ctx_size: int = DEFAULT_PPL_CTX_SIZE,
    chunks: int = DEFAULT_PPL_CHUNKS,
    ngl: int = DEFAULT_NGL,
    seed: int = DEFAULT_SEED,
) -> dict[str, Metric]:
    """Compare one variant against saved baseline logits.

    Returns:
        Every KL-divergence statistic the run reported, plus "ppl" for this
        variant (taken from the same pass, so it costs nothing extra).
    """
    output = run_perplexity(
        Path(model), corpus, logfile,
        ctx_size=ctx_size, chunks=chunks, ngl=ngl, seed=seed,
        logits_file=logits_file, compare_to_logits=True,
    )
    metrics = parse_divergence(output)
    ppl = parse_perplexity(output)
    if ppl:
        metrics["ppl"] = ppl
    return metrics
