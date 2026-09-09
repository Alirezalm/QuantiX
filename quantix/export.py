"""The summary CSV format, in both directions.

The database is the source of truth; this module is the bridge to the flat
15-column CSV that `scripts/plot_results.py` and the web UI's upload/download
flow still speak. Keeping the legacy shape exactly means the migration to the
store does not require rewriting the plotting or UI code at the same time.

Only *measured* values are stored. `size_mb`, `compression_ratio` and the two
retention columns are derived here, on read, from the stored values and the
family's baseline — so nothing in the database is a number that was never
observed.
"""

import csv
import json
from pathlib import Path
from typing import Optional

from .config import order_variants
from .db.store import Store, utcnow
from .errors import QuantixError
from .measure.size import BYTES_PER_MB

# Column order for the summary CSV, unchanged from the pre-database format.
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
    # Distribution-level quality, added when the perplexity/KLD phases run.
    # The database keeps more of the KLD distribution (p99.9, min, mean delta-p)
    # than the flat format has room for; query it when the tails matter.
    "ppl",
    "ppl_ratio",
    "kld_mean",
    "kld_median",
    "kld_p90",
    "kld_p95",
    "kld_p99",
    "kld_max",
    "top1_agreement",
    "delta_p_rms",
]

# Scalar metrics: CSV column -> (phase, metric, unit).
#
# Throughput is deliberately absent: its columns encode a parameter in the
# name (pp512 is "prompt throughput at n_prompt=512"), so it is handled
# separately against measurements.params rather than by a flat lookup.
_SCALAR_METRICS: dict[str, tuple[str, str, str]] = {
    "ttft_median_ms": ("latency", "ttft_p50", "ms"),
    "ttft_p95_ms": ("latency", "ttft_p95", "ms"),
    "e2e_median_ms": ("latency", "e2e_p50", "ms"),
    "peak_rss_mb": ("latency", "peak_rss", "MiB"),
    "mmlu_acc": ("mmlu", "mmlu_acc", "ratio"),
    "gsm8k_em": ("gsm8k", "gsm8k_em", "ratio"),
    "ppl": ("perplexity", "ppl", "ppl"),
    "ppl_ratio": ("kld", "ppl_ratio", "ratio"),
    "kld_mean": ("kld", "kld_mean", "nats"),
    "kld_median": ("kld", "kld_median", "nats"),
    "kld_p90": ("kld", "kld_p90", "nats"),
    "kld_p95": ("kld", "kld_p95", "nats"),
    "kld_p99": ("kld", "kld_p99", "nats"),
    "kld_max": ("kld", "kld_max", "nats"),
    "top1_agreement": ("kld", "top1_agreement", "ratio"),
    "delta_p_rms": ("kld", "delta_p_rms", "ratio"),
}

# Provenance columns appended after the legacy 15, so a CSV read out of context
# still says what produced it.
#
# They go at the end, and not as a `#` comment header, because every consumer
# (the figure code, the UI's upload path, any external tool) reads this file
# with csv.DictReader -- which would treat a comment line as the header row and
# read by name thereafter, so trailing columns are invisible to code that does
# not ask for them. The full record goes in the JSON sidecar; see
# provenance.write_sidecar.
PROVENANCE_CSV_FIELDS = [
    "run_id",
    "run_started_at",
    "host",
    "cpu_info",
    "gpu_info",
    "backends",
    "llama_build_commit",
    "quantix_version",
    "eval_limit",
]

# Provenance values are text; everything in SUMMARY_CSV_FIELDS except `variant`
# is numeric. Readers use this to know which cells to coerce.
TEXT_CSV_FIELDS = {"variant", *PROVENANCE_CSV_FIELDS} - {"run_id", "eval_limit"}

# Columns computed on export rather than stored.
_DERIVED_COLUMNS = ["size_mb", "compression_ratio", "mmlu_retention", "gsm8k_retention"]

# (accuracy column, retention column) pairs, both derived against the baseline.
_RETENTION_PAIRS = [("mmlu_acc", "mmlu_retention"), ("gsm8k_em", "gsm8k_retention")]

# Prompt sizes and generation lengths the legacy CSV has columns for. A run
# that tested other sizes still stores them; they simply have nowhere to go in
# this format, which is one of the reasons the database exists.
_LEGACY_PROMPT_SIZES = [128, 512, 2048]
_LEGACY_GEN_TOKENS = [128]


def _retention(score: Optional[float], baseline: Optional[float]) -> Optional[float]:
    """Fraction of the baseline's score a variant keeps, or None if undefined.

    A baseline of zero has no meaningful retention to express — it happens
    when `--limit` is small enough that the F16 model scores 0 on a smoke
    test — so the column is left empty rather than dividing by zero.
    """
    if score is None or not baseline:
        return None
    return score / baseline


def families_in_run(store: Store, run_id: int) -> list[str]:
    """Return the model families a run measured, in alphabetical order."""
    return sorted({m["family"] for m in store.measurements_for_run(run_id)})


def export_all_families(store: Store, run_id: int, outdir: Path) -> dict[str, Path]:
    """Export every family in a run to its own CSV under `outdir`.

    Returns:
        {family: path written}. A single-family run still gets a
        family-named file here; `quantix run` is what keeps the
        conventional summary.csv name for that case.

    Raises:
        QuantixError: If the run recorded no measurements. A cancelled or
            failed run has no families, and looping zero times would report
            success while writing nothing.
    """
    families = families_in_run(store, run_id)
    if not families:
        run = store.get_run(run_id) or {}
        status = run.get("status", "unknown")
        raise QuantixError(
            f"Run {run_id} ({status}) has no measurements to export. "
            "Pick a completed run — `quantix db runs` lists them."
        )
    return {
        family: export_run_csv(store, run_id, outdir / f"{family}.csv", family=family)
        for family in families
    }


def _provenance_columns(store: Store, run_id: int) -> dict:
    """Return the per-row provenance cells for a run."""
    run = store.get_run(run_id) or {}
    params = json.loads(run["params_json"]) if run.get("params_json") else {}
    return {
        "run_id": run_id,
        "run_started_at": run.get("started_at"),
        "host": run.get("host"),
        "cpu_info": run.get("cpu_info"),
        "gpu_info": run.get("gpu_info"),
        "backends": run.get("backends"),
        "llama_build_commit": run.get("llama_build_commit"),
        "quantix_version": run.get("quantix_version"),
        "eval_limit": params.get("limit"),
    }


def rows_for_run(store: Store, run_id: int, family: Optional[str] = None) -> list[dict]:
    """Build legacy-shaped summary rows for one run.

    Args:
        store: Open measurement store.
        run_id: Run to export.
        family: Model family to scope to. Optional when the run covers exactly
            one family.

    Returns:
        One dict per variant, keyed by SUMMARY_CSV_FIELDS, ordered F16-first.

    Raises:
        QuantixError: If the run has no measurements, or covers several
            families and none was chosen.
    """
    measurements = store.measurements_for_run(run_id)
    if not measurements:
        raise QuantixError(f"Run {run_id} has no measurements to export.")

    families = sorted({m["family"] for m in measurements})
    if family is None:
        if len(families) > 1:
            raise QuantixError(
                f"Run {run_id} covers {len(families)} model families "
                f"({', '.join(families)}). Choose one with --family; the flat CSV "
                "has no column for it."
            )
        family = families[0]
    elif family not in families:
        raise QuantixError(
            f"Run {run_id} has no measurements for family '{family}'. "
            f"Available: {', '.join(families)}."
        )

    scoped = [m for m in measurements if m["family"] == family]

    prov = _provenance_columns(store, run_id)

    rows: dict[str, dict] = {}
    sizes: dict[str, int] = {}
    baseline_variant: Optional[str] = None

    for record in scoped:
        variant = record["variant"]
        row = rows.setdefault(
            variant, {field: None for field in SUMMARY_CSV_FIELDS} | dict(prov)
        )
        row["variant"] = variant
        sizes[variant] = record["size_bytes"]
        if record["is_baseline"]:
            baseline_variant = variant

        column = _column_for(record)
        if column is not None:
            row[column] = record["value"]

    for variant, row in rows.items():
        row["size_mb"] = sizes[variant] / BYTES_PER_MB

    # Fall back to F16 when nothing is flagged as the baseline, matching how
    # the pre-database pipeline picked it.
    if baseline_variant is None:
        baseline_variant = "F16" if "F16" in rows else next(iter(rows))

    base_size = sizes.get(baseline_variant)
    base_row = rows[baseline_variant]
    for variant, row in rows.items():
        if base_size:
            row["compression_ratio"] = base_size / sizes[variant]
        for score_column, retention_column in _RETENTION_PAIRS:
            row[retention_column] = _retention(row[score_column], base_row[score_column])

    return [rows[v] for v in order_variants(rows)]


def _column_for(record: dict) -> Optional[str]:
    """Map one measurement onto its legacy CSV column, or None if it has no home."""
    metric = record["metric"]

    if metric == "prompt_throughput":
        n_prompt = record["params"].get("n_prompt")
        return f"pp{n_prompt}_tps" if n_prompt in _LEGACY_PROMPT_SIZES else None
    if metric == "gen_throughput":
        n_gen = record["params"].get("n_gen")
        return f"tg{n_gen}_tps" if n_gen in _LEGACY_GEN_TOKENS else None

    for column, (_phase, name, _unit) in _SCALAR_METRICS.items():
        if name == metric:
            return column
    return None


def export_run_csv(
    store: Store,
    run_id: int,
    outfile: Path,
    family: Optional[str] = None,
) -> Path:
    """Write one run's measurements out as a legacy summary CSV.

    Args:
        store: Open measurement store.
        run_id: Run to export.
        outfile: Path to write to; parent directories are created.
        family: Model family to scope to (see rows_for_run).

    Returns:
        The path written.
    """
    rows = rows_for_run(store, run_id, family=family)

    outfile.parent.mkdir(parents=True, exist_ok=True)
    with open(outfile, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS + PROVENANCE_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return outfile


def _as_float(text: Optional[str]) -> Optional[float]:
    """Parse a CSV cell into a float, treating blank as "not measured"."""
    if text is None or text.strip() == "":
        return None
    return float(text)


def import_summary_csv(
    store: Store,
    csv_path: Path,
    family: str = "imported",
    label: Optional[str] = None,
) -> int:
    """Load a pre-database summary CSV into the store as one completed run.

    The CSV carries no provenance — that is the gap this migration exists to
    close — so the environment columns stay NULL and the run is annotated with
    where it came from. Derived columns in the file (compression_ratio, the
    retentions) are not imported: they are recomputed on export from the
    values they were derived from.

    Args:
        store: Open measurement store.
        csv_path: Summary CSV to read.
        family: Family name to file these variants under. The flat format has
            no column for it, so it cannot be recovered from the file.
        label: Optional human name for the resulting run.

    Returns:
        The id of the run created.

    Raises:
        QuantixError: If the file is missing or has no rows.
    """
    if not csv_path.exists():
        raise QuantixError(f"{csv_path} not found.")

    with open(csv_path, newline="") as f:
        source_rows = list(csv.DictReader(f))
    if not source_rows:
        raise QuantixError(f"{csv_path} has no rows.")

    from . import __version__

    run_id = store.create_run(
        quantix_version=__version__,
        status="completed",
        finished_at=utcnow(),
        label=label or f"imported:{csv_path.name}",
        params={"imported_from": str(csv_path), "family": family},
        notes=(
            f"Imported from {csv_path} on {utcnow()}. Provenance (machine, backend, "
            "llama.cpp commit, run parameters) was not recorded by the CSV format "
            "and is unknown for this run."
        ),
    )
    store.finish_run(run_id, "completed")

    measured_at = utcnow()
    for seq, source in enumerate(source_rows):
        variant = (source.get("variant") or "").strip()
        if not variant:
            continue

        size_mb = _as_float(source.get("size_mb")) or 0.0
        model_id = store.upsert_model(
            family=family,
            variant=variant,
            # No real path is recoverable from the CSV; a stable synthetic one
            # keeps upsert identity working without pretending the file is here.
            path=f"imported://{family}/{variant}",
            size_bytes=round(size_mb * BYTES_PER_MB),
            is_baseline=(variant == "F16"),
        )

        for n_prompt in _LEGACY_PROMPT_SIZES:
            _import_metric(
                store, run_id, model_id, seq, source, f"pp{n_prompt}_tps",
                phase="throughput", metric="prompt_throughput", unit="tok/s",
                params={"n_prompt": n_prompt},
            )
        for n_gen in _LEGACY_GEN_TOKENS:
            _import_metric(
                store, run_id, model_id, seq, source, f"tg{n_gen}_tps",
                phase="throughput", metric="gen_throughput", unit="tok/s",
                params={"n_gen": n_gen},
            )
        for column, (phase, metric, unit) in _SCALAR_METRICS.items():
            _import_metric(
                store, run_id, model_id, seq, source, column,
                phase=phase, metric=metric, unit=unit, params=None,
            )

    store.add_check(
        run_id, "provenance", "warn",
        "Imported from a summary CSV: machine, backend, llama.cpp commit and "
        "run parameters are unknown.",
    )
    return run_id


def _import_metric(
    store: Store,
    run_id: int,
    model_id: int,
    seq: int,
    source: dict,
    column: str,
    *,
    phase: str,
    metric: str,
    unit: str,
    params: Optional[dict],
) -> None:
    """Insert one CSV cell as a measurement, skipping cells that are blank.

    A blank cell means the phase did not run, which is not the same as a
    measurement of zero — so no row is written at all.
    """
    value = _as_float(source.get(column))
    if value is None:
        return
    store.add_measurement(
        run_id=run_id, model_id=model_id, phase=phase, metric=metric,
        value=value, unit=unit, params=params, seq=seq,
    )
