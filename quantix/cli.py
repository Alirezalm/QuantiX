"""The `quantix` command line.

Argument parsing and user-facing output only: every command here delegates to
`engine/` or `pipeline/`. The one piece of logic it owns is turning a
QuantixError into a red message and an exit code, which is why the layers
below it never need to import Typer.
"""

import shutil
import sys
from pathlib import Path
from typing import List, Optional

import typer

from . import console
from .config import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_GGUF_DIR,
    DEFAULT_LATENCY_TOKENS,
    DEFAULT_CTX_SIZE,
    DEFAULT_DB_PATH,
    DEFAULT_GEN_TOKENS,
    DEFAULT_HOST,
    DEFAULT_NGL,
    DEFAULT_PARALLEL,
    DEFAULT_PORT,
    DEFAULT_PPL_CHUNKS,
    DEFAULT_PPL_CTX_SIZE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_PROMPT_SIZES,
    DEFAULT_REPETITIONS,
    STORAGE_CATEGORIES,
    GGUFOutType,
    QuantType,
)
from .catalog import baseline_for, discover_models, group_by_family
from .db.store import Store
from .engine.hub import download_model
from .engine.llamacpp import benchmark_model, convert_to_gguf, quantize_model, serve_model
from .errors import QuantixError
from .export import (
    export_all_families,
    export_run_csv,
    families_in_run,
    import_summary_csv,
)
from .provenance import write_sidecar
from .pipeline import RUN_PHASES, benchmark_all, quantize_all, run_all

app = typer.Typer(help="Quantix: download and quantize LLMs.")


@app.callback()
def callback():
    """Quantix: download and quantize LLMs."""
    # Typer collapses a single-command app to the top level (e.g. `quantix
    # MODEL_ID` instead of `quantix download MODEL_ID`). Registering this
    # callback keeps `download` addressable as an explicit subcommand as
    # more commands (e.g. `quantize`) are added.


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
            raise QuantixError(
                "--outfile can't be used with --type all, since it produces multiple files."
            )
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
    family: Optional[List[str]] = typer.Option(
        None, "--family", "-f",
        help="With --all, restrict to these model families; repeat to pick several.",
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
            raise QuantixError("Pass either MODEL or --all, not both.")
        if outfile is not None:
            raise QuantixError(
                "--outfile can't be used with --all, since it produces multiple files."
            )
        benchmark_all(
            prompt_sizes=sizes, gen_tokens=gen_tokens, repetitions=repetitions,
            ngl=ngl, families=family or None,
        )
    else:
        if model is None:
            raise QuantixError("MODEL is required unless --all is given.")
        if family:
            raise QuantixError("--family only applies with --all.")
        benchmark_model(
            model, prompt_sizes=sizes, gen_tokens=gen_tokens, repetitions=repetitions,
            ngl=ngl, outfile=outfile,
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
        model, host=host, port=port, ctx_size=ctx_size, parallel=parallel,
        ngl=ngl, cache_prompt=cache_prompt,
    )


@app.command(name="run")
def run_command(
    prompt_sizes: str = typer.Option(
        ",".join(str(p) for p in DEFAULT_PROMPT_SIZES),
        "--prompt-sizes",
        help="Comma-separated prompt lengths for the throughput phase.",
    ),
    gen_tokens: int = typer.Option(
        DEFAULT_GEN_TOKENS, "--gen-tokens", "-n",
        help="Tokens generated per throughput test.",
    ),
    repetitions: int = typer.Option(
        DEFAULT_REPETITIONS, "--repetitions", "-r",
        help="Repetitions per throughput test.",
    ),
    latency_runs: int = typer.Option(
        DEFAULT_REPETITIONS, "--latency-runs", help="Number of latency samples per model."
    ),
    latency_tokens: int = typer.Option(
        DEFAULT_LATENCY_TOKENS, "--latency-tokens",
        help="Tokens generated per latency sample.",
    ),
    ngl: int = typer.Option(
        DEFAULT_NGL, "--ngl",
        help="Layers offloaded to the GPU, for every phase that loads a model.",
    ),
    ctx_size: int = typer.Option(
        DEFAULT_CTX_SIZE, "--ctx-size", "-c",
        help="Context size for the latency, MMLU and GSM8K phases.",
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
    family: Optional[List[str]] = typer.Option(
        None, "--family", "-f",
        help="Model family to measure; repeat to pick several. Default: every family found.",
    ),
    variant: Optional[List[str]] = typer.Option(
        None, "--variant",
        help="Quantization type to measure (e.g. Q4_K_M); repeat to pick several.",
    ),
    corpus: Optional[Path] = typer.Option(
        None, "--corpus",
        help=(
            "Calibration text for the perplexity and KL-divergence phases "
            f"(default: {DEFAULT_CORPUS_PATH}). Numbers only compare across runs "
            "that used the same corpus."
        ),
    ),
    ppl_chunks: int = typer.Option(
        DEFAULT_PPL_CHUNKS, "--ppl-chunks",
        help="Chunks of the corpus to score. KL-divergence stores ~60 MB of logits per chunk.",
    ),
    ppl_ctx_size: int = typer.Option(
        DEFAULT_PPL_CTX_SIZE, "--ppl-ctx", help="Tokens per perplexity chunk."
    ),
    label: Optional[str] = typer.Option(
        None, "--label", help="Human name for this run, shown in `quantix db runs` and the UI."
    ),
    db: Path = typer.Option(
        DEFAULT_DB_PATH, "--db", help="Measurement database to record this run in."
    ),
):
    """Measure every GGUF model on disk, recording each result in the database.

    Every measurement is recorded in the database together with the machine,
    backend, llama.cpp build and parameters that produced it; the CSVs are then
    exported from those rows.

    Models are grouped into families (one underlying model, several
    quantizations). Each family is measured against its own full-precision
    baseline and gets its own CSV, because ratios and retention only mean
    something within a family.

    The perplexity and KL-divergence phases need a calibration corpus. Without
    one they are skipped with a notice, unless you named them with --phase, in
    which case the missing corpus is an error.

    Pass --phase to measure only part of the set: the columns of a skipped
    phase are written empty, and the CSV keeps its full header either way.
    """
    run_all(
        latency_runs=latency_runs, limit=limit, outfile=outfile,
        phases=phase or None, db_path=db, label=label,
        families=family or None, variants=variant or None,
        corpus=corpus, ppl_chunks=ppl_chunks, ppl_ctx_size=ppl_ctx_size,
        prompt_sizes=[int(p) for p in prompt_sizes.split(",") if p.strip()],
        gen_tokens=gen_tokens, repetitions=repetitions,
        latency_tokens=latency_tokens, ngl=ngl, ctx_size=ctx_size,
    )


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
def models(
    family: Optional[List[str]] = typer.Option(
        None, "--family", "-f", help="Only show these families; repeat to pick several."
    ),
):
    """List the GGUF models on disk, grouped into families.

    The same grouping `run` uses, so this is how to see what `--family` and
    `--variant` will match before starting a long measurement.
    """
    grouped = group_by_family(discover_models())
    if not grouped:
        raise QuantixError(
            f"No .gguf files found in {DEFAULT_GGUF_DIR}. Convert or quantize a model first."
        )
    if family:
        unknown = [f for f in family if f not in grouped]
        if unknown:
            raise QuantixError(
                f"Unknown model famil{'y' if len(unknown) == 1 else 'ies'}: "
                f"{', '.join(unknown)}. Found: {', '.join(grouped)}."
            )
        grouped = {f: grouped[f] for f in grouped if f in set(family)}

    for name, members in grouped.items():
        base = baseline_for(members)
        total_mb = sum(m.size_bytes for m in members) / 1_000_000
        console.heading(
            f"\n{name}  ({len(members)} variant{'s' if len(members) != 1 else ''}, "
            f"baseline {base.variant}, {total_mb:,.0f} MB on disk)"
        )
        console.table_header(f"  {'variant':<10} {'size (MB)':>10} {'ratio':>7}  path")
        for model in members:
            ratio = base.size_bytes / model.size_bytes
            console.plain(
                f"  {model.variant:<10} {model.size_bytes / 1_000_000:>10.1f} "
                f"{ratio:>6.2f}x  {model.path}"
            )


def _tree_size(root: Path) -> tuple[int, int]:
    """Return (bytes, file count) under `root`, or (0, 0) if it does not exist."""
    if not root.is_dir():
        return 0, 0
    total = count = 0
    for path in root.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
            count += 1
    return total, count


def _gb(size_bytes: int) -> str:
    """Format a byte count for a terminal table."""
    return f"{size_bytes / 1e9:,.2f} GB" if size_bytes >= 1e8 else f"{size_bytes / 1e6:,.1f} MB"


@app.command()
def storage():
    """Show what Quantix has written to disk, and what `clean` would remove."""
    console.table_header(f"  {'category':<11} {'size':>11} {'files':>7}  path")
    total = 0
    for key, (label, root) in STORAGE_CATEGORIES.items():
        size, count = _tree_size(root)
        total += size
        console.plain(f"  {key:<11} {_gb(size):>11} {count:>7}  {root}  ({label})")

    database = DEFAULT_DB_PATH
    if database.is_file():
        console.plain(
            f"  {'database':<11} {_gb(database.stat().st_size):>11} {1:>7}  {database}"
        )
        console.detail("             (not cleanable in bulk — remove runs with `db delete`)")
    console.plain(f"  {'total':<11} {_gb(total):>11}")


@app.command()
def clean(
    categories: List[str] = typer.Argument(
        ..., help=f"What to delete. Choose from: {', '.join(STORAGE_CATEGORIES)}."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be deleted and exit."
    ),
):
    """Delete everything in one or more storage categories.

    Irreversible. Measurements already recorded in the database survive — this
    removes artifacts on disk, not history. To remove history, use `db delete`.
    """
    unknown = [c for c in categories if c not in STORAGE_CATEGORIES]
    if unknown:
        raise QuantixError(
            f"Unknown categor{'y' if len(unknown) == 1 else 'ies'}: {', '.join(unknown)}. "
            f"Choose from: {', '.join(STORAGE_CATEGORIES)}."
        )

    targets = []
    total = 0
    for key in dict.fromkeys(categories):
        label, root = STORAGE_CATEGORIES[key]
        size, count = _tree_size(root)
        total += size
        targets.append((key, label, root, size, count))

    for key, label, root, size, count in targets:
        console.plain(f"  {key:<11} {_gb(size):>11} {count:>6} file(s)  {root}")
    if not total:
        console.notice("Nothing to delete.")
        return
    console.plain(f"  {'total':<11} {_gb(total):>11}")

    if dry_run:
        console.notice("Dry run — nothing was deleted.")
        return
    if not yes and not typer.confirm(f"\nPermanently delete {_gb(total)}?"):
        console.notice("Cancelled.")
        return

    for _key, _label, root, _size, _count in targets:
        if not root.is_dir():
            continue
        for child in root.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    console.success(f"Freed {_gb(total)}.")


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
        from .webui import app as webui
    except ImportError as exc:
        raise QuantixError(f"The web UI needs the `ui` extra: pip install -e '.[ui]'  ({exc})")

    typer.secho(f"Quantix UI on http://{host}:{port}", fg=typer.colors.CYAN, bold=True)
    console.detail(
        "Verbose llama.cpp output stays here; the browser shows phase progress. "
        "Ctrl+C stops the UI and any job it is running."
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


db_app = typer.Typer(help="Inspect and export the measurement database.")
app.add_typer(db_app, name="db")


def _sole_family(store: Store, run_id: int) -> Optional[str]:
    """The run's only family, or None when it covers several."""
    families = families_in_run(store, run_id)
    return families[0] if len(families) == 1 else None


def _resolve_run(store: Store, run: Optional[int]) -> int:
    """Return the run to act on: the one named, or the most recent."""
    run_id = run if run is not None else store.latest_run_id()
    if run_id is None:
        raise QuantixError(
            "The database has no runs yet. Record one with `quantix run`, or load an "
            "existing CSV with `quantix db import`."
        )
    if store.get_run(run_id) is None:
        raise QuantixError(f"No run {run_id} in the database.")
    return run_id


@db_app.command("init")
def db_init(
    path: Path = typer.Option(DEFAULT_DB_PATH, "--path", help="Database file to create."),
):
    """Create the measurement database, or migrate an existing one forward."""
    with Store.open(path) as store:
        version = store.conn.execute("PRAGMA user_version").fetchone()[0]
    console.success(f"Database ready at {path} (schema version {version}).")


@db_app.command("runs")
def db_runs(
    path: Path = typer.Option(DEFAULT_DB_PATH, "--path", help="Database file to read."),
    limit: int = typer.Option(20, "--limit", "-n", help="How many runs to list."),
):
    """List recorded runs, newest first."""
    with Store.open(path) as store:
        runs = store.list_runs(limit=limit)

    if not runs:
        console.notice("No runs recorded yet.")
        return

    console.table_header(f"{'id':>4}  {'started':<26} {'status':<10} {'label'}")
    for run in runs:
        console.plain(
            f"{run['id']:>4}  {run['started_at']:<26} {run['status']:<10} {run['label'] or ''}"
        )


@db_app.command("show")
def db_show(
    run: Optional[int] = typer.Argument(None, help="Run id. Defaults to the most recent."),
    path: Path = typer.Option(DEFAULT_DB_PATH, "--path", help="Database file to read."),
):
    """Show one run's provenance, checks, and measurement count."""
    with Store.open(path) as store:
        run_id = _resolve_run(store, run)
        record = store.get_run(run_id)
        measurements = store.measurements_for_run(run_id)
        checks = store.checks_for_run(run_id)
        artifacts = store.artifacts_for_run(run_id)

    console.heading(f"Run {run_id}  [{record['status']}]")
    for field in ("started_at", "finished_at", "label", "quantix_version",
                  "llama_build_commit", "host", "os", "cpu_info", "gpu_info", "backends"):
        if record.get(field):
            console.plain(f"  {field:<20} {record[field]}")
    console.plain(f"  {'params':<20} {record['params_json']}")

    families = sorted({m['family'] for m in measurements})
    variants = sorted({m['variant'] for m in measurements})
    console.plain(f"  {'families':<20} {', '.join(families) or 'none'}")
    console.plain(f"  {'variants':<20} {', '.join(variants) or 'none'}")
    console.plain(f"  {'measurements':<20} {len(measurements)}")

    if checks:
        console.table_header("\nChecks")
        for check in checks:
            line = f"  {check['status']:<6} {check['name']:<16} {check['detail'] or ''}"
            if check["status"] == "pass":
                console.success(line)
            elif check["status"] == "warn":
                console.notice(line)
            else:
                console.error(line)
    if artifacts:
        console.table_header("\nRaw output kept")
        for artifact in artifacts:
            console.plain(f"  {artifact['kind']:<12} {artifact['path']}")

    if record["notes"]:
        console.detail(f"\n  {record['notes']}")


@db_app.command("delete")
def db_delete(
    run: int = typer.Argument(..., help="Run id to delete."),
    path: Path = typer.Option(DEFAULT_DB_PATH, "--path", help="Database file."),
    artifacts: bool = typer.Option(
        False, "--artifacts",
        help="Also delete the raw tool output this run kept (off by default).",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
):
    """Delete one recorded run and everything measured under it.

    Irreversible. Model rows that no other run refers to are pruned with it;
    the GGUF files themselves are never touched.
    """
    with Store.open(path) as store:
        record = store.get_run(run)
        if record is None:
            raise QuantixError(f"No run {run} in {path}.")
        measurements = len(store.measurements_for_run(run))
        kept = store.artifacts_for_run(run)

        console.plain(
            f"  run {run}  {record['started_at']}  {record['status']}  "
            f"{record['label'] or ''}"
        )
        console.plain(f"  {measurements} measurement(s)"
                      + (f", {len(kept)} artifact file(s)" if artifacts else ""))
        if not yes and not typer.confirm("\nPermanently delete this run?"):
            console.notice("Cancelled.")
            return

        freed = 0
        if artifacts:
            for artifact in kept:
                candidate = Path(artifact["path"])
                if candidate.is_file():
                    freed += candidate.stat().st_size
                    candidate.unlink()
        counts = store.delete_run(run)
        pruned = store.prune_orphan_models()

    detail = ", ".join(f"{n} {name}" for name, n in counts.items() if n)
    console.success(f"Deleted run {run} ({detail or 'no rows'}).")
    if pruned:
        console.detail(f"     pruned {pruned} model row(s) nothing referenced")
    if freed:
        console.detail(f"     freed {_gb(freed)} of raw output")


@db_app.command("export")
def db_export(
    run: Optional[int] = typer.Argument(None, help="Run id. Defaults to the most recent."),
    path: Path = typer.Option(DEFAULT_DB_PATH, "--path", help="Database file to read."),
    outfile: Optional[Path] = typer.Option(
        None, "--outfile", "-o",
        help="CSV to write (default: results/processed/summary.csv).",
    ),
    family: Optional[str] = typer.Option(
        None, "--family",
        help="Model family to export. Required when a run covers more than one.",
    ),
    all_families: bool = typer.Option(
        False, "--all",
        help="Export every family in the run to results/processed/<family>.csv.",
    ),
):
    """Export a run as a summary CSV in the legacy 15-column format.

    The flat format has no family column, so a run covering several families
    is exported one file per family rather than interleaved.
    """
    with Store.open(path) as store:
        run_id = _resolve_run(store, run)
        run_row = store.get_run(run_id)
        checks = store.checks_for_run(run_id)
        if all_families:
            if outfile is not None or family is not None:
                raise QuantixError("--all can't be combined with --outfile or --family.")
            written = export_all_families(store, run_id, DEFAULT_PROCESSED_DIR)
            for name, target in written.items():
                write_sidecar(target, run_row, checks, family=name)
                console.success(f"Exported {name} -> {target}")
            return
        target = export_run_csv(
            store, run_id, outfile or DEFAULT_PROCESSED_DIR / "summary.csv", family=family
        )
        # Same sidecar `quantix run` writes, so an exported CSV carries the full
        # parameter set and checks rather than only its provenance columns.
        write_sidecar(target, run_row, checks, family=family or _sole_family(store, run_id))
    console.success(f"Exported run {run_id} -> {target}")


@db_app.command("import")
def db_import(
    csv_file: Path = typer.Argument(..., help="Summary CSV written by an earlier quantix run."),
    path: Path = typer.Option(DEFAULT_DB_PATH, "--path", help="Database file to write to."),
    family: str = typer.Option(
        "imported", "--family",
        help="Model family to file these variants under; the flat CSV has no column for it.",
    ),
    label: Optional[str] = typer.Option(None, "--label", help="Human name for the imported run."),
):
    """Load a pre-database summary CSV into the store as one completed run.

    The CSV carries no provenance, so the imported run is flagged with a
    `provenance` warning rather than presented as if its environment were known.
    """
    with Store.open(path) as store:
        run_id = import_summary_csv(store, csv_file, family=family, label=label)
        count = len(store.measurements_for_run(run_id))
    console.success(f"Imported {csv_file} as run {run_id} ({count} measurements).")
    console.notice(
        "Provenance is unknown for imported runs: machine, backend, llama.cpp commit "
        "and run parameters were not recorded by the CSV format."
    )


def main():
    """CLI entry point.

    Renders a QuantixError raised anywhere below as the red one-liner the
    commands used to print themselves, and exits with the code it carries so
    a failing llama.cpp tool's status still reaches the shell.
    """
    try:
        app()
    except QuantixError as exc:
        console.error(str(exc))
        sys.exit(exc.exit_code)


if __name__ == "__main__":
    main()
