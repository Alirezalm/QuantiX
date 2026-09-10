"""Deciding which figures to draw, from what, and where they go.

Two sources:

* a **summary CSV**, as before, which describes exactly one model family and
  produces one flat set of figures;
* a **run in the measurement database**, which may cover several families and
  produces a figure set per family plus the cross-family comparison set.

With no arguments the database is preferred when it has a run, because that is
the only source that can express more than one model. A CSV is still what an
uploaded or emailed summary looks like, so it stays a first-class input.
"""

import argparse
from pathlib import Path
from typing import Optional

from ..config import DEFAULT_DB_PATH, DEFAULT_FIGURES_DIR, DEFAULT_PROCESSED_DIR
from ..db.store import Store
from ..pipeline import RUN_PHASES
from ..export import rows_for_run
from . import figures
from .comparison import render_comparison

# Relative, like every other quantix path: they resolve against the directory
# the command is run from, so figures land beside the results they describe.
DEFAULT_CSV = DEFAULT_PROCESSED_DIR / "summary.csv"
DEFAULT_OUTDIR = DEFAULT_FIGURES_DIR

# Where the cross-family figures go. Leading underscore so it sorts and reads
# as "not a model family" next to the per-family directories beside it.
COMPARISON_DIRNAME = "_comparison"


def _stamp_provenance(csv_path: Optional[Path], run: Optional[dict], params: Optional[dict]) -> str:
    """Set the provenance footer every figure carries, and describe it.

    Figures get screenshotted out of context, so each one has to say what
    machine, build and evaluation limit produced it.
    """
    if run is not None:
        note, limit_note = figures._provenance_notes_from_fields({
            "cpu_info": run.get("cpu_info"),
            "gpu_info": run.get("gpu_info"),
            "backends": run.get("backends"),
            "commit": run.get("llama_build_commit"),
            "date": (run.get("started_at") or "")[:10],
            "version": run.get("quantix_version"),
            "limit": (params or {}).get("limit"),
        })
    elif csv_path is not None:
        note, limit_note = figures._provenance_notes(csv_path)
    else:
        note, limit_note = "", ""

    figures._PROVENANCE_NOTE = note
    figures._LIMIT_NOTE = limit_note
    return note


def _skipped_note(drawn: int, measured_phases: set[str]) -> str:
    """Explain a short figure count by naming the phases that would fill it.

    A partial run drawing 4 of 16 figures looks broken unless you are told
    why — so say how many were skipped and which measurements are missing,
    rather than leaving the reader to count.
    """
    skipped = len(figures.FIGURES) - drawn
    if skipped <= 0:
        return ""
    missing = [phase for phase in RUN_PHASES if phase not in measured_phases]
    if not missing:
        # Every phase ran but some figures still had nothing to draw from — a
        # phase that failed, or a metric the tool did not report.
        return f"  ({skipped} skipped for want of data)"
    return f"  ({skipped} skipped — needs --phase {', '.join(missing)})"


def render_from_run(
    run_id: int,
    outdir: Path,
    db_path: Path = DEFAULT_DB_PATH,
    families: Optional[list[str]] = None,
) -> dict:
    """Draw every figure for one recorded run.

    A single-family run writes its figures flat into `outdir`, matching what a
    CSV produces. A multi-family run writes `outdir/<family>/` per model plus
    `outdir/_comparison/` for the figures that put them side by side.

    Returns:
        {"families": {family: [stems]}, "comparison": [stems], "outdir": str}
    """
    with Store.open(db_path) as store:
        run = store.get_run(run_id)
        if run is None:
            raise SystemExit(f"No run {run_id} in {db_path}.")
        measurements = store.measurements_for_run(run_id)
        available = sorted({m["family"] for m in measurements})
        chosen = [f for f in available if not families or f in set(families)]
        if not chosen:
            raise SystemExit(
                f"Run {run_id} has no measurements for {', '.join(families or [])}. "
                f"Available: {', '.join(available)}."
            )
        by_family = {family: rows_for_run(store, run_id, family=family) for family in chosen}
        params = store.get_run(run_id)["params_json"]
        measured_phases = {m["phase"] for m in measurements}

    import json

    _stamp_provenance(None, run, json.loads(params) if params else {})

    drawn: dict[str, list[str]] = {}
    for family, rows in by_family.items():
        target = outdir if len(by_family) == 1 else outdir / family
        drawn[family] = figures.render_family(rows, target)
        print(f"  {family}: {len(drawn[family])} figures -> {target}{_skipped_note(len(drawn[family]), measured_phases)}")

    comparison = render_comparison(by_family, outdir / COMPARISON_DIRNAME)
    if comparison:
        print(f"  comparison: {len(comparison)} figures -> {outdir / COMPARISON_DIRNAME}")
    elif len(by_family) > 1:
        print("  comparison: nothing to draw (no metric measured for more than one family)")

    return {
        "families": drawn,
        "comparison": comparison,
        "outdir": str(outdir),
    }


def render_from_csv(csv_path: Path, outdir: Path) -> dict:
    """Draw the per-family figure set from a single summary CSV."""
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} not found. Run `quantix run` first to generate it.")

    rows = figures._load_summary(csv_path)
    if not rows:
        raise SystemExit(f"{csv_path} has no rows.")

    note = _stamp_provenance(csv_path, None, None)
    if not note:
        print("No provenance found for this CSV; figures will not be stamped.")

    variants = [row["variant"] for row in figures._ordered_rows(rows)]
    print(f"Loaded {len(rows)} model variant(s) from {csv_path}: {', '.join(variants)}")

    stems = figures.render_family(rows, outdir)
    skipped = len(figures.FIGURES) - len(stems)
    note = f" ({skipped} skipped for want of data)" if skipped else ""
    print(f"Saved {len(stems)} figures (PNG + PDF) to {outdir}{note}")
    return {"families": {csv_path.stem: stems}, "comparison": [], "outdir": str(outdir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path,
                        help="Summary CSV to plot (one model family).")
    source.add_argument("--run", type=int,
                        help="Run id in the measurement database. Covers every "
                             "family the run measured; omit the value to use the latest.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH,
                        help=f"Measurement database (default: {DEFAULT_DB_PATH}).")
    parser.add_argument("--family", action="append",
                        help="With --run, restrict to this family; repeat to pick several.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help="Directory to write figures to (default: results/figures).")
    args = parser.parse_args()

    if args.csv is not None:
        return render_from_csv(args.csv, args.outdir)

    run_id = args.run
    if run_id is None:
        # No explicit source: prefer the database, since it is the only one
        # that can describe more than one model family.
        if args.db.exists():
            with Store.open(args.db) as store:
                run_id = store.latest_run_id()
        if run_id is None:
            return render_from_csv(DEFAULT_PROCESSED_DIR / "summary.csv", args.outdir)

    print(f"Plotting run {run_id} from {args.db}")
    return render_from_run(run_id, args.outdir, db_path=args.db, families=args.family)
