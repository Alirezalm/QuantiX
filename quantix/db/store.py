"""SQLite storage for runs, models, and measurements.

All SQL lives here. Callers work in terms of runs, models and measurements and
never see a cursor; nothing in this module knows what a metric means.

The store is opened per use and is safe for one writer at a time, which is the
only mode Quantix runs in: two concurrent benchmarks would contend for the
hardware being measured, so the web UI already refuses to start a second job.
WAL is enabled so the UI can read a run's progress while the pipeline writes it.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from ..config import DEFAULT_DB_PATH

_SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# Ordered schema migrations. Index + 1 is the version each one produces, so
# appending a statement here is the only way the schema ever changes; never
# edit a migration that has shipped.
_MIGRATIONS: list[str] = [
    _SCHEMA_PATH.read_text(),
]

SCHEMA_VERSION = len(_MIGRATIONS)


def utcnow() -> str:
    """Return the current UTC time as an ISO-8601 string, to the second.

    One helper so every timestamp in the database is written the same way and
    sorts lexicographically.
    """
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_or_none(value: Optional[dict]) -> Optional[str]:
    """Serialise an optional params dict, keeping NULL distinct from '{}'."""
    return None if value is None else json.dumps(value, sort_keys=True)


class Store:
    """A connection to the measurement database.

    Usable as a context manager:

        with Store.open() as store:
            run_id = store.create_run(quantix_version="0.1.0")
    """

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def open(cls, path: Path | str = DEFAULT_DB_PATH) -> "Store":
        """Open (creating if needed) the database at `path` and migrate it forward.

        Args:
            path: Database file. Parent directories are created as needed.

        Returns:
            A ready-to-use Store at the current SCHEMA_VERSION.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        # Off by default in SQLite, and we rely on ON DELETE CASCADE to keep
        # samples and checks from outliving the run they describe.
        conn.execute("PRAGMA foreign_keys = ON")
        # Lets the web UI read a run's progress while the pipeline writes it.
        conn.execute("PRAGMA journal_mode = WAL")

        store = cls(conn)
        store._migrate()
        return store

    def close(self) -> None:
        """Close the underlying connection."""
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _migrate(self) -> None:
        """Apply any migrations this database has not seen yet."""
        current = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if current > SCHEMA_VERSION:
            raise RuntimeError(
                f"Database is at schema version {current}, but this Quantix "
                f"understands up to {SCHEMA_VERSION}. Upgrade Quantix."
            )
        for version in range(current, SCHEMA_VERSION):
            self.conn.executescript(_MIGRATIONS[version])
            # PRAGMA does not accept a bound parameter, and `version + 1` is an
            # int from range(), so interpolation here cannot inject.
            self.conn.execute(f"PRAGMA user_version = {version + 1}")

    # -- runs --------------------------------------------------------------

    def create_run(
        self,
        *,
        quantix_version: str,
        status: str = "running",
        started_at: Optional[str] = None,
        label: Optional[str] = None,
        params: Optional[dict] = None,
        notes: Optional[str] = None,
        **provenance: Any,
    ) -> int:
        """Insert a run and return its id.

        Args:
            quantix_version: Version of Quantix producing the run.
            status: Lifecycle state; defaults to "running" so an interrupted
                run is visibly unfinished rather than silently complete.
            started_at: ISO-8601 UTC timestamp. Defaults to now.
            label: Optional human name for the run.
            params: Every invocation parameter, stored as JSON.
            notes: Free-text note, e.g. the provenance of an imported CSV.
            **provenance: Any of the runs table's environment columns
                (host, os, cpu_info, gpu_info, llama_build_commit, ...).

        Returns:
            The new run's id.

        Raises:
            ValueError: If a provenance keyword isn't a column on `runs`.
        """
        columns = {
            "started_at": started_at or utcnow(),
            "status": status,
            "label": label,
            "quantix_version": quantix_version,
            "params_json": json.dumps(params or {}, sort_keys=True),
            "notes": notes,
        }

        allowed = self._column_names("runs")
        unknown = set(provenance) - allowed
        if unknown:
            raise ValueError(f"Unknown run column(s): {', '.join(sorted(unknown))}")
        columns.update(provenance)

        placeholders = ", ".join("?" for _ in columns)
        sql = (
            f"INSERT INTO runs ({', '.join(columns)}) VALUES ({placeholders})"
        )
        cursor = self.conn.execute(sql, tuple(columns.values()))
        return cursor.lastrowid

    def finish_run(self, run_id: int, status: str, finished_at: Optional[str] = None) -> None:
        """Mark a run finished with a terminal status."""
        self.conn.execute(
            "UPDATE runs SET status = ?, finished_at = ? WHERE id = ?",
            (status, finished_at or utcnow(), run_id),
        )

    def update_run(self, run_id: int, **columns: Any) -> None:
        """Fill in run columns that were not knowable when the run started.

        GPU, backends and llama-bench's own CPU string only become available
        once a benchmark has actually run, so the run row is created with what
        the host can report and upgraded from the first bench JSON.

        Raises:
            ValueError: If a keyword isn't a column on `runs`.
        """
        if not columns:
            return
        unknown = set(columns) - self._column_names("runs")
        if unknown:
            raise ValueError(f"Unknown run column(s): {', '.join(sorted(unknown))}")
        assignments = ", ".join(f"{name} = ?" for name in columns)
        self.conn.execute(
            f"UPDATE runs SET {assignments} WHERE id = ?",
            (*columns.values(), run_id),
        )

    def set_run_params(self, run_id: int, params: dict) -> None:
        """Replace a run's recorded parameters."""
        self.conn.execute(
            "UPDATE runs SET params_json = ? WHERE id = ?",
            (json.dumps(params, sort_keys=True, default=str), run_id),
        )

    def get_run(self, run_id: int) -> Optional[dict]:
        """Return one run as a dict, or None if there is no such run."""
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        """Return runs newest-first."""
        rows = self.conn.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def latest_run_id(self) -> Optional[int]:
        """Return the most recent run's id, or None if the database is empty."""
        row = self.conn.execute("SELECT MAX(id) AS id FROM runs").fetchone()
        return row["id"]

    def delete_run(self, run_id: int) -> dict:
        """Delete a run and everything recorded under it.

        Measurements, samples, checks and artifact *records* go with it via
        ON DELETE CASCADE. The artifact *files* on disk are not touched here —
        deciding whether to keep raw tool output is the caller's call, and this
        layer does not do filesystem work.

        Model rows survive: they are a catalogue of what exists on disk, not
        part of the run. Use `prune_orphan_models()` to drop ones nothing
        references any more.

        Args:
            run_id: The run to delete.

        Returns:
            Counts of what was removed, for reporting back to the user.

        Raises:
            KeyError: If there is no such run.
        """
        if self.get_run(run_id) is None:
            raise KeyError(run_id)

        counts = {
            table: self.conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            for table in ("measurements", "run_checks", "artifacts", "system_samples")
        }
        counts["samples"] = self.conn.execute(
            """SELECT COUNT(*) FROM samples
                WHERE measurement_id IN (SELECT id FROM measurements WHERE run_id = ?)""",
            (run_id,),
        ).fetchone()[0]

        self.conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return counts

    def prune_orphan_models(self) -> int:
        """Drop model rows that no surviving measurement refers to.

        Returns:
            How many rows were removed.
        """
        cursor = self.conn.execute(
            "DELETE FROM models WHERE id NOT IN (SELECT DISTINCT model_id FROM measurements)"
        )
        return cursor.rowcount

    # -- models ------------------------------------------------------------

    def upsert_model(
        self,
        *,
        family: str,
        variant: str,
        path: str,
        size_bytes: int,
        n_params: Optional[int] = None,
        model_type: Optional[str] = None,
        is_baseline: bool = False,
        file_sha256: Optional[str] = None,
    ) -> int:
        """Insert a model artifact, or update the one already at this path.

        A GGUF at a known path can legitimately change — requantizing rewrites
        it in place — so an existing row has its size and metadata refreshed
        rather than being duplicated.

        Returns:
            The model's id.
        """
        row = self.conn.execute(
            "SELECT id FROM models WHERE family = ? AND variant = ? AND path = ?",
            (family, variant, path),
        ).fetchone()

        if row is not None:
            self.conn.execute(
                """UPDATE models
                      SET size_bytes = ?, n_params = COALESCE(?, n_params),
                          model_type = COALESCE(?, model_type), is_baseline = ?,
                          file_sha256 = COALESCE(?, file_sha256)
                    WHERE id = ?""",
                (size_bytes, n_params, model_type, int(is_baseline), file_sha256, row["id"]),
            )
            return row["id"]

        cursor = self.conn.execute(
            """INSERT INTO models
                   (family, variant, path, size_bytes, n_params, model_type,
                    is_baseline, file_sha256, first_seen_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (family, variant, path, size_bytes, n_params, model_type,
             int(is_baseline), file_sha256, utcnow()),
        )
        return cursor.lastrowid

    def get_model(self, model_id: int) -> Optional[dict]:
        """Return one model as a dict, or None if there is no such model."""
        row = self.conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return dict(row) if row else None

    def models_for_run(self, run_id: int) -> list[dict]:
        """Return every model measured in a run, baseline first then by variant."""
        rows = self.conn.execute(
            """SELECT DISTINCT m.*
                 FROM models m
                 JOIN measurements ms ON ms.model_id = m.id
                WHERE ms.run_id = ?
                ORDER BY m.family, m.is_baseline DESC, m.variant""",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- measurements ------------------------------------------------------

    def add_measurement(
        self,
        *,
        run_id: int,
        model_id: int,
        phase: str,
        metric: str,
        value: Optional[float],
        stderr: Optional[float] = None,
        n: Optional[int] = None,
        unit: Optional[str] = None,
        params: Optional[dict] = None,
        measured_at: Optional[str] = None,
        seq: Optional[int] = None,
    ) -> int:
        """Record one measured value.

        `value` may be None to record that a measurement was attempted and did
        not produce a number. That is deliberately distinct from writing 0.

        Returns:
            The new measurement's id, for attaching raw samples to.
        """
        cursor = self.conn.execute(
            """INSERT INTO measurements
                   (run_id, model_id, phase, metric, value, stderr, n, unit,
                    params_json, measured_at, seq)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, model_id, phase, metric, value, stderr, n, unit,
             _json_or_none(params), measured_at or utcnow(), seq),
        )
        return cursor.lastrowid

    def add_samples(self, measurement_id: int, values: Iterable[float]) -> None:
        """Attach the raw per-repetition values behind a measurement.

        Keeping these makes it possible to recompute an interval, or apply a
        different test, without re-running the benchmark.
        """
        self.conn.executemany(
            "INSERT INTO samples (measurement_id, idx, value) VALUES (?, ?, ?)",
            [(measurement_id, i, float(v)) for i, v in enumerate(values)],
        )

    def measurements_for_run(self, run_id: int) -> list[dict]:
        """Return every measurement in a run, joined to its model.

        Each dict carries the measurement columns plus `family`, `variant`,
        `size_bytes` and `is_baseline` from the model, and `params` decoded
        from JSON — enough for an exporter or a plot to work without a second
        query.
        """
        rows = self.conn.execute(
            """SELECT ms.*, m.family, m.variant, m.size_bytes, m.is_baseline
                 FROM measurements ms
                 JOIN models m ON m.id = ms.model_id
                WHERE ms.run_id = ?
                ORDER BY ms.seq, ms.id""",
            (run_id,),
        ).fetchall()

        out = []
        for row in rows:
            record = dict(row)
            record["params"] = json.loads(record["params_json"]) if record["params_json"] else {}
            out.append(record)
        return out

    def samples_for_measurement(self, measurement_id: int) -> list[float]:
        """Return the raw sample values behind a measurement, in order."""
        rows = self.conn.execute(
            "SELECT value FROM samples WHERE measurement_id = ? ORDER BY idx",
            (measurement_id,),
        ).fetchall()
        return [r["value"] for r in rows]

    # -- checks, system samples, artifacts ---------------------------------

    def add_check(self, run_id: int, name: str, status: str, detail: Optional[str] = None) -> int:
        """Record the outcome of a methodological check on a run."""
        cursor = self.conn.execute(
            "INSERT INTO run_checks (run_id, name, status, detail) VALUES (?, ?, ?, ?)",
            (run_id, name, status, detail),
        )
        return cursor.lastrowid

    def checks_for_run(self, run_id: int) -> list[dict]:
        """Return a run's checks in the order they were recorded."""
        rows = self.conn.execute(
            "SELECT * FROM run_checks WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def add_system_sample(
        self,
        *,
        run_id: int,
        context: Optional[str] = None,
        cpu_pct: Optional[float] = None,
        load1: Optional[float] = None,
        mem_avail_mb: Optional[float] = None,
        thermal_pressure: Optional[str] = None,
        at: Optional[str] = None,
    ) -> int:
        """Record the machine's state at a point in a run."""
        cursor = self.conn.execute(
            """INSERT INTO system_samples
                   (run_id, at, context, cpu_pct, load1, mem_avail_mb, thermal_pressure)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, at or utcnow(), context, cpu_pct, load1, mem_avail_mb, thermal_pressure),
        )
        return cursor.lastrowid

    def add_artifact(
        self, run_id: int, kind: str, path: str, model_id: Optional[int] = None
    ) -> int:
        """Register a raw output file (bench JSON, perplexity log, saved logits).

        The file stays on disk; this records what it is and what produced it,
        so a parse can be revisited without repeating the measurement.
        """
        cursor = self.conn.execute(
            "INSERT INTO artifacts (run_id, model_id, kind, path) VALUES (?, ?, ?, ?)",
            (run_id, model_id, kind, path),
        )
        return cursor.lastrowid

    def artifacts_for_run(self, run_id: int) -> list[dict]:
        """Return every artifact registered against a run."""
        rows = self.conn.execute(
            "SELECT * FROM artifacts WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # -- introspection -----------------------------------------------------

    def _column_names(self, table: str) -> set[str]:
        """Return a table's column names, for validating caller-supplied fields."""
        # `table` is only ever a literal from this module, never user input.
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {r["name"] for r in rows}
