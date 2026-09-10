"""Local web UI for Quantix.

A thin FastAPI wrapper over the same functions the CLI calls, plus a static
single-page frontend, so the whole download -> convert -> quantize -> measure
-> plot loop can be driven from a browser.

Design notes:

* **One job at a time.** Benchmarks measure the machine, so two concurrent
  runs would contend for CPU/GPU and report numbers that mean nothing.
  Starting a second job while one runs is refused rather than queued.
* **Progress, not logs.** Long pipelines report structured events (see
  quantix.ProgressFn) that drive a phase grid in the UI. The full, verbose
  llama.cpp output stays in the terminal running `quantix ui`; the browser
  gets phase state plus a short tail of recent status lines.
* **Localhost only.** Bound to 127.0.0.1 by default and deliberately has no
  auth: it runs the local machine's own binaries on the local machine's own
  files, so exposing it to a network would hand out shell-equivalent access.

Relative paths (models/, results/) resolve against the working directory, the
same as every other quantix command, so run this from the project root.
"""

import asyncio
import copy
import csv
import io
import json
import re
import shutil
import subprocess
import threading
import time
from urllib.parse import quote
from collections import deque
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import quantix
from quantix.db.store import Store
from quantix.export import (
    TEXT_CSV_FIELDS,
    rows_for_run,
    export_all_families,
    families_in_run,
    import_summary_csv,
)
from quantix.plots.render import COMPARISON_DIRNAME
from quantix.provenance import read_sidecar, write_sidecar

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Keep the UI's "recent activity" tail short: it is a status readout, not a
# log viewer. The terminal running `quantix ui` has the unabridged output.
RECENT_LINES = 40

# ANSI colour codes reach us because we let click keep writing them to the
# real terminal; strip them before they land in JSON.
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

app = FastAPI(title="Quantix", docs_url=None, redoc_url=None)


# --------------------------------------------------------------------------
# Job state
# --------------------------------------------------------------------------

_LOCK = threading.Lock()
_JOB: Optional[dict] = None
_CANCEL = threading.Event()


class _Tee(io.TextIOBase):
    """Forward writes to the real stream while collecting lines for the UI.

    Reports the underlying stream's isatty() so click keeps emitting colour to
    the terminal; the copy we keep is stripped of escape codes.
    """

    def __init__(self, stream, sink: deque):
        self._stream = stream
        self._sink = sink
        self._partial = ""

    def write(self, text: str) -> int:
        self._stream.write(text)
        self._partial += text
        while "\n" in self._partial:
            line, self._partial = self._partial.split("\n", 1)
            line = ANSI_RE.sub("", line).strip()
            if line:
                self._sink.append(line)
        return len(text)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()


def _new_job(kind: str, title: str, mode: str, **extra) -> dict:
    """Build a fresh job record. Caller must hold _LOCK."""
    return {
        "id": f"{kind}-{int(time.time() * 1000)}",
        "kind": kind,
        "title": title,
        "mode": mode,            # "grid" | "steps" | "spinner"
        "status": "running",
        "started_at": time.time(),
        "finished_at": None,
        "error": None,
        "result": None,
        "recent": deque(maxlen=RECENT_LINES),
        "completed_units": 0,
        "total_units": None,
        "current": None,
        "variants": [],
        "phases": [],
        "cells": {},
        "steps": [],
        "rows": [],
        **extra,
    }


def _snapshot() -> Optional[dict]:
    """JSON-serializable copy of the current job, with elapsed time filled in.

    Deep-copied under the lock: the worker thread mutates nested dicts as it
    goes, and serializing those live would race with it.
    """
    with _LOCK:
        if _JOB is None:
            return None
        job = copy.deepcopy(_JOB)
    job["recent"] = list(job["recent"])
    end = job["finished_at"] or time.time()
    job["elapsed"] = end - job["started_at"]
    job["cancel_requested"] = _CANCEL.is_set()
    return job


def _cell_key(family: Optional[str], variant: str) -> str:
    """Key a progress-grid cell. Family-qualified unless there isn't one."""
    return f"{family}/{variant}" if family else variant


def _progress_sink(event: dict) -> None:
    """Fold one quantix progress event into the live job record."""
    with _LOCK:
        if _JOB is None:
            return
        kind = event["event"]

        if kind == "pipeline_start":
            # A run can span several model families, and two families routinely
            # share a variant name (both have a Q4_K_M), so grid cells are keyed
            # by family and variant together.
            families = event.get("families") or [
                {"family": None, "variants": event["variants"],
                 "baseline": event.get("baseline")}
            ]
            _JOB["families"] = families
            _JOB["variants"] = event["variants"]
            _JOB["phases"] = event["phases"]
            _JOB["total_units"] = (
                sum(len(f["variants"]) for f in families) * len(event["phases"])
            )
            _JOB["cells"] = {
                _cell_key(f["family"], variant): {
                    p: {"status": "pending"} for p in event["phases"]
                }
                for f in families
                for variant in f["variants"]
            }
            _JOB["baseline"] = event.get("baseline")
        elif kind == "phase_start":
            key = _cell_key(event.get("family"), event["variant"])
            _JOB["cells"][key][event["phase"]] = {"status": "running"}
            _JOB["current"] = {
                "variant": event["variant"], "family": event.get("family"),
                "phase": event["phase"],
            }
        elif kind == "phase_skipped":
            # A phase that resolved without measuring anything (a baseline's
            # divergence from itself). It counts as complete: leaving it pending
            # would stall the progress bar at less than 100%.
            key = _cell_key(event.get("family"), event["variant"])
            _JOB["cells"][key][event["phase"]] = {
                "status": "skipped",
                "detail": event.get("detail"),
            }
            _JOB["completed_units"] += 1
        elif kind == "phase_done":
            key = _cell_key(event.get("family"), event["variant"])
            _JOB["cells"][key][event["phase"]] = {
                "status": "done",
                "seconds": event["seconds"],
                "detail": event["detail"],
            }
            _JOB["completed_units"] += 1
        elif kind == "pipeline_done":
            _JOB["current"] = None
            _JOB["run_id"] = event.get("run_id")
            _JOB["result_families"] = event.get("families") or []

        # quantize_all / benchmark_all: a flat list of steps.
        elif kind == "start":
            _JOB["steps"] = [{"label": item, "status": "pending"} for item in event["items"]]
            _JOB["total_units"] = event["total"]
        elif kind == "item_start":
            _JOB["steps"][event["index"] - 1].update(status="running")
            _JOB["current"] = {"label": event["label"]}
        elif kind == "item_done":
            _JOB["steps"][event["index"] - 1].update(
                status="done", seconds=event["seconds"], detail=event.get("detail"),
            )
            _JOB["completed_units"] += 1
        elif kind == "done":
            _JOB["current"] = None


def _start_job(kind: str, title: str, mode: str, target, **extra) -> dict:
    """Run `target(on_progress, should_cancel)` on a background thread.

    Returns the initial job snapshot. Raises HTTPException(409) if a job is
    already running.
    """
    global _JOB

    with _LOCK:
        if _JOB is not None and _JOB["status"] == "running":
            raise HTTPException(
                status_code=409,
                detail=(
                    f"A {_JOB['kind']} job is already running. Benchmarks measure this "
                    "machine, so Quantix runs one at a time — wait for it to finish or stop it."
                ),
            )
        _CANCEL.clear()
        _JOB = _new_job(kind, title, mode, **extra)
        sink = _JOB["recent"]

    def worker():
        # Tee Python-level output (typer.secho, warnings) into the job's tail.
        # Subprocesses inherit the real fds, so llama.cpp's own verbose output
        # goes straight to the terminal and never floods the UI.
        import contextlib
        import sys

        tee_out, tee_err = _Tee(sys.stdout, sink), _Tee(sys.stderr, sink)
        try:
            with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                result = target(_progress_sink, _CANCEL.is_set)
        except quantix.PipelineCancelled:
            _finish("cancelled", error="Stopped after the current step.")
        except BaseException as exc:  # noqa: BLE001 - surface anything to the UI
            _finish("failed", error=_describe_error(exc))
        else:
            _finish("done", result=result)

    threading.Thread(target=worker, name=f"quantix-{kind}", daemon=True).start()
    return _snapshot()


def _describe_error(exc: BaseException) -> str:
    """Turn an exception into something worth showing in a browser.

    typer.Exit carries only a status code — the human-readable reason went to
    stderr — so point at the tail we captured instead of showing "Exit(1)".
    """
    from click.exceptions import Exit as ClickExit

    if isinstance(exc, ClickExit):
        return (
            f"The step failed (exit code {exc.exit_code}). See the messages below, "
            "or the terminal running `quantix ui` for the full output."
        )
    # A QuantixError's message is already written for a person to read; the
    # class name in front of it is noise.
    if isinstance(exc, quantix.QuantixError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _finish(status: str, result=None, error: Optional[str] = None) -> None:
    with _LOCK:
        if _JOB is None:
            return
        _JOB["status"] = status
        _JOB["finished_at"] = time.time()
        _JOB["error"] = error
        _JOB["current"] = None
        _JOB["result"] = _jsonable(result)


def _jsonable(value):
    """Coerce a job result (often Paths) into something JSON can carry."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


# --------------------------------------------------------------------------
# Path helpers
# --------------------------------------------------------------------------

def _contained(path: Path, root: Path) -> Path:
    """Resolve `path` and require it to sit inside `root`.

    The UI is single-user and local, but a typo'd or crafted path shouldn't be
    able to read or overwrite files outside the project's result directories.
    """
    resolved = Path(path).resolve()
    root = root.resolve()
    if root not in resolved.parents and resolved != root:
        raise HTTPException(status_code=400, detail=f"Path must be inside {root}.")
    return resolved


def _gguf_files() -> list[Path]:
    """Every GGUF on disk, flat or nested, in family then ladder order."""
    return [model.path for model in quantix.discover_models()]


def _variant_sort_key(tag: str) -> tuple:
    """Order variants F16 first, then the standard quantization ladder."""
    order = ["F16", *quantix.QUANT_TYPES]
    return (order.index(tag), "") if tag in order else (len(order), tag)


# --------------------------------------------------------------------------
# Environment / inventory
# --------------------------------------------------------------------------

@app.exception_handler(quantix.QuantixError)
async def quantix_error_handler(request: Request, exc: quantix.QuantixError) -> JSONResponse:
    """Report a QuantixError as the message it carries, not a bare 500.

    The lower layers raise QuantixError for conditions the user can act on — a
    llama.cpp binary that was never built, an argument combination that makes
    no sense — and `cli.py` renders those as a one-line message. Without this,
    the same condition reaches the browser as "Internal Server Error" with the
    explanation stranded in the terminal.
    """
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/api/status")
def api_status() -> dict:
    """What's installed, what's built, and what's on disk."""
    import importlib.util
    import shutil

    def has(module: str) -> bool:
        return importlib.util.find_spec(module) is not None

    gguf = _gguf_files()
    hf_dirs = (
        sorted(p for p in quantix.DEFAULT_MODELS_DIR.iterdir() if p.is_dir())
        if quantix.DEFAULT_MODELS_DIR.is_dir() else []
    )
    return {
        "cwd": str(Path.cwd()),
        "llama_cpp": {
            "dir": str(quantix.LLAMA_CPP_DIR),
            "convert_script": quantix.CONVERT_SCRIPT.exists(),
            "quantize": quantix.QUANTIZE_BIN.exists(),
            "bench": quantix.BENCH_BIN.exists(),
            "server": quantix.SERVER_BIN.exists(),
        },
        "extras": {
            "hf_cli": shutil.which("hf") is not None,
            "convert": has("torch") and has("transformers"),
            "eval": has("lm_eval"),
            "viz": has("matplotlib"),
        },
        "counts": {
            "hf_models": len(hf_dirs),
            "gguf_models": len(gguf),
            "summaries": len(list(quantix.DEFAULT_PROCESSED_DIR.glob("*.csv")))
            if quantix.DEFAULT_PROCESSED_DIR.is_dir() else 0,
            "figures": len(list((Path("results") / "figures").glob("*.png")))
            if (Path("results") / "figures").is_dir() else 0,
        },
        "defaults": {
            "prompt_sizes": quantix.DEFAULT_PROMPT_SIZES,
            "gen_tokens": quantix.DEFAULT_GEN_TOKENS,
            "repetitions": quantix.DEFAULT_REPETITIONS,
            "ngl": quantix.DEFAULT_NGL,
            "host": quantix.DEFAULT_HOST,
            "port": quantix.DEFAULT_PORT,
            "ctx_size": quantix.DEFAULT_CTX_SIZE,
            "parallel": quantix.DEFAULT_PARALLEL,
            "quant_types": quantix.QUANT_TYPES,
            "outtypes": quantix.GGUF_OUTTYPES,
            "base_outtypes": quantix.BASE_OUTTYPES,
            "phases": quantix.RUN_PHASES,
            # Drives the metric picker on the Measure tab: each phase's label,
            # what it costs, and the columns it fills.
            "phase_metrics": quantix.PHASE_METRICS,
        },
    }


@app.get("/api/models")
def api_models() -> dict:
    """Hugging Face checkouts and GGUF files currently on disk."""
    hf = []
    if quantix.DEFAULT_MODELS_DIR.is_dir():
        for path in sorted(p for p in quantix.DEFAULT_MODELS_DIR.iterdir() if p.is_dir()):
            weights = list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
            hf.append({
                "name": path.name,
                "path": str(path),
                "has_config": (path / "config.json").exists(),
                "weight_files": len(weights),
                "size_mb": sum(f.stat().st_size for f in weights) / 1_000_000,
            })

    models = quantix.discover_models()
    grouped = quantix.group_by_family(models)

    # Sizes are quoted against the baseline of the *same family*, so a
    # quantized file shows what it actually bought and two models with a
    # shared variant name are never compared to each other by accident.
    baselines = {
        family: quantix.baseline_for(members) for family, members in grouped.items()
    }
    gguf = []
    for model in models:
        size = model.size_bytes
        base = baselines.get(model.family)
        base_size = base.size_bytes if base is not None else None
        gguf.append({
            "name": model.path.name,
            "path": str(model.path),
            "variant": model.variant,
            "model": model.family,
            "family": model.family,
            "size_mb": size / 1_000_000,
            # Only a full-precision file may be quantized; see is_base_gguf.
            "is_base": model.is_base,
            "is_baseline": base is not None and base.path == model.path,
            "compression_ratio": (base_size / size) if base_size else None,
        })

    families = [
        {
            "name": family,
            "variants": [m.variant for m in members],
            "baseline": baselines[family].variant if baselines[family] else None,
            "total_mb": sum(m.size_bytes for m in members) / 1_000_000,
        }
        for family, members in grouped.items()
    ]
    return {"hf": hf, "gguf": gguf, "families": families}


# --------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------

@app.post("/api/jobs/download")
async def job_download(request: Request) -> dict:
    body = await request.json()
    model_id = (body.get("model_id") or "").strip()
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required.")
    revision = (body.get("revision") or "").strip() or None

    return _start_job(
        "download", f"Downloading {model_id}", "spinner",
        target=lambda _p, _c: quantix.download_model(model_id, revision=revision),
    )


@app.post("/api/jobs/convert")
async def job_convert(request: Request) -> dict:
    body = await request.json()
    model_dir = body.get("model_dir")
    if not model_dir:
        raise HTTPException(status_code=400, detail="model_dir is required.")
    outtype = body.get("outtype") or "f16"
    path = Path(model_dir)
    if not path.is_dir():
        raise HTTPException(status_code=400, detail=f"{model_dir} is not a directory.")

    return _start_job(
        "convert", f"Converting {path.name} to GGUF ({outtype.upper()})", "spinner",
        target=lambda _p, _c: quantix.convert_to_gguf(path, outtype=outtype),
    )


@app.post("/api/jobs/quantize")
async def job_quantize(request: Request) -> dict:
    body = await request.json()
    model = body.get("model")
    quant_type = body.get("quant_type") or "Q4_K_M"
    if not model:
        raise HTTPException(status_code=400, detail="model is required.")
    path = Path(model)
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"{model} not found.")

    # Quantization always starts from the full-precision file. Re-quantizing an
    # already-quantized one stacks a second lossy pass on weights whose
    # originals are gone, so the result is worse than quantizing the base
    # directly — and it would silently overwrite a sibling variant's file.
    if not quantix.is_base_gguf(path):
        raise HTTPException(
            status_code=400,
            detail=(
                f"{path.name} is already quantized ({quantix.model_variant(path)}). "
                "Quantize the full-precision base file "
                f"({', '.join(t.upper() for t in quantix.BASE_OUTTYPES)}) instead — "
                "every variant should come from the same original weights."
            ),
        )

    if quant_type == "all":
        return _start_job(
            "quantize", f"Quantizing {path.name} to all {len(quantix.QUANT_TYPES)} types", "steps",
            target=lambda p, c: quantix.quantize_all(path, on_progress=p, should_cancel=c),
        )
    if quant_type not in quantix.QUANT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unknown quantization type {quant_type}.")
    return _start_job(
        "quantize", f"Quantizing {path.name} to {quant_type}", "spinner",
        target=lambda _p, _c: quantix.quantize_model(path, quant_type),
    )


@app.post("/api/jobs/benchmark")
async def job_benchmark(request: Request) -> dict:
    body = await request.json()
    sizes = body.get("prompt_sizes") or quantix.DEFAULT_PROMPT_SIZES
    gen_tokens = int(body.get("gen_tokens") or quantix.DEFAULT_GEN_TOKENS)
    repetitions = int(body.get("repetitions") or quantix.DEFAULT_REPETITIONS)
    ngl = int(body.get("ngl") or quantix.DEFAULT_NGL)
    sizes = [int(s) for s in sizes]

    if body.get("all"):
        if not _gguf_files():
            raise HTTPException(status_code=400, detail="No GGUF files in models/gguf.")
        return _start_job(
            "benchmark", f"Benchmarking {len(_gguf_files())} models", "steps",
            target=lambda p, c: quantix.benchmark_all(
                prompt_sizes=sizes, gen_tokens=gen_tokens, repetitions=repetitions,
                ngl=ngl, on_progress=p, should_cancel=c,
            ),
        )

    model = body.get("model")
    if not model:
        raise HTTPException(status_code=400, detail="model is required unless all=true.")
    path = Path(model)
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"{model} not found.")
    return _start_job(
        "benchmark", f"Benchmarking {path.name}", "spinner",
        target=lambda _p, _c: quantix.benchmark_model(
            path, prompt_sizes=sizes, gen_tokens=gen_tokens,
            repetitions=repetitions, ngl=ngl,
        ),
    )


@app.post("/api/jobs/run")
async def job_run(request: Request) -> dict:
    body = await request.json()
    latency_runs = int(body.get("latency_runs") or quantix.DEFAULT_REPETITIONS)
    limit = body.get("limit")
    limit = int(limit) if limit not in (None, "", 0) else None
    outfile = body.get("outfile")

    files = _gguf_files()
    if not files:
        raise HTTPException(
            status_code=400,
            detail="No GGUF files in models/gguf — download, convert and quantize a model first.",
        )

    # An empty/absent selection means "everything", matching the CLI default.
    requested = body.get("phases") or None
    if requested is not None:
        unknown = [p for p in requested if p not in quantix.RUN_PHASES]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown measurement(s): {', '.join(unknown)}.",
            )
    phases = [p for p in quantix.RUN_PHASES if requested is None or p in requested]

    corpus = body.get("corpus")
    ppl_chunks = int(body.get("ppl_chunks") or quantix.DEFAULT_PPL_CHUNKS)
    ppl_ctx_size = int(body.get("ppl_ctx_size") or quantix.DEFAULT_PPL_CTX_SIZE)
    prompt_sizes = body.get("prompt_sizes") or list(quantix.DEFAULT_PROMPT_SIZES)
    gen_tokens = int(body.get("gen_tokens") or quantix.DEFAULT_GEN_TOKENS)
    repetitions = int(body.get("repetitions") or quantix.DEFAULT_REPETITIONS)
    latency_tokens = int(body.get("latency_tokens") or quantix.DEFAULT_LATENCY_TOKENS)
    ngl = body.get("ngl")
    ngl = quantix.DEFAULT_NGL if ngl is None else int(ngl)
    ctx_size = int(body.get("ctx_size") or quantix.DEFAULT_CTX_SIZE)
    run_label = (body.get("label") or "").strip() or None
    families = body.get("families") or None
    variants = body.get("variants") or None
    known = list(quantix.group_by_family(quantix.discover_models()))
    if families is not None:
        unknown = [f for f in families if f not in known]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model famil{'y' if len(unknown) == 1 else 'ies'}: "
                       f"{', '.join(unknown)}.",
            )

    # Fail before starting a job the corpus makes impossible: the phases were
    # named explicitly here, so a missing corpus is an error rather than a skip.
    if set(phases) & set(quantix.CORPUS_PHASES):
        quantix.load_corpus(Path(corpus) if corpus else quantix.DEFAULT_CORPUS_PATH,
                            chunks=ppl_chunks)

    wanted_families = set(families) if families else None
    wanted_variants = {v.upper() for v in variants} if variants else None
    selected_count = sum(
        1 for m in quantix.discover_models()
        if (wanted_families is None or m.family in wanted_families)
        and (wanted_variants is None or m.variant.upper() in wanted_variants)
    )
    phase_title = "Full pipeline" if len(phases) == len(quantix.RUN_PHASES) else (
        ", ".join(quantix.PHASE_METRICS[p]["label"] for p in phases)
    )
    # "variants" for the GGUF count and "models" for families: the run measures
    # several quantizations of each model, and conflating the two reads as a
    # contradiction ("2 models · 1 of 2 models").
    noun = "variant" if len(known) > 1 else "model"
    scope = "" if families is None or len(families) == len(known) else (
        f" · {len(families)} of {len(known)} models"
    )
    return _start_job(
        "run",
        f"{phase_title} · {selected_count} {noun}"
        f"{'' if selected_count == 1 else 's'}{scope}",
        "grid",
        target=lambda p, c: quantix.run_all(
            latency_runs=latency_runs, limit=limit,
            outfile=Path(outfile) if outfile else None,
            phases=phases, on_progress=p, should_cancel=c,
            families=families, variants=variants, label=run_label,
            corpus=Path(corpus) if corpus else None,
            ppl_chunks=ppl_chunks, ppl_ctx_size=ppl_ctx_size,
            prompt_sizes=prompt_sizes, gen_tokens=gen_tokens,
            repetitions=repetitions, latency_tokens=latency_tokens,
            ngl=ngl, ctx_size=ctx_size,
        ),
        limit=limit,
        latency_runs=latency_runs,
        selected_phases=phases,
        selected_families=families or known,
    )


@app.post("/api/jobs/plot")
async def job_plot(request: Request) -> dict:
    """Generate the figure set by running the quantix.plots module.

    Prefers a recorded run over a single CSV: a run knows every model family it
    measured, so it produces the per-family sets *and* the cross-model
    comparison figures. A CSV describes one family and can only produce one set.
    """
    body = await request.json()
    outdir = quantix.DEFAULT_FIGURES_DIR

    run_id = body.get("run")
    if run_id is None and quantix.DEFAULT_DB_PATH.exists():
        with Store.open(quantix.DEFAULT_DB_PATH) as store:
            run_id = store.latest_run_id()

    if run_id is not None:
        command = ["--run", str(int(run_id)), "--db", str(quantix.DEFAULT_DB_PATH)]
        with Store.open(quantix.DEFAULT_DB_PATH) as store:
            families = families_in_run(store, int(run_id))
        title = (
            f"Plotting run {run_id} · {len(families)} model(s)" if families
            else f"Plotting run {run_id}"
        )
    else:
        csv_path = body.get("csv") or str(quantix.DEFAULT_PROCESSED_DIR / "summary.csv")
        csv_file = _contained(Path(csv_path), quantix.DEFAULT_PROCESSED_DIR)
        if not csv_file.is_file():
            raise HTTPException(status_code=400, detail=f"{csv_path} not found.")
        command = ["--csv", str(csv_file)]
        title = f"Plotting figures from {csv_file.name}"

    def target(_p, _c):
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "quantix.plots", *command, "--outdir", str(outdir)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                (result.stderr or result.stdout or "figure generation failed").strip().splitlines()[-1]
            )
        print(result.stdout.strip())
        return {"outdir": str(outdir), "detail": result.stdout.strip().splitlines()[-1:]}

    return _start_job("plot", title, "spinner", target=target)


@app.get("/api/job")
def api_job() -> JSONResponse:
    return JSONResponse(_snapshot())


@app.post("/api/job/cancel")
def api_job_cancel() -> dict:
    with _LOCK:
        running = _JOB is not None and _JOB["status"] == "running"
    if not running:
        raise HTTPException(status_code=409, detail="No job is running.")
    _CANCEL.set()
    return {"cancel_requested": True}


@app.get("/api/job/stream")
async def api_job_stream() -> StreamingResponse:
    """Server-sent events carrying the job snapshot whenever it changes."""

    async def events():
        last = None
        while True:
            payload = json.dumps(_snapshot(), default=str)
            if payload != last:
                yield f"data: {payload}\n\n"
                last = payload
            else:
                yield ": keepalive\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------
# Results: summary CSVs and figures
# --------------------------------------------------------------------------

@app.get("/api/summaries")
def api_summaries() -> dict:
    directory = quantix.DEFAULT_PROCESSED_DIR
    if not directory.is_dir():
        return {"files": [], "fields": quantix.SUMMARY_CSV_FIELDS}
    files = [
        {
            "name": f.name,
            "path": str(f),
            "size_kb": f.stat().st_size / 1000,
            "modified": f.stat().st_mtime,
        }
        for f in sorted(directory.glob("*.csv"), key=lambda f: f.stat().st_mtime, reverse=True)
    ]
    return {"files": files, "fields": quantix.SUMMARY_CSV_FIELDS}


@app.get("/api/summary")
def api_summary(path: Optional[str] = None) -> dict:
    """Parsed rows of one summary CSV, ordered F16 first."""
    target = Path(path) if path else quantix.DEFAULT_PROCESSED_DIR / "summary.csv"
    target = _contained(target, quantix.DEFAULT_PROCESSED_DIR)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"{target.name} not found.")

    with open(target, newline="") as f:
        rows = list(csv.DictReader(f))

    # Only the measurement columns are numeric. The provenance columns appended
    # by `quantix run` are text (machine, backend, commit), so coercing every
    # column would raise on them.
    for row in rows:
        for key, value in row.items():
            if key in TEXT_CSV_FIELDS:
                continue
            try:
                row[key] = float(value) if value not in (None, "") else None
            except ValueError:
                row[key] = None
    rows.sort(key=lambda r: _variant_sort_key(r.get("variant", "")))
    return {"path": str(target), "name": target.name, "rows": rows,
            "fields": quantix.SUMMARY_CSV_FIELDS,
            "provenance": _summary_provenance(target, rows)}


def _summary_provenance(csv_path: Path, rows: list[dict]) -> Optional[dict]:
    """Describe the run behind a summary CSV, for the UI's run header.

    Prefers the JSON sidecar `quantix run` writes next to the CSV, which has
    the full parameter set and the run's checks. Falls back to the provenance
    columns carried in the CSV itself, so an uploaded summary still identifies
    itself. Returns None for a legacy CSV that has neither -- the UI says so
    rather than showing a header full of blanks.
    """
    sidecar = read_sidecar(csv_path)
    if sidecar:
        run = sidecar.get("run", {})
        params = sidecar.get("params", {})
        return {
            "source": "sidecar",
            "family": sidecar.get("family"),
            "run_id": run.get("id"),
            "started_at": run.get("started_at"),
            "label": run.get("label"),
            "status": run.get("status"),
            "host": run.get("host"),
            "cpu_info": run.get("cpu_info"),
            "gpu_info": run.get("gpu_info"),
            "backends": run.get("backends"),
            "llama_build_commit": run.get("llama_build_commit"),
            "llama_build_number": run.get("llama_build_number"),
            "quantix_version": run.get("quantix_version"),
            "quantix_git_sha": run.get("quantix_git_sha"),
            "os": run.get("os"),
            "arch": run.get("arch"),
            "cpu_cores": run.get("cpu_cores"),
            "ram_total_mb": run.get("ram_total_mb"),
            "limit": params.get("limit"),
            "params": params,
            "checks": sidecar.get("checks", []),
        }

    first = rows[0] if rows else {}
    if not first.get("llama_build_commit") and not first.get("host"):
        return None
    return {
        "source": "csv",
        # The flat format has no family column; the filename is the only hint.
        "family": csv_path.stem,
        # run_id and eval_limit come back from the CSV as floats, having gone
        # through the numeric coercion above; render them as the counts they are.
        "run_id": _as_int(first.get("run_id")),
        "started_at": first.get("run_started_at"),
        "host": first.get("host"),
        "cpu_info": first.get("cpu_info"),
        "gpu_info": first.get("gpu_info"),
        "backends": first.get("backends"),
        "llama_build_commit": first.get("llama_build_commit"),
        "quantix_version": first.get("quantix_version"),
        "limit": _as_int(first.get("eval_limit")),
        "params": {},
        "checks": [],
    }


def _as_int(value) -> Optional[int]:
    """Render a whole-number CSV cell as an int, or None if it isn't one."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@app.get("/api/runs")
def api_runs(limit: int = 25) -> dict:
    """Recorded runs, newest first, from the measurement database."""
    if not quantix.DEFAULT_DB_PATH.exists():
        return {"runs": [], "db": str(quantix.DEFAULT_DB_PATH), "exists": False}
    with Store.open(quantix.DEFAULT_DB_PATH) as store:
        runs = store.list_runs(limit=limit)
    return {"runs": runs, "db": str(quantix.DEFAULT_DB_PATH), "exists": True}


@app.get("/api/runs/{run_id}")
def api_run(run_id: int) -> dict:
    """One run's provenance, parameters, checks, and measurement summary."""
    if not quantix.DEFAULT_DB_PATH.exists():
        raise HTTPException(status_code=404, detail="No measurement database yet.")
    with Store.open(quantix.DEFAULT_DB_PATH) as store:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"No run {run_id}.")
        measurements = store.measurements_for_run(run_id)
        checks = store.checks_for_run(run_id)
        artifacts = store.artifacts_for_run(run_id)
        rows = []
        for family in families_in_run(store, run_id):
            for row in rows_for_run(store, run_id, family=family):
                rows.append({**row, "family": family})

    return {
        "run": run,
        "params": json.loads(run["params_json"]) if run["params_json"] else {},
        "checks": checks,
        "artifacts": artifacts,
        # Rows come straight from the store, not from an exported CSV: a CSV may
        # be missing, stale, or from another run, and the results view must show
        # the run the user actually selected.
        "rows": rows,
        "families": sorted({m["family"] for m in measurements}),
        "variants": sorted({m["variant"] for m in measurements}),
        "measurement_count": len(measurements),
        "metrics": sorted({m["metric"] for m in measurements}),
        "phases": sorted({m["phase"] for m in measurements}),
    }


@app.post("/api/runs/{run_id}/export")
def api_run_export(run_id: int) -> dict:
    """Write every family in a run out as a summary CSV, with its sidecar.

    The same thing `quantix db export --all` does. Exporting is cheap and
    synchronous — it reads rows and writes text — so it does not go through the
    job machinery.
    """
    if not quantix.DEFAULT_DB_PATH.exists():
        raise HTTPException(status_code=404, detail="No measurement database yet.")
    with Store.open(quantix.DEFAULT_DB_PATH) as store:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"No run {run_id}.")
        written = export_all_families(store, run_id, quantix.DEFAULT_PROCESSED_DIR)
        checks = store.checks_for_run(run_id)
        for name, target in written.items():
            write_sidecar(target, run, checks, family=name)
    return {"written": {name: str(path) for name, path in written.items()}}


@app.post("/api/runs/import")
async def api_run_import(request: Request) -> dict:
    """Load a pre-database summary CSV into the store as one completed run.

    The counterpart to `quantix db import`, for summaries produced before the
    database existed or copied in from another machine.
    """
    body = await request.json()
    csv_path = body.get("csv")
    if not csv_path:
        raise HTTPException(status_code=400, detail="csv is required.")
    target = _contained(Path(csv_path), quantix.DEFAULT_PROCESSED_DIR)
    if not target.is_file():
        raise HTTPException(status_code=400, detail=f"{csv_path} not found.")

    family = (body.get("family") or "").strip() or target.stem
    with Store.open(quantix.DEFAULT_DB_PATH) as store:
        run_id = import_summary_csv(store, target, family=family, label=body.get("label"))
        count = len(store.measurements_for_run(run_id))
    return {"run_id": run_id, "family": family, "measurements": count}


@app.post("/api/summaries/upload")
async def api_upload_summary(file: UploadFile = File(...)) -> dict:
    """Accept a summary CSV so figures can be plotted from an existing run."""
    # Keep only the basename: an uploaded name is untrusted input and must not
    # be able to steer the write outside results/processed.
    name = Path(file.filename or "uploaded.csv").name
    if not name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    raw = (await file.read()).decode("utf-8-sig", errors="replace")
    header = next(csv.reader(io.StringIO(raw)), [])
    missing = [f for f in ("variant", "size_mb") if f not in header]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                f"That CSV is missing the {', '.join(missing)} column(s). Expected the "
                f"columns `quantix run` writes: {', '.join(quantix.SUMMARY_CSV_FIELDS)}."
            ),
        )

    destination = quantix.DEFAULT_PROCESSED_DIR / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(raw)
    return {"path": str(destination), "name": name,
            "unknown_columns": [h for h in header if h not in quantix.SUMMARY_CSV_FIELDS]}


@app.get("/api/summaries/download")
def api_download_summary(path: str) -> FileResponse:
    target = _contained(Path(path), quantix.DEFAULT_PROCESSED_DIR)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(target, media_type="text/csv", filename=target.name)


# --------------------------------------------------------------------------
# Raw llama-bench JSON
# --------------------------------------------------------------------------

def _bench_test_label(record: dict) -> str:
    """llama-bench's own name for one test row, e.g. "pp512" or "tg128@d256"."""
    n_prompt, n_gen = record.get("n_prompt") or 0, record.get("n_gen") or 0
    if n_prompt and n_gen:
        label = f"pp{n_prompt}+tg{n_gen}"
    elif n_gen:
        label = f"tg{n_gen}"
    else:
        label = f"pp{n_prompt}"
    depth = record.get("n_depth") or 0
    return f"{label}@d{depth}" if depth else label


def _summarize_bench_file(path: Path) -> dict:
    """Condense one llama-bench JSON array into a row-per-test summary.

    llama-bench repeats the whole environment on every record; the interesting
    part is the handful of fields that differ per test, plus the sample spread
    that says whether the machine was quiet while measuring.
    """
    records = json.loads(path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("expected a non-empty JSON array of llama-bench records")

    first = records[0]
    model_size = first.get("model_size") or 0
    n_params = first.get("model_n_params") or 0

    tests = []
    for record in records:
        samples = record.get("samples_ts") or []
        tests.append({
            "label": _bench_test_label(record),
            "kind": "tg" if (record.get("n_gen") or 0) else "pp",
            "tokens": (record.get("n_gen") or 0) or (record.get("n_prompt") or 0),
            "avg_ts": record.get("avg_ts"),
            "stddev_ts": record.get("stddev_ts"),
            "avg_ms": (record.get("avg_ns") or 0) / 1e6,
            "samples": len(samples),
            "min_ts": min(samples) if samples else None,
            "max_ts": max(samples) if samples else None,
            # Coefficient of variation: the one number that says how much to
            # trust the mean. Above a couple of percent, something else was
            # using the machine.
            "cv_pct": (
                100 * record["stddev_ts"] / record["avg_ts"]
                if record.get("avg_ts") and record.get("stddev_ts") is not None
                else None
            ),
            "test_time": record.get("test_time"),
        })

    return {
        "variant": path.stem.removesuffix("_bench"),
        "file": path.name,
        "path": str(path),
        "modified": path.stat().st_mtime,
        "model_filename": first.get("model_filename"),
        "model_type": first.get("model_type"),
        "model_size_mb": model_size / 1_000_000,
        "n_params": n_params,
        # Effective precision actually stored, which is the number a
        # quantization comparison is really about.
        "bits_per_weight": (8 * model_size / n_params) if n_params else None,
        "build_commit": first.get("build_commit"),
        "build_number": first.get("build_number"),
        "backends": first.get("backends"),
        "cpu_info": first.get("cpu_info"),
        "gpu_info": first.get("gpu_info"),
        "n_threads": first.get("n_threads"),
        "n_gpu_layers": first.get("n_gpu_layers"),
        "n_batch": first.get("n_batch"),
        "test_time": first.get("test_time"),
        "tests": tests,
    }


@app.get("/api/benchmarks")
def api_benchmarks() -> dict:
    """Summarize every raw llama-bench JSON in results/raw.

    These are the files `benchmark` writes and `run` reads its throughput
    numbers out of; surfacing them means a measurement can be inspected
    (sample spread, build, backend) without opening the JSON by hand.
    """
    directory = quantix.DEFAULT_RESULTS_DIR
    if not directory.is_dir():
        return {"runs": [], "errors": [], "dir": str(directory)}

    runs, errors = [], []
    for path in sorted(directory.glob("*_bench.json")):
        try:
            runs.append(_summarize_bench_file(path))
        except (ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
            # One malformed file shouldn't blank the whole table.
            errors.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})

    runs.sort(key=lambda r: _variant_sort_key(r["variant"]))
    return {"runs": runs, "errors": errors, "dir": str(directory)}


@app.get("/api/benchmarks/file")
def api_benchmark_file(name: str) -> FileResponse:
    """Serve one raw benchmark JSON, for downloading the unabridged record."""
    target = _contained(quantix.DEFAULT_RESULTS_DIR / Path(name).name,
                        quantix.DEFAULT_RESULTS_DIR)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(target, media_type="application/json", filename=target.name)


@app.get("/api/figures")
def api_figures() -> dict:
    """Generated figures, grouped by the model family they describe.

    A multi-family run writes `results/figures/<family>/` per model plus
    `results/figures/_comparison/` for the cross-model set; a single-family run
    writes flat into `results/figures`. Both shapes are reported the same way,
    so the UI does not need to know which produced them.
    """
    root = quantix.DEFAULT_FIGURES_DIR
    if not root.is_dir():
        return {"figures": [], "groups": []}

    groups: dict[str, list[dict]] = {}
    for png in sorted(root.rglob("*.png")):
        relative = png.relative_to(root)
        group = relative.parent.as_posix() if relative.parent != Path(".") else ""
        groups.setdefault(group, []).append(_figure_entry(png, relative))

    ordered = []
    for name in _figure_group_order(groups):
        ordered.append({
            "name": name,
            "label": _figure_group_label(name),
            "kind": _figure_group_kind(name),
            "figures": groups[name],
        })

    # Flat list kept so the full-screen viewer can index across every figure.
    return {"figures": [f for g in ordered for f in g["figures"]], "groups": ordered}


def _figure_entry(png: Path, relative: Path) -> dict:
    pdf = png.with_suffix(".pdf")
    return {
        "stem": png.stem,
        "path": relative.as_posix(),
        # Underscored stems are the figure's identity on disk; the UI wants
        # something readable ("fig01_model_size" -> "Model size").
        "title": re.sub(r"^(fig|cross)\d+_", "", png.stem).replace("_", " ").capitalize(),
        "png": f"/api/figures/file?name={quote(relative.as_posix())}",
        "pdf": (f"/api/figures/file?name={quote(relative.with_suffix('.pdf').as_posix())}"
                if pdf.exists() else None),
        "modified": png.stat().st_mtime,
    }


def _figure_group_order(groups: dict) -> list[str]:
    """Comparison first — it is the reason to look at a multi-model run at all."""
    names = list(groups)
    comparison = [n for n in names if n == COMPARISON_DIRNAME]
    flat = [n for n in names if n == ""]
    families = sorted(n for n in names if n not in {COMPARISON_DIRNAME, ""})
    return comparison + flat + families


def _figure_group_kind(name: str) -> str:
    if name == COMPARISON_DIRNAME:
        return "comparison"
    return "all" if name == "" else "family"


def _figure_group_label(name: str) -> str:
    if name == COMPARISON_DIRNAME:
        return "Model comparison"
    return name or "All figures"


@app.get("/api/figures/file")
def api_figure_file(name: str) -> FileResponse:
    root = quantix.DEFAULT_FIGURES_DIR
    target = _contained(root / name, root)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found.")
    media = "application/pdf" if target.suffix == ".pdf" else "image/png"
    return FileResponse(target, media_type=media)


# --------------------------------------------------------------------------
# Deleting things
#
# Everything here is destructive and irreversible, so all of it goes through
# three guards: the target must resolve inside a directory Quantix manages, no
# job may be running (deleting a GGUF out from under a benchmark would produce
# nonsense, not an error), and every response reports exactly what went and how
# much space it freed.
# --------------------------------------------------------------------------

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


def _require_idle(action: str) -> None:
    """Refuse a destructive action while a job is running."""
    with _LOCK:
        # _JOB is None until the first job of the session starts.
        running = _JOB is not None and _JOB["status"] == "running"
    if running:
        raise HTTPException(
            status_code=409,
            detail=f"A job is running. Stop it before {action}.",
        )


def _remove(path: Path) -> int:
    """Delete a file or directory tree, returning the bytes freed."""
    if path.is_dir():
        freed, _ = _tree_size(path)
        shutil.rmtree(path)
        return freed
    freed = path.stat().st_size
    path.unlink()
    return freed


@app.get("/api/storage")
def api_storage() -> dict:
    """What Quantix has written to disk, by category, with sizes."""
    categories = []
    for key, (label, root) in quantix.STORAGE_CATEGORIES.items():
        size, count = _tree_size(root)
        categories.append({
            "key": key, "label": label, "path": str(root),
            "bytes": size, "files": count, "exists": root.is_dir(),
        })

    db = quantix.DEFAULT_DB_PATH
    return {
        "categories": categories,
        "database": {
            "path": str(db),
            "bytes": db.stat().st_size if db.is_file() else 0,
            "exists": db.is_file(),
        },
    }


@app.delete("/api/storage/{category}")
def api_storage_clear(category: str) -> dict:
    """Delete everything in one storage category."""
    if category not in quantix.STORAGE_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category '{category}'. "
                   f"Choose from: {', '.join(quantix.STORAGE_CATEGORIES)}.",
        )
    _require_idle(f"clearing {category}")

    label, root = quantix.STORAGE_CATEGORIES[category]
    if not root.is_dir():
        return {"category": category, "freed_bytes": 0, "removed": 0}

    freed, count = _tree_size(root)
    for child in root.iterdir():
        _remove(child)
    return {"category": category, "label": label, "freed_bytes": freed, "removed": count}


@app.delete("/api/models/file")
def api_delete_model(path: str) -> dict:
    """Delete one GGUF file, or one Hugging Face checkout directory.

    The model's rows in the database are left alone: a measurement stays true
    after the file it described is gone, and deleting the history because the
    artifact was tidied up would lose the more valuable half.
    """
    _require_idle("deleting a model")
    target = Path(path)
    root = (quantix.DEFAULT_GGUF_DIR if target.suffix == ".gguf"
            else quantix.DEFAULT_MODELS_DIR)
    target = _contained(target, root)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"{path} not found.")

    freed = _remove(target)
    return {"path": str(target), "freed_bytes": freed}


@app.delete("/api/runs/{run_id}")
def api_delete_run(run_id: int, artifacts: bool = False) -> dict:
    """Delete one recorded run.

    Args:
        run_id: The run to remove.
        artifacts: Also delete the raw tool output it kept. Off by default —
            those files are the evidence behind the numbers, and they are
            shared with no other run only by convention.
    """
    _require_idle("deleting a run")
    if not quantix.DEFAULT_DB_PATH.exists():
        raise HTTPException(status_code=404, detail="No measurement database yet.")

    freed = 0
    with Store.open(quantix.DEFAULT_DB_PATH) as store:
        if artifacts:
            for artifact in store.artifacts_for_run(run_id):
                candidate = Path(artifact["path"])
                if candidate.is_file():
                    freed += _remove(candidate)
        try:
            counts = store.delete_run(run_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"No run {run_id}.")
        pruned = store.prune_orphan_models()

    return {"run_id": run_id, "deleted": counts, "pruned_models": pruned,
            "freed_bytes": freed}


@app.delete("/api/summaries")
def api_delete_summary(path: str) -> dict:
    """Delete one exported CSV and its provenance sidecar."""
    _require_idle("deleting a CSV")
    target = _contained(Path(path), quantix.DEFAULT_PROCESSED_DIR)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"{path} not found.")

    freed = _remove(target)
    sidecar = target.with_suffix(".provenance.json")
    if sidecar.is_file():
        freed += _remove(sidecar)
    return {"path": str(target), "freed_bytes": freed}


# --------------------------------------------------------------------------
# Managed llama-server (the `serve` command)
# --------------------------------------------------------------------------

_SERVER: dict = {"process": None, "info": None}


@app.get("/api/serve")
def api_serve_status() -> dict:
    process = _SERVER["process"]
    if process is None:
        return {"running": False}
    code = process.poll()
    if code is not None:
        _SERVER["process"] = None
        return {"running": False, "exit_code": code, "info": _SERVER["info"]}
    return {"running": True, "info": _SERVER["info"]}


@app.post("/api/serve/start")
async def api_serve_start(request: Request) -> dict:
    if api_serve_status().get("running"):
        raise HTTPException(status_code=409, detail="A model server is already running.")

    body = await request.json()
    model = body.get("model")
    if not model:
        raise HTTPException(status_code=400, detail="model is required.")
    path = Path(model)
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"{model} not found.")

    host = body.get("host") or quantix.DEFAULT_HOST
    port = int(body.get("port") or quantix.DEFAULT_PORT)
    command = quantix.serve_command(
        path,
        host=host,
        port=port,
        ctx_size=int(body.get("ctx_size") or quantix.DEFAULT_CTX_SIZE),
        parallel=int(body.get("parallel") or quantix.DEFAULT_PARALLEL),
        ngl=int(body.get("ngl") or quantix.DEFAULT_NGL),
        cache_prompt=bool(body.get("cache_prompt")),
    )
    # Its own process group, so stopping the server can't signal the UI too.
    process = subprocess.Popen(command, start_new_session=True)
    _SERVER["process"] = process
    _SERVER["info"] = {
        "model": path.name,
        "variant": quantix.model_variant(path),
        "url": f"http://{host}:{port}",
        "pid": process.pid,
        "started_at": time.time(),
    }
    return api_serve_status()


@app.post("/api/serve/stop")
def api_serve_stop() -> dict:
    process = _SERVER["process"]
    if process is None or process.poll() is not None:
        _SERVER["process"] = None
        raise HTTPException(status_code=409, detail="No model server is running.")
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
    _SERVER["process"] = None
    return {"running": False}


# --------------------------------------------------------------------------
# Static frontend (mounted last so /api/* wins)
# --------------------------------------------------------------------------

@app.middleware("http")
async def no_store_frontend(request: Request, call_next):
    """Serve the frontend uncached.

    The UI is edited while the server it is served from keeps running, and a
    browser holding a stale app.js against a fresh index.html fails in ways
    that look like application bugs. Nothing here is remote, so there is no
    caching win to give up.
    """
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


def serve_ui(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    """Run the web UI with uvicorn. Blocks until interrupted."""
    import uvicorn

    url = f"http://{host}:{port}"
    if open_browser:
        # Fire after a beat so the server is accepting connections by the time
        # the browser asks; a failed open is not worth interrupting startup.
        def opener():
            import webbrowser

            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=opener, daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="warning")
