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
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import quantix

STATIC_DIR = Path(__file__).resolve().parent / "webui_static"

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


def _progress_sink(event: dict) -> None:
    """Fold one quantix progress event into the live job record."""
    with _LOCK:
        if _JOB is None:
            return
        kind = event["event"]

        if kind == "pipeline_start":
            _JOB["variants"] = event["variants"]
            _JOB["phases"] = event["phases"]
            _JOB["total_units"] = len(event["variants"]) * len(event["phases"])
            _JOB["cells"] = {
                v: {p: {"status": "pending"} for p in event["phases"]}
                for v in event["variants"]
            }
            _JOB["baseline"] = event["baseline"]
        elif kind == "phase_start":
            _JOB["cells"][event["variant"]][event["phase"]] = {"status": "running"}
            _JOB["current"] = {"variant": event["variant"], "phase": event["phase"]}
        elif kind == "phase_done":
            _JOB["cells"][event["variant"]][event["phase"]] = {
                "status": "done",
                "seconds": event["seconds"],
                "detail": event["detail"],
            }
            _JOB["completed_units"] += 1
        elif kind == "model_done":
            _JOB["rows"].append(event["row"])
        elif kind == "pipeline_done":
            _JOB["current"] = None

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
    return sorted(quantix.DEFAULT_GGUF_DIR.glob("*.gguf"))


def _variant_sort_key(tag: str) -> tuple:
    """Order variants F16 first, then the standard quantization ladder."""
    order = ["F16", *quantix.QUANT_TYPES]
    return (order.index(tag), "") if tag in order else (len(order), tag)


# --------------------------------------------------------------------------
# Environment / inventory
# --------------------------------------------------------------------------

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
            "phases": quantix.RUN_PHASES,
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

    gguf = [
        {
            "name": f.name,
            "path": str(f),
            "variant": quantix._model_tag(f),
            "model": quantix._model_name(f),
            "size_mb": f.stat().st_size / 1_000_000,
        }
        for f in _gguf_files()
    ]
    gguf.sort(key=lambda g: _variant_sort_key(g["variant"]))
    return {"hf": hf, "gguf": gguf}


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

    return _start_job(
        "run", f"Full pipeline · {len(files)} models", "grid",
        target=lambda p, c: quantix.run_all(
            latency_runs=latency_runs, limit=limit,
            outfile=Path(outfile) if outfile else None,
            on_progress=p, should_cancel=c,
        ),
        limit=limit,
        latency_runs=latency_runs,
    )


@app.post("/api/jobs/plot")
async def job_plot(request: Request) -> dict:
    """Generate the figure set by running scripts/plot_results.py."""
    body = await request.json()
    csv_path = body.get("csv") or str(quantix.DEFAULT_PROCESSED_DIR / "summary.csv")
    csv_file = _contained(Path(csv_path), quantix.DEFAULT_PROCESSED_DIR)
    if not csv_file.is_file():
        raise HTTPException(status_code=400, detail=f"{csv_path} not found.")

    script = Path(__file__).resolve().parent / "scripts" / "plot_results.py"
    outdir = Path("results") / "figures"

    def target(_p, _c):
        import sys

        result = subprocess.run(
            [sys.executable, str(script), "--csv", str(csv_file), "--outdir", str(outdir)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                (result.stderr or result.stdout or "plot_results.py failed").strip().splitlines()[-1]
            )
        print(result.stdout.strip())
        return {"outdir": str(outdir)}

    return _start_job("plot", f"Plotting figures from {csv_file.name}", "spinner", target=target)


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
    for row in rows:
        for key, value in row.items():
            if key != "variant":
                row[key] = float(value) if value not in (None, "") else None
    rows.sort(key=lambda r: _variant_sort_key(r.get("variant", "")))
    return {"path": str(target), "name": target.name, "rows": rows,
            "fields": quantix.SUMMARY_CSV_FIELDS}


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


@app.get("/api/figures")
def api_figures() -> dict:
    directory = Path("results") / "figures"
    if not directory.is_dir():
        return {"figures": []}
    figures = []
    for png in sorted(directory.glob("*.png")):
        pdf = png.with_suffix(".pdf")
        figures.append({
            "stem": png.stem,
            # Underscored stems are the figure's identity on disk; the UI wants
            # something readable ("fig01_model_size" -> "Model size").
            "title": re.sub(r"^fig\d+_", "", png.stem).replace("_", " ").capitalize(),
            "png": f"/api/figures/file?name={png.name}",
            "pdf": f"/api/figures/file?name={pdf.name}" if pdf.exists() else None,
            "modified": png.stat().st_mtime,
        })
    return {"figures": figures}


@app.get("/api/figures/file")
def api_figure_file(name: str) -> FileResponse:
    target = _contained((Path("results") / "figures") / Path(name).name,
                        Path("results") / "figures")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found.")
    media = "application/pdf" if target.suffix == ".pdf" else "image/png"
    return FileResponse(target, media_type=media)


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
        "variant": quantix._model_tag(path),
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
