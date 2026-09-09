"""Capture of the environment a measurement was produced in.

A throughput number is meaningless without the machine, the backend and the
llama.cpp build that produced it — llama.cpp's own performance moves week to
week, so a result without its commit cannot be reproduced or compared over
time. This module gathers that context once per run.

Two sources are combined:

* the host, via `platform` and `psutil`, plus Quantix's own version and commit;
* llama.cpp's identity, from `llama-server --version` at run start and then, more
  authoritatively, from the llama-bench JSON once a benchmark has actually run
  (that file also names the GPU and the active backends, which no `--version`
  reports).

Privacy note: the raw hostname is deliberately *not* recorded. On macOS it
routinely embeds the device serial number (a default host name looks like
"Q2-ALIREZA-GYK0DKVTJG"), and summary CSVs get shared. `host` is a stable hash
instead, which still answers the only question benchmarking asks of it — "same
machine or a different one?" — while the useful, non-identifying part of the
answer lives in `cpu_info` and `gpu_info`.
"""

import hashlib
import json
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import psutil

from .config import LLAMA_CPP_DIR, PROJECT_ROOT, SERVER_BIN

# `version: 0.4.0-dev (build 10820, commit 74a7c897f)` as printed by any
# llama.cpp tool's --version. llama-bench itself has no --version flag, so
# llama-server (already required) is the one we ask.
_VERSION_RE = re.compile(r"build\s+(\d+),\s*commit\s+([0-9a-f]+)", re.IGNORECASE)

# Keep the machine hash short: it is an identity token, not a checksum.
_MACHINE_ID_CHARS = 12


@dataclass(frozen=True)
class Provenance:
    """Everything known about where a run's numbers came from.

    Field names match the `runs` table's columns, so this maps straight onto
    `Store.create_run(**provenance.as_columns())`.
    """

    quantix_version: str
    quantix_git_sha: Optional[str] = None
    host: Optional[str] = None
    os: Optional[str] = None
    os_version: Optional[str] = None
    arch: Optional[str] = None
    cpu_info: Optional[str] = None
    cpu_cores: Optional[int] = None
    gpu_info: Optional[str] = None
    backends: Optional[str] = None
    ram_total_mb: Optional[float] = None
    python_version: Optional[str] = None
    llama_build_commit: Optional[str] = None
    llama_build_number: Optional[int] = None

    def as_columns(self) -> dict:
        """Return the non-None fields, ready to pass to Store.create_run()."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def summary(self) -> str:
        """One-line description for a figure footnote or a UI header."""
        parts = [p for p in (self.cpu_info, self.gpu_info) if p]
        machine = " / ".join(dict.fromkeys(parts)) or self.arch or "unknown machine"
        if self.backends:
            machine += f" ({self.backends})"
        if self.llama_build_commit:
            machine += f" · llama.cpp {self.llama_build_commit}"
        return machine


def machine_id(hostname: Optional[str] = None) -> str:
    """Return a stable, non-identifying id for this machine.

    Hashed rather than stored raw because hostnames commonly embed a device
    serial (see the module docstring). Stable across runs on one machine and
    different across machines, which is all a comparison needs.
    """
    raw = hostname if hostname is not None else platform.node()
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{platform.system().lower()}-{digest[:_MACHINE_ID_CHARS]}"


def _git_sha(repo: Path) -> Optional[str]:
    """Return `repo`'s short HEAD sha, suffixed "-dirty" if the tree is modified.

    The suffix matters: a measurement taken from an edited working tree was not
    produced by that commit, and silently labelling it as such would make the
    run look reproducible when it is not.
    """
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short=9", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if sha.returncode != 0:
            return None
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    revision = sha.stdout.strip()
    if status.returncode == 0 and status.stdout.strip():
        revision += "-dirty"
    return revision or None


def _cpu_brand() -> Optional[str]:
    """Best-effort CPU model name.

    `platform.processor()` returns a bare "arm" on Apple silicon and is often
    empty on Linux, so ask the platform's own source first. llama-bench's
    `cpu_info` supersedes this whenever a benchmark has run.
    """
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


def llama_cpp_version() -> dict:
    """Read llama.cpp's build identity from `llama-server --version`.

    Returns:
        {"llama_build_number": int, "llama_build_commit": str}, or {} if the
        binary is missing or its output is not recognised. Falls back to the
        checked-out source commit, which is right whenever the build is current.
    """
    if SERVER_BIN.exists():
        try:
            result = subprocess.run(
                [str(SERVER_BIN), "--version"], capture_output=True, text=True, timeout=30
            )
            # The banner goes to stderr on some builds and stdout on others.
            match = _VERSION_RE.search(f"{result.stdout}\n{result.stderr}")
            if match:
                return {
                    "llama_build_number": int(match.group(1)),
                    "llama_build_commit": match.group(2),
                }
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    sha = _git_sha(LLAMA_CPP_DIR)
    return {"llama_build_commit": sha} if sha else {}


def from_bench_record(record: dict) -> dict:
    """Extract provenance from one llama-bench JSON result object.

    This is the authoritative source: it describes the build and device that
    actually produced the numbers, rather than whatever is on disk now.

    Returns:
        A dict of `runs` columns, omitting anything the record didn't carry.
    """
    mapping = {
        "build_commit": "llama_build_commit",
        "build_number": "llama_build_number",
        "cpu_info": "cpu_info",
        "gpu_info": "gpu_info",
        "backends": "backends",
    }
    return {
        column: record[key]
        for key, column in mapping.items()
        if record.get(key) not in (None, "")
    }


def realized_bench_params(record: dict) -> dict:
    """Extract the settings llama-bench actually ran with.

    Distinct from the parameters Quantix asked for: llama-bench resolves
    thread counts and batch sizes itself, and `flash_attn: -1` means "auto".
    Recording both is what makes a run reproducible.
    """
    keys = [
        "n_threads", "n_batch", "n_ubatch", "n_gpu_layers", "flash_attn",
        "type_k", "type_v", "split_mode", "main_gpu", "model_type", "model_n_params",
    ]
    return {key: record[key] for key in keys if key in record}


def capture(quantix_version: str) -> Provenance:
    """Gather everything knowable about this machine before a run starts.

    Args:
        quantix_version: The running Quantix version (`quantix.__version__`).

    Returns:
        A Provenance record. GPU and backend stay None until a benchmark
        supplies them; see `from_bench_record`.
    """
    memory = psutil.virtual_memory()
    return Provenance(
        quantix_version=quantix_version,
        quantix_git_sha=_git_sha(PROJECT_ROOT),
        host=machine_id(),
        os=platform.system(),
        os_version=platform.release(),
        arch=platform.machine(),
        cpu_info=_cpu_brand(),
        cpu_cores=psutil.cpu_count(logical=False) or psutil.cpu_count(),
        ram_total_mb=round(memory.total / 1_000_000, 1),
        python_version=platform.python_version(),
        **llama_cpp_version(),
    )


def write_sidecar(
    csv_path: Path, run: dict, checks: list[dict], family: Optional[str] = None
) -> Path:
    """Write a run's full provenance beside its CSV, as JSON.

    The CSV itself can only carry a handful of provenance columns without
    becoming unreadable, and a comment header would break every `csv.DictReader`
    that consumes it. The sidecar has room for the whole record.

    Args:
        csv_path: The CSV this describes.
        run: The `runs` row.
        checks: The run's `run_checks` rows.
        family: The model family this CSV holds. A run can cover several, each
            exported separately, and the flat format has no column to say which
            — so it is recorded here rather than inferred from the filename.

    Returns:
        The path written: `<csv stem>.provenance.json`.
    """
    payload = {
        "run": run,
        "checks": checks,
        "family": family,
        "params": json.loads(run["params_json"]) if run.get("params_json") else {},
    }
    sidecar = csv_path.with_suffix(".provenance.json")
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return sidecar


def read_sidecar(csv_path: Path) -> Optional[dict]:
    """Read the provenance sidecar beside a CSV, or None if there isn't one."""
    sidecar = csv_path.with_suffix(".provenance.json")
    if not sidecar.is_file():
        return None
    try:
        return json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError):
        return None
