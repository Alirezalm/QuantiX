"""Quantix: an LLM compression benchmarking system.

Quantizes models with llama.cpp and measures what that costs — size,
throughput, latency, memory, and answer quality — recording each measurement
with the environment that produced it.

This module is the public API. The web UI and any external caller import from
here, so the names below stay stable even as the internal layout moves.
"""

from importlib.metadata import PackageNotFoundError, version as _package_version

from .config import (
    BASE_OUTTYPES,
    DEFAULT_CORPUS_PATH,
    BENCH_BIN,
    CONVERT_SCRIPT,
    DEFAULT_CTX_SIZE,
    DEFAULT_DB_PATH,
    DEFAULT_FIGURES_DIR,
    DEFAULT_GEN_TOKENS,
    DEFAULT_GGUF_DIR,
    DEFAULT_HOST,
    DEFAULT_LATENCY_TOKENS,
    DEFAULT_LOGITS_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_NGL,
    DEFAULT_PARALLEL,
    DEFAULT_PORT,
    DEFAULT_PPL_CHUNKS,
    DEFAULT_PPL_CTX_SIZE,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_PROMPT_SIZES,
    DEFAULT_REPETITIONS,
    DEFAULT_RESULTS_DIR,
    GGUF_OUTTYPES,
    LLAMA_CPP_DIR,
    QUANT_TYPES,
    QUANTIZE_BIN,
    STORAGE_CATEGORIES,
    SERVER_BIN,
    GGUFOutType,
    QuantType,
    is_base_gguf,
    model_family,
    model_variant,
    order_variants,
)
from .catalog import ModelFile, baseline_for, discover_models, group_by_family
from .engine.hub import download_model
from .engine.llamacpp import (
    benchmark_model,
    convert_to_gguf,
    quantize_model,
    running_server,
    serve_command,
    serve_model,
)
from .errors import PipelineCancelled, QuantixError
from .export import (
    SUMMARY_CSV_FIELDS,
    TEXT_CSV_FIELDS,
    export_all_families,
    export_run_csv,
    families_in_run,
    import_summary_csv,
)
from .pipeline import (
    ALWAYS_MEASURED_FIELDS,
    CORPUS_PHASES,
    PHASE_METRICS,
    RUN_PHASES,
    CancelFn,
    CorpusSpec,
    ProgressFn,
    benchmark_all,
    quantize_all,
    load_corpus,
    resolve_phases,
    run_all,
)

try:
    __version__ = _package_version("quantix")
except PackageNotFoundError:
    # Running from a source tree that was never installed (e.g. a plain
    # `python -c "import quantix"` from the repo root).
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    # Configuration and vocabulary
    "BASE_OUTTYPES", "BENCH_BIN", "CONVERT_SCRIPT", "DEFAULT_CORPUS_PATH", "DEFAULT_CTX_SIZE",
    "DEFAULT_DB_PATH", "DEFAULT_LOGITS_DIR",
    "DEFAULT_FIGURES_DIR", "DEFAULT_GEN_TOKENS", "DEFAULT_GGUF_DIR", "DEFAULT_HOST", "DEFAULT_LATENCY_TOKENS", "DEFAULT_MODELS_DIR",
    "DEFAULT_NGL", "DEFAULT_PARALLEL", "DEFAULT_PORT", "DEFAULT_PROCESSED_DIR",
    "DEFAULT_PPL_CHUNKS", "DEFAULT_PPL_CTX_SIZE", "DEFAULT_PROMPT_SIZES", "DEFAULT_REPETITIONS", "DEFAULT_RESULTS_DIR", "GGUF_OUTTYPES",
    "LLAMA_CPP_DIR", "QUANTIZE_BIN", "QUANT_TYPES", "STORAGE_CATEGORIES", "SERVER_BIN", "GGUFOutType", "QuantType",
    "is_base_gguf", "model_family", "model_variant", "order_variants",
    # Model discovery
    "ModelFile", "baseline_for", "discover_models", "group_by_family",
    # Engine
    "benchmark_model", "convert_to_gguf", "download_model", "quantize_model",
    "running_server", "serve_command", "serve_model",
    # Pipeline
    "ALWAYS_MEASURED_FIELDS", "CORPUS_PHASES", "PHASE_METRICS", "RUN_PHASES",
    "CancelFn", "CorpusSpec", "ProgressFn", "load_corpus",
    "benchmark_all", "quantize_all", "resolve_phases", "run_all",
    # Storage and export
    "SUMMARY_CSV_FIELDS", "TEXT_CSV_FIELDS", "export_all_families", "export_run_csv",
    "families_in_run", "import_summary_csv",
    # Errors
    "PipelineCancelled", "QuantixError",
]
