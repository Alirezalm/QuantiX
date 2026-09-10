"""Paths, defaults, and the vocabulary of model files.

Everything here is data: no I/O, no subprocesses. Import it freely from any
layer.
"""

import enum
from pathlib import Path

# Default root for models pulled from the Hugging Face Hub.
DEFAULT_MODELS_DIR = Path("models/hf")

# Default root for converted GGUF files.
DEFAULT_GGUF_DIR = Path("models/gguf")

# Default root for benchmark results.
DEFAULT_RESULTS_DIR = Path("results/raw")

# Default root for the summary CSV produced by `run`.
DEFAULT_PROCESSED_DIR = Path("results/processed")

# Default root for generated figures.
DEFAULT_FIGURES_DIR = Path("results/figures")

# Calibration text for perplexity and KL-divergence. Not shipped: perplexity is
# only comparable between models scored on the *same* corpus, so the corpus is
# an input the user chooses and Quantix records, rather than something invented
# here. See the README for what to point this at.
DEFAULT_CORPUS_PATH = Path("data/calibration.txt")

# Saved base logits live here while a family is being measured. They are large
# — roughly 60 MB per chunk for a 128k-vocabulary model — so they are deleted
# once the family's variants have been scored against them.
DEFAULT_LOGITS_DIR = Path("results/logits")

# llama.cpp is cloned and built into the project root (see README). Anchored
# to this file's own location rather than the caller's cwd, so these resolve
# correctly regardless of where quantix is invoked from. Note this makes the
# repo the root even for an installed copy, which is why the documented
# install is editable (`uv sync` / `pip install -e`).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LLAMA_CPP_DIR = PROJECT_ROOT / "llama.cpp"
CONVERT_SCRIPT = LLAMA_CPP_DIR / "convert_hf_to_gguf.py"
QUANTIZE_BIN = LLAMA_CPP_DIR / "build/bin/llama-quantize"
PERPLEXITY_BIN = LLAMA_CPP_DIR / "build/bin/llama-perplexity"
BENCH_BIN = LLAMA_CPP_DIR / "build/bin/llama-bench"
SERVER_BIN = LLAMA_CPP_DIR / "build/bin/llama-server"

# The measurement database. Lives under results/, which is gitignored: it is
# this machine's observations, not source.
DEFAULT_DB_PATH = Path("results/quantix.db")

# llama-bench defaults, matching the project's standard benchmark invocation.
DEFAULT_PROMPT_SIZES = [128, 512, 2048]
DEFAULT_GEN_TOKENS = 128
DEFAULT_REPETITIONS = 10
DEFAULT_NGL = 99

# llama-perplexity defaults. The context size is llama.cpp's own default for
# perplexity work; chunks is kept modest because each one costs both time and
# ~60 MB of saved logits during a KL-divergence run.
# Tokens generated per latency sample. Fixed workload so variants are
# compared on the same amount of work.
DEFAULT_LATENCY_TOKENS = 128

DEFAULT_PPL_CTX_SIZE = 512
DEFAULT_PPL_CHUNKS = 32

# Fixed so a re-run of the same corpus and model is comparable. llama-perplexity
# is deterministic given its inputs, but pinning the seed removes the question.
DEFAULT_SEED = 1234

# llama-server defaults, matching the project's standard serve invocation.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_CTX_SIZE = 4096
DEFAULT_PARALLEL = 1


class GGUFOutType(str, enum.Enum):
    """Output tensor types convert_hf_to_gguf.py accepts (its own --outtype choices)."""

    f32 = "f32"
    f16 = "f16"
    bf16 = "bf16"
    q8_0 = "q8_0"
    tq1_0 = "tq1_0"
    tq2_0 = "tq2_0"
    auto = "auto"


# Kept as a plain list for validating outtype when convert_to_gguf() is
# called directly (i.e. outside the CLI, where Typer enforces this itself).
GGUF_OUTTYPES = [t.value for t in GGUFOutType]


class QuantType(str, enum.Enum):
    """Quantization types this command supports (llama-quantize's own type names)."""

    q8_0 = "Q8_0"
    q6_k = "Q6_K"
    q5_k_m = "Q5_K_M"
    q4_k_m = "Q4_K_M"
    q3_k_m = "Q3_K_M"
    q2_k = "Q2_K"
    all = "all"


# All real quantization types (excludes the CLI-only "all" sentinel).
QUANT_TYPES = [t.value for t in QuantType if t is not QuantType.all]

# Outtypes that leave the weights at full precision, and so are the only
# legitimate *source* for llama-quantize. Quantizing an already-quantized file
# compounds the error of both passes, and the second pass has no original
# weights left to choose its scales from, so the result is strictly worse than
# quantizing the base file directly. "q8_0"/"tq*_0" are in GGUF_OUTTYPES
# because convert_hf_to_gguf.py can emit them, but they are quantized already.
BASE_OUTTYPES = ["f32", "f16", "bf16"]

# Every tag that can appear as a GGUF filename suffix, longest first so that
# matching "-Q4_K_M" is never cut short by a shorter tag that shares a prefix.
_FILENAME_TAGS = sorted(GGUF_OUTTYPES + QUANT_TYPES, key=len, reverse=True)


def model_family(gguf_file: Path) -> str:
    """Return a GGUF file's model name with its trailing type tag removed.

    The family is what groups variants of the same underlying model together
    ("llama-3.2-1b-instruct" for both its F16 and Q4_K_M files), which is how
    baselines and comparisons are scoped.
    """
    stem = gguf_file.stem
    for tag in _FILENAME_TAGS:
        if stem.upper().endswith(f"-{tag.upper()}"):
            return stem[: -(len(tag) + 1)]
    return stem


def model_variant(gguf_file: Path) -> str:
    """Return a GGUF file's trailing type tag (e.g. "F16", "Q4_K_M").

    Falls back to the whole stem when nothing matches, so a hand-named file
    still gets a stable identity rather than being dropped.
    """
    stem = gguf_file.stem
    for tag in _FILENAME_TAGS:
        if stem.upper().endswith(f"-{tag.upper()}"):
            return stem[-len(tag):]
    return stem


def is_base_gguf(gguf_file: Path) -> bool:
    """True if this GGUF still holds full-precision weights, so it can be quantized.

    Everything else in models/gguf is an *output* of quantization. Re-quantizing
    one stacks a second lossy pass on weights that already lost information, so
    the callers that offer quantization (the web UI, `quantize --all`) use this
    to keep the base file as the only source.
    """
    return model_variant(gguf_file).lower() in BASE_OUTTYPES


def order_variants(variants) -> list[str]:
    """Order variant tags F16-first, then by decreasing precision.

    Anything unrecognized (a hand-named file, a custom outfile) is appended
    rather than dropped, so a row is never silently lost from a summary.
    """
    order = ["F16", *QUANT_TYPES]
    known = [v for v in order if v in variants]
    return known + [v for v in variants if v not in order]


# The directories Quantix writes to, and what each holds. Used by `quantix
# storage`/`quantix clean` and by the web UI's Storage view, so both offer the
# same set and neither can drift.
#
# The database is deliberately absent: losing every recorded measurement should
# take deleting runs one at a time, not one sweep.
STORAGE_CATEGORIES: dict[str, tuple[str, Path]] = {
    "gguf": ("Quantized models", DEFAULT_GGUF_DIR),
    "hf": ("Hugging Face checkouts", DEFAULT_MODELS_DIR),
    "raw": ("Raw tool output", DEFAULT_RESULTS_DIR),
    "logits": ("Saved logits", DEFAULT_LOGITS_DIR),
    "figures": ("Figures", DEFAULT_FIGURES_DIR),
    "processed": ("Exported CSVs", DEFAULT_PROCESSED_DIR),
}
