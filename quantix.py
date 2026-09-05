"""Quantix CLI: download and quantize LLMs."""

import enum
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(help="Quantix: download and quantize LLMs.")

# Default root for models pulled from the Hugging Face Hub.
DEFAULT_MODELS_DIR = Path("models/hf")

# Default root for converted GGUF files.
DEFAULT_GGUF_DIR = Path("models/gguf")

# llama.cpp is vendored (cloned) at the project root; see README for setup.
CONVERT_SCRIPT = Path("llama.cpp/convert_hf_to_gguf.py")
QUANTIZE_BIN = Path("llama.cpp/build/bin/llama-quantize")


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


@app.callback()
def callback():
    """Quantix: download and quantize LLMs."""
    # Typer collapses a single-command app to the top level (e.g. `quantix
    # MODEL_ID` instead of `quantix download MODEL_ID`). Registering this
    # callback keeps `download` addressable as an explicit subcommand as
    # more commands (e.g. `quantize`) are added.


def download_model(
    model_id: str,
    local_dir: Optional[Path] = None,
    revision: Optional[str] = None,
) -> Path:
    """Download a model repo from the Hugging Face Hub.

    Shells out to the `hf` CLI (from the huggingface_hub package) instead of
    calling its Python API directly, so downloads get the same resumable,
    multi-threaded transfer and live progress bars as running the command
    by hand.

    Args:
        model_id: Hugging Face repo id, e.g. "meta-llama/Llama-3.2-1B-Instruct".
        local_dir: Destination directory. Defaults to models/hf/<repo-name>.
        revision: Optional branch, tag, or commit SHA to download.

    Returns:
        The local directory the model was downloaded into.

    Raises:
        typer.Exit: If the `hf` CLI is missing or the download fails.
    """
    if shutil.which("hf") is None:
        typer.secho(
            "The `hf` CLI was not found. Install it with `pip install -U huggingface_hub`.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if local_dir is None:
        # e.g. "meta-llama/Llama-3.2-1B-Instruct" -> "models/hf/Llama-3.2-1B-Instruct"
        local_dir = DEFAULT_MODELS_DIR / model_id.split("/")[-1]

    command = ["hf", "download", model_id, "--local-dir", str(local_dir)]
    if revision is not None:
        command += ["--revision", revision]

    typer.secho(f"Downloading {model_id} -> {local_dir}", fg=typer.colors.CYAN)
    # Stream straight to the terminal so `hf`'s own progress bars render
    # live instead of being buffered and dumped once the process exits.
    result = subprocess.run(command)
    if result.returncode != 0:
        typer.secho(
            f"Download failed (exit code {result.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=result.returncode)

    typer.secho(f"Done: {local_dir}", fg=typer.colors.GREEN)
    return local_dir


def convert_to_gguf(
    model_dir: Path,
    outfile: Optional[Path] = None,
    outtype: str = "f16",
) -> Path:
    """Convert a local Hugging Face model directory to a GGUF file.

    Runs llama.cpp's convert_hf_to_gguf.py in-process (via sys.executable)
    so it shares this interpreter's venv, which is where its dependencies
    (torch, transformers, sentencepiece, ...) are installed.

    Args:
        model_dir: Path to a local Hugging Face model directory, e.g. the
            output of download_model(), such as models/hf/Llama-3.2-1B-Instruct.
        outfile: Path to write the GGUF file to. Defaults to
            models/gguf/<model-name>-<OUTTYPE>.gguf.
        outtype: Output tensor type. One of GGUF_OUTTYPES.

    Returns:
        The path the GGUF file was written to.

    Raises:
        typer.Exit: If outtype is invalid, llama.cpp isn't checked out, or
            the conversion fails.
    """
    if outtype not in GGUF_OUTTYPES:
        typer.secho(
            f"Invalid outtype '{outtype}'. Choose from: {', '.join(GGUF_OUTTYPES)}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if not CONVERT_SCRIPT.exists():
        typer.secho(
            f"{CONVERT_SCRIPT} not found. Clone llama.cpp into the project root (see README).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if outfile is None:
        # e.g. "Llama-3.2-1B-Instruct" + "f16" -> "llama-3.2-1b-instruct-F16.gguf"
        outfile = DEFAULT_GGUF_DIR / f"{model_dir.name.lower()}-{outtype.upper()}.gguf"

    # convert_hf_to_gguf.py opens --outfile directly; it won't create
    # missing parent directories itself.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(CONVERT_SCRIPT),
        str(model_dir),
        "--outfile",
        str(outfile),
        "--outtype",
        outtype,
    ]

    typer.secho(f"Converting {model_dir} -> {outfile}", fg=typer.colors.CYAN)
    # Stream straight to the terminal so the script's own progress output
    # renders live instead of being buffered and dumped once it exits.
    result = subprocess.run(command)
    if result.returncode != 0:
        typer.secho(
            f"Conversion failed (exit code {result.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=result.returncode)

    typer.secho(f"Done: {outfile}", fg=typer.colors.GREEN)
    return outfile


def _model_name(gguf_file: Path) -> str:
    """Strip a trailing type tag (e.g. "-F16", "-Q4_K_M") off a GGUF filename stem."""
    stem = gguf_file.stem
    for suffix in GGUF_OUTTYPES + QUANT_TYPES:
        if stem.upper().endswith(f"-{suffix.upper()}"):
            return stem[: -(len(suffix) + 1)]
    return stem


def quantize_model(
    base_gguf: Path,
    quant_type: str,
    outfile: Optional[Path] = None,
) -> Path:
    """Quantize a GGUF file to a lower-precision format via llama-quantize.

    Args:
        base_gguf: Source GGUF file, typically an F16/F32 file produced by
            convert_to_gguf().
        quant_type: One of QUANT_TYPES, e.g. "Q4_K_M".
        outfile: Path to write the quantized file to. Defaults to
            models/gguf/<model-name>-<quant_type>.gguf, where <model-name>
            is base_gguf's name with its own type tag stripped.

    Returns:
        The path the quantized GGUF file was written to.

    Raises:
        typer.Exit: If quant_type is invalid, llama-quantize hasn't been
            built, or quantization fails.
    """
    if quant_type not in QUANT_TYPES:
        typer.secho(
            f"Invalid quantization type '{quant_type}'. Choose from: {', '.join(QUANT_TYPES)}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if not QUANTIZE_BIN.exists():
        typer.secho(
            f"{QUANTIZE_BIN} not found. Build llama.cpp first (see README).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if outfile is None:
        outfile = DEFAULT_GGUF_DIR / f"{_model_name(base_gguf)}-{quant_type}.gguf"

    # llama-quantize opens its output path directly; it won't create
    # missing parent directories itself.
    outfile.parent.mkdir(parents=True, exist_ok=True)

    command = [str(QUANTIZE_BIN), str(base_gguf), str(outfile), quant_type]

    typer.secho(f"Quantizing {base_gguf} -> {outfile} ({quant_type})", fg=typer.colors.CYAN)
    # Stream straight to the terminal so llama-quantize's own progress
    # output renders live instead of being buffered and dumped once it exits.
    result = subprocess.run(command)
    if result.returncode != 0:
        typer.secho(
            f"Quantization failed (exit code {result.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=result.returncode)

    typer.secho(f"Done: {outfile}", fg=typer.colors.GREEN)
    return outfile


def quantize_all(base_gguf: Path) -> list[Path]:
    """Quantize a GGUF file to every type in QUANT_TYPES.

    Args:
        base_gguf: Source GGUF file to quantize.

    Returns:
        The output paths, one per entry in QUANT_TYPES, in order.
    """
    return [quantize_model(base_gguf, quant_type) for quant_type in QUANT_TYPES]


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
            typer.secho(
                "--outfile can't be used with --type all, since it produces multiple files.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        quantize_all(model)
    else:
        quantize_model(model, quant_type.value, outfile=outfile)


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


def main():
    app()


if __name__ == "__main__":
    main()
