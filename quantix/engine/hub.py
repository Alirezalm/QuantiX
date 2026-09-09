"""Model acquisition from the Hugging Face Hub."""

import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .. import console
from ..config import DEFAULT_MODELS_DIR
from ..errors import QuantixError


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
        QuantixError: If the `hf` CLI is missing or the download fails.
    """
    if shutil.which("hf") is None:
        raise QuantixError(
            "The `hf` CLI was not found. Install it with `pip install -U huggingface_hub`."
        )

    if local_dir is None:
        # e.g. "meta-llama/Llama-3.2-1B-Instruct" -> "models/hf/Llama-3.2-1B-Instruct"
        local_dir = DEFAULT_MODELS_DIR / model_id.split("/")[-1]

    command = ["hf", "download", model_id, "--local-dir", str(local_dir)]
    if revision is not None:
        command += ["--revision", revision]

    console.info(f"Downloading {model_id} -> {local_dir}")
    # Stream straight to the terminal so `hf`'s own progress bars render
    # live instead of being buffered and dumped once the process exits.
    result = subprocess.run(command)
    if result.returncode != 0:
        raise QuantixError(
            f"Download failed (exit code {result.returncode}).", exit_code=result.returncode
        )

    console.success(f"Done: {local_dir}")
    return local_dir
