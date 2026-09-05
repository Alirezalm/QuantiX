"""Shared utility helpers for Quantix."""

from pathlib import Path


def compression_ratio(quantized_gguf: str, base_gguf: str) -> float:
    """Compute how much smaller a quantized GGUF file is than its base.

    Args:
        quantized_gguf: Path to the quantized GGUF file.
        base_gguf: Path to the original (typically F16) GGUF file it was
            quantized from.

    Returns:
        base_gguf's size divided by quantized_gguf's size, e.g. 3.0 means
        the quantized file is a third of the base file's size.
    """
    return Path(base_gguf).stat().st_size / Path(quantized_gguf).stat().st_size
