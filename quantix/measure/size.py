"""Size properties read off the model files themselves.

These cost a stat() rather than a measurement, which is why they are filled in
for every model regardless of which phases were selected.
"""

from pathlib import Path

# Sizes are reported in decimal megabytes (1e6 bytes), matching how llama.cpp
# and the Hub state model sizes. Peak RSS elsewhere uses binary MiB, because
# that is what the OS reports; the two are not interchangeable.
BYTES_PER_MB = 1_000_000


def size_mb(gguf_file: str) -> float:
    """Return a GGUF file's size in decimal megabytes."""
    return Path(gguf_file).stat().st_size / BYTES_PER_MB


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
