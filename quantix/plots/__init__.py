"""Figure generation from a summary CSV.

Run as a module: `python -m quantix.plots [--csv PATH] [--outdir DIR]`.
"""

from .figures import DEFAULT_CSV, DEFAULT_OUTDIR, FIGURES, main

__all__ = ["DEFAULT_CSV", "DEFAULT_OUTDIR", "FIGURES", "main"]
