"""Figure generation from a measurement run or a summary CSV.

Run as a module: `python -m quantix.plots [--run N | --csv PATH] [--outdir DIR]`.
"""

from .comparison import COMPARISON_FIGURES, render_comparison
from .figures import FIGURES, render_family
from .render import DEFAULT_CSV, DEFAULT_OUTDIR, main, render_from_csv, render_from_run

__all__ = [
    "COMPARISON_FIGURES", "DEFAULT_CSV", "DEFAULT_OUTDIR", "FIGURES",
    "main", "render_comparison", "render_family", "render_from_csv", "render_from_run",
]
