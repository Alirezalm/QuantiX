#!/usr/bin/env python
"""Compatibility shim for the documented figure-generation command.

The figure code now lives in `quantix.plots`, so it ships with the package and
is reachable as `python -m quantix.plots`. This keeps the path printed in the
README working:

    python scripts/plot_results.py [--csv PATH] [--outdir DIR]
"""

from quantix.plots import main

if __name__ == "__main__":
    main()
