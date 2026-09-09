"""User-facing terminal output.

Every layer writes status through these helpers rather than calling
`typer.secho` directly. That keeps `engine/` and `measure/` free of a CLI
dependency (see CLAUDE.md's module boundaries) while producing byte-identical
output to the pre-package CLI, and gives later phases one place to redirect
or silence progress text.
"""

import typer


def info(message: str) -> None:
    """Announce the start of an operation."""
    typer.secho(message, fg=typer.colors.CYAN)


def success(message: str) -> None:
    """Report an operation that completed."""
    typer.secho(message, fg=typer.colors.GREEN)


def warn(message: str) -> None:
    """Report something the user should notice but which is not fatal."""
    typer.secho(message, fg=typer.colors.YELLOW, err=True)


def notice(message: str) -> None:
    """Flag a caveat on stdout, in line with the output it qualifies.

    Distinct from warn(): this belongs in the run's own transcript (e.g.
    "evals capped at N examples"), not on the error stream.
    """
    typer.secho(message, fg=typer.colors.YELLOW)


def error(message: str) -> None:
    """Report a failure. Callers raise QuantixError; this only prints."""
    typer.secho(message, fg=typer.colors.RED, err=True)


def detail(message: str) -> None:
    """Print secondary text, e.g. a per-step timing under a phase heading."""
    typer.secho(message, fg=typer.colors.BRIGHT_BLACK)


def plain(message: str) -> None:
    """Print an unstyled line, e.g. a row of the end-of-run summary table."""
    typer.secho(message)


def step(message: str) -> None:
    """Print a step heading inside a running pipeline."""
    typer.secho(message, fg=typer.colors.WHITE)


def heading(message: str) -> None:
    """Print a section heading, e.g. the per-model banner in a pipeline."""
    typer.secho(message, fg=typer.colors.CYAN, bold=True)


def banner(message: str) -> None:
    """Print a top-level banner, e.g. a pipeline's start and finish lines."""
    typer.secho(message, fg=typer.colors.MAGENTA, bold=True)


def table_header(message: str) -> None:
    """Print the header row of a summary table."""
    typer.secho(message, fg=typer.colors.WHITE, bold=True)
