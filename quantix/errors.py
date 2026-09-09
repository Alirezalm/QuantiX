"""Domain exceptions.

The measurement and engine layers raise these instead of calling into Typer,
so they stay usable from the web UI, a notebook, or a test without dragging
the CLI along. `cli.py` owns the single handler that turns a QuantixError
into a red message and a process exit code.
"""


class QuantixError(Exception):
    """A failure that should be reported to the user and end the command.

    Attributes:
        exit_code: Process exit status the CLI should use. Defaults to 1;
            subprocess wrappers pass the failed tool's own code through so
            `quantix quantize ... ; echo $?` keeps reporting what llama.cpp
            reported.
    """

    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code


class PipelineCancelled(Exception):
    """Raised when a `should_cancel` sink asks a pipeline to stop."""
