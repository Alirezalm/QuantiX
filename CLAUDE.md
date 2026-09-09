# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

Quantix is an **LLM compression benchmarking system**. It quantizes models with
llama.cpp and measures what that costs: size, throughput, latency, memory, and answer
quality — then stores those measurements with enough context that someone else can
trust and reproduce them.

The distinction matters for every change: the product is not "numbers", it is
**defensible numbers**. A feature that produces a value without its provenance and
uncertainty is not finished.

## Commands

```bash
uv sync --all-extras           # install everything
uv run quantix --help          # CLI entry point
uv run quantix run --limit 2   # fast smoke test of the full pipeline
uv run python scripts/plot_results.py
uv run quantix ui              # local web interface
```

llama.cpp is expected at `<repo root>/llama.cpp`, built into `llama.cpp/build/bin/`.
It is not vendored — see the README.

## Working against the roadmap

`ROADMAP.md` holds the implementation plan as a checklist.

- **Work the phases in order.** Later phases assume the store and module layout the
  earlier ones establish.
- **Tick the box in the same change that implements the step.** A step is done when
  the CLI path works, the UI reflects it, the figures regenerate, and `quantix db export`
  still produces a readable CSV — not when the code merely compiles.
- If a step turns out to be wrong or unnecessary, edit the roadmap and say why in the
  commit rather than silently skipping it.
- Do not tick a box you have not verified by running the thing.

## Architecture

See `ROADMAP.md` §D5 for the target package layout. The boundaries to respect:

| Module | Owns | Must not |
|---|---|---|
| `cli.py` | Argument parsing, user-facing output | Contain measurement or orchestration logic |
| `pipeline.py` | Run orchestration, phase sequencing, controls | Shell out to binaries directly |
| `engine/llamacpp.py` | Every `subprocess` call to a llama.cpp binary | Know about the database or the CLI |
| `measure/*` | Turning raw tool output into values with units and uncertainty | Write to the database |
| `db/store.py` | All SQL | Contain domain logic or formatting |
| `plots/`, `webui/` | Presentation | Compute a metric that isn't already stored |

Data flows one way: `engine` → `measure` → `pipeline` → `db` → (`export`, `plots`, `webui`).
Presentation layers read from the store; they never recompute.

## Coding standards

**Pythonic and modular.** Small functions with one job. Prefer composition over flags
that change what a function fundamentally does. If a function needs a comment to explain
what its three boolean parameters mean, split it.

**Type hints everywhere.** Builtin generics (`list[dict]`, `dict[str, float]`), `Optional`
for genuinely optional values. `pathlib.Path` for paths, never string concatenation.

**Google-style docstrings** on every public function, matching the existing style:

```python
def compression_ratio(quantized_gguf: str, base_gguf: str) -> float:
    """One-line summary in the imperative mood.

    Args:
        quantized_gguf: Path to the quantized GGUF file.
        base_gguf: Path to the full-precision baseline.

    Returns:
        Base size divided by quantized size.

    Raises:
        FileNotFoundError: If either file is missing.
    """
```

**Comment the non-obvious, not the obvious.** Explain *why*, never *what*. The existing
code does this well — follow it:

```python
# A baseline of zero has no meaningful retention to express — it happens
# when `--limit` is small enough that the F16 model scores 0 on a smoke
# test — so the column is left empty rather than dividing by zero.
```

That comment earns its place. `# increment the counter` does not.

Non-obvious things in this codebase that always deserve a comment: units and their
conversions, why a measurement is ordered where it is, statistical choices (why Wilson
and not normal-approximation), and anything that exists to work around llama.cpp
behaviour.

**Errors.** Never bare `except:`. Catch specific exceptions. A measurement that failed
must be recorded as failed, never silently written as zero or omitted — a missing row
and a zero row mean very different things to someone reading the results.

**Line length** ~100 characters, matching the current files.

## Measurement integrity rules

These are specific to this project and override general convenience:

1. **Never fabricate, interpolate, or default a measured value.** If it wasn't measured,
   it is `NULL`.
2. **Every stored metric carries `stderr` and `n`** where the underlying tool provides
   them — and llama-bench, lm-eval and llama-perplexity all do. Discarding uncertainty
   that a tool already computed is a bug, not a simplification.
3. **Every run records its full environment and parameters**, `--limit` above all. A
   limited run must be identifiable from the data alone, without the README.
4. **Never claim a significance you have not tested.** Quantix stores `stderr` and `n`
   but does not act on them: rankings, Pareto frontiers and the results table all use
   point estimates. So no code comment, UI string or README sentence may assert that one
   variant *beats* another on a small margin — say what was measured, and leave the
   reader to see the interval. If you ever add significance testing, this rule inverts
   into the stronger one.
5. **Do not change a metric's definition without changing its name.** Old rows in the
   database must keep meaning what they meant when they were written.
6. **Raw tool output is kept**, registered in `artifacts`, so a parse can be revisited
   without re-running a multi-hour measurement.

## Web UI

Plain HTML/CSS/JS in `webui/static/` — no build step, and keep it that way. The backend
is FastAPI, bound to `127.0.0.1` with no authentication by design; it runs local binaries
on local files.

One job at a time is enforced deliberately: two concurrent benchmarks would produce
numbers that mean nothing. Preserve that invariant.

Progress reaches the browser over SSE (`/api/job/stream`). Verbose llama.cpp output stays
in the terminal; the browser gets phase state and a short activity tail.

## Figures

Figures are generated from the database, via `quantix db export` or a direct query — never
from hand-entered numbers. Every figure carries a provenance footnote (machine, backend,
llama.cpp commit, date, and whether the run was limited) through the existing
`_save(..., footnote)` hook. A figure that could be screenshotted out of context must
still say what produced it.

## Git

- Do not commit anything under `models/`, `results/`, or `llama.cpp/`.
- `results/system_info.txt` contains hardware serials — if automated hardware capture is
  added, strip serial numbers and UUIDs before they reach the database or any export.
- Commit or push only when asked.
