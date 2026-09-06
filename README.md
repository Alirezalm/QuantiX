# Quantix

Quantix is a CLI for quantizing LLMs with [llama.cpp](https://github.com/ggml-org/llama.cpp) and
measuring what that quantization actually costs and saves: model size, throughput, latency,
memory, and answer quality (MMLU/GSM8K).

Point it at a Hugging Face model and it can download it, convert it to GGUF, quantize it to
several precisions (Q8_0 down to Q2_K), benchmark and serve each variant, and produce one CSV
comparing them all — then plot that CSV into figures.

## What you get

- **`download` / `convert` / `quantize`** — pull a model from the Hub, convert it to GGUF, and
  quantize it to one or every supported precision.
- **`benchmark` / `serve`** — run llama.cpp's own throughput benchmark, or serve a model over
  HTTP, for a single GGUF file at a time.
- **`run`** — the end-to-end pipeline: benchmarks, latency/memory profiling, and MMLU/GSM8K
  quality evals for *every* GGUF file you've produced, written to one summary CSV.
- **`scripts/plot_results.py`** — turns that CSV into eleven figures (model size, memory,
  throughput, latency, MMLU/GSM8K accuracy, and Pareto frontiers of quality vs. size/speed).
- **`ui`** — a local web interface over all of the above: launch runs, watch phase-by-phase
  progress, browse the results table and figures, and upload/download summary CSVs.

## Example results

Two of the eleven figures from a run over Llama-3.2-1B-Instruct (seven variants, F16 down to
Q2_K) on a single machine:

![Decode throughput by quantization type](figs/fig04_decode_throughput.png)

Token generation gets faster as precision drops — Q4_K_M generates at 270 tok/s against F16's
109 tok/s, a 2.5x speedup, because decoding is memory-bandwidth bound and smaller weights mean
less to read per token.

![MMLU accuracy vs. model size](figs/fig09_pareto_mmlu_vs_size.png)

But size buys quality unevenly. Q6_K matches F16's MMLU accuracy at 2.4x smaller, so everything
to its right (Q8_0, F16) is dominated — paying for bytes that add nothing here. The frontier,
not the smallest file, is what you pick from. (This particular run used a small MMLU subset on a
1B model, where accuracy sits near chance; run the full eval before trusting the ordering.)

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`
- CMake and a C++17 compiler, to build llama.cpp
- A machine that can run the model sizes you care about — CPU works, Metal/CUDA is faster

## Setup

### 1. Clone this repository

```bash
git clone https://github.com/alirezalm/quantix.git
cd quantix
```

### 2. Install Quantix

Quantix's dependencies are split into a light core (download/quantize/benchmark/serve/run's
throughput and latency measurements) and optional extras for the heavier pieces:

| Extra | Adds | Needed for |
|---|---|---|
| `convert` | torch, transformers, sentencepiece, gguf | `quantix convert` |
| `eval` | lm-evaluation-harness | MMLU/GSM8K (`quantix run`, or calling `utils.mmlu_accuracy`/`gsm8k_accuracy` directly) |
| `viz` | matplotlib | `scripts/plot_results.py` |
| `ui` | fastapi, uvicorn | `quantix ui` (the web interface) |
| `all` | all of the above | the full pipeline described below |

For the full walkthrough in this README, install everything:

```bash
uv sync --all-extras
```

(or, without uv: `pip install -e ".[all]"`)

### 3. Build llama.cpp

Quantix drives llama.cpp's own binaries rather than reimplementing them, so it needs a local
build. Clone it **into the project root** (so you end up with `quantix/llama.cpp/`) and build it:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
cd ..
```

CMake picks up whatever acceleration your platform supports (Metal on macOS, CUDA if the
toolkit's installed, plain CPU otherwise) — see
[llama.cpp's own build docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) for
backend-specific flags.

### 4. Verify

```bash
uv run quantix --help
```

If some Hugging Face models you want are gated (e.g. Meta's Llama checkpoints), authenticate
once with `uv run hf auth login` before downloading them.

> Every command below assumes `uv run` in front of it (or an activated venv, in which case drop
> `uv run`). Every path (`models/`, `results/`, `llama.cpp/`) is relative to wherever you run
> `quantix` from — cd into the project root first.

## Quickstart: quantize and compare a model end-to-end

```bash
# 1. Download a model from the Hugging Face Hub
quantix download meta-llama/Llama-3.2-1B-Instruct

# 2. Convert it to a GGUF (F16 by default) -> models/gguf/llama-3.2-1b-instruct-F16.gguf
quantix convert models/hf/Llama-3.2-1B-Instruct

# 3. Quantize it to every supported precision
quantix quantize models/gguf/llama-3.2-1b-instruct-F16.gguf --type all
# -> models/gguf/llama-3.2-1b-instruct-{Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M,Q2_K}.gguf

# 4. Run the full benchmark + quality pipeline over all seven variants
quantix run
# -> results/processed/summary.csv

# 5. Plot the results
uv run python scripts/plot_results.py
# -> results/figures/*.{png,pdf}  (11 figures)
```

Steps 1–3 work on any GGUF model, one file/type at a time, so you can build up whichever set of
variants you actually want to compare (skip `--type all` and quantize just the ones you need).

## Web UI

If you'd rather not drive all of that from a terminal, `quantix ui` serves the same
functionality as a local web app:

```bash
quantix ui
# -> http://127.0.0.1:8000 (opens automatically; --no-open to skip)
```

Five tabs, mapping onto the commands above:

| Tab | What you can do |
|---|---|
| **Models** | Download a Hub repo, convert a checkout to GGUF, quantize a GGUF to one type or the whole ladder |
| **Measure** | Start the full pipeline (with latency-sample and eval-limit controls), or run just the throughput benchmark with custom prompt sizes/reps/`-ngl` |
| **Results** | Browse the summary table, upload a CSV from a previous run, download the current one, generate figures |
| **Figures** | The eleven plotted figures, with PDF download links |
| **Serve** | Start/stop a background `llama-server` on any GGUF and get its URL |

A progress dock at the bottom of the window tracks whatever is running. For a full pipeline it
draws a grid of every model against the four phases (throughput, latency, MMLU, GSM8K), filling
cells in as they complete and showing each phase's headline number as it lands, so you can see
where a multi-hour run actually is. It deliberately does **not** mirror llama.cpp's verbose
output: that keeps streaming to the terminal running `quantix ui`, while the browser shows phase
state plus a short "recent activity" tail.

Two things worth knowing:

- **One job at a time.** Benchmarks measure this machine, so running two at once would produce
  numbers that mean nothing. Starting a second job is refused rather than queued.
- **Stopping is cooperative.** *Stop* takes effect at the next phase boundary — a step already
  inside `llama-bench` or an lm-eval task runs to completion first. For long unattended runs
  prefer the CLI, which isn't tied to the lifetime of a browser tab or the UI process.

The UI binds to `127.0.0.1` and has no authentication by design: it runs local binaries on local
files, so anything that can reach it can do what you can. Don't put it on a shared address
(`--host 0.0.0.0`) or forward the port.

## Fine-grained control vs. `run`

`quantix run` is the fast path: it benchmarks, latency/memory-profiles, and evaluates every
`.gguf` file under `models/gguf/` and writes one CSV. For more control — one model at a time,
custom prompt sizes, a quick smoke test — use the individual commands it's built from:

```bash
# Benchmark one model (llama-bench: prompt sizes 128/512/2048, 128 generated tokens, 10 reps)
quantix benchmark models/gguf/llama-3.2-1b-instruct-Q4_K_M.gguf
# -> results/raw/Q4_K_M_bench.json

# ...or every model at once
quantix benchmark --all

# Serve a model over HTTP (OpenAI-compatible /v1/completions, plus llama.cpp's own /completion)
quantix serve models/gguf/llama-3.2-1b-instruct-Q4_K_M.gguf
# -> http://127.0.0.1:8080

# Run the full pipeline, but cap MMLU/GSM8K to a handful of examples for a quick sanity check
quantix run --limit 5 --outfile results/processed/smoke_test.csv
```

Every command has its own `--help` (e.g. `quantix quantize --help`) listing all options and
defaults — `-ngl`, context size, host/port, repetitions, etc.

## Command reference

| Command | Does | Key options |
|---|---|---|
| `download MODEL_ID` | `hf download` a HF repo into `models/hf/` | `--local-dir`, `--revision` |
| `convert MODEL_DIR` | HF model -> GGUF via llama.cpp's `convert_hf_to_gguf.py` | `--outtype` (`f16` default, or `f32`/`bf16`/`q8_0`/...), `--outfile` |
| `quantize MODEL` | GGUF -> a lower-precision GGUF via `llama-quantize` | `--type` (`Q8_0`/`Q6_K`/`Q5_K_M`/`Q4_K_M`/`Q3_K_M`/`Q2_K`/`all`), `--outfile` |
| `benchmark [MODEL]` | Throughput via `llama-bench` | `--all`, `--prompt-sizes`, `--gen-tokens`, `--repetitions`, `--ngl` |
| `serve MODEL` | Foreground `llama-server` | `--host`, `--port`, `--ctx-size`, `--parallel`, `--cache-prompt` |
| `run` | Benchmark + latency/memory + MMLU/GSM8K for every GGUF, -> one CSV | `--latency-runs`, `--limit`, `--outfile` |
| `ui` | Local web interface over every command above | `--host`, `--port`, `--no-open` |

`scripts/plot_results.py` reads that CSV and isn't a `quantix` subcommand — run it directly:

```bash
uv run python scripts/plot_results.py [--csv PATH] [--outdir DIR]
```

## The summary CSV

One row per model variant (`F16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q3_K_M`, `Q2_K`):

| Column | Meaning |
|---|---|
| `variant` | Quantization type (the GGUF filename's trailing tag) |
| `size_mb` | GGUF file size |
| `compression_ratio` | F16 size / this variant's size |
| `pp128_tps`, `pp512_tps`, `pp2048_tps` | Prompt-processing throughput at each tested prompt size (tokens/sec) |
| `tg128_tps` | Generation throughput (tokens/sec) |
| `ttft_median_ms`, `ttft_p95_ms` | Time-to-first-token, over `--latency-runs` sampled requests |
| `e2e_median_ms` | End-to-end request latency (median) |
| `peak_rss_mb` | Peak resident memory of the server process during the latency run |
| `mmlu_acc` | MMLU accuracy (generative variant, exact match on the answer letter) |
| `gsm8k_em` | GSM8K accuracy (exact match, flexible-extract filter) |
| `mmlu_retention`, `gsm8k_retention` | This variant's accuracy as a fraction of F16's (`1.0` = no quality loss) |

## Project layout

```
quantix.py               CLI (Typer): download, convert, quantize, benchmark, serve, run, ui
utils.py                 Shared logic: throughput/latency/memory measurement, MMLU/GSM8K eval
webui.py                 FastAPI backend for `quantix ui` (wraps the same functions the CLI calls)
webui_static/            Frontend (plain HTML/CSS/JS, no build step)
scripts/plot_results.py  summary.csv -> results/figures/*.{png,pdf}
figs/                    two sample figures checked into git for the README
llama.cpp/                built locally, not tracked in git (see Setup)
models/hf/                downloaded HF models (gitignored)
models/gguf/               converted/quantized GGUF files (gitignored)
results/raw/               per-model llama-bench JSON (gitignored)
results/processed/         summary.csv (gitignored)
results/figures/           plotted figures (gitignored)
```

## Notes

- MMLU/GSM8K run against a temporary `llama-server` instance via
  [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)'s `gguf` backend.
  MMLU specifically uses the *generative* task variant (the model writes out the answer letter,
  scored by exact match) rather than the harness's default loglikelihood scoring: llama-server's
  `/v1/completions` only returns logprobs for newly generated tokens, not for echoed
  prompt/continuation tokens, so the usual echo-and-score approach doesn't work against it.
- All of the above assumes llama.cpp is built at `<quantix root>/llama.cpp`. If you'd rather point
  at a llama.cpp build elsewhere, edit the `LLAMA_CPP_DIR` constant near the top of `quantix.py`
  (and `SERVER_BIN` in `utils.py`).

## License

MIT — see [LICENSE](LICENSE).
