# Quantix

Quantix is an **LLM compression benchmarking system**. It quantizes models with
[llama.cpp](https://github.com/ggml-org/llama.cpp) and measures what that costs — size,
throughput, latency, memory, and answer quality — recording every measurement together with the
machine, the backend, the llama.cpp build and the parameters that produced it.

The distinction matters. Plenty of scripts produce quantization numbers. The product here is
**numbers you can defend**: a value nobody can reproduce, or compare against another run, is not
a benchmark result.

## What you get

- **`download` / `convert` / `quantize`** — pull a model from the Hugging Face Hub, convert it to
  GGUF, and quantize it to one or every supported precision.
- **`benchmark` / `serve`** — llama.cpp's own throughput benchmark, or an HTTP server, for a
  single GGUF at a time.
- **`run`** — the measurement pipeline, over every model on disk, writing to a SQLite database:
  throughput, latency/memory, **perplexity**, **KL divergence**, and MMLU/GSM8K.
- **`db`** — inspect recorded runs, their provenance and their checks; export any of them to CSV.
- **`ui`** — a local web interface over all of the above.
- **`quantix.plots`** — 16 figures per model plus 7 that compare models against each other.

## Example results

One run over Llama-3.2-1B-Instruct, seven variants from F16 to Q2_K, on an Apple M5 Pro
(Metal), llama.cpp `74a7c897f`. Perplexity and divergence are scored on 32 chunks of 512
tokens of llama.cpp's own documentation — an arbitrary but *fixed* corpus, recorded by hash,
which is the only thing that makes these numbers comparable with each other.

| variant | size (MB) | ratio | tg128 tok/s | PPL | mean KLD | top-1 agreement |
|---|---|---|---|---|---|---|
| F16    | 2479.6 | 1.00× | 108.3 | 14.989 | — | — |
| Q8_0   | 1321.1 | 1.88× | 182.0 | 15.004 | 0.0007 | 98.8% |
| Q6_K   | 1021.8 | 2.43× | 217.1 | 15.030 | 0.0072 | 95.8% |
| Q5_K_M |  911.5 | 2.72× | 239.7 | 15.175 | 0.0152 | 94.3% |
| Q4_K_M |  807.7 | 3.07× | 268.0 | 15.524 | 0.0518 | 89.7% |
| Q3_K_M |  690.8 | 3.59× | 268.6 | 17.411 | 0.1997 | 80.0% |
| Q2_K   |  580.9 | 4.27× | 296.8 | 45.938 | 1.2161 | 53.9% |

![Decode throughput by quantization type](figs/fig04_decode_throughput.png)

Generation gets faster as precision drops — 108 tok/s at F16 against 268 at Q4_K_M, a 2.5×
speedup — because decoding is memory-bandwidth bound and smaller weights mean less to read per
token. Note that it stops paying: Q3_K_M is no faster than Q4_K_M despite being 14% smaller.

![KL divergence from the full-precision baseline](figs/fig14_kl_divergence.png)

And this is what it costs. KL divergence measures how far each variant's output distribution has
moved from the F16 model's, token by token over the same text. It separates every rung of the
ladder across three orders of magnitude, and the shape of that ladder is the actual finding:
**cost is flat and then it is not.** Q8_0 through Q4_K_M give up almost nothing (perplexity rises
3.6% over a 3× size reduction), Q3_K_M starts to bite, and Q2_K falls off a cliff — perplexity
triples and the model picks a different most-likely token on nearly half of all positions.

On this model Q4_K_M is the pick: 3.1× smaller, 2.5× faster, 3.6% worse perplexity.

The whiskers matter too. They span the median to the 99th percentile of the per-token
distribution, and the caret marks the maximum. Q4_K_M's mean divergence is 0.05, but its worst
tokens reach 3.2 — usually faithful, occasionally not, which a single average would hide.

**What this does not show.** MMLU and GSM8K were not run here. On a 1B model they sit near chance,
where the difference between two quantizations is indistinguishable from sampling noise — which
is precisely why divergence is the instrument on the second chart. And these are point estimates — the
standard errors are recorded in the database but nothing ranks on them, so see
[Known limits](#known-limits) before reading a small gap as a real one.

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

Dependencies are split into a light core and optional extras:

| Extra | Adds | Needed for |
|---|---|---|
| `convert` | torch, transformers, sentencepiece, gguf | `quantix convert` |
| `eval` | lm-evaluation-harness | MMLU/GSM8K |
| `viz` | matplotlib | figures |
| `ui` | fastapi, uvicorn | `quantix ui` |
| `all` | all of the above | everything below |

```bash
uv sync --all-extras
```

(or, without uv: `pip install -e ".[all]"`)

Perplexity and KL divergence need no extra — they are llama.cpp binaries.

### 3. Build llama.cpp

Quantix drives llama.cpp's binaries rather than reimplementing them. Clone it **into the project
root** and build it:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
cd ..
```

CMake picks up whatever acceleration your platform supports (Metal on macOS, CUDA if the toolkit
is installed, plain CPU otherwise).

### 4. Verify

```bash
uv run quantix --help
```

If a model you want is gated (e.g. Meta's Llama checkpoints), authenticate once with
`uv run hf auth login`.

> **Where paths resolve.** `models/`, `results/` and `data/` are relative to the directory you run
> `quantix` from. `llama.cpp/` is the exception: it is found next to the installed package, so it
> keeps working whatever your working directory. Every command below assumes `uv run` in front of
> it, or an activated venv.

## Quickstart

```bash
# 1. Download a model
quantix download meta-llama/Llama-3.2-1B-Instruct

# 2. Convert to GGUF -> models/gguf/llama-3.2-1b-instruct-F16.gguf
quantix convert models/hf/Llama-3.2-1B-Instruct

# 3. Quantize to every supported precision
quantix quantize models/gguf/llama-3.2-1b-instruct-F16.gguf --type all

# 4. Measure everything, into results/quantix.db
quantix run

# 5. Plot it — reads the database directly, no export needed
python -m quantix.plots    # -> results/figures/
```

`quantix db export` is separate: it writes CSVs for other tools, and plotting does not
need it.

## Model families

Models are grouped into **families**: one underlying model, several quantizations. Two layouts
work:

```
models/gguf/llama-3.2-1b-instruct-Q4_K_M.gguf     flat — what convert/quantize produce
models/gguf/qwen2.5-7b-instruct/model-Q4_K_M.gguf nested — the directory names the family
```

Each family is measured against **its own** full-precision baseline and exported to its own CSV.
A Q4_K_M of a 1B model and a Q4_K_M of a 7B model share a name and nothing else, so compression
ratios and quality retention are never compared across families.

```bash
quantix run --family qwen2.5-7b-instruct    # one model
quantix run --variant Q4_K_M --variant Q8_0 # one rung of every ladder
```

With more than one family, `python -m quantix.plots` writes a figure set per model *plus* a
`_comparison/` set that puts them on shared axes — normalised to each model's own baseline, so
the curves are comparable despite different absolute numbers. That is where cross-model questions
get answered: whether low-bit quantization hurts a small model more than a large one, and which
model *and* quantization to pick at a given memory budget.

## Measurement phases

| Phase | Measures | Cost |
|---|---|---|
| `throughput` | Prompt-processing and generation rates, via `llama-bench` | fast |
| `latency` | Time-to-first-token, end-to-end latency, peak resident memory | fast |
| `perplexity` | Loss on a fixed calibration corpus | medium |
| `kld` | KL divergence from the family's own baseline, plus that variant's perplexity | medium |
| `mmlu` | Multiple-choice knowledge accuracy | slow |
| `gsm8k` | Grade-school math exact match | slow |

```bash
quantix run --phase throughput               # just the fast one
quantix run --phase throughput --phase kld   # skip the slow task evals
```

Each phase's parameters are settable, and what you set is what gets recorded:

```bash
quantix run --phase throughput --prompt-sizes 512,4096 --gen-tokens 256 -r 20
quantix run --phase latency --latency-runs 50 --latency-tokens 512 -c 8192
quantix run --ngl 0                          # CPU only, every phase
```

| Phase | Options |
|---|---|
| `throughput` | `--prompt-sizes`, `--gen-tokens`, `--repetitions` |
| `latency` | `--latency-runs`, `--latency-tokens` |
| `perplexity` / `kld` | `--corpus`, `--ppl-chunks`, `--ppl-ctx` |
| `mmlu` / `gsm8k` | `--limit` |
| *(all of them)* | `--ngl`, `--ctx-size` |

`--ngl` and `--ctx-size` are shared deliberately: the same values go to llama-bench,
llama-server and llama-perplexity, and letting them differ between phases of one run
would make those phases incomparable.

The Measure tab exposes the same set, grouped under the phase each one affects.

Note that the flat CSV has throughput columns only for the conventional
`pp128/pp512/pp2048` and `tg128`. Measure other sizes and they are still recorded in full
— the database keeps every one — but they have no column in the CSV, and Quantix says so
when you start such a run.

A skipped phase leaves its columns empty; the CSV keeps its full header either way.

### Which phases produce which figures

Each phase unlocks a set of figures. Run a subset and you get a subset — this is normal,
not a failure, and the plotter tells you what is missing:

| Phase | Figures it fills |
|---|---|
| *(any run)* | `fig01` model size, `fig12` trade-off heatmap |
| `throughput` | `fig03` prompt throughput, `fig04` decode throughput |
| `latency` | `fig02` peak memory, `fig05` TTFT, `fig06` end-to-end latency |
| `perplexity` | `fig13` perplexity |
| `kld` | `fig14` KL divergence, `fig15` top-1 agreement, `fig16` divergence-vs-size Pareto |
| `mmlu` | `fig07` accuracy, `fig09` MMLU-vs-size Pareto |
| `gsm8k` | `fig08` exact match, `fig10` GSM8K-vs-size Pareto |
| `mmlu` + `throughput` | `fig11` MMLU-vs-speed Pareto |

Size and the heatmap come from the files themselves, so they draw whatever you measured.

### A throughput-only run, end to end

```bash
quantix run --phase throughput
python -m quantix.plots
```

```
Plotting run 1 from results/quantix.db
  qwen3-0.6b: 4 figures -> results/figures  (12 skipped — needs --phase latency, perplexity, kld, mmlu, gsm8k)
```

Four figures is the correct answer for a throughput-only run: size, the heatmap, and the
two throughput charts. The note names the phases that would fill the other twelve. A
`--phase latency` run draws a different five, and so on down the table.

Re-running the plotter after a later, fuller run replaces the figure set — figures the new
run cannot support are deleted rather than left behind looking current.

Selecting both `perplexity` and `kld` runs only the divergence pass — it reports the variant's own
perplexity in the same pass, so measuring it twice would be wasted time.

## The calibration corpus

Perplexity and KL divergence score a model against a fixed body of text. **Quantix does not ship
or download one.** Perplexity is only comparable between models scored on the *same* text, so a
corpus invented here would produce numbers that look real and cannot be compared with anyone
else's.

Point `--corpus` at any plain-text file, or drop one at `data/calibration.txt`:

```bash
# wikitext-2 raw is the usual choice in the llama.cpp community
quantix run --phase kld --corpus data/wikitext-2-raw/wiki.test.raw
```

Its path, byte size and SHA-256 are recorded in the run's parameters and surfaced as a `corpus`
check, so two runs on different text can never be silently compared.

Without a corpus, these two phases are **skipped with a notice** on a default run, and are a hard
error if you named them with `--phase`.

> **Disk.** A KL-divergence run saves the baseline's logits — roughly **60 MB per chunk** for a
> 128k-vocabulary model, so the 32-chunk default peaks around 2 GB. The file is deleted as soon as
> the family's variants have been scored against it. Lower `--ppl-chunks` if that is tight.

## The measurement database

Every run lands in `results/quantix.db` (SQLite, no server). One row per run holds the machine,
OS, CPU, GPU, backends, llama.cpp build commit, Quantix version and git SHA, and the full
parameter set. Measurements are stored long/narrow — one row per
`(run, model, phase, metric)` — each with the uncertainty and sample count the tool reported.

```bash
quantix models               # what is on disk, grouped into families
quantix db runs              # every recorded run, newest first
quantix db show              # one run's provenance, parameters and checks
quantix db export --all      # every family -> results/processed/<family>.csv
quantix db import old.csv    # load a pre-database summary CSV
quantix db delete 3          # remove a run and everything under it
```

`quantix db show` also lists the raw tool output the run kept — the llama-bench JSON and
perplexity/divergence logs behind every number — so a parse can be revisited without
repeating the measurement.

CSVs are an **export**, not the source of truth. Each one is written with a
`<name>.provenance.json` sidecar carrying the full record, and carries nine provenance columns of
its own so a file that travels alone still says what produced it.

## Deleting things

Quantized models are large, and a KL-divergence run writes gigabytes of logits before
cleaning them up. `quantix storage` shows where the space went:

```
$ quantix storage
  category           size   files  path
  gguf           12.55 GB      14  models/gguf  (Quantized models)
  hf              6.47 GB      71  models/hf  (Hugging Face checkouts)
  raw              0.2 MB      35  results/raw  (Raw tool output)
  logits           0.0 MB       0  results/logits  (Saved logits)
  figures          7.8 MB      84  results/figures  (Figures)
  processed        0.0 MB       9  results/processed  (Exported CSVs)
  database         0.2 MB       1  results/quantix.db
  total          19.03 GB
```

```bash
quantix clean gguf figures       # delete whole categories (asks first; --yes to skip)
quantix clean logits --dry-run   # show what would go and stop
quantix db delete 3              # delete one recorded run
quantix db delete 3 --artifacts  # ...and the raw tool output it kept
```

The Runs tab has the same thing: a Storage table with a **Clear** per category, a **Delete
run** button on any run, and per-file delete on models and CSVs. Every one of them shows
what will go and how much it frees before doing it.

Two rules the tool enforces rather than documents:

- **Deleting files never deletes history.** Removing a GGUF leaves every measurement taken
  from it intact — the number stays true after the artifact is tidied away, and the
  measurement is the more valuable half. Only `db delete` removes measurements.
- **The database is not clearable in bulk.** There is no "delete all runs" button anywhere.
  Runs go one at a time, deliberately.

Nothing can be deleted while a job is running, and every path is checked to be inside a
directory Quantix manages before anything is removed.

## Web UI

```bash
quantix ui        # -> http://127.0.0.1:8000
```

| Tab | What you can do |
|---|---|
| **Models** | What is on disk, per family, with a size bar per variant. Download a checkout, convert it, quantize it, delete a file, or serve one over HTTP |
| **Measure** | Pick phases, models and variants; set every per-phase option; start the run and watch the progress grid |
| **Results** | Run picker with full provenance and checks, an **interactive chart**, the measurement table, the generated figures, and storage |

The chart is the reason the Results tab exists. Pick any measured metric for Y, and
either the variant ladder (bars) or another metric (scatter) for X — so `Mean KLD` against
`Size` draws the quality-vs-size trade-off, `Decode` against `Variant` draws the speed
ladder, and a log-Y toggle handles metrics like divergence that span orders of magnitude.
With several models loaded, each is drawn as its own line along the ladder. Variant colours
are shared with the exported figures, so a quantization is the same colour on screen as in
a PNG.

Everything the CLI can do, the UI can do.

Two things worth knowing:

- **One job at a time.** Benchmarks measure this machine, so a second concurrent run would
  produce numbers that mean nothing. Starting one is refused rather than queued.
- **Stopping is cooperative.** *Stop* takes effect at the next phase boundary. For long
  unattended runs prefer the CLI, which is not tied to a browser tab.

The UI binds to `127.0.0.1` and has no authentication by design: it runs local binaries on local
files, so anything that can reach it can do what you can. Do not put it on a shared address.

## Command reference

| Command | Does | Options |
|---|---|---|
| `models` | List the GGUF families and variants on disk | `--family` |
| `storage` | Show what Quantix has written to disk | — |
| `clean CATEGORY...` | Delete whole storage categories | `--yes`, `--dry-run` |
| `download MODEL_ID` | `hf download` into `models/hf/` | `--local-dir`, `--revision` |
| `convert MODEL_DIR` | HF model → GGUF | `--outtype`, `--outfile` |
| `quantize MODEL` | GGUF → lower precision | `--type` (or `all`), `--outfile` |
| `benchmark [MODEL]` | Throughput via `llama-bench` | `--all`, `--family`, `--prompt-sizes`, `--gen-tokens`, `--repetitions`, `--ngl`, `--outfile` |
| `serve MODEL` | Foreground `llama-server` | `--host`, `--port`, `--ctx-size`, `--parallel`, `--ngl`, `--cache-prompt` |
| `run` | The measurement pipeline | scope: `--phase`, `--family`, `--variant` · throughput: `--prompt-sizes`, `--gen-tokens`, `--repetitions` · latency: `--latency-runs`, `--latency-tokens` · perplexity: `--corpus`, `--ppl-chunks`, `--ppl-ctx` · evals: `--limit` · shared: `--ngl`, `--ctx-size` · `--label`, `--db`, `--outfile` |
| `db init/runs/show/export/import/delete` | The measurement database | `--path`, `--outfile`, `--family`, `--all`, `--label`, `--limit`, `--artifacts`, `--yes` |
| `ui` | Local web interface | `--host`, `--port`, `--open/--no-open` |

Figures are a module, not a subcommand:

```bash
python -m quantix.plots [--run N | --csv PATH] [--family NAME] [--outdir DIR]
```

With no arguments it plots the most recent run in the database, which is the only source that can
describe more than one model. `scripts/plot_results.py` still works as a shim.

## The summary CSV

One row per variant of one family, ordered F16 first.

| Column | Meaning |
|---|---|
| `variant` | Quantization type |
| `size_mb`, `compression_ratio` | File size, and baseline size ÷ this size |
| `pp128_tps`, `pp512_tps`, `pp2048_tps` | Prompt-processing throughput at each prompt size |
| `tg128_tps` | Generation throughput |
| `ttft_median_ms`, `ttft_p95_ms`, `e2e_median_ms` | Latency |
| `peak_rss_mb` | Peak resident memory of the server process |
| `mmlu_acc`, `gsm8k_em` | Task accuracy |
| `mmlu_retention`, `gsm8k_retention` | Accuracy as a fraction of the baseline's |
| `ppl` | Perplexity on the calibration corpus |
| `ppl_ratio` | Perplexity relative to the baseline, covariance-corrected |
| `kld_mean`, `kld_median`, `kld_p90`, `kld_p95`, `kld_p99`, `kld_max` | KL divergence and its tail |
| `top1_agreement` | Share of tokens where the variant's most likely token matches the baseline's |
| `delta_p_rms` | RMS change in token probability |
| *provenance* | `run_id`, `run_started_at`, `host`, `cpu_info`, `gpu_info`, `backends`, `llama_build_commit`, `quantix_version`, `eval_limit` |

The database keeps more than the flat format has room for — the 99.9th percentile and minimum of
the KL distribution, mean Δp, the perplexity *difference* with its covariance-corrected interval,
and every metric's standard error. Query it when the tails matter.

## Methodology

What a number here does and does not entitle you to conclude.

### What is controlled

- **Provenance.** Machine, OS, CPU, GPU, active backends, llama.cpp build commit and number,
  Quantix version and git SHA (suffixed `-dirty` if the tree was modified), and every invocation
  parameter, recorded per run. Values that llama-bench resolves for itself — thread count, batch
  and micro-batch size, flash-attention mode, KV cache types — are recorded separately under
  `realized`, because what was asked for and what ran are not always the same thing.
- **Per-family baselines.** Ratios and retention are always against the same model's
  full-precision variant, never a global one.
- **A pinned corpus.** Perplexity and divergence record the corpus SHA-256; the seed is fixed.
- **Smoke tests are self-identifying.** `--limit` is recorded in the run parameters, raised as a
  `warn` check, exported as a CSV column, and stamped in red on every figure. A capped run cannot
  be mistaken for a full one after the fact.
- **One job at a time**, enforced by the web UI.

### What is measured, and with what uncertainty

`llama-bench` reports `avg_ts` ± `stddev_ts` over its repetitions; both are stored, along with the
sample count. Quantix uses `avg_ts` — the mean of the per-repetition throughputs — rather than
deriving a figure from the mean elapsed time, because that is the mean the reported standard
deviation actually describes.

`llama-perplexity` reports its own uncertainty for perplexity, mean KLD, top-1 agreement and Δp,
including a **covariance-corrected** interval on the perplexity difference: both models are scored
on the same text, so their errors are correlated and combining them naively would overstate the
spread. None of this is recomputed; it is parsed and stored as given.

### How to read the quality metrics

**KL divergence is the sensitive instrument.** It compares full output distributions over the same
tokens, so it separates adjacent rungs of the ladder that a task score cannot. Read the tail as
well as the mean: a variant can be faithful on most tokens and badly wrong on a few, and only the
percentiles show that.

**Task scores are the blunt one.** On a small model MMLU sits near chance, where the difference
between two quantizations disappears into sampling noise. They answer "can it still do the task",
not "how much did it change".

### Known limits

These are real, and this section exists so nobody has to discover them by being wrong.

- **Comparisons do not test significance.** Standard errors and sample counts are measured and
  stored for every metric that reports them, and you can read them out of the database — but
  Quantix does not act on them. The Pareto frontiers and the results table rank on point
  estimates, so two variants within each other's error bars will still be drawn in an order.
  Treat small differences as ties, and check the interval before reading a gap as real.
- **No thermal or ordering control.** Models are measured back to back in ladder order, with no
  warmup and no cooldown, and each family's baseline is measured once at the start. On a laptop
  that systematically disadvantages whatever is measured last. When gaps are small, compare
  across runs rather than between neighbours within one.
- **Peak memory is host RSS, and is not always obtainable.** Meaningful under unified memory; on a
  discrete GPU the weights live in VRAM and this column will not reflect them. Where the OS
  refuses to report a live server's task info, the column is left empty rather than filled with
  whatever was last sampled.
- **Single-stream only.** Everything is measured at batch 1, where decode is memory-bandwidth
  bound. Under real serving load the picture changes, and quantization's advantage can shrink.
- **Perplexity is corpus-relative.** A perplexity from one corpus says nothing about a perplexity
  from another. The SHA-256 is recorded so you can check.
- **No degenerate-output guard.** A variant that has collapsed into repetition still produces a
  throughput number and a plausible-looking eval score.

## Project layout

```
quantix/
  cli.py            the `quantix` command
  config.py         paths, defaults, model naming
  catalog.py        GGUF discovery, grouped into families
  provenance.py     environment capture
  pipeline.py       run orchestration and phases
  export.py         summary CSV <-> database
  db/               schema and store
  engine/           every llama.cpp / Hub subprocess call
  measure/          throughput, latency, quality, divergence, size
  plots/            per-family figures, cross-family comparison, rendering
  webui/            FastAPI backend and the frontend
models/hf, models/gguf      downloaded and quantized models (gitignored)
data/                       your calibration corpus (gitignored)
results/                    database, raw tool output, CSVs, figures (gitignored)
llama.cpp/                  built locally, not tracked (see Setup)
```

## Notes

- MMLU/GSM8K run against a temporary `llama-server` via
  [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). MMLU uses the
  *generative* variant: llama-server's `/v1/completions` only returns logprobs for newly generated
  tokens, not for echoed prompt tokens, so the harness's usual echo-and-score approach cannot work
  against it.
- Raw tool output (llama-bench JSON, perplexity and divergence logs) is kept under `results/raw/`
  and registered in the database, so a parse can be revisited without repeating a measurement.
- To point at a llama.cpp build elsewhere, edit `LLAMA_CPP_DIR` in `quantix/config.py`.

## License

MIT — see [LICENSE](LICENSE).
