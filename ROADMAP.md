# Quantix Roadmap — from benchmark script to compression benchmarking system

## Goal

Today Quantix produces numbers. The goal of this roadmap is to make those numbers
**defensible and comparable**: every value carries the environment that produced it,
an uncertainty interval, and a record of the controls that were in place when it was
measured — stored in a queryable database rather than a single overwritten CSV.

## Scope

Five agreed items, each landing in the CLI, the SQLite store, the web UI, and the figures:

| # | Item | Why it's required |
|---|---|---|
| 1 | **Provenance on every row** | A number without its environment is not reproducible. `--limit` in particular is invisible today, so a smoke test is indistinguishable from a full run. |
| 2 | **Uncertainty on every metric** | Point estimates make the Pareto frontier report noise as dominance. |
| 3 | **Confound control** | Back-to-back runs bias later variants; the baseline is currently measured in a different thermal/session state than the variants it anchors. |
| 4 | **Perplexity + KL-divergence** | MMLU/GSM8K sit near chance on small models and cannot resolve quantization damage. KLD is the sensitive, standard instrument. |
| 5 | **Multi-model support** | Compression damage is strongly size-dependent; single-model results do not generalize. |
| — | **SQLite store** | Runs, models, measurements and their provenance need a relational home. Prerequisite for 1, 2, 3 and 5. |

### Out of scope (deliberately deferred)

Batch/concurrency sweeps, VRAM-vs-RSS memory accounting, degenerate-output guards,
`quantix compare <run_a> <run_b>`, and additional engines. The schema below leaves room
for all of them without migration.

---

## Key design decisions

### D1. Measurements are stored long/narrow, not wide

`SUMMARY_CSV_FIELDS` is a hardcoded 15-column list. Every new metric (ppl, kld_mean,
kld_p99, top1_agreement, …) currently means editing that list, the row builder, the
plotting code and the UI table together.

A `measurements` table keyed `(run, model, phase, metric)` with a `params_json` column
absorbs new metrics with no schema change. Prompt sizes become
`metric='prompt_throughput', params={'n_prompt': 512}` rather than three fixed columns,
so testing a fourth prompt size costs nothing.

### D2. CSV becomes an export, not the source of truth

`quantix/export.py` owns the legacy summary-CSV format in *both* directions —
`export_run_csv` and `import_summary_csv` — so one module defines the mapping once.
It reproduces **today's exact column shape** when scoped to a single model family. This keeps `scripts/plot_results.py` and the UI's upload/download flow
working throughout the migration instead of forcing a big-bang rewrite.

### D3. Provenance and uncertainty are largely a parsing fix, not new measurement

`llama-bench` already writes 40 fields per test — `build_commit`, `gpu_info`,
`backends`, `n_threads`, `n_batch`, `n_gpu_layers`, `flash_attn`, `test_time`,
`stddev_ts`, and the raw `samples_ts` array. `utils.prompt_throughput` reads exactly
one of them (`avg_ns`) and discards the rest. `lm_eval.simple_evaluate` likewise
returns `exact_match_stderr,get_response` next to the accuracy we keep.

Most of Phases 1 and 2 is *stopping the discard*.

### D4. `llama-perplexity` supplies its own uncertainty

Verified against the vendored llama.cpp:

- `Final estimate: PPL = %.4lf +/- %.5lf` (`tools/perplexity/perplexity.cpp:654`)
- `Mean KLD: %10.6lf ± %10.6lf` (`:1949`), plus min/median/max and the 1/5/10/90/95/99/99.9 percentiles
- `Same top p: %6.3lf ± %5.3lf %%` (`:2005`) — top-1 agreement with the base model
- `Mean PPL(Q)-PPL(base) : %10.6lf ± %10.6lf` (`:1943`) — **covariance-corrected**, because both models are scored on the same corpus

That last one is a properly paired comparison and is the single best "how much did this
quantization actually cost?" number available. Output is stdout text, so it needs a parser.

### D5. Package layout

`quantix.py` is ~1180 lines and would roughly double. Splitting into a package first
keeps each later phase a small, reviewable change:

```
quantix/
  __init__.py        public API re-exports, __version__
  config.py          paths, defaults, constants
  cli.py             Typer app (command layer only)
  provenance.py      environment capture                        [item 1]
  stats.py           CIs, significance, Pareto-with-ties        [item 2]
  pipeline.py        orchestration: warmup, ordering, drift     [item 3]
  console.py         user-facing terminal output (keeps Typer out of the lower layers)
  errors.py          QuantixError / PipelineCancelled
  export.py          summary CSV <-> DB (back-compat, both directions)
  db/
    schema.sql       DDL
    store.py         connection, migrations, typed read/write API
  engine/
    llamacpp.py      every llama.cpp binary wrapper
    hub.py           Hugging Face Hub downloads
  measure/
    throughput.py    llama-bench JSON -> Measurement(+stderr, +samples)
    size.py          file size and compression ratio
    latency.py       HTTP latency / memory
    quality.py       MMLU / GSM8K (+stderr)
    divergence.py    perplexity + KL-divergence                 [item 4]
  catalog.py         GGUF discovery, grouped into model families          [item 5]
  plots/
    figures.py       per-family figures and the shared Material-3 style
    comparison.py    cross-family figures (several models on shared axes) [item 5]
    render.py        chooses the source (run or CSV) and the output layout
  webui/
    app.py           FastAPI backend
    static/          frontend
```

`scripts/plot_results.py` becomes a thin shim into `quantix.plots` so the documented
command keeps working.

### D6. Schema

```sql
CREATE TABLE runs (
    id                 INTEGER PRIMARY KEY,
    started_at         TEXT NOT NULL,           -- ISO-8601 UTC
    finished_at        TEXT,
    status             TEXT NOT NULL,           -- running|completed|failed|cancelled
    label              TEXT,
    -- provenance [item 1]
    quantix_version    TEXT NOT NULL,
    quantix_git_sha    TEXT,
    llama_build_commit TEXT,
    llama_build_number INTEGER,
    host               TEXT,
    os                 TEXT,
    os_version         TEXT,
    arch               TEXT,
    cpu_info           TEXT,
    cpu_cores          INTEGER,
    gpu_info           TEXT,
    backends           TEXT,
    ram_total_mb       REAL,
    python_version     TEXT,
    params_json        TEXT NOT NULL,           -- every parameter, incl. --limit
    notes              TEXT
);

CREATE TABLE models (
    id            INTEGER PRIMARY KEY,
    family        TEXT NOT NULL,                -- llama-3.2-1b-instruct   [item 5]
    variant       TEXT NOT NULL,                -- Q4_K_M
    path          TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    n_params      INTEGER,
    model_type    TEXT,
    is_baseline   INTEGER NOT NULL DEFAULT 0,
    file_sha256   TEXT,                        -- optional; hashing a GGUF is expensive
    first_seen_at TEXT NOT NULL,
    -- Identity is the artifact's location, not its hash: hashing every
    -- multi-gigabyte GGUF on each run would cost more than the measurements,
    -- and a NULL hash would make UNIQUE treat every row as distinct.
    UNIQUE (family, variant, path)
);

CREATE TABLE measurements (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    model_id    INTEGER NOT NULL REFERENCES models(id),
    phase       TEXT NOT NULL,                  -- throughput|latency|mmlu|gsm8k|perplexity|kld
    metric      TEXT NOT NULL,                  -- prompt_throughput|ttft_p50|ppl|kld_mean|...
    value       REAL,
    stderr      REAL,                           -- [item 2]
    n           INTEGER,
    unit        TEXT,
    params_json TEXT,                           -- {"n_prompt": 512}      [D1]
    measured_at TEXT NOT NULL,
    seq         INTEGER                         -- position in run, for drift analysis
);

CREATE TABLE samples (                          -- raw per-repetition values [item 2]
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    idx            INTEGER NOT NULL,
    value          REAL NOT NULL,
    PRIMARY KEY (measurement_id, idx)
) WITHOUT ROWID;

CREATE TABLE system_samples (                   -- [item 3]
    id               INTEGER PRIMARY KEY,
    run_id           INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    at               TEXT NOT NULL,
    context          TEXT,                      -- phase-boundary label
    cpu_pct          REAL,
    load1            REAL,
    mem_avail_mb     REAL,
    thermal_pressure TEXT                       -- macOS nominal|fair|serious|critical
);

CREATE TABLE run_checks (                       -- makes controls visible [item 3]
    id     INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name   TEXT NOT NULL,                       -- baseline_drift|machine_idle|eval_limit
    status TEXT NOT NULL,                       -- pass|warn|fail
    detail TEXT
);

CREATE TABLE artifacts (                        -- pointers to raw files on disk
    id       INTEGER PRIMARY KEY,
    run_id   INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    model_id INTEGER REFERENCES models(id),
    kind     TEXT NOT NULL,                     -- bench_json|ppl_log|kld_log|logits
    path     TEXT NOT NULL
);
```

---

## Implementation plan

Tick each box when the step is done and verified (see `CLAUDE.md`).

### Phase 0 — Foundation

Mechanical restructure plus the store. No metric changes; the CLI must produce
byte-identical output to `main` at the end of this phase.

- [x] 0.1 Create the `quantix/` package skeleton per D5; move `quantix.py`, `utils.py`, `webui.py` and `webui_static/` in with import-only edits
- [x] 0.2 Split `quantix.py` into `cli.py` (commands) / `pipeline.py` (orchestration) / `config.py` (constants); split `utils.py` into `measure/{throughput,latency,quality}.py` and `engine/llamacpp.py`
- [x] 0.3 Move `scripts/plot_results.py` into `quantix/plots/`, leaving a shim at the documented path
- [x] 0.4 Update `pyproject.toml`: package discovery, `quantix = "quantix.cli:main"`, wheel contents
- [x] 0.5 Verify parity — `quantix --help`, every subcommand's `--help`, and a `--limit 2` pipeline produce the same results as before the move
- [x] 0.6 Write `db/schema.sql` (D6) and `db/store.py`: connection handling, `schema_version` + forward migrations, typed insert/query helpers
- [x] 0.7 Add `quantix/export.py` — DB → CSV in today's exact 15-column shape when scoped to one family (D2)
- [x] 0.8 Add `quantix db` CLI group: `init`, `runs`, `show <run>`, `export`
- [x] 0.9 Import path for legacy `results/processed/summary.csv` files, so existing results survive

### Phase 1 — Item 1: Provenance

- [x] 1.1 `provenance.py`: capture host, OS + version, arch, CPU model + cores, RAM, Python version, `quantix.__version__`, and the quantix git SHA
- [x] 1.2 Capture llama.cpp identity — `build_commit` / `build_number`, `gpu_info`, `backends`, `cpu_info` — parsed from the llama-bench JSON, with `llama-server --version` as fallback when no bench ran (llama-bench has no `--version`; llama-server reports the same `build N, commit SHA`)
- [x] 1.3 Persist the full parameter set to `runs.params_json`: prompt sizes, gen tokens, repetitions, ngl, ctx size, **`--limit`**, latency runs, the latency prompt, and what llama-bench resolved for itself (threads, batch/ubatch, flash-attn, KV types) under `realized`. **No seed is recorded because none is set** — neither the llama-bench invocation nor the lm-eval calls pin one, so recording a seed would be fiction. Pinning one is step 3.8
- [x] 1.4 Record per-measurement parameters in `measurements.params_json` (D1) instead of encoding them in column names
- [x] 1.5 Raise a `run_checks` entry with status `warn` whenever `--limit` is set, so a smoke test is self-identifying in the data
- [x] 1.6 Extend `export.py` with provenance columns, plus a JSON sidecar for the full record (a `#` comment header would break every `csv.DictReader` that consumes the file, so provenance is appended as trailing columns instead)
- [x] 1.7 **UI**: run-header panel showing machine, backend, llama.cpp commit and full parameters; a prominent "SMOKE TEST — limited to N examples" badge on any limited run
- [x] 1.8 **Figures**: extend the existing `_save(..., footnote)` hook to stamp machine, backend, llama.cpp commit, date and `--limit` on every figure

### Phase 2 — Item 2: Uncertainty

- [ ] 2.1 `stats.py`: mean/stderr helpers, Student-t CI for small samples, Wilson interval for proportions, Welch's t-test, and a CI-overlap tie test
- [ ] 2.2 Throughput — persist `samples_ts` to the `samples` table (Phase 1 already stores `stddev_ts` and `n`, since storing a value while discarding the uncertainty the tool computed alongside it would have shipped a CLAUDE.md violation)
- [ ] 2.3 Quality — capture `exact_match_stderr,get_response` from lm-eval and compute a Wilson interval from the example count
- [ ] 2.4 Latency — bootstrap CIs for the median and p95, since those have no closed form
- [ ] 2.5 Retention and compression ratio — propagate uncertainty through the division rather than reporting a bare quotient
- [ ] 2.6 Rewrite `_pareto_frontier_indices` so a variant only dominates when it wins **outside** the confidence interval; ties are reported as a shared frontier
- [ ] 2.7 **Figures**: error bars on every bar chart, CI ellipses/bands on the Pareto plots, and visually distinct shading for statistical ties
- [ ] 2.8 **UI**: results table renders `value ± stderr`, greys out differences that are not significant, and adds a "hide non-significant differences" toggle

### Phase 3 — Item 3: Confound control

- [ ] 3.1 Warmup pass before each measured phase, with its results discarded and recorded as such
- [ ] 3.2 Sample system state at every phase boundary into `system_samples` (CPU, load average, available memory; macOS thermal pressure where obtainable without privileges)
- [ ] 3.3 Measure the baseline model at both the **start and end** of every run; store both with an `ord` and a `baseline_position` param
- [ ] 3.4 `baseline_drift` check — compare the two baselines and emit `pass`/`warn`/`fail` into `run_checks` with the observed delta
- [ ] 3.5 `machine_idle` precheck — warn when load average or competing GPU processes suggest the machine is busy before measurement starts
- [ ] 3.6 Interleave model ordering by default (`--order interleaved|sorted|random`) so thermal drift no longer correlates with quant name
- [ ] 3.7 Optional inter-model cooldown (`--cooldown SECONDS`), recorded in run params
- [ ] 3.8 Pin and record a seed for every sampled measurement (nothing sets one today, so eval runs are not bit-reproducible; see 1.3)
- [ ] 3.9 **UI**: "Run health" panel listing every `run_checks` result with its status colour; a warning banner on results from a run that failed a check
- [ ] 3.10 **Figures**: footnote any figure drawn from a run with a failed or warning check

### Phase 4 — Item 4: Perplexity and KL-divergence

- [ ] 4.1 Wrap `llama-perplexity` in `engine/llamacpp.py` (both plain PPL and KLD modes)
- [ ] 4.2 Ship or fetch a fixed default calibration corpus, and record corpus identity + chunk count in run params so PPL numbers are comparable across runs
- [ ] 4.3 `measure/divergence.py` — parse `Final estimate: PPL = x +/- y` into a `Measurement` with its stderr (D4)
- [ ] 4.4 Base-logits generation via `--kl-divergence-base` for each family's baseline; register the logits file in `artifacts` and reuse it across variants
- [ ] 4.5 Parse the KLD block: `kld_mean` (± its stderr), `kld_median`, `kld_p90/p95/p99/p999`, `kld_max`, `top1_agreement` (± stderr), and the covariance-corrected `ppl_diff` (± unc)
- [ ] 4.6 Add `perplexity` and `kld` phases to the pipeline, `RUN_PHASES` and `PHASE_METRICS`
- [ ] 4.7 **UI**: both phases in the progress grid, their metrics in the results table, headline KLD in the phase-complete event
- [ ] 4.8 **Figures**: PPL vs bits-per-weight; mean KLD vs bpw with percentile whiskers; top-1 agreement by variant; and a KLD-based quality-vs-size Pareto that supersedes the near-chance MMLU one

### Phase 5 — Item 5: Multi-model

- [x] 5.1 Register model families from GGUF filenames (`_model_name` already strips the variant tag), supporting both flat and `models/gguf/<family>/` layouts
- [x] 5.2 Resolve the baseline **per family** rather than globally
- [x] 5.3 Pipeline iterates the (family × variant) matrix; `pipeline_start` publishes families so the UI can lay out before results land
- [x] 5.4 `--family` / `--variant` filters on `run`, `--family` on `benchmark --all`, and `--family` / `--all` on `db export` (which now also writes the provenance sidecar)
- [ ] 5.5 Guard the interaction with Phase 4: KL-divergence is only meaningful within a family, so base logits are per family and never shared across them. **Not yet applicable** — Phase 4 is not implemented, so there is nothing to guard; do this as part of 4.4 rather than ticking it here
- [x] 5.6 **UI**: family selector; progress grid scoped to one family at a time with a family switcher; results table grouped by family
- [x] 5.7 **Figures**: `results/figures/<family>/` per model plus `results/figures/_comparison/` for five cross-family figures — absolute decode throughput, decode speedup normalised to each model's own baseline, MMLU retention, peak memory, and a quality-vs-size frontier drawn across every model at once. A `python -m quantix.plots --run N` mode reads all families from the database; `--csv` still plots a single family

### Phase 5 corrections made while implementing

* Figure paths were **repo-anchored** (`PROJECT_ROOT / "results" / "figures"`) while
  `quantix run` writes cwd-relative, a pre-existing mismatch that only stayed invisible
  because both resolve the same way from the repo root. Both now use the relative
  `DEFAULT_FIGURES_DIR` / `DEFAULT_PROCESSED_DIR`, so figures land beside the results
  they describe wherever the command is run.
* `--outfile` is refused for a multi-family run rather than silently writing one
  family's rows, matching how `--outfile` already behaves with `--all` elsewhere.
* `export_all_families` raises on a run with no measurements. A cancelled or failed
  run has no families, so the loop ran zero times and reported success having
  written nothing — `quantix db export --all` now names the run and its status.
* The provenance sidecar records **which family** its CSV holds. The flat format has
  no column for it and the filename is only a hint, so the UI would otherwise have to
  guess what the table it is showing describes.

### Phase 6 — Documentation

- [ ] 6.1 Rewrite `README.md` around the new model: runs, provenance, uncertainty, the DB, and the phase list
- [ ] 6.2 Add a METHODOLOGY section — what is controlled, what is measured, how significance is decided, and the known limits
- [ ] 6.3 Fix the pre-existing README errors: figure count says eleven but `FIGURES` has twelve; the claim that paths are cwd-relative is wrong (`PROJECT_ROOT` is module-relative); `run --phase`, `serve --ngl` and `benchmark --outfile` are undocumented
- [ ] 6.4 Regenerate the sample figures from a full (unlimited) run and update the README's headline numbers with their confidence intervals

---

## Verification per phase

Each phase is done when:

1. The CLI path works end-to-end on at least two variants of one family.
2. The same result is visible and correct in the web UI.
3. The figures regenerate without error and reflect the new data.
4. `quantix export` still produces a CSV the previous plotting code can read.
5. The relevant boxes above are ticked in the same commit as the change.
