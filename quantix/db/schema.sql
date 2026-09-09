-- Quantix measurement store, schema version 1.
--
-- Shape notes:
--
-- * `measurements` is long/narrow — one row per (run, model, phase, metric) —
--   rather than one wide row per model. New metrics (ppl, kld_mean,
--   top1_agreement, a fourth prompt size) then cost an INSERT rather than a
--   migration, and every metric carries its own uncertainty next to it.
-- * Only *measured* values live here. Derived quantities (compression ratio,
--   retention) are computed on read from the values and the baseline, so a
--   stored number is always something that was observed.

CREATE TABLE runs (
    id                 INTEGER PRIMARY KEY,
    started_at         TEXT    NOT NULL,        -- ISO-8601, UTC
    finished_at        TEXT,
    status             TEXT    NOT NULL,        -- running|completed|failed|cancelled
    label              TEXT,

    -- Provenance: what produced these numbers.
    quantix_version    TEXT    NOT NULL,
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

    -- Every parameter the run was invoked with, including --limit, as JSON.
    params_json        TEXT    NOT NULL DEFAULT '{}',
    notes              TEXT
);

CREATE TABLE models (
    id            INTEGER PRIMARY KEY,
    family        TEXT    NOT NULL,             -- llama-3.2-1b-instruct
    variant       TEXT    NOT NULL,             -- F16, Q4_K_M, ...
    path          TEXT    NOT NULL,
    size_bytes    INTEGER NOT NULL,
    n_params      INTEGER,
    model_type    TEXT,
    is_baseline   INTEGER NOT NULL DEFAULT 0,
    file_sha256   TEXT,                         -- optional; hashing a GGUF is expensive
    first_seen_at TEXT    NOT NULL,

    -- Identity is the artifact's location, not its hash: hashing every
    -- multi-gigabyte GGUF on each run would cost more than the measurements.
    UNIQUE (family, variant, path)
);

CREATE TABLE measurements (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES runs(id)   ON DELETE CASCADE,
    model_id    INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    phase       TEXT    NOT NULL,               -- throughput|latency|mmlu|gsm8k|...
    metric      TEXT    NOT NULL,               -- prompt_throughput|ttft_p50|mmlu_acc|...
    value       REAL,                           -- NULL means "not measured", never 0
    stderr      REAL,
    n           INTEGER,                        -- sample/example count behind the value
    unit        TEXT,
    params_json TEXT,                           -- e.g. {"n_prompt": 512}
    measured_at TEXT    NOT NULL,
    seq         INTEGER                         -- position within the run, for drift analysis
);

CREATE INDEX ix_measurements_run    ON measurements (run_id);
CREATE INDEX ix_measurements_lookup ON measurements (run_id, model_id, phase, metric);

CREATE TABLE samples (
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    idx            INTEGER NOT NULL,
    value          REAL    NOT NULL,
    PRIMARY KEY (measurement_id, idx)
) WITHOUT ROWID;

CREATE TABLE system_samples (
    id               INTEGER PRIMARY KEY,
    run_id           INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    at               TEXT    NOT NULL,
    context          TEXT,                      -- phase-boundary label
    cpu_pct          REAL,
    load1            REAL,
    mem_avail_mb     REAL,
    thermal_pressure TEXT                       -- macOS: nominal|fair|serious|critical
);

CREATE INDEX ix_system_samples_run ON system_samples (run_id);

CREATE TABLE run_checks (
    id     INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name   TEXT    NOT NULL,                    -- baseline_drift|machine_idle|eval_limit
    status TEXT    NOT NULL,                    -- pass|warn|fail
    detail TEXT
);

CREATE INDEX ix_run_checks_run ON run_checks (run_id);

CREATE TABLE artifacts (
    id       INTEGER PRIMARY KEY,
    run_id   INTEGER NOT NULL REFERENCES runs(id)   ON DELETE CASCADE,
    model_id INTEGER          REFERENCES models(id) ON DELETE CASCADE,
    kind     TEXT    NOT NULL,                  -- bench_json|ppl_log|kld_log|logits
    path     TEXT    NOT NULL
);

CREATE INDEX ix_artifacts_run ON artifacts (run_id);
