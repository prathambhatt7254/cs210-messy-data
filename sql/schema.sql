DROP SCHEMA IF EXISTS raw, truth, dirty, repaired, meta CASCADE;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE SCHEMA raw;
CREATE SCHEMA truth;
CREATE SCHEMA dirty;
CREATE SCHEMA repaired;
CREATE SCHEMA meta;

CREATE TABLE meta.dataset_version (
    version_id        serial PRIMARY KEY,
    dataset           text NOT NULL CHECK (dataset IN ('adult', 'bank', 'taxi')),
    kind              text NOT NULL CHECK (kind IN ('truth', 'dirty', 'repaired')),
    parent_version_id integer REFERENCES meta.dataset_version (version_id),
    error_type        text CHECK (error_type IN ('missing', 'duplicate', 'category', 'missing_group')),
    error_rate        numeric(4, 2) CHECK (error_rate BETWEEN 0 AND 1),
    seed              integer,
    n_rows            integer CHECK (n_rows >= 0),
    created_at        timestamptz NOT NULL DEFAULT now(),
    CHECK (kind <> 'dirty' OR (error_type IS NOT NULL AND error_rate IS NOT NULL AND seed IS NOT NULL))
);

CREATE TABLE meta.error_injection (
    injection_id   bigserial PRIMARY KEY,
    version_id     integer NOT NULL REFERENCES meta.dataset_version (version_id),
    row_id         integer NOT NULL,
    source_row_id  integer NOT NULL,
    column_name    text,
    error_type     text NOT NULL CHECK (error_type IN ('missing', 'duplicate', 'category', 'missing_group')),
    original_value text,
    dirty_value    text
);
CREATE INDEX ON meta.error_injection (version_id);

CREATE TABLE meta.category_domain (
    dataset     text NOT NULL,
    column_name text NOT NULL,
    value       text NOT NULL,
    PRIMARY KEY (dataset, column_name, value)
);

CREATE TABLE meta.cleaning_run (
    run_id            serial PRIMARY KEY,
    input_version_id  integer NOT NULL REFERENCES meta.dataset_version (version_id),
    output_version_id integer NOT NULL REFERENCES meta.dataset_version (version_id),
    method            text NOT NULL,
    engine            text NOT NULL CHECK (engine IN ('sql', 'pandas')),
    rows_in           integer,
    rows_out          integer,
    flagged           integer,
    injected          integer,
    true_positives    integer,
    repaired_correct  integer,
    elapsed_ms        double precision,
    created_at        timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE meta.model_result (
    result_id    serial PRIMARY KEY,
    version_id   integer NOT NULL REFERENCES meta.dataset_version (version_id),
    run_id       integer REFERENCES meta.cleaning_run (run_id),
    model        text NOT NULL CHECK (model IN ('logreg', 'random_forest', 'linreg')),
    seed         integer NOT NULL,
    n_train      integer NOT NULL,
    f1           double precision CHECK (f1 BETWEEN 0 AND 1),
    auc          double precision CHECK (auc BETWEEN 0 AND 1),
    rmse         double precision CHECK (rmse >= 0),
    tpr_by_group jsonb,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE raw.adult (
    raw_id         serial PRIMARY KEY,
    source_file    text NOT NULL CHECK (source_file IN ('adult.data', 'adult.test')),
    age text, workclass text, fnlwgt text, education text, education_num text,
    marital_status text, occupation text, relationship text, race text, sex text,
    capital_gain text, capital_loss text, hours_per_week text, native_country text, income text
);

CREATE TABLE raw.bank (
    raw_id   serial PRIMARY KEY,
    age text, job text, marital text, education text, "default" text, balance text,
    housing text, loan text, contact text, day text, month text, duration text,
    campaign text, pdays text, previous text, poutcome text, y text
);

CREATE TABLE truth.adult (
    row_id         integer PRIMARY KEY REFERENCES raw.adult (raw_id),
    split          text     NOT NULL CHECK (split IN ('train', 'test')),
    age            smallint NOT NULL CHECK (age BETWEEN 17 AND 90),
    workclass      text     NOT NULL,
    fnlwgt         integer  NOT NULL CHECK (fnlwgt > 0),
    education      text     NOT NULL,
    education_num  smallint NOT NULL CHECK (education_num BETWEEN 1 AND 16),
    marital_status text     NOT NULL,
    occupation     text     NOT NULL,
    relationship   text     NOT NULL,
    race           text     NOT NULL,
    sex            text     NOT NULL CHECK (sex IN ('Male', 'Female')),
    capital_gain   integer  NOT NULL CHECK (capital_gain >= 0),
    capital_loss   integer  NOT NULL CHECK (capital_loss >= 0),
    hours_per_week smallint NOT NULL CHECK (hours_per_week BETWEEN 1 AND 99),
    native_country text     NOT NULL,
    label          boolean  NOT NULL
);

CREATE TABLE truth.bank (
    row_id      integer PRIMARY KEY REFERENCES raw.bank (raw_id),
    split       text     NOT NULL CHECK (split IN ('train', 'test')),
    age         smallint NOT NULL CHECK (age BETWEEN 18 AND 100),
    job         text     NOT NULL CHECK (job <> 'unknown'),
    marital     text     NOT NULL,
    education   text     NOT NULL CHECK (education <> 'unknown'),
    has_default text     NOT NULL CHECK (has_default IN ('yes', 'no')),
    balance     integer  NOT NULL,
    housing     text     NOT NULL CHECK (housing IN ('yes', 'no')),
    loan        text     NOT NULL CHECK (loan IN ('yes', 'no')),
    contact     text     NOT NULL,
    day         smallint NOT NULL CHECK (day BETWEEN 1 AND 31),
    month       text     NOT NULL CHECK (month IN ('jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec')),
    campaign    smallint NOT NULL CHECK (campaign >= 1),
    pdays       smallint NOT NULL CHECK (pdays >= -1),
    previous    smallint NOT NULL CHECK (previous >= 0),
    poutcome    text     NOT NULL,
    label       boolean  NOT NULL
);

CREATE TABLE dirty.adult (
    version_id integer NOT NULL REFERENCES meta.dataset_version (version_id),
    row_id     integer NOT NULL,
    age smallint, workclass text, fnlwgt integer, education text, education_num smallint,
    marital_status text, occupation text, relationship text, race text, sex text,
    capital_gain integer, capital_loss integer, hours_per_week smallint, native_country text,
    label boolean NOT NULL,
    PRIMARY KEY (version_id, row_id)
);
CREATE TABLE repaired.adult (LIKE dirty.adult INCLUDING ALL);
ALTER TABLE repaired.adult ADD FOREIGN KEY (version_id) REFERENCES meta.dataset_version (version_id);

CREATE TABLE dirty.bank (
    version_id integer NOT NULL REFERENCES meta.dataset_version (version_id),
    row_id     integer NOT NULL,
    age smallint, job text, marital text, education text, has_default text, balance integer,
    housing text, loan text, contact text, day smallint, month text, campaign smallint,
    pdays smallint, previous smallint, poutcome text,
    label boolean NOT NULL,
    PRIMARY KEY (version_id, row_id)
);
CREATE TABLE repaired.bank (LIKE dirty.bank INCLUDING ALL);
ALTER TABLE repaired.bank ADD FOREIGN KEY (version_id) REFERENCES meta.dataset_version (version_id);

-- pandas vs SQL timing of the same repair on the same dirty version
CREATE TABLE meta.engine_benchmark (
    bench_id      serial PRIMARY KEY,
    version_id    integer NOT NULL REFERENCES meta.dataset_version (version_id),
    method        text NOT NULL,
    engine        text NOT NULL CHECK (engine IN ('sql', 'pandas')),
    load_ms       double precision,
    repair_ms     double precision NOT NULL,
    rows_out      integer NOT NULL,
    rows_match_sql integer,
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- EXPLAIN ANALYZE timings with and without an index
CREATE TABLE meta.query_benchmark (
    bench_id     serial PRIMARY KEY,
    query_name   text NOT NULL,
    with_index   boolean NOT NULL,
    plan_node    text,
    median_ms    double precision NOT NULL,
    runs         integer NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE VIEW meta.results AS
SELECT v.dataset,
       COALESCE(v.error_type, 'none') AS error_type,
       COALESCE(v.error_rate, 0)      AS error_rate,
       CASE WHEN v.kind = 'truth' THEN 'clean'
            WHEN v.kind = 'dirty' THEN 'no_repair'
            ELSE c.method END         AS treatment,
       r.model, r.seed, r.n_train, r.f1, r.auc, r.tpr_by_group,
       r.version_id, r.run_id
FROM meta.model_result r
JOIN meta.dataset_version v USING (version_id)
LEFT JOIN meta.cleaning_run c USING (run_id);

-- detection quality per dataset / error type / repair / rate (summed over seeds)
CREATE VIEW meta.detection AS
SELECT v.dataset, v.error_type, c.method, v.error_rate,
       count(*) AS runs,
       sum(c.injected) AS injected, sum(c.flagged) AS flagged, sum(c.true_positives) AS true_pos,
       round(sum(c.true_positives)::numeric / sum(c.injected), 4) AS recall,
       round(sum(c.true_positives)::numeric / nullif(sum(c.flagged), 0), 4) AS precision,
       round(sum(c.repaired_correct)::numeric / sum(c.injected), 4) AS repair_accuracy,
       round(avg(c.elapsed_ms)::numeric, 1) AS avg_ms
FROM meta.cleaning_run c
JOIN meta.dataset_version v ON v.version_id = c.input_version_id
GROUP BY 1, 2, 3, 4;
