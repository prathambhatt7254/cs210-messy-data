# How Much Does Messy Data Hurt ML?
CS 210 Data Management for Data Science, Fall 2026, final project.
Niketh Raya and Pratham Bhatt.

We take two clean datasets, put known errors into the training data (missing values, duplicate rows,
inconsistent category names), find and fix them with SQL in PostgreSQL, and check whether the fix actually
changes model scores. Every data version, every injected error, every cleaning run and every model score is
stored in PostgreSQL and linked by IDs, so any number in the report can be traced back to the exact data that produced it.

## What's in this folder

| Path | What it is |
|---|---|
| `notebooks/final_project.ipynb` | **Main notebook.** Runs everything and makes every table and figure in the report |
| `src/messy.py` | All the pipeline code (loading, baseline, error injection, SQL repairs, pandas repairs, models, benchmarks) |
| `src/run_all.py` | Same pipeline from the command line, no plots |
| `sql/schema.sql` | Creates the 5 schemas, all tables, constraints, foreign keys and views |
| `sql/baseline.sql` | Builds the clean baseline (`truth` schema) from the raw tables |
| `data/` | The raw UCI files (see below) |
| `results/` | CSVs and figures written by the notebook |
| `notebooks/midterm_pipeline.ipynb` | Our interim notebook, kept for reference |
| `report.pdf` | Final report |

## Requirements
- Python 3.10+ (we used 3.13) and the packages in `requirements.txt`
- PostgreSQL 16 with the `pg_trgm` extension (it ships with the standard Postgres and the official docker image)
- About 4 GB free disk for the database (it stores every data version)

```
pip install -r requirements.txt
```

## 1. Get the data
Both datasets are public, from the UCI Machine Learning Repository:
- Adult: https://archive.ics.uci.edu/dataset/2/adult — put `adult.data` and `adult.test` in `data/adult/`
- Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing — the download has `bank.zip` inside it; unzip that and put `bank-full.csv` in `data/bank/`

The files are small (about 10 MB total) so they are also included in this folder already.

## 2. Start PostgreSQL
Easiest way is docker:
```
docker run -d --name cs210-pg -e POSTGRES_USER=cs210 -e POSTGRES_PASSWORD=<pick_a_password> \
    -e POSTGRES_DB=messydata -p 127.0.0.1:5433:5432 postgres:16
```
A normal local PostgreSQL 16 install works too, just make an empty database for it.

Then copy `.env.example` to `.env` and put your password in it:
```
CS210_PG_DSN=postgresql://cs210:<your_password>@localhost:5433/messydata
```
(`.env` is in `.gitignore`, no credentials are committed. You can also set `CS210_PG_DSN` as an environment variable instead.)

## 3. Run it
```
cd notebooks
jupyter notebook final_project.ipynb
```
and run all cells. On an empty database the first code section runs the whole pipeline
(about 90 minutes on a 2-core machine, faster with more cores; almost all of it is the random forests). If the database already has results it skips that
and only redraws the tables and plots from PostgreSQL. To force a full rerun set `RUN_PIPELINE = True`.

Or from the command line (no plots):
```
python src/run_all.py
```

Everything is seeded, so a rerun gives the same injected errors and the same model scores
(timings will differ by machine). 

## Database design
Five schemas, so raw data, clean data, corrupted data, repaired data and experiment tracking never mix: 

| Schema | Tables | Purpose |
|---|---|---|
| `raw` | `adult`, `bank` | Files exactly as downloaded, every column stored as text |
| `truth` | `adult`, `bank` | Clean typed baseline with `NOT NULL` and `CHECK` constraints, has the train/test split |
| `dirty` | `adult`, `bank` | Every corrupted training version, keyed by `(version_id, row_id)`, no constraints so errors fit |
| `repaired` | `adult`, `bank` | Every repaired version, same layout as `dirty` |
| `meta` | `dataset_version`, `error_injection`, `category_domain`, `cleaning_run`, `model_result`, `engine_benchmark`, `query_benchmark`, views `results`, `detection` | Tracks how every version was made and what it scored |

How the tracking tables link:
- `dataset_version` has one row per data version (truth, dirty or repaired), with `parent_version_id` pointing at the version it came from.
- `error_injection` logs each injected error (row, column, original value, dirty value) for a dirty version.
- `cleaning_run` links an input (dirty) version to the output (repaired) version, with detection counts checked against the log.
- `model_result` links a score to the version it was trained on and the cleaning run (if any).
- `truth.*.row_id` is a foreign key to `raw.*.raw_id`, so any clean row can be traced back to the original file line.

Representative queries (all in the notebook): detection precision/recall per error type (`meta.detection` view),
trigram mapping with `CROSS JOIN LATERAL` + `similarity()`, duplicate detection with `row_number() OVER (PARTITION BY ...)`,
anti-joins against the valid category list, median/mode imputation with `percentile_cont` / `mode()`,
the stratified 80/20 split with window functions, and `EXPLAIN ANALYZE` comparisons with and without indexes.

