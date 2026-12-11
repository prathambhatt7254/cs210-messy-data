# CS210 project - Niketh Raya, Pratham Bhatt
# "How Much Does Messy Data Hurt ML?"
#
# All the pipeline functions live here, the notebook just calls them in order:
#   load_raw -> build_truth -> run_experiments -> benchmark_engines -> benchmark_queries
# Everything (raw data, clean baseline, every dirty/repaired version, the error log,
# cleaning runs, model scores, timings) is stored in PostgreSQL.

import json
import re
import statistics
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
SQL_DIR = PROJECT_DIR / "sql"
DATA_DIR = PROJECT_DIR / "data"

ADULT_RAW_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
                  "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
                  "hours_per_week", "native_country", "income"]
BANK_RAW_COLS = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
                 "contact", "day", "month", "duration", "campaign", "pdays", "previous",
                 "poutcome", "y"]

SPEC = {
    "adult": {
        "num": ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"],
        "cat": ["workclass", "education", "marital_status", "occupation", "relationship",
                "race", "sex", "native_country"],
        "stored": ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
                   "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
                   "hours_per_week", "native_country"],
        "groups": ["sex", "race"],
        "error_types": ["missing", "duplicate", "category", "missing_group"],
    },
    "bank": {
        "num": ["age", "balance", "day", "campaign", "pdays", "previous"],
        "cat": ["job", "marital", "education", "has_default", "housing", "loan", "contact",
                "month", "poutcome"],
        "stored": ["age", "job", "marital", "education", "has_default", "balance", "housing",
                   "loan", "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"],
        "groups": [],
        "error_types": ["missing", "duplicate", "category"],
    },
}

INT_COLS = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week",
            "balance", "day", "campaign", "pdays", "previous"]

# missing_group = missing values that hit women's rows 3x as often as men's (adult only).
# new types go at the end so the random seeds of the old ones don't change
ERROR_TYPES = ["missing", "duplicate", "category", "missing_group"]
MISSING_TYPES = ["missing", "missing_group"]
GROUP_WEIGHT = 3.0
RATES = [0.05, 0.10, 0.20, 0.40]
SEEDS = list(range(10))   # was 5 at the midterm, 5 pairs can't get below p = 0.0625
MODELS = ["logreg", "random_forest"]

REPAIRS = {
    "missing": ["row_deletion", "impute_median_mode"],
    "missing_group": ["row_deletion", "impute_median_mode"],
    "duplicate": ["dedupe"],
    "category": ["trgm_mapping"],
}

DUP_ROW_START = 1000000


def get_dsn():
    dsn = os.environ.get("CS210_PG_DSN")
    env_file = PROJECT_DIR / ".env"
    if not dsn and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("CS210_PG_DSN="):
                dsn = line.split("=", 1)[1].strip()
    if not dsn:
        raise RuntimeError("CS210_PG_DSN is not set (see README.md)")
    return dsn


def connect():
    return psycopg.connect(get_dsn(), autocommit=True)


def run_sql_file(conn, filename):
    sql = (SQL_DIR / filename).read_text()
    conn.execute(sql)


def query_df(conn, sql, params=None):
    cur = conn.cursor()
    cur.execute(sql, params)
    columns = [d.name for d in cur.description]
    rows = cur.fetchall()
    cur.close()
    return pd.DataFrame(rows, columns=columns)


def scalar(conn, sql, params=None):
    return conn.execute(sql, params).fetchone()[0]


def copy_rows(conn, table, columns, rows):
    column_list = ", ".join('"' + c + '"' for c in columns)
    cur = conn.cursor()
    with cur.copy("COPY " + table + " (" + column_list + ") FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)
    cur.close()


def load_raw(conn):
    adult_train = pd.read_csv(DATA_DIR / "adult" / "adult.data", header=None,
                              names=ADULT_RAW_COLS, dtype=str, keep_default_na=False)
    adult_test = pd.read_csv(DATA_DIR / "adult" / "adult.test", header=None,
                             names=ADULT_RAW_COLS, dtype=str, keep_default_na=False, skiprows=1)
    bank = pd.read_csv(DATA_DIR / "bank" / "bank-full.csv", sep=";",
                       dtype=str, keep_default_na=False)
    assert list(bank.columns) == BANK_RAW_COLS

    conn.execute("TRUNCATE raw.adult, raw.bank RESTART IDENTITY CASCADE")

    adult_rows = []
    for row in adult_train.itertuples(index=False):
        adult_rows.append(("adult.data",) + tuple(row))
    for row in adult_test.itertuples(index=False):
        adult_rows.append(("adult.test",) + tuple(row))
    copy_rows(conn, "raw.adult", ["source_file"] + ADULT_RAW_COLS, adult_rows)

    bank_rows = [tuple(row) for row in bank.itertuples(index=False)]
    copy_rows(conn, "raw.bank", BANK_RAW_COLS, bank_rows)

    return {"adult.data": len(adult_train), "adult.test": len(adult_test),
            "bank-full.csv": len(bank)}


def build_truth(conn):
    run_sql_file(conn, "baseline.sql")

    conn.execute("TRUNCATE meta.category_domain")
    for ds in SPEC:
        for col in SPEC[ds]["cat"]:
            sql = ("INSERT INTO meta.category_domain SELECT DISTINCT %s::text, %s::text, " + col +
                   " FROM truth." + ds + " WHERE split = 'train'")
            conn.execute(sql, (ds, col))

    truth_versions = {}
    for ds in SPEC:
        n_rows = scalar(conn, "SELECT count(*) FROM truth." + ds + " WHERE split = 'train'")
        version_id = scalar(conn, "INSERT INTO meta.dataset_version (dataset, kind, n_rows) "
                                  "VALUES (%s, 'truth', %s) RETURNING version_id", (ds, n_rows))
        truth_versions[ds] = version_id
    return truth_versions


def reset_experiments(conn):
    conn.execute("TRUNCATE meta.model_result, meta.cleaning_run, meta.error_injection, "
                 "meta.engine_benchmark, meta.query_benchmark, "
                 "dirty.adult, dirty.bank, repaired.adult, repaired.bank")
    conn.execute("DELETE FROM meta.dataset_version WHERE kind <> 'truth'")


def load_table(conn, ds, schema, version_id=None, split=None):
    columns = ["row_id"] + SPEC[ds]["stored"] + ["label"]
    sql = "SELECT " + ", ".join(columns) + " FROM " + schema + "." + ds
    if schema == "truth":
        df = query_df(conn, sql + " WHERE split = %s ORDER BY row_id", (split,))
    else:
        df = query_df(conn, sql + " WHERE version_id = %s ORDER BY row_id", (version_id,))

    for col in SPEC[ds]["stored"]:
        if col in INT_COLS:
            df[col] = pd.to_numeric(df[col]).astype(float)
    df["label"] = df["label"].astype(bool)
    return df


def corrupt_category(value, valid_values, rng):
    variants = ["case", "separator", "typo", "whitespace"]
    for attempt in range(20):
        variant = variants[rng.integers(len(variants))]

        if variant == "case":
            if value != value.lower():
                new_value = value.lower()
            else:
                new_value = value.title()
        elif variant == "separator":
            if "-" in value:
                new_value = value.replace("-", " ")
            elif "." in value:
                new_value = value.replace(".", "")
            else:
                continue
        elif variant == "typo":
            if len(value) < 4:
                continue
            pos = int(rng.integers(1, len(value) - 1))
            new_value = value[:pos] + value[pos + 1:]
        else:
            new_value = value + " "

        if new_value != value and new_value not in valid_values:
            return new_value, variant

    return value.upper() + "_", "fallback"


def inject_missing(df, picked, ds, rng):
    features = SPEC[ds]["num"] + SPEC[ds]["cat"]
    log = []
    for i in picked:
        col = features[rng.integers(len(features))]
        j = df.columns.get_loc(col)
        original = df.iat[i, j]
        if col in INT_COLS:
            df.iat[i, j] = np.nan
            original_text = str(int(original))
        else:
            df.iat[i, j] = None
            original_text = str(original)
        row_id = int(df.iat[i, 0])
        log.append((row_id, row_id, col, "missing", original_text, None))
    return df, log


def inject_duplicates(df, picked):
    k = len(picked)
    copies = df.iloc[picked].copy()
    new_ids = DUP_ROW_START + np.arange(k)
    log = []
    for source_id, new_id in zip(copies["row_id"].tolist(), new_ids.tolist()):
        log.append((int(new_id), int(source_id), None, "duplicate", None, None))
    copies["row_id"] = new_ids
    df = pd.concat([df, copies], ignore_index=True)
    return df, log


def inject_categories(df, picked, ds, rng, valid_values):
    cat_cols = SPEC[ds]["cat"]
    log = []
    for i in picked:
        col = cat_cols[rng.integers(len(cat_cols))]
        j = df.columns.get_loc(col)
        original = df.iat[i, j]
        new_value, variant = corrupt_category(original, valid_values[col], rng)
        df.iat[i, j] = new_value
        row_id = int(df.iat[i, 0])
        log.append((row_id, row_id, col, "category", original, new_value))
    return df, log


def inject(truth_train, ds, error_type, rate, seed, valid_values):
    dataset_number = list(SPEC).index(ds)
    error_number = ERROR_TYPES.index(error_type)
    rng = np.random.default_rng([seed, error_number, int(rate * 100), dataset_number])

    df = truth_train.copy()
    n = len(df)
    k = int(round(rate * n))
    if error_type == "missing_group":
        # same number of bad rows, but a woman's row is GROUP_WEIGHT times as likely to be picked
        weights = np.where(df["sex"].to_numpy() == "Female", GROUP_WEIGHT, 1.0)
        picked = np.sort(rng.choice(n, size=k, replace=False, p=weights / weights.sum()))
    else:
        picked = np.sort(rng.choice(n, size=k, replace=False))

    if error_type in MISSING_TYPES:
        return inject_missing(df, picked, ds, rng)
    elif error_type == "duplicate":
        return inject_duplicates(df, picked)
    elif error_type == "category":
        return inject_categories(df, picked, ds, rng, valid_values)
    else:
        raise ValueError("unknown error type: " + error_type)


def fix_value(value, col):
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if col in INT_COLS:
        return int(value)
    return value


def store_version(conn, ds, schema, df, version_id):
    stored = SPEC[ds]["stored"]
    rows = []
    for record in df.to_dict("records"):
        row = [version_id, int(record["row_id"])]
        for col in stored:
            row.append(fix_value(record[col], col))
        row.append(bool(record["label"]))
        rows.append(row)
    copy_rows(conn, schema + "." + ds, ["version_id", "row_id"] + stored + ["label"], rows)


def create_dirty_versions(conn, ds, truth_version_id, log=print):
    truth_train = load_table(conn, ds, "truth", split="train")
    valid_values = {}
    for col in SPEC[ds]["cat"]:
        valid_values[col] = set(truth_train[col].unique())

    dirty_ids = []
    for error_type in SPEC[ds]["error_types"]:
        for rate in RATES:
            for seed in SEEDS:
                dirty, changes = inject(truth_train, ds, error_type, rate, seed, valid_values)
                with conn.transaction():
                    version_id = scalar(conn,
                        "INSERT INTO meta.dataset_version (dataset, kind, parent_version_id, "
                        "error_type, error_rate, seed, n_rows) "
                        "VALUES (%s, 'dirty', %s, %s, %s, %s, %s) RETURNING version_id",
                        (ds, truth_version_id, error_type, rate, seed, len(dirty)))
                    store_version(conn, ds, "dirty", dirty, version_id)
                    log_rows = []
                    for change in changes:
                        log_rows.append((version_id,) + change)
                    copy_rows(conn, "meta.error_injection",
                              ["version_id", "row_id", "source_row_id", "column_name",
                               "error_type", "original_value", "dirty_value"], log_rows)
                dirty_ids.append(version_id)
        log("  " + ds + ": injected " + error_type + " at " + str(len(RATES)) + " rates x "
            + str(len(SEEDS)) + " seeds")
    return dirty_ids


def any_null(columns, prefix=""):
    parts = []
    for col in columns:
        parts.append(prefix + col + " IS NULL")
    return "(" + " OR ".join(parts) + ")"


def repair_missing(conn, ds, dirty_id, new_id, method):
    features = SPEC[ds]["num"] + SPEC[ds]["cat"]
    cols = ", ".join(SPEC[ds]["stored"])
    params = {"v": dirty_id, "new": new_id}

    flagged = scalar(conn, "SELECT count(*) FROM dirty." + ds + " WHERE version_id = %(v)s AND "
                     + any_null(features), params)
    true_pos = scalar(conn,
        "SELECT count(*) FROM dirty." + ds + " d "
        "JOIN (SELECT DISTINCT row_id FROM meta.error_injection WHERE version_id = %(v)s) e "
        "USING (row_id) WHERE d.version_id = %(v)s AND " + any_null(features, "d."), params)

    if method == "row_deletion":
        conn.execute("INSERT INTO repaired." + ds + " (version_id, row_id, " + cols + ", label) "
                     "SELECT %(new)s, row_id, " + cols + ", label FROM dirty." + ds + " "
                     "WHERE version_id = %(v)s AND NOT " + any_null(features), params)
    elif method == "impute_median_mode":
        stats = []
        for col in SPEC[ds]["num"]:
            stats.append("round(percentile_cont(0.5) WITHIN GROUP (ORDER BY " + col + ")) AS " + col)
        for col in SPEC[ds]["cat"]:
            stats.append("mode() WITHIN GROUP (ORDER BY " + col + ") AS " + col)
        fills = []
        for col in SPEC[ds]["stored"]:
            if col in features:
                fills.append("COALESCE(d." + col + ", s." + col + ")")
            else:
                fills.append("d." + col)
        conn.execute("WITH s AS (SELECT " + ", ".join(stats) + " FROM dirty." + ds +
                     " WHERE version_id = %(v)s) "
                     "INSERT INTO repaired." + ds + " (version_id, row_id, " + cols + ", label) "
                     "SELECT %(new)s, d.row_id, " + ", ".join(fills) + ", d.label "
                     "FROM dirty." + ds + " d CROSS JOIN s WHERE d.version_id = %(v)s", params)
    else:
        raise ValueError("unknown method: " + method)
    return flagged, true_pos


def repair_duplicates(conn, ds, dirty_id, new_id):
    cols = ", ".join(SPEC[ds]["stored"])
    params = {"v": dirty_id, "new": new_id}

    ranked = ("SELECT *, row_number() OVER (PARTITION BY " + cols + ", label ORDER BY row_id) "
              "AS rn FROM dirty." + ds + " WHERE version_id = %(v)s")

    flagged = scalar(conn, "SELECT count(*) FROM (" + ranked + ") t WHERE rn > 1", params)
    true_pos = scalar(conn, "SELECT count(*) FROM (" + ranked + ") t JOIN meta.error_injection e "
                      "ON e.version_id = %(v)s AND e.row_id = t.row_id WHERE rn > 1", params)
    conn.execute("INSERT INTO repaired." + ds + " (version_id, row_id, " + cols + ", label) "
                 "SELECT %(new)s, row_id, " + cols + ", label FROM (" + ranked + ") t "
                 "WHERE rn = 1", params)
    return flagged, true_pos


def repair_categories(conn, ds, dirty_id, new_id):
    cat_cols = SPEC[ds]["cat"]
    cols = ", ".join(SPEC[ds]["stored"])
    params = {"v": dirty_id, "new": new_id}
    v = str(int(dirty_id))

    parts = []
    for col in cat_cols:
        parts.append("SELECT row_id, '" + col + "' AS column_name, " + col + " AS value "
                     "FROM dirty." + ds + " d WHERE version_id = " + v + " AND NOT EXISTS ("
                     "SELECT 1 FROM meta.category_domain m WHERE m.dataset = '" + ds + "' "
                     "AND m.column_name = '" + col + "' AND m.value = d." + col + ")")
    conn.execute("CREATE TEMP TABLE bad_cells ON COMMIT DROP AS " + " UNION ALL ".join(parts))
    flagged = scalar(conn, "SELECT count(*) FROM bad_cells")
    true_pos = scalar(conn, "SELECT count(*) FROM bad_cells b JOIN meta.error_injection e "
                      "ON e.version_id = %(v)s AND e.row_id = b.row_id "
                      "AND e.column_name = b.column_name", params)

    conn.execute("CREATE TEMP TABLE value_map ON COMMIT DROP AS "
                 "SELECT b.column_name, b.value AS dirty_value, best.value AS clean_value, best.sim "
                 "FROM (SELECT DISTINCT column_name, value FROM bad_cells) b "
                 "CROSS JOIN LATERAL ("
                 "SELECT m.value, similarity(m.value, b.value) AS sim FROM meta.category_domain m "
                 "WHERE m.dataset = '" + ds + "' AND m.column_name = b.column_name "
                 "ORDER BY similarity(m.value, b.value) DESC, m.value LIMIT 1) best")

    joins = ""
    fills = []
    for col in cat_cols:
        joins += (" LEFT JOIN value_map m_" + col + " ON m_" + col + ".column_name = '" + col +
                  "' AND m_" + col + ".dirty_value = d." + col)
    for col in SPEC[ds]["stored"]:
        if col in cat_cols:
            fills.append("COALESCE(m_" + col + ".clean_value, d." + col + ")")
        else:
            fills.append("d." + col)
    conn.execute("INSERT INTO repaired." + ds + " (version_id, row_id, " + cols + ", label) "
                 "SELECT %(new)s, d.row_id, " + ", ".join(fills) + ", d.label "
                 "FROM dirty." + ds + " d" + joins + " WHERE d.version_id = %(v)s", params)

    correct = scalar(conn, "SELECT count(*) FROM meta.error_injection e "
                     "JOIN value_map m ON m.column_name = e.column_name "
                     "AND m.dirty_value = e.dirty_value "
                     "WHERE e.version_id = %(v)s AND m.clean_value = e.original_value", params)
    return flagged, true_pos, correct


def detect_and_repair(conn, ds, dirty_id, method):
    error_type, rate, seed = conn.execute(
        "SELECT error_type, error_rate, seed FROM meta.dataset_version WHERE version_id = %s",
        (dirty_id,)).fetchone()
    injected = scalar(conn, "SELECT count(*) FROM meta.error_injection WHERE version_id = %s",
                      (dirty_id,))

    with conn.transaction():
        new_id = scalar(conn, "INSERT INTO meta.dataset_version (dataset, kind, parent_version_id, "
                        "error_type, error_rate, seed) VALUES (%s, 'repaired', %s, %s, %s, %s) "
                        "RETURNING version_id", (ds, dirty_id, error_type, rate, seed))

        correct = None
        start = time.perf_counter()
        if error_type in MISSING_TYPES:
            flagged, true_pos = repair_missing(conn, ds, dirty_id, new_id, method)
        elif error_type == "duplicate":
            flagged, true_pos = repair_duplicates(conn, ds, dirty_id, new_id)
        elif error_type == "category":
            flagged, true_pos, correct = repair_categories(conn, ds, dirty_id, new_id)
        else:
            raise ValueError("unknown error type: " + error_type)
        elapsed_ms = (time.perf_counter() - start) * 1000

        rows_in = scalar(conn, "SELECT count(*) FROM dirty." + ds + " WHERE version_id = %s",
                         (dirty_id,))
        rows_out = scalar(conn, "SELECT count(*) FROM repaired." + ds + " WHERE version_id = %s",
                          (new_id,))
        conn.execute("UPDATE meta.dataset_version SET n_rows = %s WHERE version_id = %s",
                     (rows_out, new_id))
        run_id = scalar(conn,
            "INSERT INTO meta.cleaning_run (input_version_id, output_version_id, method, engine, "
            "rows_in, rows_out, flagged, injected, true_positives, repaired_correct, elapsed_ms) "
            "VALUES (%s, %s, %s, 'sql', %s, %s, %s, %s, %s, %s, %s) RETURNING run_id",
            (dirty_id, new_id, method, rows_in, rows_out, flagged, injected, true_pos,
             correct, elapsed_ms))
    return run_id


def make_model(name, ds, seed):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), SPEC[ds]["num"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), SPEC[ds]["cat"]),
    ])
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000)
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
    else:
        raise ValueError("unknown model: " + name)
    return Pipeline([("pre", preprocess), ("clf", clf)])


def score(model, test, ds):
    features = SPEC[ds]["num"] + SPEC[ds]["cat"]
    y = test["label"].to_numpy()
    prob = model.predict_proba(test[features])[:, 1]
    pred = prob >= 0.5

    result = {"f1": float(f1_score(y, pred)), "auc": float(roc_auc_score(y, prob)), "tpr": None}

    if SPEC[ds]["groups"]:
        tpr = {}
        for group_col in SPEC[ds]["groups"]:
            tpr[group_col] = {}
            for group in sorted(test[group_col].unique()):
                positives = (test[group_col] == group).to_numpy() & y
                if positives.any():
                    tpr[group_col][str(group)] = float(pred[positives].mean())
        result["tpr"] = tpr
    return result


def fit_and_record(conn, ds, train, test, version_id, run_id, model_name, seed):
    features = SPEC[ds]["num"] + SPEC[ds]["cat"]
    model = make_model(model_name, ds, seed)
    model.fit(train[features], train["label"])
    s = score(model, test, ds)

    tpr_json = None
    if s["tpr"] is not None:
        tpr_json = json.dumps(s["tpr"])
    conn.execute("INSERT INTO meta.model_result (version_id, run_id, model, seed, n_train, f1, auc, "
                 "tpr_by_group) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                 (version_id, run_id, model_name, seed, len(train), s["f1"], s["auc"], tpr_json))
    return s


def run_experiments(conn, truth_versions, log=print):
    for ds in truth_versions:
        start = time.perf_counter()
        truth_id = truth_versions[ds]
        test = load_table(conn, ds, "truth", split="test")
        train = load_table(conn, ds, "truth", split="train")

        for seed in SEEDS:
            for model_name in MODELS:
                fit_and_record(conn, ds, train, test, truth_id, None, model_name, seed)
        log(ds + ": clean baseline done")

        dirty_ids = create_dirty_versions(conn, ds, truth_id, log=log)
        for dirty_id in dirty_ids:
            error_type, seed = conn.execute("SELECT error_type, seed FROM meta.dataset_version "
                                            "WHERE version_id = %s", (dirty_id,)).fetchone()

            if error_type not in MISSING_TYPES:   # sklearn can't train on NULLs
                dirty = load_table(conn, ds, "dirty", version_id=dirty_id)
                for model_name in MODELS:
                    fit_and_record(conn, ds, dirty, test, dirty_id, None, model_name, seed)

            for method in REPAIRS[error_type]:
                run_id = detect_and_repair(conn, ds, dirty_id, method)
                fixed_id = scalar(conn, "SELECT output_version_id FROM meta.cleaning_run "
                                        "WHERE run_id = %s", (run_id,))
                fixed = load_table(conn, ds, "repaired", version_id=fixed_id)
                for model_name in MODELS:
                    fit_and_record(conn, ds, fixed, test, fixed_id, run_id, model_name, seed)

        log(ds + ": all versions done in " + str(round(time.perf_counter() - start)) + "s")


# ---------------------------------------------------------------------------
# pandas versions of the same repairs (to compare against the SQL ones)
# ---------------------------------------------------------------------------

def trigrams(text):
    # same idea as pg_trgm: lowercase, split into words of letters/digits,
    # pad each word with 2 spaces in front and 1 behind, take every 3-char window
    grams = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        padded = "  " + word + " "
        for i in range(len(padded) - 2):
            grams.add(padded[i:i + 3])
    return grams


def trgm_similarity(a, b):
    ga, gb = trigrams(a), trigrams(b)
    if not ga and not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def pandas_repair(df, ds, method, domain):
    features = SPEC[ds]["num"] + SPEC[ds]["cat"]
    df = df.sort_values("row_id").reset_index(drop=True)

    if method == "row_deletion":
        return df.dropna(subset=features)

    if method == "impute_median_mode":
        out = df.copy()
        for col in SPEC[ds]["num"]:
            out[col] = out[col].fillna(float(np.rint(out[col].median())))
        for col in SPEC[ds]["cat"]:
            out[col] = out[col].fillna(sorted(out[col].dropna().mode())[0])
        return out

    if method == "dedupe":
        return df.drop_duplicates(subset=SPEC[ds]["stored"] + ["label"], keep="first")

    if method == "trgm_mapping":
        out = df.copy()
        for col in SPEC[ds]["cat"]:
            valid = sorted(domain[col])
            bad = set(out[col].dropna().unique()) - set(valid)
            mapping = {}
            for value in bad:
                # highest similarity wins, ties go to the alphabetically first value (like the SQL)
                # (max() keeps the first one it sees, and valid is sorted)
                mapping[value] = max(valid, key=lambda v: trgm_similarity(v, value))
            out[col] = out[col].replace(mapping)
        return out

    raise ValueError("unknown method: " + method)


def same_rows(a, b, ds):
    # how many rows of a also appear (same row_id, same values) in b
    cols = ["row_id"] + SPEC[ds]["stored"] + ["label"]
    a = a[cols].copy()
    b = b[cols].copy()
    for frame in (a, b):
        for col in SPEC[ds]["cat"]:
            frame[col] = frame[col].fillna("<NULL>")
        for col in SPEC[ds]["num"]:
            frame[col] = frame[col].fillna(-999999.0)
    return len(a.merge(b, on=cols, how="inner"))


def sql_repair_statements(ds, dirty_id, method):
    """The same detection + repair SQL as the repair_* functions, but writing into a temp
    table and without the extra queries that check results against the error log.
    Used only to time the SQL fairly against pandas."""
    features = SPEC[ds]["num"] + SPEC[ds]["cat"]
    cols = ", ".join(SPEC[ds]["stored"])
    v = str(int(dirty_id))
    src = "FROM dirty." + ds + " d WHERE d.version_id = " + v
    if method == "row_deletion":
        return ["CREATE TEMP TABLE bench_out AS SELECT d.row_id, " + cols + ", d.label " + src +
                " AND NOT " + any_null(features, "d.")]
    if method == "impute_median_mode":
        stats = ["round(percentile_cont(0.5) WITHIN GROUP (ORDER BY " + c + ")) AS " + c for c in SPEC[ds]["num"]]
        stats += ["mode() WITHIN GROUP (ORDER BY " + c + ") AS " + c for c in SPEC[ds]["cat"]]
        fills = ["COALESCE(d." + c + ", s." + c + ") AS " + c if c in features else "d." + c for c in SPEC[ds]["stored"]]
        return ["CREATE TEMP TABLE bench_out AS WITH s AS (SELECT " + ", ".join(stats) + " FROM dirty." + ds +
                " WHERE version_id = " + v + ") SELECT d.row_id, " + ", ".join(fills) + ", d.label " +
                "FROM dirty." + ds + " d CROSS JOIN s WHERE d.version_id = " + v]
    if method == "dedupe":
        return ["CREATE TEMP TABLE bench_out AS SELECT row_id, " + cols + ", label FROM (SELECT *, row_number() "
                "OVER (PARTITION BY " + cols + ", label ORDER BY row_id) AS rn FROM dirty." + ds +
                " WHERE version_id = " + v + ") t WHERE rn = 1"]
    if method == "trgm_mapping":
        cat_cols = SPEC[ds]["cat"]
        parts = []
        for col in cat_cols:
            parts.append("SELECT row_id, '" + col + "' AS column_name, " + col + " AS value " + src +
                         " AND NOT EXISTS (SELECT 1 FROM meta.category_domain m WHERE m.dataset = '" + ds +
                         "' AND m.column_name = '" + col + "' AND m.value = d." + col + ")")
        joins = ""
        for col in cat_cols:
            joins += (" LEFT JOIN bench_map m_" + col + " ON m_" + col + ".column_name = '" + col +
                      "' AND m_" + col + ".dirty_value = d." + col)
        fills = ["COALESCE(m_" + c + ".clean_value, d." + c + ") AS " + c if c in cat_cols else "d." + c
                 for c in SPEC[ds]["stored"]]
        return ["CREATE TEMP TABLE bench_bad AS " + " UNION ALL ".join(parts),
                "CREATE TEMP TABLE bench_map AS SELECT b.column_name, b.value AS dirty_value, best.value AS clean_value "
                "FROM (SELECT DISTINCT column_name, value FROM bench_bad) b CROSS JOIN LATERAL ("
                "SELECT m.value FROM meta.category_domain m WHERE m.dataset = '" + ds + "' AND m.column_name = b.column_name "
                "ORDER BY similarity(m.value, b.value) DESC, m.value LIMIT 1) best",
                "CREATE TEMP TABLE bench_out AS SELECT d.row_id, " + ", ".join(fills) + ", d.label " +
                "FROM dirty." + ds + " d" + joins + " WHERE d.version_id = " + v]
    raise ValueError("unknown method: " + method)


def time_sql_repair(conn, ds, dirty_id, method):
    with conn.transaction(force_rollback=True):   # temp tables are thrown away afterwards
        start = time.perf_counter()
        for stmt in sql_repair_statements(ds, dirty_id, method):
            conn.execute(stmt)
        elapsed = (time.perf_counter() - start) * 1000
        rows = scalar(conn, "SELECT count(*) FROM bench_out")
    return elapsed, rows


def benchmark_engines(conn, seeds=(0, 1, 2), log=print):
    """Run each repair in pandas and in SQL on the same dirty versions, time both, and check the
    pandas output has exactly the same rows as what the SQL repair wrote to the repaired schema."""
    for ds in SPEC:
        domain = {}
        for col in SPEC[ds]["cat"]:
            domain[col] = set(query_df(conn, "SELECT value FROM meta.category_domain WHERE dataset = %s "
                                       "AND column_name = %s", (ds, col))["value"])
        runs = query_df(conn, """
            SELECT c.input_version_id, c.output_version_id, c.method
            FROM meta.cleaning_run c JOIN meta.dataset_version v ON v.version_id = c.input_version_id
            WHERE v.dataset = %s AND v.seed = ANY(%s) ORDER BY c.run_id""", (ds, list(seeds)))
        for r in runs.itertuples(index=False):
            vid = int(r.input_version_id)
            sql_ms, sql_rows = time_sql_repair(conn, ds, vid, r.method)

            t0 = time.perf_counter()
            dirty = load_table(conn, ds, "dirty", version_id=vid)
            load_ms = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            fixed = pandas_repair(dirty, ds, r.method, domain)
            repair_ms = (time.perf_counter() - t0) * 1000

            sql_out = load_table(conn, ds, "repaired", version_id=int(r.output_version_id))
            match = same_rows(fixed, sql_out, ds)

            conn.execute("INSERT INTO meta.engine_benchmark (version_id, method, engine, load_ms, repair_ms, "
                         "rows_out, rows_match_sql) VALUES (%s, %s, 'sql', NULL, %s, %s, %s), "
                         "(%s, %s, 'pandas', %s, %s, %s, %s)",
                         (vid, r.method, sql_ms, int(sql_rows), int(sql_rows),
                          vid, r.method, load_ms, repair_ms, len(fixed), match))
        log(ds + ": pandas vs SQL benchmark done (" + str(len(runs)) + " runs)")


# ---------------------------------------------------------------------------
# EXPLAIN ANALYZE with and without indexes
# ---------------------------------------------------------------------------

def explain_ms(conn, sql, runs=7):
    times = []
    node = None
    for _ in range(runs):
        plan = conn.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + sql).fetchone()[0][0]
        times.append(plan["Execution Time"])
        top = plan["Plan"]
        while top.get("Plans") and top["Node Type"] in ("Aggregate", "Gather", "Finalize Aggregate",
                                                         "Partial Aggregate", "Gather Merge"):
            top = top["Plans"][0]
        node = top["Node Type"]
    return statistics.median(times), node


def benchmark_queries(conn, runs=7, log=print):
    vid = scalar(conn, "SELECT version_id FROM meta.dataset_version WHERE dataset = 'adult' AND kind = 'dirty' "
                       "AND error_type = 'category' AND error_rate = 0.20 AND seed = 0")
    results = []

    # 1) load one dirty version. dirty.adult has a primary key on (version_id, row_id)
    q = "SELECT * FROM {t} WHERE version_id = " + str(vid)
    conn.execute("DROP TABLE IF EXISTS public.dirty_adult_noindex")
    conn.execute("CREATE TABLE public.dirty_adult_noindex AS SELECT * FROM dirty.adult")
    conn.execute("ANALYZE public.dirty_adult_noindex")
    conn.execute("ANALYZE dirty.adult")
    results.append(("load one dirty version", False) + explain_ms(conn, q.format(t="public.dirty_adult_noindex"), runs))
    results.append(("load one dirty version", True) + explain_ms(conn, q.format(t="dirty.adult"), runs))
    conn.execute("DROP TABLE public.dirty_adult_noindex")

    # 2) look up the error log of one version (used for every true-positive count)
    q = "SELECT count(*) FROM meta.error_injection WHERE version_id = " + str(vid)
    conn.execute("DROP INDEX IF EXISTS meta.error_injection_version_id_idx")
    conn.execute("ANALYZE meta.error_injection")
    results.append(("error log for one version", False) + explain_ms(conn, q, runs))
    conn.execute("CREATE INDEX error_injection_version_id_idx ON meta.error_injection (version_id)")
    conn.execute("ANALYZE meta.error_injection")
    results.append(("error log for one version", True) + explain_ms(conn, q, runs))

    # 3) follow one row across all versions. the PK starts with version_id so it can't help here
    q = "SELECT version_id, workclass, occupation FROM dirty.adult WHERE row_id = 100"
    results.append(("one row across all versions", False) + explain_ms(conn, q, runs))
    conn.execute("CREATE INDEX dirty_adult_row_id_idx ON dirty.adult (row_id)")
    conn.execute("ANALYZE dirty.adult")
    results.append(("one row across all versions", True) + explain_ms(conn, q, runs))
    conn.execute("DROP INDEX dirty.dirty_adult_row_id_idx")

    for name, with_index, ms, node in results:
        conn.execute("INSERT INTO meta.query_benchmark (query_name, with_index, plan_node, median_ms, runs) "
                     "VALUES (%s, %s, %s, %s, %s)", (name, with_index, node, ms, runs))
    log("query benchmark done")


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running_max
    return adjusted
