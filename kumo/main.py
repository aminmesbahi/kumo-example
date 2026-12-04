"""Kumo Engine service.

Bridges PostgreSQL and Kumo Engine, which only reads local files / cloud /
warehouse connectors (there is no PostgreSQL connector):

    1. Read `users` and `orders` from PostgreSQL.
    2. Export them to CSV in a scratch directory.
    3. Build a graph, train a temporal GNN, and predict the probability that
       each user places an order in the next N days.
    4. Write the predictions back to the `predictions` table in PostgreSQL.

Exits 0 on success and non-zero on failure so `docker compose` can gate the
.NET consumer on `service_completed_successfully`.
"""

import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
import psycopg

import classic_ml

from kumo.engine import (
    Edge,
    FileConnector,
    Graph,
    PredictiveQuery,
    Table,
    Trainer,
    configure,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("kumo-service")

# --- configuration ----------------------------------------------------------
PGHOST = os.environ.get("PGHOST", "postgres")
PGPORT = int(os.environ.get("PGPORT", "5432"))
PGUSER = os.environ.get("PGUSER", "kumo")
PGPASSWORD = os.environ.get("PGPASSWORD", "kumo")
PGDATABASE = os.environ.get("PGDATABASE", "kumo_example")

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
SCRATCH_DIR = Path(os.environ.get("SCRATCH_DIR", "/app/scratch"))
PREDICT_WINDOW_DAYS = int(os.environ.get("PREDICT_WINDOW_DAYS", "30"))
ACCELERATOR = os.environ.get("ACCELERATOR", "cpu")

# The Kumo *modeling* code is the 10 statements below (graph -> query -> train
# -> predict). That is all you write: Kumo derives the features, temporal
# correctness, and sampling for you. Classic ML hand-builds ~100x that.
KUMO_LOC = 10


def pg_dsn() -> str:
    return (
        f"host={PGHOST} port={PGPORT} dbname={PGDATABASE} "
        f"user={PGUSER} password={PGPASSWORD}"
    )


def read_table(conn, sql: str) -> pd.DataFrame:
    """Run a query and return the rows as a DataFrame (column names preserved)."""
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [d.name for d in cur.description]
    return pd.DataFrame(rows, columns=cols)


def export_tables() -> str:
    """Read Postgres -> safe typed CSVs. Returns the prediction anchor string."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with psycopg.connect(pg_dsn()) as conn:
        users = read_table(
            conn,
            "SELECT user_id, country, age, is_vip FROM users ORDER BY user_id",
        )
        orders = read_table(
            conn,
            "SELECT order_id, user_id, order_time, amount, category "
            "FROM orders ORDER BY order_id",
        )
        anchor = read_table(
            conn,
            "SELECT to_char(max(order_time), 'YYYY-MM-DD HH24:MI:SS') AS t "
            "FROM orders",
        )["t"].iloc[0]

    # Normalize types so Kumo's CSV reader infers them unambiguously.
    users["is_vip"] = users["is_vip"].astype(int)          # bool -> 0/1
    orders["amount"] = orders["amount"].astype(float)      # Decimal -> float
    orders["order_time"] = (
        pd.to_datetime(orders["order_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    )

    users.to_csv(DATA_DIR / "users.csv", index=False)
    orders.to_csv(DATA_DIR / "orders.csv", index=False)

    log.info("Exported %d users and %d orders to %s", len(users), len(orders), DATA_DIR)
    log.info("Prediction anchor (latest order_time): %s", anchor)
    return str(anchor)


def run_kumo() -> tuple[pd.DataFrame, dict]:
    """Train the GNN, time each phase, and return (prediction frame, benchmark)."""
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    configure(scratch_dir=str(SCRATCH_DIR))

    t0 = time.perf_counter()
    files = FileConnector(root_dir=str(DATA_DIR))

    users = Table.from_source_table(
        files["users"],
        column_names=["user_id", "country", "age", "is_vip"],
        primary_key="user_id",
    )
    orders = Table.from_source_table(
        files["orders"],
        column_names=["order_id", "user_id", "order_time", "amount", "category"],
        primary_key="order_id",
        time_column="order_time",
    )

    graph = Graph(
        tables={"users": users, "orders": orders},
        edges=[Edge(src_table="orders", fkey="user_id", dst_table="users")],
    )
    snapshot = graph.snapshot()
    prep_s = time.perf_counter() - t0
    log.info("Graph snapshot ready (scratch: %s)", SCRATCH_DIR)

    query = PredictiveQuery(
        graph,
        f"PREDICT COUNT(orders.*, 0, {PREDICT_WINDOW_DAYS}, days) > 0 "
        f"FOR EACH users.user_id",
    )

    t0 = time.perf_counter()
    trainer = Trainer(query.suggest_model_plan(snapshot), accelerator=ACCELERATOR)
    training_result = trainer.fit(
        query.generate_training_table(snapshot), snapshot=snapshot
    )
    train_s = time.perf_counter() - t0
    log.info("Kumo training metrics: %s", training_result.metrics)

    t0 = time.perf_counter()
    result = trainer.predict(
        query.generate_prediction_table(snapshot),
        snapshot=snapshot,
        binary_classification_threshold=0.5,
    )
    predict_s = time.perf_counter() - t0
    log.info("Kumo predicted %d rows.", result.num_rows)

    metrics = training_result.metrics
    bench = {
        "method": "kumo",
        "lines_of_code": KUMO_LOC,
        "prep_time_s": prep_s,
        "train_time_s": train_s,
        "predict_time_s": predict_s,
        "auroc": _metric(metrics, "test_auroc"),
        "auprc": _metric(metrics, "test_auprc"),
        "note": "Kumo Engine temporal GNN, features + point-in-time sampling derived automatically",
    }
    return result.frame, bench


def _metric(metrics, key):
    """Read a metric from either a dict or an attribute object."""
    if isinstance(metrics, dict):
        return metrics.get(key)
    return getattr(metrics, key, None)


def _col(frame: pd.DataFrame, *candidates: str) -> str:
    lowered = {str(c).lower(): c for c in frame.columns}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise KeyError(f"none of {candidates} found in columns {list(frame.columns)}")


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def write_predictions(frame: pd.DataFrame, prediction_time: str) -> None:
    """Persist the prediction frame to the `predictions` table."""
    entity = _col(frame, "ENTITY")
    target = _col(frame, "TARGET_PRED")
    true_prob = _col(frame, "TRUE_PROB", "True_PROB")
    false_prob = _col(frame, "FALSE_PROB", "False_PROB")

    records = [
        (
            int(row[entity]),
            _as_bool(row[target]),
            float(row[true_prob]),
            float(row[false_prob]),
            prediction_time,
        )
        for _, row in frame.iterrows()
    ]

    with psycopg.connect(pg_dsn()) as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO predictions
                    (user_id, target_pred, true_prob, false_prob, prediction_time)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    target_pred     = EXCLUDED.target_pred,
                    true_prob       = EXCLUDED.true_prob,
                    false_prob      = EXCLUDED.false_prob,
                    prediction_time = EXCLUDED.prediction_time,
                    created_at      = now()
                """,
                records,
            )
            conn.commit()

    log.info("Wrote %d predictions to PostgreSQL.", len(records))


def write_benchmark(row: dict) -> None:
    """Upsert one comparison row into the `benchmarks` table."""
    with psycopg.connect(pg_dsn()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO benchmarks
                    (method, lines_of_code, prep_time_s, train_time_s,
                     predict_time_s, auroc, auprc, note)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (method) DO UPDATE SET
                    lines_of_code  = EXCLUDED.lines_of_code,
                    prep_time_s    = EXCLUDED.prep_time_s,
                    train_time_s   = EXCLUDED.train_time_s,
                    predict_time_s = EXCLUDED.predict_time_s,
                    auroc          = EXCLUDED.auroc,
                    auprc          = EXCLUDED.auprc,
                    note           = EXCLUDED.note,
                    updated_at     = now()
                """,
                (
                    row["method"],
                    int(row["lines_of_code"]),
                    float(row["prep_time_s"]),
                    float(row["train_time_s"]),
                    float(row["predict_time_s"]),
                    row.get("auroc"),
                    row.get("auprc"),
                    row["note"],
                ),
            )
            conn.commit()
    log.info("Benchmark recorded: method=%s LOC=%d train=%.3fs auroc=%s",
             row["method"], row["lines_of_code"], row["train_time_s"],
             row.get("auroc"))


def main() -> None:
    log.info("Starting Kumo Engine service.")
    prediction_time = export_tables()

    frame, kumo_bench = run_kumo()
    write_predictions(frame, prediction_time)
    write_benchmark(kumo_bench)

    log.info("Running classic ML baseline for comparison ...")
    write_benchmark(classic_ml.run(DATA_DIR))

    log.info("Done. Predictions + benchmarks are in PostgreSQL.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("Fatal error")
        sys.exit(1)