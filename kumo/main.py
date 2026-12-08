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

from tempfile import TemporaryDirectory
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


def run_kumo(data_dir, scratch_dir) -> tuple[pd.DataFrame, dict]:
    """Train the GNN, time each phase, and return (prediction frame, benchmark)."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    configure(scratch_dir=str(scratch_dir))

    t0 = time.perf_counter()
    files = FileConnector(root_dir=str(data_dir))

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
    log.info("Graph snapshot ready (scratch: %s)", scratch_dir)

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

    bench = {
        "method": "kumo",
        "lines_of_code": KUMO_LOC,
        "prep_time_s": prep_s,
        "train_time_s": train_s,
        "predict_time_s": predict_s,
        "note": "Kumo Engine temporal GNN, features + point-in-time sampling derived automatically",
    }
    return result.frame, bench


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


def write_predictions(cur, frame: pd.DataFrame, prediction_time: str) -> None:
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


def write_benchmark(cur, row: dict) -> None:
    """Upsert one comparison row into the `benchmarks` table."""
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


def publish(frame, prediction_time, kumo_bench, classic_bench):
    with psycopg.connect(pg_dsn()) as conn, conn.cursor() as cur:
        write_predictions(cur, frame, prediction_time)
        write_benchmark(cur, kumo_bench)
        write_benchmark(cur, classic_bench)


def main() -> None:
    log.info("Starting Kumo Engine service.")
    prediction_time = export_tables()

    users = pd.read_csv(DATA_DIR / "users.csv")
    orders = pd.read_csv(DATA_DIR / "orders.csv", parse_dates=["order_time"])
    window = pd.Timedelta(days=PREDICT_WINDOW_DAYS)
    if window <= pd.Timedelta(0):
        raise ValueError("PREDICT_WINDOW_DAYS must be positive")
    latest = orders["order_time"].max()
    history = orders[orders["order_time"] <= latest - window]
    if history.empty:
        raise ValueError("Insufficient order history for a complete evaluation window")
    # Kumo anchors inference at the latest timestamp in its snapshot.
    anchor = history["order_time"].max()
    labels = classic_ml.labels_at(users, orders, anchor, window)
    with TemporaryDirectory() as temp:
        data = Path(temp) / "data"
        data.mkdir()
        users.to_csv(data / "users.csv", index=False)
        history.to_csv(data / "orders.csv", index=False)
        held_out, kumo_bench = run_kumo(data, Path(temp) / "scratch")
    probabilities = held_out.set_index(_col(held_out, "ENTITY"))[_col(held_out, "TRUE_PROB")]
    probabilities.index = pd.to_numeric(probabilities.index)
    classic_ml.score(kumo_bench, labels, probabilities, anchor, window)
    classic_bench = classic_ml.run(users, history, anchor, window, labels)

    # Refit on all observations for the forward-looking dashboard predictions.
    frame, _ = run_kumo(DATA_DIR, SCRATCH_DIR)
    publish(frame, prediction_time, kumo_bench, classic_bench)

    log.info("Done. Predictions + benchmarks are in PostgreSQL.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("Fatal error")
        sys.exit(1)