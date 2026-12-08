# Kumo Engine + .NET + PostgreSQL example

A runnable, Docker Compose-ready example of using [NVIDIA Kumo Engine](https://github.com/NVIDIA/kumo-engine)
to predict, for every user, whether they will place an order in the next 30 days —
with the data living in **PostgreSQL** and the results consumed by **.NET 11 apps**
(a console report and a browser dashboard).

![](./demo.png)

## Performance:
![Banchmark](./benchmark.png)
## Stack

- **.NET 11** (C# 15), console app + ASP.NET Core minimal-API dashboard, `Npgsql` 11
- **PostgreSQL 19**, source of truth for the dummy data and the predictions
- **Kumo Engine 1.2.0** (Python 3.11), trains the temporal GNN and writes predictions

## What this demonstrates

Kumo Engine learns directly on relational data. This example trains a temporal
graph neural network (GNN) over two linked tables and answers, in one query:

```
PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id
```

…then writes the per-user probability back to PostgreSQL so a normal .NET app
can read it like any other table.

```
                       ┌─────────────┐
                       │  postgres   │  dummy users + orders (init.sql)
                       └──────┬──────┘
                              │  reads via psycopg
                       ┌──────▼──────┐
                       │    kumo     │  Python: Postgres → CSV → train GNN → predict
                       │  (Kumo      │
                       │   Engine)   │
                       └──────┬──────┘
                              │  INSERT INTO predictions
                    ┌─────────┴──────────┐
                    ▼                    ▼
              ┌───────────┐      ┌────────────────┐
              │    app    │      │      web       │
              │  console  │      │  dashboard at  │
              │  report   │      │ localhost:8080 │
              └───────────┘      └────────────────┘
```

## Why Python + CSV in the middle?

Two things about Kumo Engine shape this design and are worth knowing up front:

1. **Kumo Engine is a Python library only.** It has no .NET SDK. The idiomatic
   way to use it from a .NET (or any) system is to run it as a service that
   reads/writes a database, and let your app consume its output.
2. **Kumo Engine has no PostgreSQL connector.** The base package reads local
   CSV/Parquet files (plus S3/GCS/ADLS and BigQuery/Snowflake/Databricks via
   extras). So the Python service bridges Postgres → CSV → Kumo, then writes
   predictions back to Postgres.

If you already run Snowflake or Databricks you could point Kumo straight at the
warehouse and skip the CSV bridge, but the Postgres → CSV → Postgres flow keeps
this example self-contained.

## Project layout

```
.
├── docker-compose.yml      # postgres + kumo + app
├── postgres/
│   └── init.sql            # schema + deterministic dummy data (users, orders)
├── kumo/                   # Python service that runs Kumo Engine
│   ├── Dockerfile
│   ├── requirements.in     # direct, latest compatible dependencies
│   ├── requirements.txt    # fully pinned transitive lock with SHA-256 hashes
│   ├── wheels/             # verified wheels for source-only dependencies
│   ├── main.py             # Kumo pipeline + benchmark writer
│   └── classic_ml.py       # classic scikit-learn baseline (for comparison)
├── app/                    # .NET 11 console consumer
│   ├── Dockerfile
│   ├── KumoExample.csproj
│   └── Program.cs          # Npgsql; prints the prediction report
└── web/                    # .NET 11 web dashboard (ASP.NET Core minimal API)
    ├── Dockerfile
    ├── Web.csproj
    ├── Program.cs          # read-only JSON API over Npgsql
    └── wwwroot/index.html  # the dashboard UI
```

## Prerequisites

- Docker with the Compose v2 plugin (`docker compose`).
- Several GB of free disk: the Kumo image pulls PyTorch and is roughly
  **5–6 GB** (see [smaller CPU image](#smaller-cpu-only-image) below).
- No GPU required, this trains on CPU in a few minutes.

## Run it

```bash
docker compose up --build
```

What happens (in order):

1. `postgres` starts and runs `postgres/init.sql`, creating **1,000 users**
   and **~9,000 orders** with a deterministic seed.
2. `kumo` starts (after Postgres is healthy), exports the tables to CSV,
   trains the GNN (a few minutes on CPU), predicts, and `INSERT`s rows into
   the `predictions` table, then exits.
3. `app` starts only after `kumo` exits successfully, reads Postgres, and
   prints a report, then exits.
4. `web` (started after `kumo` succeeds) keeps serving a live dashboard at
   <http://localhost:8080>.

For the demo, the dashboard is the fastest thing to show: open it in a browser
once `kumo` finishes.

```bash
docker compose up --build -d     # detached
docker compose logs -f kumo      # watch training progress
docker compose logs app          # read the .NET console report
# then open http://localhost:8080 in your browser
docker compose down              # tear down (volume persists unless -v)
```

Add `-v` to `down` to wipe the database too: `docker compose down -v`.

### Example report

```
=== Kumo Engine demo (.NET consumer) ===
Connected to PostgreSQL.
Source data: 1000 users, 8467 orders.
Predictions ready (1000 rows).

Predicted to order in the next 30 days: 412 of 1000 users.
Prediction anchor (latest order_time): 2026-11-30 11:32:45

Top 20 users most likely to order in the next 30 days:
   user_id  age vip pred true% false% country
       214   43 yes True  99 %   1 %     JP
       512   29  no True  98 %   2 %     US
       ...
```

_(Exact numbers vary run to run; Kumo training is non-deterministic.)_

## Web dashboard

When the stack is up, open **<http://localhost:8080>** for a live dashboard:

- summary cards (users, orders, predictions, predicted "will order", anchor)
- the 20 users most likely to order in the next 30 days
- the 20 users least likely to order (churn risk)
- a per-country breakdown of predicted orders

The page auto-refreshes every 10 seconds, so if you open it while `kumo` is
still training you'll see the numbers appear as soon as the predictions land.
The underlying API is read-only:

| Endpoint | Returns |
| --- | --- |
| `GET /api/summary` | row counts + prediction anchor |
| `GET /api/predictions?limit=20&sort=desc` | ranked predictions (`asc` = churn risk) |
| `GET /api/countries` | per-country predicted-order breakdown |
| `GET /api/benchmarks` | Kumo vs classic-ML comparison (LOC, timing, AUC) |

## Kumo vs classic ML

The `kumo` service also trains a classic scikit-learn baseline on the same data
so you can compare the two approaches directly in the dashboard. Both answer the
same question, *"will the user order in the next 30 days?"*:

- **Kumo Engine**, you describe the graph + one predictive query, and it derives
  the features, the point-in-time correctness, and the sampling for you (~10 lines).
- **Classic ML** (`kumo/classic_ml.py`), hand-built rolling features (orders in the
  last 7/30/90/365 days, spend, recency) plus a `GradientBoostingClassifier`
  (~100 lines).

The evaluation cutoff is the latest order with a full prediction window still observable. Both models see orders through that cutoff and are scored against orders in the following window. The classic model learns from the preceding window. Kumo trains once on the historical snapshot for comparison, then again on the full export for current predictions. Benchmark timings cover the historical run. Predictions and both benchmark rows commit together.

Both write their results to the `benchmarks` table; the dashboard charts them:

| Metric | What it shows |
| --- | --- |
| Lines of code | Kumo is ~10× less code, no hand-written feature engineering. |
| Prep / train / predict time | Wall-clock per phase. |
| Test AUROC / AUPRC | Both models score every demo user at the same historical cutoff. AUROC measures ranking and AUPRC is computed as average precision. |

> **Honest reading:** on this 1,000-user toy dataset the classic model is
> *faster* wall-clock (ms vs tens of seconds) and can edge out the GNN on AUC —
> GNNs want data. Kumo's real advantages, **less code**, **automatic
> point-in-time correctness**, and **speed at scale** (larger-than-memory
> graphs, ~40× faster sampling), can't fully show on toy data, but the code
> saving already does.

## Query Postgres directly

The demo uses `kumo / kumo` on `localhost:5432`, database `kumo_example`:

```bash
docker run --rm -it --network host postgres:19-alpine \
  psql postgresql://kumo:kumo@localhost:5432/kumo_example
```

```sql
-- how many users are predicted to order this month, by country
SELECT u.country,
       count(*) FILTER (WHERE p.target_pred) AS predicted_to_order,
       count(*)                              AS total
FROM predictions p
JOIN users u USING (user_id)
GROUP BY u.country
ORDER BY predicted_to_order DESC;
```

## Customize

| Knob | Where | Notes |
| --- | --- | --- |
| Prediction window | `PREDICT_WINDOW_DAYS` in `docker-compose.yml` | The "next N days" in the predictive query. |
| Dataset size | `generate_series(1, 1000)` in `postgres/init.sql` | More users = longer training. |
| Accelerator | `ACCELERATOR` in `docker-compose.yml` | `cpu` by default; use `gpu` with an NVIDIA GPU + `gpus:` under the `kumo` service. |
| Threshold | `binary_classification_threshold=0.5` in `kumo/main.py` | Trade precision/recall for the hard label. |

## Troubleshooting

### The image is too big / build is slow

That's PyTorch (a Kumo Engine dependency). The default Linux install pulls the
CUDA-enabled Torch wheel, even though the demo can train on CPU. The image stays
on the fully hash-pinned lock so builds cannot silently change dependency code.

### Training takes too long

On a CPU, the built-in hyperparameter search is the bulk of the time. Reduce the
dataset size in `postgres/init.sql` (e.g. 300 users) to iterate faster. On a GPU
it completes far quicker.

### `kumo` fails with "none of ... found in columns"

Kumo changed the prediction frame column names. The quickstart output uses
`ENTITY`, `TARGET_PRED`, `True_PROB`, `False_PROB`; `kumo/main.py` finds these
case-insensitively. If a newer release renamed them, adjust `_col(...)` in
`kumo/main.py` to match `result.frame`'s columns.

### Updating Python dependencies

Update `kumo/requirements.in`, then run the command documented at the top of
that file to regenerate `kumo/requirements.txt`. The lock is generated on
Python 3.11 because Kumo Engine 1.2.0 does not support the newer Python and
pandas combinations. The checked-in wheels in `kumo/wheels/` let the Docker
build remain wheel-only and avoid executing source-package build scripts.

### Postgres 18+ data directory

Postgres 18+ images (including the `postgres:19-alpine` pinned here) store data
in a versioned subdirectory, `/var/lib/postgresql/<major>/docker`, so the
compose file mounts the volume at `/var/lib/postgresql`, not the legacy
`/var/lib/postgresql/data`. If you switch back to a Postgres 16 image, change
the mount path back and run `docker compose down -v` to reseed.

## Notes on the data

- `orders.order_time` is temporal and is the only "time column"; `users` has no
  time column.
- The latest `order_time` in the table is Kumo's default prediction anchor, so
  predictions are "the 30 days after the newest order".
- The `recency` column is a **data generator only**, it's dropped in
  `init.sql` before modeling so the GNN can't cheat by reading the label it
  encodes.