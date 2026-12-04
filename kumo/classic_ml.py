"""Classic ML baseline: manual feature engineering + gradient-boosted trees.

Reimplements, *without* Kumo Engine, the exact question the predictive query
answers:

    PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id

i.e. "will this user place an order in the next 30 days?"

The flow:
  1. pick a single point-in-time cutoff 30 days before the latest order,
  2. hand-build flat features for every user from orders strictly *before*
     the cutoff (rolling order counts, spend, recency),
  3. train a scikit-learn GradientBoostingClassifier on those features,
  4. report AUROC / AUPRC on a held-out 25% of users.

Everything in this file, the feature engineering especially, is what Kumo
does automatically from the raw relational tables.
"""

import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

WINDOW_DAYS = 30


def _features(users: pd.DataFrame, orders: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Roll up order history (before the cutoff) into one flat row per user."""
    past = orders[orders["order_time"] < cutoff]

    df = users[["user_id", "country", "age", "is_vip"]].copy()

    # order counts in each trailing window
    for days in (7, 30, 90, 365):
        lo = cutoff - pd.Timedelta(days=days)
        window = orders[(orders["order_time"] >= lo) & (orders["order_time"] < cutoff)]
        df = df.merge(
            window.groupby("user_id").size().rename(f"orders_{days}d").reset_index(),
            on="user_id", how="left",
        )

    # spend in each trailing window
    for days in (30, 90, 365):
        lo = cutoff - pd.Timedelta(days=days)
        window = orders[(orders["order_time"] >= lo) & (orders["order_time"] < cutoff)]
        df = df.merge(
            window.groupby("user_id")["amount"].sum().rename(f"spend_{days}d").reset_index(),
            on="user_id", how="left",
        )

    # recency + all-time aggregates
    last_order = past.groupby("user_id")["order_time"].max()
    df = df.merge(
        (cutoff - last_order).dt.days.rename("days_since_last_order").reset_index(),
        on="user_id", how="left",
    )
    df = df.merge(
        past.groupby("user_id").size().rename("total_orders").reset_index(),
        on="user_id", how="left",
    )
    df = df.merge(
        past.groupby("user_id")["amount"].sum().rename("total_spend").reset_index(),
        on="user_id", how="left",
    )

    # users with no orders in a window get 0; "never ordered" -> large recency
    for col in df.columns:
        if col in ("user_id", "country"):
            continue
        df[col] = df[col].fillna(9999 if col == "days_since_last_order" else 0)

    return df


def _loc() -> int:
    """Count this module's non-blank, non-comment, non-import source lines."""
    return sum(
        1
        for line in Path(__file__).read_text(encoding="utf-8").splitlines()
        if line.strip()
        and not line.lstrip().startswith("#")
        and not line.lstrip().startswith("import ")
        and not line.lstrip().startswith("from ")
    )


def run(data_dir: Path) -> dict:
    """Train + evaluate the classic model. Returns a benchmark row dict."""
    t0 = time.perf_counter()
    users = pd.read_csv(data_dir / "users.csv")
    orders = pd.read_csv(data_dir / "orders.csv", parse_dates=["order_time"])

    # leave the final 30 days as the (fully observed) target window
    cutoff = orders["order_time"].max() - pd.Timedelta(days=WINDOW_DAYS)
    features = _features(users, orders, cutoff)
    y = users["user_id"].isin(
        orders[orders["order_time"] >= cutoff]["user_id"]
    ).astype(int)
    prep_s = time.perf_counter() - t0

    X = features.drop(columns=["user_id"])
    numeric = [c for c in X.columns if c != "country"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=(y if y.nunique() > 1 else None),
        random_state=42,
    )

    model = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["country"]),
        ])),
        ("model", GradientBoostingClassifier(random_state=42)),
    ])

    t1 = time.perf_counter()
    model.fit(X_train, y_train)
    train_s = time.perf_counter() - t1

    t1 = time.perf_counter()
    proba = model.predict_proba(X_test)[:, 1]
    predict_s = time.perf_counter() - t1

    return {
        "method": "classic",
        "lines_of_code": _loc(),
        "prep_time_s": prep_s,
        "train_time_s": train_s,
        "predict_time_s": predict_s,
        "auroc": float(roc_auc_score(y_test, proba)),
        "auprc": float(average_precision_score(y_test, proba)),
        "note": "Scikit-learn GradientBoosting on hand-built rolling features",
    }