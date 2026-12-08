"""Classic ML baseline: manual feature engineering + gradient-boosted trees.

Reimplements, *without* Kumo Engine, the exact question the predictive query
answers:

    PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id

i.e. "will this user place an order in the next 30 days?"

Train on an earlier labeled window and evaluate on the shared historical cohort.

Everything in this file, the feature engineering especially, is what Kumo
does automatically from the raw relational tables.
"""

import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def _features(users: pd.DataFrame, orders: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Roll up order history (before the cutoff) into one flat row per user."""
    past = orders[orders["order_time"] <= cutoff]

    df = users[["user_id", "country", "age", "is_vip"]].copy()

    # order counts in each trailing window
    for days in (7, 30, 90, 365):
        lo = cutoff - pd.Timedelta(days=days)
        window = orders[(orders["order_time"] >= lo) & (orders["order_time"] <= cutoff)]
        df = df.merge(
            window.groupby("user_id").size().rename(f"orders_{days}d").reset_index(),
            on="user_id", how="left",
        )

    # spend in each trailing window
    for days in (30, 90, 365):
        lo = cutoff - pd.Timedelta(days=days)
        window = orders[(orders["order_time"] >= lo) & (orders["order_time"] <= cutoff)]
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


def labels_at(users, orders, anchor, window):
    future = orders["order_time"].between(anchor, anchor + window, inclusive="right")
    cohort = pd.Index(users["user_id"])
    return pd.Series(cohort.isin(orders.loc[future, "user_id"]), index=cohort)


def score(row, labels, probabilities, anchor, window):
    if not probabilities.index.is_unique or set(probabilities.index) != set(labels.index):
        raise ValueError("Prediction IDs must match the evaluation cohort exactly")
    scores = probabilities.reindex(labels.index)
    if not scores.between(0, 1).all():
        raise ValueError("Invalid prediction probabilities")
    row["auroc"] = float(roc_auc_score(labels, scores)) if labels.nunique() == 2 else None
    row["auprc"] = float(average_precision_score(labels, scores)) if labels.any() else None
    row["note"] += (f". Cutoff {anchor}, next {window.days} days, "
                    f"{len(labels)} users, {labels.mean():.1%} ordered.")


def run(users, orders, anchor, window, labels):
    t0 = time.perf_counter()
    train_anchor = anchor - window
    X_train = _features(users, orders, train_anchor).set_index("user_id")
    y_train = labels_at(users, orders, train_anchor, window).reindex(X_train.index)
    X_test = _features(users, orders, anchor).set_index("user_id")
    numeric = [c for c in X_train.columns if c != "country"]
    prep_s = time.perf_counter() - t0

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

    row = {
        "method": "classic",
        "lines_of_code": _loc(),
        "prep_time_s": prep_s,
        "train_time_s": train_s,
        "predict_time_s": predict_s,
        "note": "Scikit-learn GradientBoosting on hand-built rolling features",
    }
    score(row, labels, pd.Series(proba, index=X_test.index), anchor, window)
    return row
