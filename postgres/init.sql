-- ===========================================================================
-- Kumo Engine demo: dummy retail data in PostgreSQL
--
-- Objective (the predictive query that Kumo will answer):
--   PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id
--   i.e. "will this user place an order in the next 30 days?"
--
-- The dataset is generated deterministically (setseed) so every fresh
-- database is identical. `recency` is only a data generator and is dropped
-- before modeling so it can't leak the label.
-- ===========================================================================

BEGIN;

CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    country TEXT    NOT NULL,
    age     INTEGER NOT NULL,
    is_vip  BOOLEAN NOT NULL,
    recency INTEGER NOT NULL DEFAULT 0   -- 0 = active, 1 = medium, 2 = lapsed
);

CREATE TABLE orders (
    order_id   INTEGER PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(user_id),
    order_time TIMESTAMP NOT NULL,
    amount     NUMERIC(10,2) NOT NULL,
    category   TEXT NOT NULL
);

-- Deterministic RNG for reproducible dummy data.
SELECT setseed(0.42);

-- 1) Users: ~40% active, ~30% medium, ~30% lapsed (a proxy for how recently
--    they tend to order; the model must learn this from order history alone).
INSERT INTO users (user_id, country, age, is_vip, recency)
SELECT
    u,
    (ARRAY['US','DE','JP','BR','IN','FR','CA'])[1 + floor(random() * 7)::int],
    18 + floor(random() * 53)::int,
    random() < 0.2,
    CASE
        WHEN random() < 0.40 THEN 0
        WHEN random() < 0.70 THEN 1
        ELSE 2
    END
FROM generate_series(1, 1000) AS u;

-- 2) Orders: order count and recency depend on the user's bucket. The latest
--    order in the whole table acts as the default prediction anchor.
INSERT INTO orders (order_id, user_id, order_time, amount, category)
SELECT
    ROW_NUMBER() OVER (ORDER BY random()) AS order_id,
    u.user_id,
    TIMESTAMP '2026-11-30 00:00:00'
        - make_interval(days => CASE u.recency
              WHEN 0 THEN floor(random() * 60)::int          -- within ~2 months
              WHEN 1 THEN 30 + floor(random() * 150)::int    -- ~1..6 months ago
              ELSE 120 + floor(random() * 245)::int          -- ~4..12 months ago
          END)
        - make_interval(secs => floor(random() * 86400)::int) AS order_time,
    round((5 + random() * 495)::numeric, 2) AS amount,
    (ARRAY['electronics','books','clothing','home','sports','toys'])[
        1 + floor(random() * 6)::int] AS category
FROM users u
CROSS JOIN LATERAL generate_series(1, CASE u.recency
        WHEN 0 THEN 8 + floor(random() * 13)::int           -- 8..20 orders
        WHEN 1 THEN 4 + floor(random() * 7)::int            -- 4..10 orders
        ELSE 1 + floor(random() * 4)::int                   -- 1..4 orders
    END);

-- `recency` was only used to generate the data; remove it from the model input.
ALTER TABLE users DROP COLUMN recency;

-- Predictions written here by the Kumo Engine service (see kumo/main.py).
CREATE TABLE predictions (
    user_id         INTEGER PRIMARY KEY REFERENCES users(user_id),
    target_pred     BOOLEAN NOT NULL,
    true_prob       DOUBLE PRECISION NOT NULL,
    false_prob      DOUBLE PRECISION NOT NULL,
    prediction_time TIMESTAMP NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT now()
);

-- Kumo Engine vs classic-ML comparison, written by kumo/main.py.
CREATE TABLE benchmarks (
    method          TEXT PRIMARY KEY,
    lines_of_code   INTEGER NOT NULL,
    prep_time_s     DOUBLE PRECISION NOT NULL,
    train_time_s    DOUBLE PRECISION NOT NULL,
    predict_time_s  DOUBLE PRECISION NOT NULL,
    auroc           DOUBLE PRECISION,
    auprc           DOUBLE PRECISION,
    note            TEXT NOT NULL,
    updated_at      TIMESTAMP NOT NULL DEFAULT now()
);

CREATE INDEX idx_orders_user_time ON orders (user_id, order_time);
CREATE INDEX idx_orders_time ON orders (order_time);

COMMIT;