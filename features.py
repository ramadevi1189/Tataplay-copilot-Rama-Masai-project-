"""Shared feature building for Part B (training) and copilot.py (re-scoring one subscriber).

Both callers pass a subscribers frame and a recharges frame (clean CSVs in Part B, SQLite rows in the copilot),
so the three recharge features are computed by exactly the same code.
"""
import numpy as np
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")
NUM = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week", "hd_hours_per_week",
       "sports_hours_per_week", "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"]
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]  # only known after the prediction moment
TARGET = "churned"


def recharge_features(rech):
    """Per subscriber: n_success_6m, n_failed_6m and recency_days (days from 2026-03-31 to the last success)."""
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= SNAP]
    g = r.groupby("subscriber_id")
    out = pd.DataFrame({
        "n_success_6m": g["status"].apply(lambda s: (s == "success").sum()),
        "n_failed_6m": g["status"].apply(lambda s: (s == "failed").sum()),
    })
    last = r[r["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = (SNAP - last).dt.days
    return out


def build_table(subs, rech):
    """Join the recharge features to subscribers; no recharge rows -> counts 0, recency stays missing."""
    t = subs.merge(recharge_features(rech), left_on="subscriber_id", right_index=True, how="left")
    t[["n_success_6m", "n_failed_6m"]] = t[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    t["recency_days"] = t["recency_days"].astype(float)
    return t.replace({None: np.nan})  # SQLite gives None for missing values; the pipeline expects NaN
