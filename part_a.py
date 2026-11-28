"""Part A -- Data Foundation: audit the raw exports, clean them, store them in SQLite and run four SQL queries.

Run: python part_a.py   (after python generate_data.py)
Reads data/raw/*.csv, writes data/clean/*.csv, data/tataplay.db and prints every figure reported in the README.
No missing value is filled here: imputation happens inside the Part B pipeline, after the split.
"""
import os
import sqlite3

import pandas as pd

RAW, CLEAN, DB, SQL = "data/raw", "data/clean", "data/tataplay.db", "sql/queries.sql"
CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad"}
CITIES = ["Chennai", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Kolkata"]
CITY_MAP.update({c.lower(): c for c in CITIES})
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def audit(df, name):
    """Print shape, dtypes and missing-value count / percentage of every column of a raw table."""
    print(f"\n=== Audit: {name} shape={df.shape}")
    rep = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(rep.to_string())


def is_plain_number(s):
    """True where a raw text value parses as a number."""
    return pd.to_numeric(s, errors="coerce").notna()


def clean_subscribers(raw):
    """Drop exact duplicates, standardise city and auto_renew, turn ages outside 10-100 into missing."""
    s = raw.drop_duplicates().copy()
    print(f"\nsubscribers: removed {len(raw) - len(s)} exact duplicate rows -> {len(s)} rows")
    before = s["city"].copy()
    s["city"] = s["city"].str.strip().str.lower().map(CITY_MAP)
    assert s["city"].notna().all(), "unmapped city spelling"
    print(f"city: {(before != s['city']).sum()} values rewritten; {s['city'].nunique()} cities")
    before = s["auto_renew"].copy()
    s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
    assert s["auto_renew"].notna().all(), "unmapped auto_renew spelling"
    print(f"auto_renew: {(before != s['auto_renew']).sum()} values rewritten")
    bad_age = s["age"].notna() & ~s["age"].between(10, 100)
    s.loc[bad_age, "age"] = float("nan")
    print(f"age: {bad_age.sum()} impossible values set to missing")
    return s


def clean_recharges(raw, subs):
    """Drop exact duplicates and unknown subscribers, lower-case status, fix amounts, parse dates."""
    r = raw.drop_duplicates().copy()
    print(f"\nrecharges: removed {len(raw) - len(r)} exact duplicate rows -> {len(r)} rows")
    n = len(r)
    r = r[r["subscriber_id"].isin(subs["subscriber_id"])].copy()
    print(f"recharges: removed {n - len(r)} rows with unknown subscriber_id -> {len(r)} rows")
    before = r["status"].copy()
    r["status"] = r["status"].str.strip().str.lower()
    print(f"status: {(before != r['status']).sum()} values lower-cased")
    amt = pd.to_numeric(r["amount_inr"], errors="coerce")
    bad = amt.isna()
    monthly = r["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    r["amount_inr"] = amt.where(~bad, monthly).astype(int)
    print(f"amount_inr: {bad.sum()} text amounts rebuilt from monthly_recharge_inr")
    r["recharge_date"] = pd.to_datetime(r["recharge_date"], format="%Y-%m-%d")
    print(f"recharge_date: parsed, range {r['recharge_date'].min().date()} .. {r['recharge_date'].max().date()}")
    return r


def run_queries(conn):
    """Run every ';'-separated query in sql/queries.sql and return a dict name -> DataFrame."""
    out = {}
    for block in open(SQL).read().split(";"):
        lines = block.strip().splitlines()
        if not lines:
            continue
        name = lines[0].lstrip("- ").split(" ")[0]  # first line is a comment such as "-- Q1 revenue by plan"
        out[name] = pd.read_sql_query(block, conn)
    return out


def main():
    """Audit, clean, store and query."""
    pd.set_option("display.width", 200)
    subs_raw = pd.read_csv(f"{RAW}/subscribers.csv")
    rech_raw = pd.read_csv(f"{RAW}/recharges.csv")
    plans = pd.read_csv(f"{RAW}/plans.csv")

    # ---- task 2: audit
    audit(subs_raw, "subscribers.csv")
    audit(rech_raw, "recharges.csv")
    age = subs_raw["age"]
    print("\nSubscriber audit figures:")
    print(f"  rows={len(subs_raw)} exact_duplicates={subs_raw.duplicated().sum()} "
          f"distinct_ids={subs_raw['subscriber_id'].nunique()} blank_age={age.isna().sum()} "
          f"age_outside_10_100={(age.notna() & ~age.between(10, 100)).sum()} "
          f"blank_payment_mode={subs_raw['payment_mode'].isna().sum()} "
          f"city_spellings={subs_raw['city'].nunique()} auto_renew_spellings={subs_raw['auto_renew'].nunique()} "
          f"blank_next_cycle_recharge={subs_raw['next_cycle_recharge_inr'].isna().sum()}")
    print(f"  raw city spellings: {sorted(subs_raw['city'].unique())}")
    print(f"  raw auto_renew spellings: {sorted(subs_raw['auto_renew'].unique())}")
    print("Recharge audit figures:")
    print(f"  rows={len(rech_raw)} exact_duplicates={rech_raw.duplicated().sum()} "
          f"distinct_recharge_id={rech_raw['recharge_id'].nunique()} "
          f"non_numeric_amounts={(~is_plain_number(rech_raw['amount_inr'])).sum()} "
          f"status_spellings={rech_raw['status'].nunique()} "
          f"unknown_subscriber_rows={(~rech_raw['subscriber_id'].isin(subs_raw['subscriber_id'])).sum()}")
    print(f"  raw status spellings: {sorted(rech_raw['status'].unique())}")

    # ---- tasks 3 and 4: clean
    subs = clean_subscribers(subs_raw)
    print("city counts:", subs["city"].value_counts().to_dict())
    print("auto_renew counts:", subs["auto_renew"].value_counts().to_dict())
    print(f"missing age={subs['age'].isna().sum()} missing payment_mode={subs['payment_mode'].isna().sum()} "
          f"missing next_cycle_recharge_inr={subs['next_cycle_recharge_inr'].isna().sum()}")
    print(f"churned={subs['churned'].sum()} ({subs['churned'].mean() * 100:.2f}%)")
    rech = clean_recharges(rech_raw, subs)
    print("status counts:", rech["status"].value_counts().to_dict())
    print(f"total successful amount INR {rech.loc[rech['status'] == 'success', 'amount_inr'].sum():,}")

    os.makedirs(CLEAN, exist_ok=True)
    subs.to_csv(f"{CLEAN}/subscribers.csv", index=False)
    rech.to_csv(f"{CLEAN}/recharges.csv", index=False, date_format="%Y-%m-%d")
    plans.to_csv(f"{CLEAN}/plans.csv", index=False)

    # ---- task 5: store and query
    if os.path.exists(DB):
        os.remove(DB)
    with sqlite3.connect(DB) as conn:
        subs.to_sql("subscribers", conn, index=False)
        rech.assign(recharge_date=rech["recharge_date"].dt.strftime("%Y-%m-%d")).to_sql("recharges", conn, index=False)
        plans.to_sql("plans", conn, index=False)
        res = run_queries(conn)

    q1 = res["Q1"]
    print("\nQ1 revenue by plan:\n", q1.to_string(index=False))
    ok = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id") \
        .merge(plans, on="plan_id").groupby("plan_name")["amount_inr"].agg(["sum", "mean", "count"])
    prem = ok.loc["Premium"]
    print(f"pandas check Premium: sum={prem['sum']:,} mean={prem['mean']:.2f}")
    assert prem["sum"] == q1.set_index("plan_name").loc["Premium", "revenue_inr"]

    q2 = res["Q2"]
    print(f"\nQ2 never recharged: {len(q2)} subscribers, {(q2['tenure_months'] == 0).sum()} with tenure 0")
    print("tenure distribution of Q2:", q2["tenure_months"].value_counts().sort_index().to_dict())

    q3 = res["Q3"]
    print("\nQ3 rank-1 counts per city:", q3[q3["rnk"] == 1].groupby("city").size().to_dict())
    print("Q3 row_number-1 counts per city:", q3[q3["row_num"] == 1].groupby("city").size().to_dict())
    print("Kolkata first four:\n", q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\nQ4 running total TP00010:\n", res["Q4"].to_string(index=False))


if __name__ == "__main__":
    main()
