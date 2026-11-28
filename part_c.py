"""Part C -- Segments, spend model and revenue at risk.

Run: python part_c.py   (after part_b.py)
Reads data/clean/subscribers.csv, data/clean/recharges.csv and outputs/test_scores.csv;
writes outputs/segments.csv and outputs/retention_priority.csv.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEG_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
K = 4  # chosen from {3, 4, 5}; reasoning in the README
NEW_SUB = [4, 15, 520]  # tenure, weekly hours, monthly recharge


def name_segments(prof):
    """Name segments from their profile: Premium = highest recharge, At-Risk = highest churn, the rest by viewing."""
    names = {}
    premium = prof["monthly_recharge_inr"].idxmax()
    at_risk = prof.drop(premium)["churn_rate"].idxmax()
    names[premium] = "Premium Binge Watchers"
    names[at_risk] = "At-Risk Newcomers"
    rest = prof.drop([premium, at_risk]).sort_values("hours_watched_per_week")
    for seg, label in zip(rest.index, ["Budget Light Viewers", "Settled Family Viewers"]):
        names[seg] = label
    assert prof["churn_rate"].idxmax() == at_risk, "highest-churn segment is also the premium one"
    return names


def main():
    """Run all Part C tasks in order."""
    pd.set_option("display.width", 200)
    subs = pd.read_csv("data/clean/subscribers.csv")

    # ---- task 1: K-means for K = 2..8
    scaler = StandardScaler().fit(subs[SEG_COLS])
    Z = scaler.transform(subs[SEG_COLS])
    print("K | inertia | silhouette")
    models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        models[k] = km
        print(f"{k} | {km.inertia_:8.1f} | {silhouette_score(Z, km.labels_):.3f}")

    # ---- task 2: profile, name, assign
    km = models[K]
    subs["segment_id"] = km.labels_
    prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"), tenure_months=("tenure_months", "mean"),
                                          hours_watched_per_week=("hours_watched_per_week", "mean"),
                                          monthly_recharge_inr=("monthly_recharge_inr", "mean"),
                                          churn_rate=("churned", "mean"))
    names = name_segments(prof)
    prof["segment_name"] = prof.index.map(names)
    print(f"\nK={K} profile:\n" + prof.round(3).to_string())

    z_new = scaler.transform(pd.DataFrame([NEW_SUB], columns=SEG_COLS))[0]
    dist = np.sqrt(((km.cluster_centers_ - z_new) ** 2).sum(axis=1))  # by hand: Euclidean distance to each centroid
    print(f"\nnew subscriber scaled: {np.round(z_new, 3)}")
    for seg in np.argsort(dist):
        print(f"  distance to segment {seg} ({names[seg]}): {dist[seg]:.3f}")
    hand = int(np.argmin(dist))
    pred = int(km.predict(z_new.reshape(1, -1))[0])
    assert hand == pred
    print(f"nearest by hand = {hand} ({names[hand]}); kmeans.predict = {pred} -> agree")
    subs["segment_name"] = subs["segment_id"].map(names)
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
    print("wrote outputs/segments.csv", len(subs))

    # ---- task 3a: collinearity
    corr = subs[VIEW].corr()
    print("\ncorrelation matrix:\n" + corr.round(3).to_string())
    for i, a in enumerate(VIEW):
        for b in VIEW[i + 1:]:
            flag = "ABOVE 0.9" if abs(corr.loc[a, b]) > 0.9 else ""
            print(f"  {a} - {b}: {corr.loc[a, b]:.3f} {flag}")

    # ---- task 3b: spend model on subscribers who stayed
    stay = subs[subs["churned"] == 0]
    X_tr, X_te, y_tr, y_te = train_test_split(stay[SPEND], stay["next_cycle_recharge_inr"], test_size=0.2,
                                              random_state=42)
    print(f"\nspend model rows: train {len(X_tr)}, test {len(X_te)}")
    reg = lambda m: Pipeline([("sc", StandardScaler()), ("model", m)])  # noqa: E731
    fitted = {"linear": reg(LinearRegression()).fit(X_tr, y_tr)}
    alpha, cv_r2 = {"linear": None}, {"linear": cross_val_score(fitted["linear"], X_tr, y_tr, cv=5,
                                                                 scoring="r2").mean()}
    for name, m in [("ridge", Ridge()), ("lasso", Lasso(max_iter=10000))]:
        gs = GridSearchCV(reg(m), {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_tr, y_tr)
        fitted[name], alpha[name], cv_r2[name] = gs.best_estimator_, gs.best_params_["model__alpha"], gs.best_score_
    print("model  | alpha | CV R2  | test R2 | MAE   | RMSE")
    for name, m in fitted.items():
        p = m.predict(X_te)
        print(f"{name:6s} | {alpha[name]} | {cv_r2[name]:.4f} | {r2_score(y_te, p):.4f}  | "
              f"{mean_absolute_error(y_te, p):.2f} | {np.sqrt(mean_squared_error(y_te, p)):.2f}")
    for name in fitted:
        print(f"{name} coefficients: " + ", ".join(f"{c}={v:.3f}" for c, v in
                                                     zip(SPEND, fitted[name].named_steps["model"].coef_)))
    lasso_coef = fitted["lasso"].named_steps["model"].coef_
    print("Lasso zero coefficients:", [c for c, v in zip(SPEND, lasso_coef) if v == 0])

    # ---- task 3d: stability of the hours coefficient
    hi = SPEND.index("hours_watched_per_week")
    coefs = {"linear": [], "ridge(alpha=30)": []}
    for k in range(5):
        Xs = X_tr.sample(frac=0.8, random_state=k)
        ys = y_tr.loc[Xs.index]
        coefs["linear"].append(reg(LinearRegression()).fit(Xs, ys).named_steps["model"].coef_[hi])
        coefs["ridge(alpha=30)"].append(reg(Ridge(alpha=30)).fit(Xs, ys).named_steps["model"].coef_[hi])
    for name, c in coefs.items():
        print(f"stability {name}: coefs={np.round(c, 3)} std(ddof=0)={np.std(c):.3f} std(ddof=1)={np.std(c, ddof=1):.3f}")

    # ---- task 4: revenue at risk on the Part B test subscribers
    ts = pd.read_csv("outputs/test_scores.csv").merge(subs, on=["subscriber_id", "churned"])
    ts["predicted_next_recharge_inr"] = fitted["ridge"].predict(ts[SPEND])
    ts["revenue_at_risk_inr"] = ts["churn_probability"] * ts["predicted_next_recharge_inr"]
    top = ts.sort_values("revenue_at_risk_inr", ascending=False).head(15)[
        ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name",
         "churned"]]
    top.to_csv("outputs/retention_priority.csv", index=False)
    print("\nretention priority top 15:\n" + top.round(3).to_string(index=False))
    print(f"sum revenue at risk INR {top['revenue_at_risk_inr'].sum():,.2f}; churned {top['churned'].sum()} of 15")
    assert top["churned"].sum() >= 9


if __name__ == "__main__":
    main()
