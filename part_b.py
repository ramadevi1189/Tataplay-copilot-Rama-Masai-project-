"""Part B -- Churn prediction you can trust.

Run: python part_b.py   (after part_a.py)
Reads data/clean/*.csv, writes outputs/churn_model.joblib and outputs/test_scores.csv, prints every reported number.
Order of use: train (fit preprocessing, models, CV grid search) -> validation (model comparison, threshold by cost,
model selection) -> test (used once, at the end, with the chosen model and threshold).
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CAT, LEAKY, NUM, TARGET, build_table

COST_FN, COST_FP = 1200, 300  # missed churner, needless offer
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)


def make_pre(num=NUM, cat=CAT):
    """One ColumnTransformer: median + scale for numbers, most-frequent + one-hot for categories."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])


def pipe(model, num=NUM, cat=CAT):
    """Pipeline = preprocessing + model, so preprocessing is always fitted on the rows the model is fitted on."""
    return Pipeline([("pre", make_pre(num, cat)), ("model", model)])


def scores(y, pred):
    """Accuracy, precision, recall and F1 of the churn class."""
    return dict(acc=accuracy_score(y, pred), prec=precision_score(y, pred, zero_division=0),
                rec=recall_score(y, pred), f1=f1_score(y, pred))


def cost(y, pred):
    """Business cost: 1,200 per missed churner + 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp


def fmt(d):
    """Format a metric dict on one line."""
    return " ".join(f"{k}={v:.3f}" for k, v in d.items())


def main():
    """Run all Part B tasks in order."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")

    # ---- task 1: class balance
    print(f"class balance: {subs[TARGET].sum()} of {len(subs)} churned ({subs[TARGET].mean() * 100:.2f}%)")

    # ---- task 2a: modelling table
    df = build_table(subs, rech)
    print(f"recency_days missing for {df['recency_days'].isna().sum()} subscribers; "
          f"{len(NUM)} numeric + {len(CAT)} categorical features")
    X, y = df, df[TARGET]

    # ---- task 2b: three-way split (test first, then train/validation)
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    for n, yy in [("train", y_tr), ("validation", y_val), ("test", y_test)]:
        print(f"{n}: {len(yy)} rows, {yy.sum()} churners")

    # ---- task 2c: leakage experiment
    rf = lambda: RandomForestClassifier(n_estimators=100, random_state=42)  # noqa: E731
    leak = pipe(rf(), NUM + ["next_cycle_recharge_inr"], CAT + ["closure_request_logged"]).fit(X_tr, y_tr)
    clean = pipe(rf()).fit(X_tr, y_tr)
    print("leakage WITH   ", fmt(scores(y_val, leak.predict(X_val))))
    print("leakage WITHOUT", fmt(scores(y_val, clean.predict(X_val))))

    # ---- task 3: preprocessing fitted on training rows only
    pre = make_pre().fit(X_tr)
    dense = lambda a: a.toarray() if hasattr(a, "toarray") else np.asarray(a)  # noqa: E731
    Z = dense(pre.transform(X_tr))
    num_pipe = pre.named_transformers_["num"]
    assert not any(np.isnan(dense(pre.transform(part))).any() for part in (X_tr, X_val, X_test))
    print(f"preprocessed output columns: {Z.shape[1]}; no NaN after transform")
    print(f"learned median age: {num_pipe.named_steps['imp'].statistics_[NUM.index('age')]}")
    print(f"scaler mean tenure (train): {num_pipe.named_steps['sc'].mean_[NUM.index('tenure_months')]:.2f} "
          f"vs full-data mean {df['tenure_months'].mean():.2f}")

    # ---- task 4: baselines and overfitting
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr[NUM], y_tr)
    print("majority baseline", fmt(scores(y_val, dummy.predict(X_val[NUM]))))
    lr = pipe(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    print("logistic regression", fmt(scores(y_val, lr.predict(X_val))))
    for name, m in [("decision tree", pipe(DecisionTreeClassifier(random_state=42))), ("random forest", clean)]:
        m.fit(X_tr, y_tr)
        print(f"{name}: train acc={accuracy_score(y_tr, m.predict(X_tr)):.3f} "
              f"val F1={f1_score(y_val, m.predict(X_val)):.3f}")
    print("depth | train_acc | val_f1")
    for d in range(1, 11):
        m = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_tr, y_tr)
        print(f"{d:5d} | {accuracy_score(y_tr, m.predict(X_tr)):.3f}     | {f1_score(y_val, m.predict(X_val)):.3f}")

    # ---- task 5: grid search with CV on training rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs_lr = GridSearchCV(pipe(LogisticRegression(max_iter=1000)), {"model__C": [0.01, 0.1, 1, 10, 100]},
                         cv=cv, scoring="f1").fit(X_tr, y_tr)
    rf_grid = {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
               "model__max_features": [3, 4, 5]}
    gs_rf = GridSearchCV(pipe(RandomForestClassifier(random_state=42)), rf_grid, cv=cv, scoring="f1").fit(X_tr, y_tr)
    for name, gs in [("logistic regression", gs_lr), ("random forest", gs_rf)]:
        r = pd.DataFrame(gs.cv_results_)
        i = gs.best_index_
        print(f"{name}: combinations={len(r)} fits={len(r) * cv.get_n_splits()} best={gs.best_params_} "
              f"CV F1={r.loc[i, 'mean_test_score']:.3f} (std {r.loc[i, 'std_test_score']:.3f})")
        if name == "logistic regression":
            print(r[["param_model__C", "mean_test_score", "std_test_score"]].round(3).to_string(index=False))

    # ---- task 6: threshold by cost on validation, then test once
    chosen = {}
    for name, gs in [("random forest", gs_rf), ("logistic regression", gs_lr)]:
        p = gs.predict_proba(X_val)[:, 1]
        curve = [(t, cost(y_val, (p >= t).astype(int))) for t in THRESHOLDS]
        t_best, c_best = min(curve, key=lambda tc: tc[1])  # ties -> the lower threshold
        chosen[name] = (gs.best_estimator_, t_best, c_best)
        print(f"{name} validation cost curve: " + ", ".join(f"{t:.2f}:{c}" for t, c in curve))
        print(f"{name}: cheapest threshold {t_best:.2f}, validation cost INR {c_best:,}")
    selected = min(chosen, key=lambda n: chosen[n][2])
    print(f"selected by validation cost: {selected}")

    print(f"no action cost INR {COST_FN * y_test.sum():,}; offer everybody INR {COST_FP * (y_test == 0).sum():,}")
    for name, (m, t, _) in chosen.items():  # the only use of the test set
        pred = (m.predict_proba(X_test)[:, 1] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        s = scores(y_test, pred)
        print(f"TEST {name} @ {t:.2f}: TN={tn} FP={fp} FN={fn} TP={tp} prec={s['prec']:.3f} rec={s['rec']:.3f} "
              f"F1={s['f1']:.3f} cost=INR {cost(y_test, pred):,} ({cost(y_test, pred) / (COST_FN * y_test.sum()):.0%} "
              f"of no action)")
    model, thr, _ = chosen[selected]
    test_pred = (model.predict_proba(X_test)[:, 1] >= thr).astype(int)
    s = scores(y_test, test_pred)
    assert cost(y_test, test_pred) <= 74160 and s["rec"] >= 0.55 and s["f1"] >= 0.50, "selected model fails a bar"
    print("selected model passes all three test bars")

    # ---- task 7a: explain
    rf_best = gs_rf.best_estimator_
    imp = pd.Series(rf_best.named_steps["model"].feature_importances_,
                    index=rf_best.named_steps["pre"].get_feature_names_out()).sort_values(ascending=False)
    print("RF top 5 features:\n" + imp.head(5).round(3).to_string())
    coef = pd.Series(gs_lr.best_estimator_.named_steps["model"].coef_[0],
                     index=gs_lr.best_estimator_.named_steps["pre"].get_feature_names_out())
    print("LR coefficients (selected):\n" + coef[[f"num__{c}" for c in
                                                ["support_calls_90d", "tenure_months", "n_failed_6m", "recency_days",
                                                 "hours_watched_per_week"]] + ["cat__auto_renew_No", "cat__auto_renew_Yes",
                                                                                "cat__payment_mode_Cash"]].round(3).to_string())

    # ---- task 7b/c: persist, reload, score
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, "outputs/churn_model.joblib")
    reloaded = joblib.load("outputs/churn_model.joblib")
    prob = reloaded.predict_proba(X_test)[:, 1]
    assert ((prob >= thr).astype(int) == test_pred).all() and np.allclose(prob, model.predict_proba(X_test)[:, 1])
    print(f"reloaded model reproduces all {len(prob)} test predictions exactly (threshold {thr:.2f})")
    pd.DataFrame({"subscriber_id": X_test["subscriber_id"].values, "churn_probability": prob,
                  "churned": y_test.values}).to_csv("outputs/test_scores.csv", index=False)
    print("wrote outputs/test_scores.csv (480 rows)")


if __name__ == "__main__":
    main()
