# Tata Play Subscriber Retention & Support Copilot

## Overview

One internal tool, built in four connected Parts, that (A) turns the messy subscriber and recharge exports into a trusted SQLite database, (B) predicts which subscribers will cancel in April 2026 with a cost-aware alert threshold, (C) segments subscribers, predicts next-cycle spend and ranks revenue at risk, and (D) adds the language-model side: a reliable chat client, a ticket classifier, validated ticket extraction, a retrieval-grounded policy assistant and a retention-brief writer that pulls all earlier Parts together.

All data is synthetic and fictional (produced by the supplied `generate_data.py`); all money is in INR. Every language-model call goes through the supplied offline `mock_llm.py`, so no key, account or money is needed.

| File | Purpose |
|---|---|
| `generate_data.py`, `mock_llm.py` | Supplied files, unmodified |
| `part_a.py`, `sql/queries.sql` | Part A: audit, clean, store, query |
| `features.py` | Shared feature builder (imported by `part_b.py` and `copilot.py`) |
| `part_b.py` | Part B: churn model, threshold by cost, saved pipeline |
| `part_c.py` | Part C: K-means segments, Ridge/Lasso spend model, revenue at risk |
| `llm_client.py` | Part D task 1: `call_llm` with retries and the `LLM_MODE=live` switch |
| `rag.py` | Part D task 4: chunking, ChromaDB store, `retrieve`, grounded `answer` |
| `part_d.py` | Part D tasks 1-4: demonstrations, classifier, extraction, retrieval evaluation |
| `copilot.py` | Part D task 5: `build_brief(subscriber_id)` and the 15 retention briefs |
| `logs/*.txt` | Full console output of the reference run that produced every number below |

Environment used for every number in this README: Python 3.11, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0, SQLite 3.45.1 (exact pins in `requirements.txt`). Embeddings use Chroma's built-in `ONNXMiniLM_L6_V2` (the all-MiniLM-L6-v2 model without PyTorch, allowed by the brief and equivalent to `SentenceTransformerEmbeddingFunction` within 0.001); sentence-transformers is therefore not installed.

## Reproduce

Run from the repository root (Linux/macOS shown; on Windows activate with `.venv\Scripts\activate`). The first run of `part_d.py` downloads the ~80 MB embedding model once (no key or account).

1. `python3.11 -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py` (last line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d.py`
9. `python copilot.py`

Runtime is about one minute in total (Part B's 225-fit grid search is the longest step). Each script asserts its key acceptance bars, so a run that finishes without an exception reproduces the checkpoints.

**Live mode (optional, not used for grading).** `llm_client.call_llm` uses `mock_llm.post` by default. Setting `LLM_MODE=live` makes the same function send the same payload with `requests.post` to `LLM_URL` (default `https://openrouter.ai/api/v1/chat/completions`) using the key in the environment variable `LLM_API_KEY`. Keep the key in a `.env` file (listed in `.gitignore`); the code contains no key.

## Part A

### Task 1 – set-up

Virtual environment created with Python 3.11, allowed libraries installed, `requirements.txt` written with `pip freeze`, `.gitignore` lists `.env`, `.venv/`, `venv/` and `__pycache__/`. `python generate_data.py` prints exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. The two supplied files are committed unmodified.

### Task 2 – audit of the raw tables

`subscribers.csv`: shape (2415, 17).

| Column | dtype | Missing | Missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

`recharges.csv`: shape (13055, 6); all six columns (`recharge_id`, `subscriber_id`, `recharge_date`, `amount_inr`, `status`, `channel`) are read as `str` with 0 missing (0.00%). `amount_inr` is text because some values arrive as `INR 498`.

| Audit figure | Value |
|---|---|
| Subscribers: rows / exact duplicate rows / distinct subscriber_id | 2,415 / 15 / 2,400 |
| Blank age / age outside 10–100 | 99 / 6 |
| Blank payment_mode | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto_renew spellings | 6 (`N`, `No`, `Y`, `Yes`, `no`, `yes`) |
| Blank next_cycle_recharge_inr | 516 |
| Recharges: rows / exact duplicate rows / distinct recharge_id | 13,055 / 60 / 12,995 |
| amount_inr values that are not plain numbers | 366 |
| Distinct raw status spellings | 6 (`FAILED`, `SUCCESS`, `Success`, `failed`, `pending`, `success`) |
| Rows whose subscriber_id is not in subscribers.csv | 10 |

### Tasks 3 and 4 – cleaning rules and what each changed

| Table | Rule | Rows / values changed |
|---|---|---|
| subscribers | Drop exact duplicate rows | 15 rows removed → 2,400 rows |
| subscribers | city: trim, lower-case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad, then canonical spelling | 892 values rewritten → exactly 7 cities |
| subscribers | auto_renew: Y/yes→Yes, N/no→No | 695 values rewritten |
| subscribers | age outside 10–100 → missing | 6 values |
| recharges | Drop exact duplicate rows | 60 rows removed → 12,995 |
| recharges | Drop rows whose subscriber does not exist | 10 rows removed → 12,985 |
| recharges | status lower-cased | 5,099 values |
| recharges | amount_inr to number; text amounts rebuilt as that subscriber's monthly_recharge_inr | 364 values rebuilt |
| recharges | recharge_date parsed as a date | all rows (2025-10-01 to 2026-03-28) |
| plans | copied unchanged | 0 |

Results after cleaning:

- City: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
- auto_renew: No 1,355 / Yes 1,045.
- Missing values that remain: age 104, payment_mode 114, next_cycle_recharge_inr 514 (exactly the churners).
- Churned: 514 subscribers (21.42%).
- Status: success 11,442, failed 1,422, pending 121. Total successful recharge amount: INR 6,457,573.

**No missing value was filled in Part A.** Imputation is a modelling decision: it belongs inside the Part B pipeline, fitted after the train/validation/test split, so that no validation or test row can influence the filled values. Filling here would leak test-set statistics into training and would also hide which values were really unknown.

Outputs: `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db` (tables `subscribers`, `recharges`, `plans`, written with `DataFrame.to_sql`).

### Task 5 – SQL queries (`sql/queries.sql`, run from `part_a.py`)

All queries use successful recharges only.

**Q1 – revenue by plan**

| plan_name | revenue_inr | avg_amount_inr | subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

pandas check: a `groupby("plan_name")` on the merged clean frames gives Premium sum 1,471,199 and mean 860.35, identical to the SQL row (asserted in code).

**Q2 – never successfully recharged:** 76 subscribers, of whom 68 have tenure_months = 0 (the rest: 7 with tenure 1, 1 with tenure 2). An INNER JOIN only keeps subscribers that have at least one matching successful recharge row, so these 76 would simply not appear in the result, with no error or warning. The LEFT JOIN keeps every subscriber and fills the recharge columns with NULL, which is what lets `recharge_id IS NULL` find them.

**Q3 – ranking within a city**

| City | Subscribers with RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata first four rows:

| subscriber_id | total_inr | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use `RANK() = 1` (or `DENSE_RANK() = 1`, which gives the same list at rank 1), because it returns every subscriber tied on the highest total; `ROW_NUMBER() = 1` silently keeps only one of the tied subscribers (chosen by the subscriber_id tie-break, not by spend), so it drops genuine top spenders such as TP00917 in Kolkata.

**Q4 – running total for TP00010:** 5 rows.

| recharge_id | recharge_date | amount_inr | running_total_inr |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

### Task 1 – framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to make a retention offer to a subscriber before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk calls flagged subscribers and makes the offer the retention policy allows; unflagged subscribers get no call. |
| Exact target column | `churned` (1 = cancelled in April 2026) |
| Number, category or absent? | A category (binary classification). |
| What does a wrong prediction cost? | Missed churner (false negative): INR 1,200 of lost revenue. Needless offer to a subscriber who would have stayed (false positive): INR 300. |

Class balance: 514 of 2,400 churned (21.42%).

### Task 2 – modelling table, split and leakage

- Added from clean recharges as of 2026-03-31: `n_success_6m`, `n_failed_6m`, `recency_days`. Subscribers with no recharge rows get 0 for both counts; `recency_days` is missing for 76 subscribers (the same 76 as Q2).
- Features: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical (city, plan_id, payment_mode, auto_renew).

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set fits the preprocessing and the models (including cross-validation); the validation set compares models and chooses the alert threshold and the final model; the test set is touched exactly once, at the very end, to report the chosen model's performance.

**Leakage.** Two columns are not known at prediction time: `closure_request_logged` (recorded while a subscriber is leaving, inside the label window) and `next_cycle_recharge_inr` (known only after the next cycle; blank exactly when the subscriber left). RandomForest(n_estimators=100, random_state=42), validation set:

| Features | Accuracy | Churn F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without them | 0.823 | 0.514 |

The leaky model scores well only because it reads the outcome itself: a logged closure request and a blank next-cycle recharge are consequences of churning, recorded after the moment we must predict. At prediction time (31 March) neither column exists for the subscribers we want to score, so the model could not be run, and its 0.96 F1 says nothing about how it would perform in April. Both columns are excluded from every model below.

### Task 3 – preprocessing without leakage

One `ColumnTransformer`: numeric → `SimpleImputer(median)` → `StandardScaler`; categorical → `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`. Every model is a `Pipeline` containing it, so it is fitted only on the rows the model is fitted on.

| Statistic | Value |
|---|---|
| Output columns | 31 |
| Median age learned by the imputer | 38.0 |
| Mean tenure_months learned by the scaler (train) | 22.65 |
| Mean tenure_months on all 2,400 subscribers | 22.46 |
| Missing values after transform (train, validation, test) | 0 (asserted) |

The two means differ because the scaler only sees the 1,440 training rows; using the full-data mean would mean that validation and test rows had shaped the preprocessing.

### Task 4 – baselines and overfitting (validation set)

| Model | Train accuracy | Val accuracy | Val precision | Val recall | Val F1 |
|---|---|---|---|---|---|
| Majority class ("stays") | – | 0.785 | 0.000 | 0.000 | 0.000 |
| LogisticRegression(max_iter=1000) | – | 0.833 | 0.646 | 0.495 | 0.560 |
| DecisionTree (unrestricted) | 1.000 | – | – | – | 0.459 |
| RandomForest (default, 100 trees) | 1.000 | – | – | – | 0.514 |

Decision-tree depth sweep:

| max_depth | Train accuracy | Val F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy keeps rising with depth while validation F1 peaks at depth 6 and then falls; the widening gap shows the deeper trees are memorising the training rows rather than learning patterns that generalise. A greedy tree picks whichever split best purifies the current node, and with no depth limit it keeps splitting until each leaf is pure, eventually carving out single noisy training rows.

### Task 5 – tuning with cross-validation (training rows only)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`.

| Model | Grid | Combinations | Fits | Best parameters | Best CV F1 (std) |
|---|---|---|---|---|---|
| Logistic regression | C ∈ {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 (0.035) |
| Random forest | n_estimators ∈ {50,100,150}, max_depth ∈ {3,4,5,6,8}, max_features ∈ {3,4,5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 (0.061) |

Logistic regression by C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507 (every C ≥ 0.1 within 0.01 of the best).

Logistic regression is the more consistent model across folds (standard deviation 0.035 against 0.061). That matters because a model whose score swings a lot between folds will also swing on next month's subscribers; a single lucky split could make it look better than it is.

### Task 6 – threshold by cost, then the test set once

Validation cost (INR) by threshold, cost = 1,200 × missed churners + 300 × needless offers:

| Threshold | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random forest | 76,800 | 63,600 | 55,800 | 54,300 | **53,100** | 58,800 | 58,200 | 66,000 | 75,600 | 89,700 | 100,500 |
| Logistic regression | 65,400 | 61,200 | **56,400** | 60,600 | 61,500 | 62,400 | 63,900 | 66,600 | 72,300 | 75,300 | 79,500 |

(Above 0.60 both curves keep rising, to 123,600 and 109,200 at 0.90.) Cheapest thresholds on my own validation curves: **random forest 0.30 (INR 53,100)**, **logistic regression 0.20 (INR 56,400)**.

Test set, used once with each model's chosen threshold:

| Model (threshold) | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) | % of no action |
|---|---|---|---|---|---|---|---|---|---|
| Random forest (0.30) — **selected** | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44% |
| Logistic regression (0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41% |
| No action | – | – | – | – | – | – | – | 123,600 | 100% |
| Offer everybody | – | – | – | – | – | – | – | 113,100 | 92% |

**Selection.** I select the random forest because it has the lower validation cost (INR 53,100 against 56,400); the test results were not used for the choice (on the test set logistic regression happens to be INR 3,900 cheaper, which is within the noise of a 480-row sample). The forest captures non-linear effects (for example the combination of many support calls and no auto-renew), but it is harder to explain: the retention desk gets a ranked list of feature importances rather than signed coefficients. Logistic regression would be easier to justify call by call ("more support calls, shorter tenure, no auto-renew"), and its CV scores were more stable, so it remains the fallback if the desk needs per-subscriber reasons. The selected model passes all three bars on the test set: cost INR 54,900 ≤ 74,160, recall 0.718 ≥ 0.55, F1 0.607 ≥ 0.50.

### Task 7 – explanation, persistence, scores

Top 5 random-forest features (`feature_importances_`, names from `get_feature_names_out()`):

| Feature | Importance | Business reading |
|---|---|---|
| num__support_calls_90d | 0.196 | Subscribers who keep calling support are the ones about to leave. |
| num__recency_days | 0.091 | A long gap since the last successful recharge signals a lapsing subscriber. |
| num__tenure_months | 0.082 | New subscribers have not built a habit yet and leave more easily. |
| num__n_success_6m | 0.079 | Regular successful recharges mean an engaged, paying subscriber. |
| num__hd_hours_per_week | 0.067 | Heavy HD viewers get more value from the service and stay. |

Logistic-regression coefficient signs (standardised features, tuned model):

| Feature | Coefficient | Business reading |
|---|---|---|
| support_calls_90d | +1.075 | Each extra support call raises churn risk most strongly. |
| tenure_months | −0.511 | Longer-standing subscribers are less likely to cancel. |
| n_failed_6m | +0.211 | Failed recharges push subscribers towards leaving. |
| recency_days | +0.273 | The longer since the last successful recharge, the higher the risk. |
| auto_renew_Yes | −1.324 | Auto-renew keeps subscribers on; setting it up is a retention lever. |

The selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib`; `joblib.load` reproduces all 480 test probabilities and predictions exactly (asserted). `outputs/test_scores.csv` has 480 rows with `subscriber_id, churn_probability, churned`.

**No imputer, scaler, encoder or threshold search saw test rows.** Order of use: (1) split off the test set; (2) split the rest into train and validation; (3) fit every pipeline (imputers, scaler, encoder, model) and both grid searches on the 1,440 training rows only; (4) compare models, choose thresholds and select the model on the 480 validation rows; (5) apply the two finished models once to the 480 test rows.

## Part C

### Task 1 – K-means on tenure, weekly hours and monthly recharge (standardised)

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

Inertia drops by 915 from K=2 to 3 and by 619 from 3 to 4, then the gains shrink (412, 279, 210, 101): the elbow is around K=4. Silhouette is flat at 0.34 for K=3–5. **I choose K=4**: it sits at the elbow, its silhouette is as good as K=3 or 5, and its four groups have clear business meanings (newcomers, budget, family, premium) with a clean At-Risk group. K=8 always has lower inertia than K=2 because every extra centroid can only shorten each point's distance to its nearest centre (inertia always falls as K rises); K=2 has the best silhouette here because the data split most cleanly into "new" versus "established" subscribers, and two big blobs are well separated. Neither fact alone picks K: inertia would always choose the largest K and silhouette rewards a coarse split that is too blunt to act on.

### Task 2 – profiles, names and assignment (K=4)

| segment_id | Name | Size | Mean tenure (months) | Mean hours/week | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 3 | **At-Risk** Newcomers | 784 | 6.3 | 14.9 | 513.5 | 32.8% | Onboarding call in the first months and an auto-renew set-up push. |
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301.3 | 22.4% | Low-cost content nudges and a cheap regional pack to raise usage. |
| 1 | Settled Family Viewers | 543 | 34.2 | 22.2 | 559.7 | 13.4% | Upsell HD/add-on packs; light-touch retention. |
| 2 | **Premium** Binge Watchers | 480 | 34.2 | 33.6 | 942.3 | 10.6% | Priority service and loyalty rewards; protect this revenue. |

Premium = highest mean monthly recharge (segment 2); At-Risk = highest churn rate (segment 3). Cluster numbers are only labels with no order; another run could number the same groups differently. The churn label was only used to describe segments, never to build them.

New subscriber (tenure 4, 15 hours/week, INR 520), assigned by hand: scaled with the fitted scaler to (−1.206, −0.323, −0.143); Euclidean distance to each centroid: segment 3 At-Risk Newcomers **0.153**, segment 0 1.708, segment 1 2.094, segment 2 3.117. Nearest = segment 3, and `kmeans.predict` also returns 3 (asserted). `outputs/segments.csv` has 2,400 rows (`subscriber_id, segment_id, segment_name`).

### Task 3 – collinearity, linear / Ridge / Lasso

Correlation matrix of the viewing columns:

| | hours | hd | sports | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is below the line).

Spend model on churned = 0 subscribers (1,508 train / 378 test), 7 features, each pipeline StandardScaler + model, alpha chosen by `GridSearchCV(cv=5, scoring="r2")`:

| Model | Best alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso(max_iter=10000) | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso coefficients that are exactly zero: **tenure_months, hours_watched_per_week, channels_watched**. hours_watched_per_week and channels_watched carry almost no information that hd_hours_per_week and sports_hours_per_week do not already carry (correlations 0.92–0.98), so the L1 penalty can drop them at almost no loss in fit and keep the one correlated feature that explains spend most directly. Lasso's penalty charges for every unit of coefficient, so among redundant features it concentrates the weight on one and sets the rest to exactly zero (tenure is dropped for a different reason: it has no real effect on next-cycle spend).

Stability: hours_watched_per_week coefficient across five 80% subsamples of the training rows (`random_state=0..4`):

| Pipeline | Coefficients | Population std (ddof=0) | Sample std (ddof=1) |
|---|---|---|---|
| StandardScaler + LinearRegression | −5.731, −1.712, −4.839, −7.736, −4.733 | 1.945 | 2.175 |
| StandardScaler + Ridge(alpha=30) | 13.260, 15.554, 13.581, 13.024, 13.786 | 0.896 | 1.001 |

I report the population standard deviation (ddof=0). Ridge's coefficient is less than half as variable, and the plain linear model even gives hours a *negative* sign although watching more obviously does not lower spend. When features are this correlated, the model can trade weight between them almost freely, so an individual coefficient's size and even its sign are not trustworthy; predictions stay accurate, but per-feature explanations should come from a regularised model or from the correlated group as a whole.

### Task 4 – revenue at risk

revenue_at_risk_inr = churn_probability (Part B random forest) × predicted_next_recharge_inr (best Ridge pipeline), for all 480 test subscribers. Top 15 in `outputs/retention_priority.csv`:

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|
| TP00798 | 0.818 | 973.56 | 796.00 | Premium Binge Watchers | 1 |
| TP02346 | 0.727 | 1012.07 | 735.80 | Premium Binge Watchers | 1 |
| TP02228 | 0.583 | 1194.10 | 695.89 | Premium Binge Watchers | 1 |
| TP00923 | 0.532 | 1298.76 | 690.81 | Premium Binge Watchers | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk Newcomers | 1 |
| TP00453 | 0.576 | 1037.07 | 597.15 | At-Risk Newcomers | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk Newcomers | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk Newcomers | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Settled Family Viewers | 1 |
| TP02317 | 0.443 | 1116.05 | 494.27 | Premium Binge Watchers | 1 |
| TP01548 | 0.366 | 1320.75 | 483.71 | Premium Binge Watchers | 0 |
| TP01015 | 0.402 | 1195.13 | 480.60 | Premium Binge Watchers | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk Newcomers | 1 |
| TP00447 | 0.443 | 1059.25 | 469.76 | At-Risk Newcomers | 0 |
| TP02113 | 0.745 | 621.59 | 463.35 | Settled Family Viewers | 1 |

Sum of revenue at risk for the 15: INR 8,716.53 per cycle. **12 of the 15 actually churned** (bar: at least 9; base rate 21%). This list is built from Part B test-set subscribers whose April outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

### Task 1 – reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds `Authorization: Bearer …` and `Content-Type` headers and the payload (`model "openai/gpt-4o-mini"`, messages, temperature, max_tokens), posts to `mock_llm.URL`, returns the text only on 200, retries only on 429 (at most 3 retries, sleeping `0.05 × 2**n` before retry n), raises `LLMError` immediately for 400, 401, 404 (and any other status), and logs a warning and counts it when `finish_reason` is `"length"`. `LLM_MODE=live` switches the transport to `requests.post` with the key from `LLM_API_KEY` (see Reproduce). `mock_llm.reset()` is called before each demonstration:

| Demonstration | Result |
|---|---|
| (a) No Authorization header | `LLMError` 401 "Missing or invalid Authorization header" |
| (a) Wrong URL (`…/chat/completion`) | `LLMError` 404 "Not Found" |
| (b) `max_tokens=3` | Text `"I am"`, finish_reason `"length"` noted (warning logged) |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) with "My name is Asha." + an assistant reply in the same list | "Your name is Asha." — the model has no memory; history must be resent |
| (d) 30 calls in a loop | 3 rate-limited responses recovered, 33 calls to `post` in total |

### Task 2 – prompts and few-shot classification

Chain: `ChatPromptTemplate.from_messages([("system", …), ("human", "{ticket}")]) | RunnableLambda(llm_step) | StrOutputParser()`, where `llm_step` converts `.to_messages()` (`system/human/ai` → `system/user/assistant`) and calls `call_llm`. 146 readable tickets (4 `...` tickets dropped).

- Weak: `TICKET CLASSIFIER. Classify the ticket.`
- Strong zero-shot: `TICKET CLASSIFIER.` + role (support-desk triage assistant) + task + the four labels `billing, signal, plan_change, cancellation` + "Respond with only the label, in lower case, with no other words." + "Do not create new labels."
- Few-shot: the strong prompt + the 13 examples as `Ticket: <text>` / `Label: <label>` lines.

| Prompt | Valid labels | Correct | Rate limits recovered |
|---|---|---|---|
| Weak | 0 of 146 (replies are sentences such as "This looks like a cancellation ticket because…") | n/a | 18 |
| Strong zero-shot | 146 | 123 (84.25%) | 18 |
| Few-shot | 146 | 142 (97.26%) | 18 |

`outputs/ticket_classification.csv` holds ticket_id, true_category, zero_shot, few_shot. The four tickets few-shot still gets wrong:

| ticket_id | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | "…My last recharge went through fine, now I want to move to the Premium plan." |
| T0094 | cancellation | signal | "I want to cancel my subscription because the picture keeps freezing." |
| T0110 | signal | cancellation | "…I do not want to cancel, but there is no signal since last night." |
| T0136 | signal | cancellation | same text as T0110 plus "Please help." |

What they have in common: each mentions two intents — the real request plus a second topic in passing (or negated). Fix: add few-shot examples of exactly this mixed pattern labelled by the main request, and tell the model to label the action the customer is asking for, ignoring topics that are mentioned as background or negated ("I do not want to cancel"). For ambiguous cases the classifier could also return a second label or a low-confidence flag so the ticket goes to a human.

Chain-of-thought prompting is worth its extra tokens when the answer needs several reasoning steps, such as weighing two intents, applying a multi-condition policy or doing arithmetic, because the model can reason before it commits. It is not needed here: a single short label for a one-sentence ticket is a pattern match the few-shot prompt already solves at 97%, and CoT would multiply output tokens (and cost) for every one of thousands of tickets while needing extra parsing to strip the reasoning.

### Task 3 – validated extraction

Pydantic `TicketRecord`: `subscriber_id: Optional[str]`, `category: Literal["billing","signal","plan_change","cancellation","other"]`, `urgency: int = Field(ge=1, le=5)`, `wants_refund: bool`.

| Hand-made input | Result | Field | Error type |
|---|---|---|---|
| urgency = "3" | coerced to int 3 | – | – |
| urgency = 9 | ValidationError | urgency | less_than_equal |
| category = "refund" | ValidationError | category | literal_error |

Chain: system message `TICKET EXTRACTOR. …` + `parser.get_format_instructions()` (inserted with `.partial`), human message = exactly the ticket text, then `llm_step`, then `PydanticOutputParser(pydantic_object=TicketRecord)`. On `OutputParserException` the bad reply is appended as an assistant message plus a user message `VALIDATION ERROR: <error>`, up to 2 retries; a ticket still failing is recorded as `manual_review` and the run continues. All 150 tickets after `mock_llm.reset()`:

| Outcome | Count |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (T0018, T0059, T0104, T0141 — the four `...` tickets) | 4 |
| Rate-limited responses recovered | 23 |

First-attempt failures: 32 in total — 16 not valid JSON (12 JSON wrapped in chatty prose with single quotes, 4 unreadable tickets) and 16 valid JSON breaking the schema (6 with urgency 7, 10 with category "Billing Issue"). Among the 146 valid records, 31 have wants_refund = true and 75 have a null subscriber_id. In production, `manual_review` tickets would go to a human queue with the original text and the model's last reply attached, the ticket would get a default priority so it is not lost, and the failure rate would be monitored (a spike suggests a prompt or model regression). Output: `outputs/ticket_extractions.jsonl` (ticket_id, status, attempts, record or null).

### Task 4 – retrieval-augmented policy assistant

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)`: starts at 0, 340, 680, …, while `start + overlap < len(text)`. 13 chunks: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

**(b) Store.** `chromadb.Client()` (in memory), collection with `configuration={"hnsw": {"space": "cosine"}}`, embedding function `embedding_functions.ONNXMiniLM_L6_V2()` (all-MiniLM-L6-v2 without PyTorch), ids `<file>#<n>`, metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity (1 − cosine distance) and text.

**(c) Retrieval evaluation (16 questions).**

| Metric | Value |
|---|---|
| Answerable questions with the correct file in the top 3 | 12 of 12 |
| Answerable questions with the correct top-1 file | 12 of 12 |
| Top-1 similarity, answerable | 0.334 to 0.637 (mean 0.514) |
| Top-1 similarity, unanswerable | cricket 0.069, paneer recipe −0.047, student discount 0.295, international roaming 0.304 |
| Keyword baseline, top-1 correct | 9 of 12 |

Keyword misses: "top-up money was deducted…" and "automatic payment does not go through" → cancellation policy, "switch to a cheaper pack right away" → retention offers policy. Meaning-based search wins because the questions use everyday words ("top-up", "cheaper pack", "automatic payment") that do not appear in the policies ("recharge", "downgrade", "auto-renew"); embeddings place synonyms close together, while keyword counts reward incidental overlap with words like "subscriber" or "account". The unanswerable question closest to being mistaken for an answerable one is "Is international roaming available on the mobile app?" (0.304, only 0.030 below the weakest answerable question), followed by "Does the company offer a student discount?" (0.295): both are phrased like genuine service questions and share topic words (app, discount, offer) with real policy text.

**(d) Calibration and grounding.** Threshold = midpoint of the lowest answerable (0.334) and highest unanswerable (0.304) top-1 similarity = **0.319**. The margin is thin: the window between the two ranges is only 0.030 wide (0.015 either side), so a different embedding build or a reworded question could flip a borderline case; on this run none flipped. `answer(question)` returns exactly `I don't have enough information to answer that.` without a model call when the best similarity is below the threshold; otherwise it sends a system message starting `POLICY ASSISTANT` that says to answer using only the context below and to say it does not have enough information otherwise, and a user message `CONTEXT:` / the three chunks each preceded by `[<file name>]` / `QUESTION:` / the question.

| Result | Value |
|---|---|
| Grounded answers containing the expected fact | 12 of 12 |
| Unanswerable questions answered with the fallback sentence | 4 of 4 |
| Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold) | all 16 get the same invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

One grounded answer (cash refund) comes back with a repeated fragment because the sentence is cut by a chunk boundary and appears in two overlapping chunks; it still contains "10 working days". Output: `outputs/rag_eval.csv` (question, expected_file, top1_source, top1_similarity, hit_at_3, grounded_answer, ungrounded_answer).

**(e) Chunk size.** Rebuilt with size 200 / overlap 30 (grounded prompt, no rejection threshold, to isolate the chunk-size effect):

| Setting | Chunks | Expected fact in top-3 chunks | Grounded answers with the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |

Lost with 200/30: "automatic payment" (the "retried twice" sentence was not retrieved, fallback answer), cash refund, cheaper pack and long-term discount (the retrieved chunks cut the key sentence in half, so the answer is a fragment that misses "10 working days", "next billing cycle" or "15 percent"). Smaller chunks cut more sentences at a boundary, so a fact and the words that make it findable often end up in different chunks; each chunk also carries less context, so its embedding matches the question less reliably.

### Task 5 – the Retention Copilot (`copilot.py`)

For each of the 15 subscribers: tenure_months and n_failed_6m are read from `data/tataplay.db` with SQL (failed sum with `COALESCE(…, 0)`); the full feature row is rebuilt from the subscriber's SQLite rows with `features.build_table` (the same function Part B uses; SQLite `None` converted to NaN); the saved `outputs/churn_model.joblib` re-scores it and the probability is asserted equal to the file's to 4 decimals (15 of 15 agree); risk band High ≥ 0.40, Medium ≥ 0.20, else Low; segment from `outputs/segments.csv`; top 3 chunks retrieved with `retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges`; one model call with a `RETENTION BRIEF` system message (one JSON object only, use only the policy context) and the `FACTS:` / `POLICY CONTEXT:` user message (integers written as integers). The reply is parsed with `PydanticOutputParser(RetentionBrief)` (subscriber_id str, risk_band Literal High/Medium/Low, recommended_action str, policy_source str) plus consistency checks (subscriber_id and risk_band equal to the ones sent, policy_source a real policy file), with the same `VALIDATION ERROR` retry as task 3.

| subscriber_id | Probability | Band | Tenure | Failed 6m | Segment | Recommended action |
|---|---|---|---|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Premium Binge Watchers | Auto-renew setup call and 7 day grace extension |
| TP02346 | 0.7270 | High | 52 | 4 | Premium Binge Watchers | Auto-renew setup call and 7 day grace extension |
| TP02228 | 0.5828 | High | 22 | 1 | Premium Binge Watchers | Loyalty discount of 15 percent on the next three recharges |
| TP00923 | 0.5319 | High | 46 | 1 | Premium Binge Watchers | Loyalty discount of 15 percent |
| TP00986 | 0.7046 | High | 0 | 0 | At-Risk Newcomers | Free add-on pack for 2 months |
| TP00453 | 0.5758 | High | 6 | 1 | At-Risk Newcomers | Free add-on pack for 2 months |
| TP00061 | 0.6887 | High | 0 | 0 | At-Risk Newcomers | Free add-on pack for 2 months |
| TP01620 | 0.6533 | High | 5 | 1 | At-Risk Newcomers | Free add-on pack for 2 months |
| TP00188 | 0.6572 | High | 38 | 3 | Settled Family Viewers | Auto-renew setup call and 7 day grace extension |
| TP02317 | 0.4429 | High | 34 | 2 | Premium Binge Watchers | Loyalty discount of 15 percent |
| TP01548 | 0.3662 | Medium | 34 | 2 | Premium Binge Watchers | No retention offer applies; keep monitoring the account |
| TP01015 | 0.4021 | High | 16 | 2 | Premium Binge Watchers | Loyalty discount of 15 percent |
| TP00834 | 0.6513 | High | 10 | 2 | At-Risk Newcomers | Free add-on pack for 2 months |
| TP00447 | 0.4435 | High | 1 | 0 | At-Risk Newcomers | Free add-on pack for 2 months |
| TP02113 | 0.7454 | High | 50 | 3 | Settled Family Viewers | Auto-renew setup call and 7 day grace extension |

| Summary | Value |
|---|---|
| Valid briefs (Pydantic + consistency checks) | 15 of 15, all on the first attempt |
| Per risk band | High 14, Medium 1 |
| Auto-renew setup call + 7 day grace extension | 4 |
| Loyalty discount of 15 percent | 4 |
| Free add-on pack for 2 months | 6 |
| "No retention offer applies" | 1 |
| policy_source | retention_offers_policy.txt for all 15 |
| Briefs that follow the rule below | 15 of 15 (asserted in code) |

TP01015's probability (0.4021) sits just above the 0.40 cut-off, so on this build it is High (14 / 1) rather than Medium as in the brief's reference (13 / 2); its offer follows the rule for its own band. Rule verified from `retention_offers_policy.txt`:

| Risk band and facts | Offer |
|---|---|
| High and 3 or more failed recharges in six months | Auto-renew setup call and 7 day grace extension (instead of a discount) |
| High, otherwise, tenure 12 months or more | Loyalty discount of 15 percent on the next three recharges |
| High, otherwise (tenure below 12 months) | Free add-on pack for 2 months |
| Medium or Low | No retention offer (offers go only to High risk or closure requests) |

Output: `outputs/retention_briefs.jsonl` (facts, file and re-scored probability, retrieved sources, status, attempts, validated brief).

## Limitations and Next Steps

1. **Synthetic data.** Every row comes from a generator with simple, known relationships (for example spend is almost a linear function of viewing), so scores such as R² 0.993 are far higher than real data would give. Next step: rerun the pipeline on a real, anonymised export.
2. **One time window.** One six-month window and one churn month (April 2026); the model has never been tested on a later month, so drift and seasonality are unknown. Next step: backtest on several rolling windows and monitor monthly.
3. **A deterministic mock, not a real model.** The classifier, extractor, policy answers and briefs come from rule-based `mock_llm.py`; exact counts like 142/146 would vary with a real model. Next step: run the same evaluations in `LLM_MODE=live` and compare.
4. **Priority list built from the test set.** The top-15 revenue-at-risk list uses test subscribers whose April outcome is already known; it illustrates the method and is not a forward-looking evaluation. Next step: score the current base as of the latest snapshot and measure the list's hit rate one month later.
5. **Thin retrieval margin.** The rejection threshold (0.319) sits in a window only 0.030 wide between answerable and unanswerable questions, measured on just 16 questions. Next step: a larger evaluation set, a re-ranker or hybrid keyword + embedding search, and a threshold tuned on more data.
6. **Model choice near the noise.** Validation and test costs for the forest and logistic regression differ by only a few thousand rupees on 480 rows, and the High/Medium cut-off sits right on one subscriber (TP01015). Next step: confidence intervals via bootstrapping, and recalibrating probabilities before applying fixed risk bands.
