# Customer Churn Prediction

An end-to-end churn prediction pipeline built on a synthetic subscription
business dataset, with a deliberate focus on realistic, defensible modeling
decisions rather than chasing an inflated accuracy number.

## Dataset

10,000 customers, 32 raw attributes covering demographics, usage/engagement,
billing, support interactions, and satisfaction surveys. Churn rate is
**10.2%** (imbalanced).

**Data quality notes**:
- `city` values don't correspond to `country` values (e.g. a "Bangladesh"
  customer based in "London") — a strong indicator the data is synthetically
  generated. `city` was dropped since it carries no reliable signal.
- `complaint_type` was null for ~20% of customers — these are customers who
  never filed a complaint, so nulls were encoded as `"No Complaint"` rather
  than imputed.
- Every raw numeric feature has weak individual correlation with churn
  (all `|r| < 0.16`), and churn rate barely moves across categorical
  segments. This dataset has a
  much weaker signal than a typical churn dataset — see "Results" for how
  that shaped the modeling approach.

## Pipeline

1. **Cleaning** — drop unreliable/identifier columns, encode missing
   `complaint_type` as its own category.
2. **Feature engineering** — since raw features carry weak individual
   signal, engineered ratios and interactions to help tree-based models
   find nonlinear patterns: `support_tickets_per_month`, `revenue_per_month`,
   `is_low_engagement` (composite activity flag), `billing_friction`
   (payment failures × recent price increase, encoded numerically before
   multiplying), `slow_support_experience`, and `sentiment_gap` (disagreement
   between NPS and CSAT).
3. **Preprocessing** — scaling for numeric features, one-hot encoding for
   categoricals.
4. **Class imbalance handling** — SMOTE applied inside the cross-validation
   pipeline (`imblearn.Pipeline`) so synthetic samples never leak into
   validation folds.
5. **Model selection & tuning** — baseline 5-fold CV across Logistic
   Regression, Random Forest, and XGBoost, then `RandomizedSearchCV` tuning
   applied to **both** tree-based candidates (not just the one that looked
   best untuned), so the final choice is made after each got a fair shot.
6. **Threshold tuning** — see "Results" below for why this step mattered.
7. **Evaluation** — held-out 20% test set, never touched during tuning.

## Results

**Baseline comparison** (5-fold CV, default hyperparameters, ROC-AUC):

| Model | CV ROC-AUC |
|---|---|
| Random Forest | 0.785 |
| XGBoost | 0.747 |
| Logistic Regression | 0.740 |

Random Forest looked strongest untuned — but untuned rankings can flip once
each model gets its own hyperparameter search, so both tree-based models
were tuned before picking a winner:

| Model | Tuned CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| Random Forest (tuned) | 0.789 | 0.791 |
| **XGBoost (tuned)** | **0.798** | **0.796** |

XGBoost overtook Random Forest once both were tuned, and was selected as the
final model.

At XGBoost's **default 0.5 probability cutoff**, though, it predicted almost
no one would churn:

| XGBoost (tuned hyperparameters) | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|
| Default threshold (0.5) | 0.48 | 0.05 | 0.10 |

**ROC-AUC measures ranking quality, not whether the default threshold is
usable.** On a dataset this imbalanced and this weakly separable, that gap
matters and shouldn't be glossed over.

**Fix — threshold tuning:** using out-of-fold predictions from
`cross_val_predict` (so the test set stays untouched), I found the
probability threshold that maximizes F1 on the training data via the
precision-recall curve, then applied it to the held-out test set:

| XGBoost | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|
| Default threshold (0.5) | 0.48 | 0.05 | 0.10 |
| **Tuned threshold (0.146)** | **0.25** | **0.84** | **0.38** |

This is a genuine trade-off, not a free lunch: precision drops from 0.48 to
0.25, meaning 3 in 4 flagged customers won't actually churn. For a churn
*prevention* use case, that's usually the right trade — a missed churner
costs more than a wasted retention offer — but it's a business call, not a
purely technical one. See the confusion matrix in `02-model.ipynb` for the
full breakdown.

## A bug worth documenting

An earlier version of the feature engineering computed `billing_friction` as
`payment_failures * price_increase_last_3m` while `price_increase_last_3m`
was still a raw `"Yes"`/`"No"` string. Python doesn't raise an error for
`int * str` — it performs string repetition (`3 * "Yes"` → `"YesYesYes"`),
so the column silently filled with values like `"No"`, `"NoNo"`,
`"YesYesYes"` instead of a numeric interaction term, and got one-hot encoded
as a near-meaningless high-cardinality categorical. Fixed in `01-EDA.ipynb`
by mapping the flag to `1`/`0` before multiplying. Re-running the pipeline
after the fix changed the numbers only slightly — a reminder that silent
type-coercion bugs like this one don't always announce themselves with an
obviously broken result, which is exactly what makes them worth checking
for deliberately rather than assuming a notebook "ran fine" means it
"ran correctly."

## Project structure

```
customer_churn_project/
├── __results__files/                     # exported EDA plots (referenced in 01-EDA.ipynb)
├── models/
│   ├── customer_churn_model.joblib
│   └── best_threshold.joblib
├── notebooks/
│   ├── 01-EDA.ipynb                      # cleaning, feature engineering, EDA
│   └── 02-model.ipynb                    # model comparison, tuning, threshold selection
├── app.py                                # Streamlit dashboard
├── customer_churn_business_dataset.csv   # raw data
├── customer_churn_feature_engineered.csv # output of 01-EDA.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01-EDA.ipynb     # cleans data, engineers features, saves the feature-engineered CSV
jupyter notebook notebooks/02-model.ipynb   # compares models, tunes both candidates, picks threshold, saves model + threshold
streamlit run app.py                        # launch the interactive dashboard
```

## What I'd highlight about this project

- Recognizing that a model can have a strong ROC-AUC and still be useless
  at its default operating point — and knowing how to diagnose and fix that
  with a data-driven threshold instead of guessing.
- Tuning every serious candidate before picking a winner, instead of locking
  in whichever model looked best with default hyperparameters.
- Being transparent about a dataset's actual signal strength (weak here)
  instead of cherry-picking a metric that looks better than the model
  really is.
- Choosing an evaluation metric (recall on the minority class) that matches
  the actual business cost of a false negative in a churn-prevention context.
- Catching and documenting a silent type-coercion bug in feature engineering
  rather than letting a shipped model quietly train on garbage inputs.

## License

MIT — see `LICENSE`.
