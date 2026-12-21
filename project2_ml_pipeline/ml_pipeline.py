"""Project 2: scikit-learn ML Pipeline - will it rain tomorrow?

Order of the work (this order is important in the viva):
 1. load data, build the target
 2. SPLIT OFF THE TEST SET FIRST (random_state + stratify)
 3. baseline score
 4. ONE Pipeline = preprocessing (ColumnTransformer) + model
 5. cross-validated hyper-parameter search (GridSearchCV) on the TRAIN set only
 6. score on the held-out test set - ONCE
 7. save the Pipeline with joblib
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")  # save graphs to files, no window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "project1_etl_eda"))   # Project 1 code: config.py, load.py
import config
from load import read_csv

SEED = 42                      # one seed everywhere -> same result on every run
N_FOLDS = 5
OUT_DIR = HERE / "ml_output"
OUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------ 1. data + target
df = read_csv().sort_values(["city", "date"]).reset_index(drop=True)

# target = will it rain TOMORROW? (rain = 1 mm or more). shift(-1) takes the next day, per city.
df["rain_tomorrow"] = df.groupby("city")["is_rainy"].shift(-1)

# extra features, built only from today and the past
df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
df["rain_yesterday"] = df.groupby("city")["is_rainy"].shift(1)
df["rain_last_3days"] = df.groupby("city")["precipitation_sum"].transform(
    lambda s: s.rolling(3, min_periods=1).sum())

df = df.dropna(subset=["rain_tomorrow"])        # last day of each city has no "tomorrow"
df["rain_tomorrow"] = df["rain_tomorrow"].astype(int)

NUM = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "precipitation_sum",
       "wind_speed_10m_max", "temp_range", "rain_yesterday", "rain_last_3days", "month"]
CAT = ["city"]
X = df[NUM + CAT]
y = df["rain_tomorrow"]

print("TARGET: rain_tomorrow (1 = rain >= 1 mm tomorrow, 0 = no rain)")
print("TASK  : binary classification")
print("Class balance (whole data):")
print(y.value_counts(normalize=True).rename({0: "no rain", 1: "rain"}).round(3).to_string())

# ------------------------------------------------------------ 2. test set FIRST
# 80% train / 20% test. stratify=y keeps the same rain share in both parts
# (rain is rare, so a plain random split could give the test set too few rainy days).
# random_state makes the split the same on every run.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
print(f"\nTrain rows: {len(X_train)}   Test rows: {len(X_test)}  (test set is now locked away)")
print(f"Rain share  train: {y_train.mean():.1%}   test: {y_test.mean():.1%}")

# ------------------------------------------------------------ 3. baseline
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)   # always says "no rain"
base_pred = baseline.predict(X_train)
print(f"\nBASELINE (always 'no rain') on train: accuracy={accuracy_score(y_train, base_pred):.3f}  "
      f"F1={f1_score(y_train, base_pred, zero_division=0):.3f}")
print("-> accuracy looks high but F1 is 0, so accuracy alone is a bad metric here.")

# ------------------------------------------------------------ 4. ONE Pipeline
# Every step below is FITTED only on the training part of each CV fold.
# If the imputer / scaler were fitted on all data before splitting, the mean and
# std of the validation/test rows would leak into training (data leakage).
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),     # fill missing numbers
                      ("scale", StandardScaler())]), NUM),              # same scale for all numbers
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),               # city -> 0/1 columns
])

pipe = Pipeline([("prep", preprocess),
                 ("model", LogisticRegression(max_iter=1000))])   # placeholder, the grid swaps it

# ------------------------------------------------------------ 5. cross-validated search
# "model__C" = <step name in the Pipeline>__<parameter name>. Plain "C" would not work,
# because the Pipeline has no parameter C itself, only its step "model" has.
param_grid = [
    {"model": [LogisticRegression(max_iter=1000, class_weight="balanced")],
     "model__C": [0.01, 0.1, 1, 10]},
    {"model": [RandomForestClassifier(random_state=SEED, class_weight="balanced")],
     "model__n_estimators": [100, 300],
     "model__max_depth": [5, 10, None],
     "model__min_samples_leaf": [1, 5]},
]
cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)  # each fold keeps rain share
# scoring="f1": F1 balances precision and recall for the rare "rain" class (accuracy would not).
search = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)

n_combos = len(ParameterGrid(param_grid))
print(f"\nSEARCH: {n_combos} parameter combinations x {N_FOLDS} folds = {n_combos * N_FOLDS} fits "
      f"(+1 final refit on all training rows)")
search.fit(X_train, y_train)      # only the training data is used here

print("Best parameters:", {k: v for k, v in search.best_params_.items()})
print(f"Best CV F1 score: {search.best_score_:.3f}")

# ------------------------------------------------------------ 6. test set - used ONCE
best = search.best_estimator_
pred = best.predict(X_test)

results = {
    "target": "rain_tomorrow (rain >= 1 mm)",
    "seed": SEED,
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "baseline_accuracy": round(accuracy_score(y_train, base_pred), 4),
    "baseline_f1": round(f1_score(y_train, base_pred, zero_division=0), 4),
    "total_fits": n_combos * N_FOLDS,
    "best_params": {k: str(v) for k, v in search.best_params_.items()},
    "cv_f1": round(search.best_score_, 4),
    "test_accuracy": round(accuracy_score(y_test, pred), 4),
    "test_precision": round(precision_score(y_test, pred, zero_division=0), 4),
    "test_recall": round(recall_score(y_test, pred, zero_division=0), 4),
    "test_f1": round(f1_score(y_test, pred, zero_division=0), 4),
}
# extra numbers for the website (confusion matrix, model comparison, top features)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
results["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
results["best_model_name"] = type(best.named_steps["model"]).__name__
cvr = pd.DataFrame(search.cv_results_)
cvr["model_name"] = cvr["param_model"].map(lambda m: type(m).__name__)
results["cv_by_model"] = {k: round(float(v), 4) for k, v in cvr.groupby("model_name")["mean_test_score"].max().items()}
results["n_features_in"] = len(NUM + CAT)
_m = best.named_steps["model"]
if hasattr(_m, "feature_importances_"):
    _names = best.named_steps["prep"].get_feature_names_out()
    _imp = pd.Series(_m.feature_importances_, index=_names).sort_values(ascending=False).head(8)
    results["top_features"] = [{"name": n.split("__", 1)[-1], "importance": round(float(v), 4)} for n, v in _imp.items()]

print("\n=== HELD-OUT TEST SET (touched once) ===")
print(classification_report(y_test, pred, target_names=["no rain", "rain"], zero_division=0))
print(f"CV F1 = {results['cv_f1']}   Test F1 = {results['test_f1']}   "
      f"gap = {abs(results['cv_f1'] - results['test_f1']):.3f}")
print("A small gap means the model generalises. A big gap (CV much higher) means overfitting.")

# ------------------------------------------------------------ 7. save
(OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
    OUT_DIR / "cv_results.csv", index=False)
joblib.dump(best, OUT_DIR / "rain_model.joblib")      # the WHOLE pipeline (prep + model)

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["no rain", "rain"],
                                        cmap="Blues", ax=ax)
ax.set_title("Confusion matrix (test set)")
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)

model = best.named_steps["model"]
if hasattr(model, "feature_importances_"):
    names = best.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(model.feature_importances_, index=names).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.plot.barh(ax=ax)
    ax.set_title("Top 10 most important features")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=150)

print("\nSaved model, results and graphs in", OUT_DIR)