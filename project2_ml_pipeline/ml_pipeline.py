"""Project 2: scikit-learn ML Pipeline - will it rain tomorrow?

Runs the 5 rubric cards in order. Each card has its own folder:
 1_problem_and_split/       target, TEST SET FIRST (random_state + stratify), baseline
 2_preprocessing_pipeline/  ONE Pipeline = ColumnTransformer + model
 3_cv_search/               GridSearchCV on the TRAIN set only
 4_test_evaluation/         score on the held-out test set - ONCE
 5_saved_model/             save with joblib (predict_demo.py reloads it)
Run:  python ml_pipeline.py
"""
import p2_setup

from build_pipeline import make_pipeline
from cv_search import run_search
from evaluate_test import evaluate_once, save_plots
from problem_split import CAT, NUM, build_data, score_baseline, split_test_first
from save_model import save_all

# 1. problem and data split
X, y = build_data()
X_train, X_test, y_train, y_test = split_test_first(X, y)
base_pred = score_baseline(X_train, y_train)

# 2. one Pipeline
pipe = make_pipeline(NUM, CAT)

# 3. cross-validated search
search, n_combos = run_search(pipe, X_train, y_train)

# 4. held-out test evaluation (once)
best, pred, results = evaluate_once(search, n_combos, X_train, X_test, y_train, y_test, base_pred, NUM, CAT)

# 5. save
save_all(best, search, results)
save_plots(best, y_test, pred)
print("\nSaved model, results and graphs in", p2_setup.OUT_DIR)
