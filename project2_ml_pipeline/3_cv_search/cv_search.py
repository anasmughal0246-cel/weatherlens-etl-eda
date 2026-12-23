"""Card 3 - Cross-validated search (GridSearchCV on the TRAIN set only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p2_setup  # noqa: E402,F401  (stage folders -> import path)

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold  # noqa: E402

SEED, N_FOLDS = p2_setup.SEED, p2_setup.N_FOLDS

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


def run_search(pipe, X_train, y_train):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)  # each fold keeps rain share
    # scoring="f1": F1 balances precision and recall for the rare "rain" class (accuracy would not).
    search = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)

    n_combos = len(ParameterGrid(param_grid))
    print(f"\nSEARCH: {n_combos} parameter combinations x {N_FOLDS} folds = {n_combos * N_FOLDS} fits "
          f"(+1 final refit on all training rows)")
    search.fit(X_train, y_train)      # only the training data is used here

    print("Best parameters:", {k: v for k, v in search.best_params_.items()})
    print(f"Best CV F1 score: {search.best_score_:.3f}")
    return search, n_combos
