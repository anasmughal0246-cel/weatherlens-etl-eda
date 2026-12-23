# Project 2: scikit-learn Pipeline

Each rubric card has its own folder.

| Rubric card | Folder | File | What it does |
|---|---|---|---|
| Problem and data split | `1_problem_and_split/` | `problem_split.py` | target `rain_tomorrow`, class balance, test set split off FIRST (`random_state`, `stratify`), baseline |
| Preprocessing in the Pipeline | `2_preprocessing_pipeline/` | `build_pipeline.py` | one `Pipeline`: `ColumnTransformer` (imputer, scaler, one-hot) + model |
| Cross-validated search | `3_cv_search/` | `cv_search.py` | `GridSearchCV`, `model__C` style names, 5 folds, scoring F1, 16 x 5 = 80 fits |
| Held-out test evaluation | `4_test_evaluation/` | `evaluate_test.py` | test set used once; precision, recall, F1, confusion matrix, CV vs test gap |
| Saved model | `5_saved_model/` | `save_model.py`, `predict_demo.py` | save with `joblib`; reload and predict one new row |

Shared files: `ml_pipeline.py` (runs the 5 stages in order), `p2_setup.py` (seed, folds, paths, import path), `ml_output/` (results, model, graphs).

Run from this folder:

```
python ml_pipeline.py
python 5_saved_model/predict_demo.py
```
