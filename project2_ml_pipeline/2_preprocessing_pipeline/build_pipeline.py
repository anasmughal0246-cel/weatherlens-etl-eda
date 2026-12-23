"""Card 2 - Preprocessing in the Pipeline.

ONE Pipeline = preprocessing (ColumnTransformer) + model.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p2_setup  # noqa: E402,F401  (stage folders -> import path)

from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402


def make_pipeline(NUM, CAT):
    # Every step below is FITTED only on the training part of each CV fold.
    # If the imputer / scaler were fitted on all data before splitting, the mean and
    # std of the validation/test rows would leak into training (data leakage).
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),     # fill missing numbers
                          ("scale", StandardScaler())]), NUM),              # same scale for all numbers
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),               # city -> 0/1 columns
    ])
    return Pipeline([("prep", preprocess),
                     ("model", LogisticRegression(max_iter=1000))])   # placeholder, the grid swaps it
