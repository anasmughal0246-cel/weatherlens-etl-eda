"""Card 4 - MLflow tracking (helpers): where runs are stored, and saving the preprocessor."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p3_setup  # noqa: E402,F401  (stage folders -> import path)

import joblib  # noqa: E402
import mlflow  # noqa: E402


def setup_mlflow():
    """Tell MLflow where to store runs, and put them in one named experiment."""
    mlflow.set_tracking_uri(p3_setup.TRACKING_URI)
    mlflow.set_experiment(p3_setup.EXPERIMENT)


def save_prep(prep):
    path = p3_setup.OUT_DIR / "preprocessor.joblib"
    joblib.dump(prep, path)
    return path
