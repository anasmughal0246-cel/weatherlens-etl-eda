"""Card 5 - Saved model (part 1): save the whole Pipeline with joblib."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p2_setup  # noqa: E402,F401  (stage folders -> import path)

import json  # noqa: E402

import joblib  # noqa: E402
import pandas as pd  # noqa: E402


def save_all(best, search, results):
    out = p2_setup.OUT_DIR
    (out / "results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
        out / "cv_results.csv", index=False)
    joblib.dump(best, out / "rain_model.joblib")      # the WHOLE pipeline (prep + model)
