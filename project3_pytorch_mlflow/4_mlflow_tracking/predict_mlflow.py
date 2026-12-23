"""Card 4 - MLflow tracking. Project 3, step 3: load the model logged in MLflow and predict ONE new row (live demo).
Run:  python 4_mlflow_tracking/predict_mlflow.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p3_setup  # noqa: E402,F401  (stage folders -> import path)


import joblib  # noqa: E402
import mlflow  # noqa: E402
import mlflow.pytorch  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

mlflow.set_tracking_uri(p3_setup.TRACKING_URI)
run_id = (p3_setup.OUT_DIR / "final_run_id.txt").read_text().strip()

model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")          # model stored by MLflow
prep_file = mlflow.artifacts.download_artifacts(f"runs:/{run_id}/preprocessor/preprocessor.joblib")
prep = joblib.load(prep_file)                                        # same scaler/encoder as training

new_row = pd.DataFrame([{
    "temperature_2m_max": 33.0, "temperature_2m_min": 26.0, "temperature_2m_mean": 29.5,
    "precipitation_sum": 8.0, "wind_speed_10m_max": 18.0, "temp_range": 7.0,
    "rain_yesterday": 1, "rain_last_3days": 12.0, "month": 8, "city": "Lahore",
}])
X = torch.from_numpy(prep.transform(new_row).astype("float32"))

model.eval()
with torch.no_grad():
    prob = torch.sigmoid(model(X)).item()
print("Loaded from MLflow run:", run_id)
print(new_row.T)
print("Prediction (1 = rain tomorrow):", int(prob >= 0.5))
print(f"Probability of rain: {prob:.1%}")
