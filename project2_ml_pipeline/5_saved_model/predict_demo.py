"""Card 5 - Saved model (part 2): reload the saved Pipeline with joblib and predict ONE new row.
Live demo for the viva.   Run:  python 5_saved_model/predict_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p2_setup  # noqa: E402

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

model = joblib.load(p2_setup.OUT_DIR / "rain_model.joblib")

# one new day: hot, humid-season Lahore day that already had some rain
new_row = pd.DataFrame([{
    "temperature_2m_max": 33.0, "temperature_2m_min": 26.0, "temperature_2m_mean": 29.5,
    "precipitation_sum": 8.0, "wind_speed_10m_max": 18.0, "temp_range": 7.0,
    "rain_yesterday": 1, "rain_last_3days": 12.0, "month": 8, "city": "Lahore",
}])

print(new_row.T)
print("Prediction (1 = rain tomorrow):", model.predict(new_row)[0])
if hasattr(model, "predict_proba"):
    print(f"Probability of rain: {model.predict_proba(new_row)[0][1]:.1%}")
