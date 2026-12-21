"""Reload the saved Pipeline with joblib and predict ONE new row (live demo for the viva)."""
import joblib
import pandas as pd

from pathlib import Path

model = joblib.load(Path(__file__).resolve().parent / "ml_output" / "rain_model.joblib")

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