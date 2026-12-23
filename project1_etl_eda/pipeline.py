import pandas as pd

import p1_setup  # noqa: F401  (stage folders -> import path)
import config
from extract import extract
from load import load, load_csv
from transform import transform

all_good = []
all_bad = []

for city, (lat, lon) in config.CITIES.items():
    print(f"Processing {city}...")
    raw = extract(city, lat, lon)
    good, bad = transform(city, raw)
    print(f"  valid rows: {len(good)}, rejected rows: {len(bad)}")
    all_good.append(good)
    all_bad.append(bad)

clean = pd.concat(all_good, ignore_index=True)
load(clean, "daily_weather")       # SQLite (used by the dashboard / Project 2)
load_csv(clean)                    # CSV  (data/weather_clean.csv)

rejected = pd.concat(all_bad, ignore_index=True)
if not rejected.empty:
    load(rejected.astype(str), "rejected_rows")
    load_csv(rejected, config.REJECTED_CSV_PATH)

print("Done! Data saved in", config.DB_PATH, "and", config.CSV_PATH)