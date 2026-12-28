import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p1_setup  # noqa: E402,F401  (stage folders -> import path)

import pandas as pd
from pydantic import ValidationError

from schemas import DailyWeather


def transform(city, raw):
    """Turn raw JSON into a clean DataFrame. Returns (good_rows, bad_rows)."""
    df = pd.DataFrame(raw["daily"])
    df = df.rename(columns={"time": "date"})
    df["city"] = city

    # cleaning with pandas
    before = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    num_cols = [c for c in df.columns if c not in ("date", "city")]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")  # text -> number
    print(f"  missing values: {int(df.isna().sum().sum())}")
    df = df.drop_duplicates(subset=["city", "date"])
    print(f"  rows before: {before}, after removing duplicates: {len(df)}")

    good = []
    bad = []
    for row in df.to_dict("records"):
        # NaN -> None so Pydantic accepts missing values
        row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        try:
            good.append(DailyWeather(**row).model_dump())
        except ValidationError as error:
            row["error"] = str(error)
            bad.append(row)

    good_df = pd.DataFrame(good)
    bad_df = pd.DataFrame(bad)

    # extra columns that will be useful in Project 2 and 3
    good_df["date"] = pd.to_datetime(good_df["date"])
    good_df["month"] = good_df["date"].dt.month
    good_df["is_rainy"] = (good_df["precipitation_sum"] >= 1).astype(int)

    return good_df, bad_df