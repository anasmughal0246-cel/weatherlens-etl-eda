"""Card 1 - Problem and data split.

Builds the target (rain tomorrow?), splits off the TEST set first, and scores the baseline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p2_setup  # noqa: E402,F401  (stage folders -> import path)

from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from load import read_csv  # noqa: E402

NUM = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "precipitation_sum",
       "wind_speed_10m_max", "temp_range", "rain_yesterday", "rain_last_3days", "month"]
CAT = ["city"]


def build_data():
    """Clean CSV from Project 1 -> features X and target y (rain_tomorrow)."""
    df = read_csv().sort_values(["city", "date"]).reset_index(drop=True)

    # target = will it rain TOMORROW? (rain = 1 mm or more). shift(-1) takes the next day, per city.
    df["rain_tomorrow"] = df.groupby("city")["is_rainy"].shift(-1)

    # extra features, built only from today and the past
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    df["rain_yesterday"] = df.groupby("city")["is_rainy"].shift(1)
    df["rain_last_3days"] = df.groupby("city")["precipitation_sum"].transform(
        lambda s: s.rolling(3, min_periods=1).sum())

    df = df.dropna(subset=["rain_tomorrow"])        # last day of each city has no "tomorrow"
    df["rain_tomorrow"] = df["rain_tomorrow"].astype(int)

    X = df[NUM + CAT]
    y = df["rain_tomorrow"]

    print("TARGET: rain_tomorrow (1 = rain >= 1 mm tomorrow, 0 = no rain)")
    print("TASK  : binary classification")
    print("Class balance (whole data):")
    print(y.value_counts(normalize=True).rename({0: "no rain", 1: "rain"}).round(3).to_string())
    return X, y


def split_test_first(X, y):
    """80% train / 20% test. stratify=y keeps the same rain share in both parts
    (rain is rare, so a plain random split could give the test set too few rainy days).
    random_state makes the split the same on every run."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=p2_setup.SEED, stratify=y)
    print(f"\nTrain rows: {len(X_train)}   Test rows: {len(X_test)}  (test set is now locked away)")
    print(f"Rain share  train: {y_train.mean():.1%}   test: {y_test.mean():.1%}")
    return X_train, X_test, y_train, y_test


def score_baseline(X_train, y_train):
    """Dumbest possible model: always says 'no rain'. Our real model must beat this."""
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_pred = baseline.predict(X_train)
    print(f"\nBASELINE (always 'no rain') on train: accuracy={accuracy_score(y_train, base_pred):.3f}  "
          f"F1={f1_score(y_train, base_pred, zero_division=0):.3f}")
    print("-> accuracy looks high but F1 is 0, so accuracy alone is a bad metric here.")
    return base_pred
