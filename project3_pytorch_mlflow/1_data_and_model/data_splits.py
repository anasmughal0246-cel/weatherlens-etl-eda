"""Card 1 - Data and model (part 1): data, splits, Dataset and DataLoader."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p3_setup  # noqa: E402,F401  (stage folders -> import path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402,F401
import torch  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from load import read_csv  # noqa: E402

SEED = p3_setup.SEED
NUM = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "precipitation_sum",
       "wind_speed_10m_max", "temp_range", "rain_yesterday", "rain_last_3days", "month"]
CAT = ["city"]


def build_frame():
    """Clean CSV from Project 1 -> features (today + past) and target rain_tomorrow."""
    df = read_csv().sort_values(["city", "date"]).reset_index(drop=True)
    df["rain_tomorrow"] = df.groupby("city")["is_rainy"].shift(-1)
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    df["rain_yesterday"] = df.groupby("city")["is_rainy"].shift(1)
    df["rain_last_3days"] = df.groupby("city")["precipitation_sum"].transform(
        lambda s: s.rolling(3, min_periods=1).sum())
    df = df.dropna(subset=["rain_tomorrow"])
    df["rain_tomorrow"] = df["rain_tomorrow"].astype(int)
    return df[NUM + CAT], df["rain_tomorrow"]


def make_splits():
    """Test set first (same split as Project 2), then validation from the training part.

    train 64% / validation 16% / test 20%.  stratify keeps the rain share equal everywhere.
    The scaler/encoder is fitted on TRAIN only, so nothing leaks from validation or test.
    """
    X, y = build_frame()
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.2, random_state=SEED, stratify=y_tmp)

    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])
    prep.fit(X_train)                                       # fit on train only

    def to_np(Xp):
        return prep.transform(Xp).astype(np.float32)        # float32: what PyTorch layers expect

    return {
        "prep": prep,
        "train": (to_np(X_train), y_train.to_numpy().astype(np.float32)),
        "val": (to_np(X_val), y_val.to_numpy().astype(np.float32)),
        "test": (to_np(X_test), y_test.to_numpy().astype(np.float32)),
    }


class RainDataset(Dataset):
    """Wraps numpy arrays so DataLoader can ask for one row at a time."""

    def __init__(self, X, y):
        self.X = torch.from_numpy(X)          # tensor of shape (rows, 12)
        self.y = torch.from_numpy(y)          # tensor of shape (rows,)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def make_loader(arrays, batch_size, shuffle):
    X, y = arrays
    return DataLoader(RainDataset(X, y), batch_size=batch_size, shuffle=shuffle)
