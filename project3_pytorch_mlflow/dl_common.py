"""Project 3 (PyTorch + MLflow): shared building blocks.

Used by dl_tune.py, dl_final.py, trace_batch.py and predict_mlflow.py.
  1. data   : same rain-tomorrow data as Project 2, split into train / validation / test
  2. Dataset + DataLoader
  3. model  : a small neural network (nn.Module)
  4. loss   : BCEWithLogitsLoss with pos_weight (rain is the rare class)
  5. loops  : train_one_epoch (zero_grad, forward, loss, backward, step) and evaluate (eval + no_grad)
"""
import copy

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "project1_etl_eda"))   # Project 1 code: config.py, load.py
import config
from load import read_csv

SEED = 42
EXPERIMENT = "rain-tomorrow-pytorch"
TRACKING_URI = "sqlite:///" + (HERE / "mlflow.db").as_posix()   # all runs live in mlflow.db
OUT_DIR = HERE / "dl_output"
OUT_DIR.mkdir(exist_ok=True)
NUM = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "precipitation_sum",
       "wind_speed_10m_max", "temp_range", "rain_yesterday", "rain_last_3days", "month"]
CAT = ["city"]


def setup_mlflow():
    """Tell MLflow where to store runs, and put them in one named experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)


def set_seed(seed=SEED):
    """Same seed everywhere -> same numbers on every run."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------ 1. data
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


# ------------------------------------------------------------ 2. Dataset + DataLoader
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


# ------------------------------------------------------------ 3. model
class RainNet(nn.Module):
    """Input 12 numbers -> [Linear -> ReLU -> Dropout] x n_layers -> Linear -> 1 number (logit)."""

    def __init__(self, in_features, hidden=32, n_layers=2, dropout=0.2):
        super().__init__()
        layers, size = [], in_features
        for _ in range(n_layers):
            layers += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        layers.append(nn.Linear(size, 1))     # no sigmoid here: the loss function adds it
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)         # (batch, 1) -> (batch,)


# ------------------------------------------------------------ 4. loss
def make_loss(y_train):
    """BCEWithLogitsLoss = sigmoid + binary cross-entropy in one stable step.
    pos_weight = (no-rain rows) / (rain rows) makes a missed rainy day cost more."""
    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos))


# ------------------------------------------------------------ 5. loops
def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()                              # dropout ON
    total = 0.0
    for X, y in loader:
        optimizer.zero_grad()                  # 1. clear old gradients (they add up otherwise)
        logits = model(X)                      # 2. forward pass
        loss = loss_fn(logits, y)              # 3. how wrong are we?
        loss.backward()                        # 4. backward pass: gradient of loss for every weight
        optimizer.step()                       # 5. move every weight a small step downhill
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def evaluate(model, loader, loss_fn):
    model.eval()                               # dropout OFF -> stable, repeatable predictions
    total, probs, targets = 0.0, [], []
    with torch.no_grad():                      # no gradients: faster, less memory, nothing is trained
        for X, y in loader:
            logits = model(X)
            total += loss_fn(logits, y).item() * len(y)
            probs.append(torch.sigmoid(logits))
            targets.append(y)
    probs = torch.cat(probs).numpy()
    targets = torch.cat(targets).numpy()
    return total / len(loader.dataset), probs, targets


def scores(probs, targets, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(targets, pred),
        "precision": precision_score(targets, pred, zero_division=0),
        "recall": recall_score(targets, pred, zero_division=0),
        "f1": f1_score(targets, pred, zero_division=0),
    }


def fit(params, data, max_epochs=40, patience=5, on_epoch=None):
    """Train with early stopping on validation loss.

    Early stopping = our answer to overfitting: when validation loss has not improved for
    `patience` epochs we stop and go back to the best epoch's weights.
    Returns (best_model, history).
    """
    set_seed()
    train_loader = make_loader(data["train"], params["batch_size"], shuffle=True)
    val_loader = make_loader(data["val"], 512, shuffle=False)
    loss_fn = make_loss(data["train"][1])

    model = RainNet(data["train"][0].shape[1], params["hidden"], params["n_layers"], params["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        tr = train_one_epoch(model, train_loader, loss_fn, optimizer)
        vl, probs, targets = evaluate(model, val_loader, loss_fn)
        f1 = scores(probs, targets)["f1"]
        history["train_loss"].append(tr)
        history["val_loss"].append(vl)
        history["val_f1"].append(f1)
        if on_epoch:
            on_epoch(epoch, tr, vl, f1)            # MLflow logging / Optuna pruning hook
        if vl < best_loss - 1e-4:
            best_loss, best_state, best_epoch, bad = vl, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return model, history


def save_prep(prep):
    path = OUT_DIR / "preprocessor.joblib"
    joblib.dump(prep, path)
    return path