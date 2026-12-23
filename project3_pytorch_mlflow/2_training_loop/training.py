"""Card 2 - Training loop: train_one_epoch, evaluate, scores and fit (early stopping)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p3_setup  # noqa: E402,F401  (stage folders -> import path)

import copy  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402

from data_splits import make_loader  # noqa: E402
from rain_net import RainNet, make_loss  # noqa: E402


def set_seed(seed=p3_setup.SEED):
    """Same seed everywhere -> same numbers on every run."""
    np.random.seed(seed)
    torch.manual_seed(seed)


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
