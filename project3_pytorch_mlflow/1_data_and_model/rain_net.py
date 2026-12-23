"""Card 1 - Data and model (part 2): the neural network (nn.Module) and the loss function."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p3_setup  # noqa: E402,F401  (stage folders -> import path)

import torch  # noqa: E402
from torch import nn  # noqa: E402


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


def make_loss(y_train):
    """BCEWithLogitsLoss = sigmoid + binary cross-entropy in one stable step.
    pos_weight = (no-rain rows) / (rain rows) makes a missed rainy day cost more."""
    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos))
