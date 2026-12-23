"""Viva helper (card 1): trace ONE batch through the model and print the tensor shape after every layer.
Run:  python 1_data_and_model/trace_batch.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p3_setup  # noqa: E402,F401  (stage folders -> import path)

import torch  # noqa: E402

from data_splits import make_loader, make_splits  # noqa: E402
from rain_net import RainNet, make_loss  # noqa: E402

data = make_splits()
loader = make_loader(data["train"], batch_size=64, shuffle=False)
X, y = next(iter(loader))                               # one batch

model = RainNet(X.shape[1], hidden=32, n_layers=2, dropout=0.2)
model.eval()
print("Dataset rows (train):", len(loader.dataset), "  batches per epoch:", len(loader))
print("one batch  X:", tuple(X.shape), "  y:", tuple(y.shape))
print("-" * 55)
out = X
with torch.no_grad():
    for layer in model.net:
        out = layer(out)
        print(f"after {layer.__class__.__name__:<8} -> {tuple(out.shape)}")
print("-" * 55)
logits = model(X)
print("forward() result (logits):", tuple(logits.shape), " <- one number per row")
loss = make_loss(data["train"][1])(logits, y)
print("loss (one number):", tuple(loss.shape), round(loss.item(), 4))
