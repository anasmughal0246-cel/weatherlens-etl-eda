"""Viva helper: trace ONE batch through the model and print the tensor shape after every layer.
Run:  python trace_batch.py
"""
import torch

import dl_common as dl

data = dl.make_splits()
loader = dl.make_loader(data["train"], batch_size=64, shuffle=False)
X, y = next(iter(loader))                               # one batch

model = dl.RainNet(X.shape[1], hidden=32, n_layers=2, dropout=0.2)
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
loss = dl.make_loss(data["train"][1])(logits, y)
print("loss (one number):", tuple(loss.shape), round(loss.item(), 4))