"""Project 3, step 2: train the best model, score the TEST set once, log everything to MLflow.

Reads dl_output/best_params.json (written by dl_tune.py).
Logged to MLflow: parameters, per-epoch loss curves, test metrics, loss_curve.png,
the preprocessor and the trained PyTorch model itself.
Run:  python dl_final.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import torch
from mlflow.models import infer_signature
from sklearn.metrics import confusion_matrix

import dl_common as dl

dl.setup_mlflow()
params = json.loads((dl.OUT_DIR / "best_params.json").read_text())
params.setdefault("weight_decay", 0.0)
data = dl.make_splits()
print("Best parameters from Optuna:", params)

with mlflow.start_run(run_name="final_best_model") as run:
    mlflow.log_params(params)
    mlflow.log_params({"max_epochs": 40, "early_stopping_patience": 5, "loss": "BCEWithLogitsLoss(pos_weight)",
                       "optimizer": "Adam", "seed": dl.SEED})

    def on_epoch(epoch, tr, vl, f1):
        mlflow.log_metrics({"train_loss": tr, "val_loss": vl, "val_f1": f1}, step=epoch)

    model, hist = dl.fit(params, data, max_epochs=40, patience=5, on_epoch=on_epoch)
    best = hist["best_epoch"]
    epochs_run = len(hist["val_loss"])
    print(f"Epochs run: {epochs_run}   best epoch (lowest validation loss): {best}")
    print(f"Train loss at best epoch {hist['train_loss'][best-1]:.3f}   "
          f"validation loss {hist['val_loss'][best-1]:.3f}")
    print(f"Train loss at last epoch {hist['train_loss'][-1]:.3f}   "
          f"validation loss {hist['val_loss'][-1]:.3f}")

    # ---- loss curve: the picture that shows where overfitting starts
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ep = range(1, epochs_run + 1)
    ax.plot(ep, hist["train_loss"], label="train loss")
    ax.plot(ep, hist["val_loss"], label="validation loss")
    ax.axvline(best, color="grey", ls="--", label=f"best epoch = {best}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Loss curves: overfitting starts after the best epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dl.OUT_DIR / "loss_curve.png", dpi=150)

    # ---- TEST set: used once
    test_loader = dl.make_loader(data["test"], 512, shuffle=False)
    loss_fn = dl.make_loss(data["train"][1])
    test_loss, probs, targets = dl.evaluate(model, test_loader, loss_fn)
    t = dl.scores(probs, targets)
    tn, fp, fn, tp = confusion_matrix(targets, (probs >= 0.5).astype(int)).ravel()
    print("\n=== TEST SET (touched once) ===")
    print(f"accuracy {t['accuracy']:.3f}  precision {t['precision']:.3f}  recall {t['recall']:.3f}  F1 {t['f1']:.3f}")
    print(f"confusion matrix: TN {tn}  FP {fp}  FN {fn}  TP {tp}")
    print("Compare: Project 2 Random Forest test F1 = 0.629")

    mlflow.log_metrics({"test_f1": t["f1"], "test_precision": t["precision"], "test_recall": t["recall"],
                        "test_accuracy": t["accuracy"], "test_loss": test_loss, "best_epoch": best,
                        "epochs_run": epochs_run, "final_val_f1": hist["val_f1"][best - 1]})

    # ---- artifacts: files saved next to the run
    prep_path = dl.save_prep(data["prep"])
    mlflow.log_artifact(str(dl.OUT_DIR / "loss_curve.png"))
    mlflow.log_artifact(str(prep_path), artifact_path="preprocessor")

    # ---- the model itself (with input/output signature)
    example = data["test"][0][:5]
    with torch.no_grad():
        signature = infer_signature(example, model(torch.from_numpy(example)).numpy())
    # serialization_format="pickle": MLflow stores the real nn.Module, so model.eval() works after loading
    try:
        mlflow.pytorch.log_model(model, name="model", signature=signature, input_example=example,
                                 serialization_format="pickle")
    except TypeError:                                    # older MLflow versions have no such argument
        mlflow.pytorch.log_model(model, artifact_path="model", signature=signature, input_example=example)

    run_id = run.info.run_id

(dl.OUT_DIR / "final_run_id.txt").write_text(run_id)
results = {
    "framework": "PyTorch", "tracking": "MLflow", "tuning": "Optuna",
    "params": params, "best_epoch": best, "epochs_run": epochs_run,
    "train_loss_best": round(hist["train_loss"][best - 1], 4), "val_loss_best": round(hist["val_loss"][best - 1], 4),
    "train_loss_last": round(hist["train_loss"][-1], 4), "val_loss_last": round(hist["val_loss"][-1], 4),
    "test_accuracy": round(t["accuracy"], 4), "test_precision": round(t["precision"], 4),
    "test_recall": round(t["recall"], 4), "test_f1": round(t["f1"], 4),
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "history": {"train_loss": [round(x, 4) for x in hist["train_loss"]], "val_loss": [round(x, 4) for x in hist["val_loss"]]},
    "run_id": run_id,
}
try:
    results["tuning"] = json.loads((dl.OUT_DIR / "tuning_summary.json").read_text())
except FileNotFoundError:
    pass
(dl.OUT_DIR / "results3.json").write_text(json.dumps(results, indent=2))
print("\nMLflow run id:", run_id)
print("Open the UI:  mlflow ui --backend-store-uri", dl.TRACKING_URI)