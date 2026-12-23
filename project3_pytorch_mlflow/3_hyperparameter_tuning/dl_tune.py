"""Card 3 - Hyperparameter tuning. Project 3, step 1: tune the PyTorch model with Optuna and track every trial in MLflow.

 - Optuna proposes hyperparameters (TPE sampler), we train, we report the validation F1.
 - Every trial = one MLflow run (params, per-epoch metrics, final metrics).
 - All trials sit under one parent run, so the MLflow UI shows them together.
 - The TEST set is NOT used here (only train + validation).
Run:  python 3_hyperparameter_tuning/dl_tune.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p3_setup  # noqa: E402,F401  (stage folders -> import path)


import json  # noqa: E402

import mlflow  # noqa: E402
import optuna  # noqa: E402

from data_splits import make_splits  # noqa: E402
from tracking import setup_mlflow  # noqa: E402
from training import fit  # noqa: E402

N_TRIALS = 20            # number of runs
MAX_EPOCHS = 40

setup_mlflow()
data = make_splits()
print(f"rows  train: {len(data['train'][1])}  validation: {len(data['val'][1])}  "
      f"test: {len(data['test'][1])} (test is not touched here)")
print(f"input features after preprocessing: {data['train'][0].shape[1]}")


def objective(trial):
    # search space: which values Optuna may try, and the range of each
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-1, log=True),              # learning rate
        "hidden": trial.suggest_categorical("hidden", [16, 32, 64, 128]),   # neurons per layer
        "n_layers": trial.suggest_int("n_layers", 1, 3),                    # hidden layers
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),                # fight overfitting
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }
    with mlflow.start_run(run_name=f"trial_{trial.number:02d}", nested=True):
        mlflow.log_params(params)

        def on_epoch(epoch, train_loss, val_loss, val_f1):
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss, "val_f1": val_f1}, step=epoch)
            trial.report(val_f1, epoch)                 # lets the pruner stop hopeless trials early
            if trial.should_prune():
                mlflow.set_tag("pruned", "yes")
                raise optuna.TrialPruned()

        model, hist = fit(params, data, max_epochs=MAX_EPOCHS, on_epoch=on_epoch)
        best = hist["best_epoch"] - 1                   # list index of the best epoch
        result = hist["val_f1"][best]                   # validation F1 at the best-loss epoch
        mlflow.log_metrics({"best_val_f1": result, "best_val_loss": hist["val_loss"][best],
                            "best_epoch": hist["best_epoch"]})
        return result


sampler = optuna.samplers.TPESampler(seed=p3_setup.SEED)
pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
optuna.logging.set_verbosity(optuna.logging.WARNING)

with mlflow.start_run(run_name="optuna_search"):         # parent run
    mlflow.log_params({"n_trials": N_TRIALS, "max_epochs": MAX_EPOCHS, "sampler": "TPE",
                       "pruner": "MedianPruner", "metric": "validation F1"})
    study.optimize(objective, n_trials=N_TRIALS)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    mlflow.log_metrics({"best_val_f1": study.best_value, "trials_completed": len(done),
                        "trials_pruned": len(pruned)})
    mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

print(f"\nTrials: {len(study.trials)}  (completed {len(done)}, pruned {len(pruned)})")
print(f"Best validation F1: {study.best_value:.3f}")
print("Best parameters   :", study.best_params)
(p3_setup.OUT_DIR / "best_params.json").write_text(json.dumps(study.best_params, indent=2))
(p3_setup.OUT_DIR / "tuning_summary.json").write_text(json.dumps({
    "n_trials": len(study.trials), "completed": len(done), "pruned": len(pruned),
    "best_val_f1": round(study.best_value, 4), "best_params": study.best_params,
    "ranges": {"lr": "1e-4 to 1e-1 (log)", "hidden": "16, 32, 64, 128", "n_layers": "1 to 3",
               "dropout": "0.0 to 0.5", "batch_size": "32, 64, 128", "weight_decay": "1e-6 to 1e-2 (log)"},
}, indent=2))
print("Saved", p3_setup.OUT_DIR / "best_params.json", "-> now run: python 5_results\\dl_final.py")
