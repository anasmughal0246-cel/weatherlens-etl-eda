# Project 3: PyTorch + Optuna + MLflow

Each rubric card has its own folder.

| Rubric card | Folder | File | What it does |
|---|---|---|---|
| Data and model | `1_data_and_model/` | `data_splits.py` | data, train/validation/test split, `Dataset`, `DataLoader` |
| | | `rain_net.py` | `nn.Module` network, `BCEWithLogitsLoss` with `pos_weight` |
| | | `trace_batch.py` | prints the tensor shape after every layer |
| Training loop | `2_training_loop/` | `training.py` | `zero_grad`, forward, loss, `backward`, `step`; `eval()` + `no_grad()`; early stopping |
| Hyperparameter tuning | `3_hyperparameter_tuning/` | `dl_tune.py` | Optuna: 6 hyperparameters, 20 trials, each trial is an MLflow run |
| MLflow tracking | `4_mlflow_tracking/` | `tracking.py` | where runs are stored, experiment name |
| | | `predict_mlflow.py` | loads the logged model from MLflow and predicts one row |
| Results | `5_results/` | `dl_final.py` | trains the best model, test set once, loss curve, logs params/metrics/artifacts/model |

Shared files: `p3_setup.py` (seed, MLflow location, paths, import path), `dl_output/` (results, plots), `mlflow.db` + `mlruns/` (MLflow data, not committed).

Run from this folder:

```
python 3_hyperparameter_tuning/dl_tune.py
python 5_results/dl_final.py
python 1_data_and_model/trace_batch.py
python 4_mlflow_tracking/predict_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
