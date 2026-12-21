# WeatherLens: weather data pipeline, ML and deep learning

Daily weather for **Lahore, Karachi and Islamabad** (2020-01-01 to 2025-12-31) from the free
[Open-Meteo Archive API](https://open-meteo.com/). One dataset, three projects.

Live site: see the `web/` folder (hosted on Vercel).

| Project | What it does | Main files |
|---|---|---|
| 1. ETL + EDA | Extract, validate, load, explore the data | `extract.py`, `transform.py`, `load.py`, `pipeline.py`, `eda.py` |
| 2. scikit-learn Pipeline | Predict "will it rain tomorrow?" with a cross-validated search | `ml_pipeline.py`, `predict_demo.py` |
| 3. PyTorch + MLflow | Same question with a neural network, tuned with Optuna, tracked with MLflow | `dl_common.py`, `dl_tune.py`, `dl_final.py`, `predict_mlflow.py` |

## Setup
```
pip install -r requirements.txt
```
Optional: copy `.env.example` to `.env` to set `API_URL` or an `API_KEY` (the API works without a key).
Secrets are read from `.env` and are never committed.

## Project 1: ETL + EDA
```
python pipeline.py    # Extract -> Transform (pandas + Pydantic) -> Load (SQLite + CSV)
python eda.py         # exploratory analysis, plots saved in figures/
```
- **Extract** (`extract.py`): `requests` call to the API. Retries on HTTP 429 and 5xx with waiting (2, 4, 8 s).
- **Transform** (`transform.py`, `schemas.py`): pandas cleaning and a Pydantic model checks every record; bad records are rejected and counted, the pipeline does not crash.
- **Load** (`load.py`): SQLite `weather.db` and `data/weather_clean.csv`. Re-running replaces the data, it never appends duplicates.
- **Result**: 6,576 rows (2,192 per city), 0 rejected, 0 missing; about 19% of days are rainy (>= 1 mm).

## Project 2: scikit-learn Pipeline
```
python ml_pipeline.py    # split, baseline, Pipeline, GridSearchCV, test score, save
python predict_demo.py   # reload the saved Pipeline with joblib and predict one new row
```
- Task: binary classification, target `rain_tomorrow` (rain >= 1 mm). Classes: 80.7% no rain, 19.3% rain.
- Test set (20%) is split off first (`random_state=42`, `stratify=y`) and used once.
- One `Pipeline`: `ColumnTransformer` (median imputer + `StandardScaler` for numbers, one-hot for `city`) + model.
- `GridSearchCV` over Logistic Regression and Random Forest, 5-fold stratified CV, scoring F1 (16 combinations x 5 folds = 80 fits).
- **Result**: Random Forest (300 trees, max_depth 10); CV F1 0.597, test F1 0.629 (baseline F1 0).
- Output in `ml_output/` (`results.json`, `cv_results.csv`, `rain_model.joblib`, graphs).

## Project 3: PyTorch + Optuna + MLflow
```
python dl_tune.py        # Optuna: 20 trials, every trial is an MLflow run
python dl_final.py       # train the best model, score the test set once, log to MLflow
python trace_batch.py    # tensor shape after every layer for one batch
python predict_mlflow.py # load the logged model from MLflow and predict one new row
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
- Same data, target and test split as Project 2. Train / validation / test = 4,206 / 1,052 / 1,315 rows.
- `Dataset` + `DataLoader`, a small `nn.Module` (Linear, ReLU, Dropout), `BCEWithLogitsLoss` with `pos_weight`, Adam, early stopping.
- Optuna (TPE sampler, median pruner) tunes learning rate, hidden units, layers, dropout, batch size and weight decay: 20 trials (10 completed, 10 pruned).
- MLflow logs parameters, per-epoch loss, test metrics, `loss_curve.png`, the preprocessor and the model.
- **Result**: best validation F1 0.612; test F1 0.620 (precision 0.514, recall 0.780). Validation loss was lowest at epoch 5; early stopping then restored those weights.
- Output in `dl_output/` (`best_params.json`, `results3.json`, `loss_curve.png`). MLflow runs live in `mlflow.db` and `mlruns/` (not committed).

## Known limits
- Train/test splits are random. Weather is a time series, so a time-based split (train 2020-2024, test 2025) would be a stricter test.
- On this small table (about 6,500 rows) the neural network scores about the same as the Random Forest.

## Files
```
config.py  extract.py  schemas.py  transform.py  load.py  pipeline.py  eda.py      Project 1
ml_pipeline.py  predict_demo.py                                                     Project 2
dl_common.py  dl_tune.py  dl_final.py  trace_batch.py  predict_mlflow.py            Project 3
web/                                                                                 website (Vercel)
```
