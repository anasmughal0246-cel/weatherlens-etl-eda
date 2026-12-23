# WeatherLens: weather data pipeline, ML and deep learning

Daily weather for **Lahore, Karachi and Islamabad** (2020-01-01 to 2025-12-31) from the free
[Open-Meteo Archive API](https://open-meteo.com/). One dataset, three projects, one folder each.

```
project1_etl_eda/          Project 1: ETL + EDA
project2_ml_pipeline/      Project 2: scikit-learn Pipeline
project3_pytorch_mlflow/   Project 3: PyTorch + Optuna + MLflow
web/                       website (hosted on Vercel, root directory = web)
requirements.txt           libraries for all three projects
```


Each project folder has its own `README.md` with a table: rubric card -> folder -> file -> what it does.

## Setup
```
pip install -r requirements.txt
```
Optional: copy `project1_etl_eda/.env.example` to `project1_etl_eda/.env` to set `API_URL` or an `API_KEY`
(the API works without a key). Secrets live in `.env` and are never committed.
Run the projects in order, because Projects 2 and 3 read the clean CSV made by Project 1.

## Project 1: ETL + EDA (`project1_etl_eda/`)
```
cd project1_etl_eda
python pipeline.py       # Extract -> Transform (pandas + Pydantic) -> Load (SQLite + CSV)
python 5_structured_eda/eda.py   # exploratory analysis, plots saved in figures/
python extras/export_data.py     # writes web/data.json for the website
```
- **Extract** (`1_extract_api/extract.py`): `requests` call to the API. Retries on HTTP 429 and 5xx with waiting (2, 4, 8 s).
- **Transform** (`2_transform_pandas/transform.py`, `3_validate_pydantic/schemas.py`): pandas cleaning and a Pydantic model checks every record; bad records are rejected and counted, the pipeline does not crash.
- **Load** (`4_load_csv/load.py`): SQLite `weather.db` and `data/weather_clean.csv`. Re-running replaces the data, it never appends duplicates.
- **Result**: 6,576 rows (2,192 per city), 0 rejected, 0 missing; about 19% of days are rainy (>= 1 mm).

## Project 2: scikit-learn Pipeline (`project2_ml_pipeline/`)
```
cd project2_ml_pipeline
python ml_pipeline.py    # split, baseline, Pipeline, GridSearchCV, test score, save
python 5_saved_model/predict_demo.py   # reload the saved Pipeline with joblib and predict one new row
```
- Task: binary classification, target `rain_tomorrow` (rain >= 1 mm). Classes: 80.7% no rain, 19.3% rain.
- Test set (20%) is split off first (`random_state=42`, `stratify=y`) and used once.
- One `Pipeline`: `ColumnTransformer` (median imputer + `StandardScaler` for numbers, one-hot for `city`) + model.
- `GridSearchCV` over Logistic Regression and Random Forest, 5-fold stratified CV, scoring F1 (16 combinations x 5 folds = 80 fits).
- **Result**: Random Forest (300 trees, max_depth 10); CV F1 0.597, test F1 0.629 (baseline F1 0).
- Output in `ml_output/` (`results.json`, `cv_results.csv`, `rain_model.joblib`, graphs).

## Project 3: PyTorch + Optuna + MLflow (`project3_pytorch_mlflow/`)
```
cd project3_pytorch_mlflow
python 3_hyperparameter_tuning/dl_tune.py   # Optuna: 20 trials, every trial is an MLflow run
python 5_results/dl_final.py   # train the best model, score the test set once, log to MLflow
python 1_data_and_model/trace_batch.py   # tensor shape after every layer for one batch
python 4_mlflow_tracking/predict_mlflow.py   # load the logged model from MLflow and predict one new row
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
- Same data, target and test split as Project 2. Train / validation / test = 4,206 / 1,052 / 1,315 rows.
- `Dataset` + `DataLoader`, a small `nn.Module` (Linear, ReLU, Dropout), `BCEWithLogitsLoss` with `pos_weight`, Adam, early stopping.
- Optuna (TPE sampler, median pruner) tunes learning rate, hidden units, layers, dropout, batch size and weight decay: 20 trials (10 completed, 10 pruned).
- MLflow logs parameters, per-epoch loss, test metrics, `loss_curve.png`, the preprocessor and the model.
- **Result**: best validation F1 0.612; test F1 0.620 (precision 0.514, recall 0.780). Validation loss was lowest at epoch 5; early stopping then restored those weights.
- Output in `dl_output/`. MLflow runs live in `mlflow.db` and `mlruns/` (not committed).

## Website (`web/`)
Static site (`index.html`, `data.json`, `ml_results.json`, `ml3_results.json`). After running a project, copy its
result file into `web/`: `project2_ml_pipeline/ml_output/results.json` becomes `web/ml_results.json`,
`project3_pytorch_mlflow/dl_output/results3.json` becomes `web/ml3_results.json`.

## Known limits
- Train/test splits are random. Weather is a time series, so a time-based split (train 2020-2024, test 2025) would be a stricter test.
- On this small table (about 6,500 rows) the neural network scores about the same as the Random Forest.
