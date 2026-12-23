# Project 1: ETL + EDA

Each rubric card has its own folder, so you can see which file does which job.

| Rubric card | Folder | File | What it does |
|---|---|---|---|
| Extract from the API | `1_extract_api/` | `extract.py` | `requests` call to Open-Meteo, query parameters, status codes, retry on 429/5xx |
| Transform with pandas | `2_transform_pandas/` | `transform.py` | cleaning: missing values, duplicates, types, row count before/after |
| Validate with Pydantic | `3_validate_pydantic/` | `schemas.py` | `BaseModel` with `Field` constraints; bad records are rejected and counted |
| Load to CSV | `4_load_csv/` | `load.py` | `to_csv(index=False)`, SQLite, `read_csv`; a rerun replaces, never duplicates |
| Structured EDA | `5_structured_eda/` | `eda.py` | questions answered with statistics and plots (`figures/`) |

Shared / other files:

| File | Job |
|---|---|
| `config.py` | settings: API URL, paths, `.env` read with pydantic-settings |
| `pipeline.py` | runs Extract, Transform, Load in order |
| `p1_setup.py` | adds the stage folders to Python's import path |
| `extras/export_data.py` | writes `web/data.json` for the website |
| `extras/dashboard.py` | optional Streamlit dashboard |
| `data/`, `weather.db`, `figures/` | outputs (clean CSV, SQLite, plots) |

Run from this folder:

```
python pipeline.py
python 5_structured_eda/eda.py
python extras/export_data.py
```
