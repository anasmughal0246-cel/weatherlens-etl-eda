import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p1_setup  # noqa: E402,F401  (stage folders -> import path)

import sqlite3

import pandas as pd

import config


def load(df, table="daily_weather"):
    """Save a DataFrame into the SQLite database (replaces the table)."""
    conn = sqlite3.connect(config.DB_PATH)
    df.to_sql(table, conn, if_exists="replace", index=False)
    conn.close()


def load_csv(df, path=config.CSV_PATH):
    """Save a DataFrame to a CSV file.

    index=False  -> do not write the 0,1,2... row numbers as an extra column.
    The file is overwritten on every run (mode 'w'), so running the pipeline
    twice never adds duplicate rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  CSV saved: {path} ({len(df)} rows)")


def read_csv(path=config.CSV_PATH):
    """Reload the CSV; parse_dates turns the 'date' text back into real dates."""
    return pd.read_csv(path, parse_dates=["date"])


def read_all(table="daily_weather"):
    """Read the table back as a DataFrame. Use this in Project 2 and 3."""
    conn = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {table}", conn, parse_dates=["date"])
    conn.close()
    return df