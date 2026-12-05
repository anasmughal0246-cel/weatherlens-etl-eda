from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).parent
DB_PATH = ROOT / "weather.db"
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "weather_clean.csv"          # clean rows
REJECTED_CSV_PATH = DATA_DIR / "rejected_rows.csv"  # rows that failed Pydantic


class Settings(BaseSettings):
    """Secrets and URLs are read from the .env file (never written in the code)."""

    # Free Open-Meteo needs no key, so API_KEY is optional.
    # Paid/commercial Open-Meteo plans give a key: put it in .env as API_KEY=...
    api_key: str | None = None
    api_url: str = "https://archive-api.open-meteo.com/v1/archive"

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")


settings = Settings()
API_URL = settings.api_url
API_KEY = settings.api_key

# city: (latitude, longitude)
CITIES = {
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Islamabad": (33.6844, 73.0479),
}

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
]