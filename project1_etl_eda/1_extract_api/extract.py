import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p1_setup  # noqa: E402,F401  (stage folders -> import path)

import time

import requests

import config

MAX_TRIES = 4  # 1 first try + 3 retries


def extract(city, lat, lon):
    """Download daily weather for one city from the API and return it as JSON (dict).

    Status codes:
      200      -> OK, return the data
      429      -> too many requests: wait, then try again
      500-599  -> server problem: wait, then try again
      other 4xx (400, 401, 404...) -> our request is wrong: retrying will not help, stop
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": config.START_DATE,
        "end_date": config.END_DATE,
        "daily": ",".join(config.DAILY_VARS),
        "timezone": "Asia/Karachi",
    }
    if config.API_KEY:  # only sent when a key exists in .env
        params["apikey"] = config.API_KEY

    for attempt in range(1, MAX_TRIES + 1):
        try:
            response = requests.get(config.API_URL, params=params, timeout=60)
        except (requests.ConnectionError, requests.Timeout) as err:
            print(f"  [{city}] network problem ({err.__class__.__name__}), try {attempt}/{MAX_TRIES}")
        else:
            code = response.status_code
            if code == 200:
                return response.json()
            if code == 429 or 500 <= code < 600:
                print(f"  [{city}] API returned {code}, try {attempt}/{MAX_TRIES}")
                if code == 429 and response.headers.get("Retry-After", "").isdigit():
                    time.sleep(int(response.headers["Retry-After"]))
                    continue
            else:
                response.raise_for_status()  # 400/404...: our mistake, do not retry

        if attempt < MAX_TRIES:
            time.sleep(2 ** attempt)  # wait 2s, 4s, 8s (exponential backoff)

    raise RuntimeError(f"{city}: API still failing after {MAX_TRIES} tries")