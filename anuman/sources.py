"""The three public feeds, each returned as a table indexed by the half hour it describes (UTC)."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import httpx
import pandas as pd

from .clock import london

ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
WEATHER = "https://previous-runs-api.open-meteo.com/v1/forecast"
# Large cities stand in for where people live. The weights are populations in millions.
CITIES = {
    "London": (51.51, -0.13, 9.0),
    "Birmingham": (52.48, -1.90, 2.6),
    "Manchester": (53.48, -2.24, 2.8),
    "Leeds": (53.80, -1.55, 1.8),
    "Glasgow": (55.86, -4.25, 1.0),
    "Cardiff": (51.48, -3.18, 0.5),
}
# Forecasts made two days ahead, so the whole target day was already covered when we predict.
# The one-day version would include runs made after our own deadline.
VARIABLES = {
    "temperature_2m_previous_day2": "temperature",
    "wind_speed_10m_previous_day2": "wind",
    "shortwave_radiation_previous_day2": "sunshine",
}


def _get(client: httpx.Client, url: str, params: dict) -> dict | list:
    for attempt in range(5):
        try:
            response = client.get(url, params=params)
            if response.status_code == 404:
                return {"data": []}
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError:
            if attempt == 4:
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def _parallel(calls: list[tuple[str, dict]], workers: int = 6) -> list:
    with (
        httpx.Client(timeout=60, headers={"User-Agent": "anuman"}) as client,
        ThreadPoolExecutor(workers) as pool,
    ):
        return list(pool.map(lambda call: _get(client, *call), calls))


def demand(start: date, end: date) -> pd.DataFrame:
    """Measured national demand in MW.

    Not transmission system demand: that adds exports and pumped storage, which the operator's
    forecast leaves out. Comparing the two makes the operator look 2,000 MW worse than it is.
    """
    calls = []
    while start <= end:
        last = min(end, start + timedelta(days=6))
        dates = {"settlementDateFrom": str(start), "settlementDateTo": str(last), "format": "json"}
        calls.append((f"{ELEXON}/demand/outturn", dates))
        start = last + timedelta(days=1)
    rows = [row for reply in _parallel(calls) for row in reply["data"]]
    return _table(rows, "initialDemandOutturn", "demand")


def operator(start: date, end: date) -> pd.DataFrame:
    """The grid operator's own forecast, as it stood at 09:00 in London on each day.

    Each one covers the 48 half hours from 05:00 the next morning.
    """
    days = pd.date_range(start, end)
    nine = [london(day.date(), 9) for day in days]
    calls = [
        (
            f"{ELEXON}/forecast/demand/day-ahead/history",
            {"publishTime": f"{time:%Y-%m-%dT%H:%MZ}", "format": "json"},
        )
        for time in nine
    ]
    tables = []
    for day, reply in zip(days, _parallel(calls), strict=True):
        rows = [row for row in reply["data"] if row["boundary"] == "N"]
        if rows:
            table = _table(rows, "nationalDemand", "operator")
            tables.append(table.assign(issued=day.date()))
    return pd.concat(tables) if tables else pd.DataFrame(columns=["operator", "issued"])


def weather(start: date, end: date) -> pd.DataFrame:
    """Population-weighted forecasts of temperature, wind and sunshine."""
    total = sum(weight for *_, weight in CITIES.values())
    calls = [
        (
            WEATHER,
            {
                "latitude": latitude,
                "longitude": longitude,
                "hourly": ",".join(VARIABLES),
                "start_date": str(start),
                "end_date": str(end),
                "timezone": "GMT",
            },
        )
        for latitude, longitude, _ in CITIES.values()
    ]
    combined = 0
    for reply, (*_, weight) in zip(_parallel(calls, 2), CITIES.values(), strict=True):
        table = pd.DataFrame(reply["hourly"]).rename(columns=VARIABLES)
        table.index = pd.to_datetime(table.pop("time"), utc=True)
        combined = combined + table.astype(float) * weight / total
    return combined.resample("30min").interpolate(limit=2)


def _table(rows: list[dict], field: str, name: str) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["startTime", field]).rename(columns={field: name})
    table.index = pd.to_datetime(table.pop("startTime"), utc=True)
    table.index.name = "time"
    return table.astype(float).sort_index()
