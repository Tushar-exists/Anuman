"""Turns the feeds into model inputs, using only what was known at 09:00 UTC on the day of issue."""

from datetime import date

import holidays
import numpy as np
import pandas as pd

from .store import Feeds

LOCAL = "Europe/London"
ISSUE_HOUR = 9
KNOWN_UNTIL = pd.Timedelta(hours=8)  # readings take up to an hour to appear
FEATURES = [
    "half_hour",
    "weekday",
    "holiday",
    "season_sin",
    "season_cos",
    "from_christmas",
    "week_ago",
    "two_weeks_ago",
    "two_days_ago",
    "recent_change",
    "temperature",
    "temperature_day",
    "temperature_change",
    "wind",
    "sunshine",
]


def target_times(issued: date) -> pd.DatetimeIndex:
    """The 48 half hours the operator also forecasts: from 05:00 tomorrow."""
    start = pd.Timestamp(issued, tz="UTC") + pd.Timedelta(days=1, hours=5)
    return pd.date_range(start, periods=48, freq="30min")


def build(feeds: Feeds, issued: list[date]) -> pd.DataFrame:
    """One row for each half hour of each forecast. `demand` is empty until it has happened."""
    demand = feeds["demand"]["demand"]
    demand = demand[~demand.index.duplicated()].asfreq("30min")
    weather = feeds["weather"].copy()
    weather["temperature_day"] = weather["temperature"].rolling(48, min_periods=24).mean()

    times = [target_times(day) for day in issued]
    rows = pd.DataFrame({"time": np.concatenate([t.tz_localize(None) for t in times])})
    rows["time"] = rows["time"].dt.tz_localize("UTC")
    rows["issued"] = np.repeat(issued, 48)
    local = rows["time"].dt.tz_convert(LOCAL)

    rows["half_hour"] = local.dt.hour * 2 + local.dt.minute // 30
    rows["weekday"] = local.dt.weekday
    years = range(local.dt.year.min(), local.dt.year.max() + 1)
    off = holidays.country_holidays("GB", subdiv="ENG", years=years)
    rows["holiday"] = local.dt.date.map(lambda day: day in off).astype(int)
    angle = 2 * np.pi * local.dt.dayofyear / 365.25
    rows["season_sin"], rows["season_cos"] = np.sin(angle), np.cos(angle)
    rows["from_christmas"] = _near_christmas(local)

    def ago(days: int) -> np.ndarray:
        return demand.reindex(rows["time"] - pd.Timedelta(days=days)).to_numpy()

    rows["week_ago"], rows["two_weeks_ago"], rows["two_days_ago"] = ago(7), ago(14), ago(2)
    rows["recent_change"] = rows["issued"].map(_recent_change(demand, issued))

    known = weather.reindex(rows["time"])
    before = weather.reindex(rows["time"] - pd.Timedelta(days=7))
    for name in ("temperature", "temperature_day", "wind", "sunshine"):
        rows[name] = known[name].to_numpy()
    rows["temperature_change"] = rows["temperature_day"] - before["temperature_day"].to_numpy()

    operator = feeds["operator"].reset_index().rename(columns={"index": "time"})
    rows = rows.merge(operator[["time", "issued", "operator"]], on=["time", "issued"], how="left")
    rows["demand"] = demand.reindex(rows["time"]).to_numpy()
    return rows


def _near_christmas(local: pd.Series) -> pd.Series:
    """Days from 25 December, capped at 10: demand is unlike any other week around it."""
    from_christmas = (local.dt.dayofyear - 359 - local.dt.is_leap_year.astype(int)) % 365
    return np.minimum(np.minimum(from_christmas, 365 - from_christmas), 10)


def _recent_change(demand: pd.Series, issued: list[date]) -> dict[date, float]:
    """How the last full day compares with the same day a week before."""
    changes = {}
    for day in issued:
        end = pd.Timestamp(day, tz="UTC") + KNOWN_UNTIL
        last = demand[end - pd.Timedelta(hours=23, minutes=30) : end].mean()
        week = pd.Timedelta(days=7)
        changes[day] = (
            last - demand[end - week - pd.Timedelta(hours=23, minutes=30) : end - week].mean()
        )
    return changes
