from datetime import date

import pandas as pd

LOCAL = "Europe/London"


def london(day: date, hour: int) -> pd.Timestamp:
    """An hour on the clock in London, as UTC. The operator keeps local time, summer included."""
    return pd.Timestamp(day.year, day.month, day.day, hour, tz=LOCAL).tz_convert("UTC")


def deadline(issued: date) -> pd.Timestamp:
    """The last reading a forecast may use. Readings take up to an hour to appear."""
    return london(issued, 8)


def target_times(issued: date) -> pd.DatetimeIndex:
    """The 48 half hours the operator also forecasts: from 05:00 tomorrow."""
    tomorrow = (pd.Timestamp(issued) + pd.Timedelta(days=1)).date()
    return pd.date_range(london(tomorrow, 5), periods=48, freq="30min")
