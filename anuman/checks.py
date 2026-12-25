"""Checks on incoming data. A forecast built on bad data is worse than none."""

from datetime import date

import pandas as pd

from .clock import deadline, target_times
from .store import Feeds

RANGES = {
    ("demand", "demand"): (5_000, 65_000),  # MW
    ("weather", "temperature"): (-25, 42),  # °C
    ("weather", "wind"): (0, 160),  # km/h
    ("weather", "sunshine"): (0, 1_100),  # W/m²
}


OPERATOR = (5_000, 65_000)


class BadData(Exception):
    pass


def clean(feeds: Feeds) -> tuple[Feeds, list[str]]:
    """Blank out impossible operator values. We can forecast without them, so they aren't fatal."""
    operator = feeds["operator"].copy()
    bad = operator["operator"].notna() & ~operator["operator"].between(*OPERATOR)
    recent = operator[bad].iloc[-48:]
    recent = recent[recent.index > operator.index.max() - pd.Timedelta(days=14)]
    operator.loc[bad, "operator"] = float("nan")
    warnings = []
    if len(recent):
        worst = recent["operator"].iloc[-1]
        warnings.append(
            f"operator: ignored {len(recent)} impossible values, such as {worst:,.0f} MW "
            f"for {recent.index[-1]:%d %b %H:%M}"
        )
    return {**feeds, "operator": operator}, warnings


def check(feeds: Feeds, today: date) -> list[str]:
    """Raise if today's forecast can't be trusted. Return smaller problems as warnings."""
    problems, warnings = [], []
    for (feed, column), (low, high) in RANGES.items():
        recent = feeds[feed][column].dropna().iloc[-48 * 14 :]
        outside = recent[(recent < low) | (recent > high)]
        if len(outside):
            problems.append(f"{feed}: {len(outside)} values of {column} outside {low} to {high}")

    needed = target_times(today)
    if feeds["weather"].reindex(needed)["temperature"].isna().any():
        problems.append("weather: tomorrow's forecast is incomplete")
    operator = feeds["operator"]
    published = operator[operator["issued"] == today].reindex(needed)["operator"].notna().sum()
    if published < len(needed):
        warnings.append(f"operator: {published} of {len(needed)} half hours published")

    now = deadline(today)
    latest = feeds["demand"]["demand"].dropna().index.max()
    if now - latest > pd.Timedelta(hours=24):
        problems.append(f"demand: the last reading is from {latest:%d %B %H:%M}")
    recent = pd.date_range(now - pd.Timedelta(days=8), now, freq="30min")
    gaps = feeds["demand"].reindex(recent)["demand"].isna().sum()
    if gaps:
        warnings.append(f"demand: {gaps} half hours missing in the last 8 days")

    if problems:
        raise BadData("; ".join(problems))
    return warnings
