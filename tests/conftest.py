from datetime import date

import numpy as np
import pandas as pd
import pytest

from anuman import store
from anuman.features import target_times

TODAY = date(2026, 6, 15)


def make_feeds(today: date = TODAY, first: str = "2025-01-01") -> dict[str, pd.DataFrame]:
    """An invented grid: daily and weekly patterns, heating demand, noise, and a decent operator."""
    random = np.random.default_rng(3)
    now = pd.Timestamp(today, tz="UTC") + pd.Timedelta(hours=8)
    times = pd.date_range(
        pd.Timestamp(first, tz="UTC"), now + pd.Timedelta(days=3), freq="30min", name="time"
    )
    hour, day = times.hour + times.minute / 60, times.dayofyear
    slow = np.repeat(random.normal(0, 3, len(times) // 96 + 1), 96)[: len(times)]
    temperature = 10 - 8 * np.cos(2 * np.pi * day / 365) + slow
    demand = (
        28_000
        + 6_000 * np.sin(2 * np.pi * (hour - 9) / 24)
        - 3_000 * (times.weekday >= 5)
        - 400 * temperature
        + random.normal(0, 200, len(times))
    )
    truth = pd.Series(np.asarray(demand), times)
    weather = pd.DataFrame(
        {"temperature": temperature, "wind": 15.0, "sunshine": 100.0}, index=times
    ).assign(wind=random.uniform(5, 30, len(times)))
    operator = pd.concat(
        pd.DataFrame(
            {"operator": truth.reindex(t) + random.normal(0, 700), "issued": d.date()}, index=t
        )
        for d in pd.date_range(first, today)
        for t in [target_times(d.date())]
    )
    operator.index.name = "time"
    return {
        "demand": truth[:now].to_frame("demand"),
        "operator": operator,
        "weather": weather,
    }


@pytest.fixture(scope="session")
def feeds():
    return make_feeds()


@pytest.fixture
def quick(monkeypatch):
    """The whole pipeline in seconds: small trees, a short history and a short backtest."""
    monkeypatch.setattr("anuman.model.ROUNDS", 60)
    monkeypatch.setattr("anuman.pipeline.BACKTEST_DAYS", 56)
    monkeypatch.setattr("anuman.pipeline.FIRST_DAY", date(2025, 1, 1))
    monkeypatch.setattr(store.Store, "update", lambda self, today: make_feeds(today))
