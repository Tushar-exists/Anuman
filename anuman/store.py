"""Local copies of the feeds. Only what is missing or may still change is downloaded again."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import sources

FIRST_DAY = date(2024, 2, 1)  # the weather archive starts in January 2024
REFRESH = timedelta(days=3)  # recent values are revised, so fetch them again
HORIZON = timedelta(days=2)

Feeds = dict[str, pd.DataFrame]


class Store:
    def __init__(self, folder: Path):
        self.folder = folder

    def load(self) -> Feeds:
        return {
            name: pd.read_parquet(self._path(name)) for name in ("demand", "operator", "weather")
        }

    def update(self, today: date) -> Feeds:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._extend("demand", sources.demand, today)
        self._extend("operator", sources.operator, today)
        self._extend("weather", sources.weather, today + HORIZON)
        return self.load()

    def _extend(self, name: str, fetch, end: date) -> None:
        path = self._path(name)
        old = pd.read_parquet(path) if path.exists() else None
        start = FIRST_DAY if old is None else max(FIRST_DAY, old.index.max().date() - REFRESH)
        new = fetch(start, end)
        if old is not None:
            new = pd.concat([old, new])
        new = new.dropna(how="all")
        # The operator publishes a time more than once, each from a different day.
        keys = [new.index] + ([new["issued"]] if "issued" in new else [])
        repeated = pd.MultiIndex.from_arrays(keys).duplicated(keep="last")
        new[~repeated].sort_index().to_parquet(path)

    def _path(self, name: str) -> Path:
        return self.folder / f"{name}.parquet"
