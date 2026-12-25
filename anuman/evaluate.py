import numpy as np
import pandas as pd

from .model import Model

BLOCK_DAYS = 7


def errors(rows: pd.DataFrame, forecast: str) -> pd.Series:
    """Mean absolute error in MW for each day, over the half hours both sides forecast."""
    done = rows.dropna(subset=["demand", forecast])
    return (done[forecast] - done["demand"]).abs().groupby(done["issued"]).mean()


def difference(ours: pd.Series, theirs: pd.Series, draws: int = 4000) -> dict:
    """How much lower our daily error is, with a 95% range.

    Bad days come in runs, so whole weeks are resampled. Single days would give too narrow a range.
    """
    gap = (ours - theirs).dropna().to_numpy()
    days = len(gap)
    if days < 2 * BLOCK_DAYS:
        return {
            "days": days,
            "mw": _round(gap.mean() if days else np.nan),
            "low": None,
            "high": None,
        }
    random = np.random.default_rng(7)
    blocks = int(np.ceil(days / BLOCK_DAYS))
    starts = random.integers(0, days - BLOCK_DAYS + 1, (draws, blocks))
    picked = (starts[..., None] + np.arange(BLOCK_DAYS)).reshape(draws, -1)[:, :days]
    low, high = np.percentile(gap[picked].mean(axis=1), [2.5, 97.5])
    return {"days": days, "mw": _round(gap.mean()), "low": _round(low), "high": _round(high)}


def summary(rows: pd.DataFrame, forecast: str = "forecast") -> dict:
    done = rows.dropna(subset=["demand", forecast])
    miss = (done[forecast] - done["demand"]).abs()
    result = {
        "days": int(done["issued"].nunique()),
        "mae": _round(miss.mean()),
        "mape": round(float((miss / done["demand"]).mean() * 100), 2),
    }
    if forecast == "forecast" and "low" in done:
        inside = done["demand"].between(done["low"], done["high"])
        result["coverage"] = round(float(inside.mean() * 100), 1)
    return result


def backtest(kind: str, rows: pd.DataFrame, days: int, refit_every: int = 28) -> pd.DataFrame:
    """Forecast each of the last `days` days with a model that had only seen earlier ones."""
    finished = rows.groupby("issued")["demand"].apply(lambda d: d.notna().all())
    issued = sorted(finished[finished].index)[-days:]
    parts = []
    for first in range(0, len(issued), refit_every):
        block = issued[first : first + refit_every]
        # A forecast issued the day before the block wasn't complete yet when the block began.
        ready = pd.Timestamp(block[0]) - pd.Timedelta(days=2)
        past = rows[pd.to_datetime(rows["issued"]) <= ready]
        future = rows[rows["issued"].isin(block)]
        parts.append(future.join(Model.train(kind, past).predict(future)))
    return pd.concat(parts)


def _round(value: float) -> float | None:
    return None if np.isnan(value) else round(float(value), 1)
