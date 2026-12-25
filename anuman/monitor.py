"""Watches for two things: inputs that look unlike the training data, and errors that grow."""

import numpy as np
import pandas as pd

WATCHED = ["temperature", "wind", "sunshine", "week_ago"]
SHIFTED = 0.25  # the usual rule of thumb for a population stability index
WORSE = 1.3


def stability(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index: 0 is identical, above 0.25 is a clear shift."""
    edges = np.unique(np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1)[1:-1]))
    shares = [
        np.bincount(np.searchsorted(edges, values.dropna()), minlength=len(edges) + 1) + 0.5
        for values in (expected, actual)
    ]
    before, after = (share / share.sum() for share in shares)
    return float(((after - before) * np.log(after / before)).sum())


def inputs(rows: pd.DataFrame, days: int = 28) -> dict[str, float]:
    """Compares the last weeks with the same season in earlier years, not with the whole year.

    Against a full year, winter alone would raise an alarm every December.
    """
    issued = pd.to_datetime(rows["issued"])
    recent = rows[issued > issued.max() - pd.Timedelta(days=days)]
    gap = (issued.dt.dayofyear - issued.max().dayofyear).abs()
    season = np.minimum(gap, 365 - gap) <= 30
    earlier = rows[season & (issued < issued.max() - pd.Timedelta(days=180))]
    if earlier.empty:
        return {}
    return {name: round(stability(earlier[name], recent[name]), 3) for name in WATCHED}


def reasons_to_retrain(
    live: pd.Series, expected_mae: float, shift: dict[str, float], model_age_days: int
) -> list[str]:
    """`live` is the daily error of forecasts already judged, oldest first."""
    reasons = []
    if model_age_days >= 28:
        reasons.append(f"the model is {model_age_days} days old")
    if len(live) >= 7 and live.iloc[-7:].mean() > WORSE * expected_mae:
        reasons.append("errors this week are 30% above what the backtest promised")
    moved = [name for name, value in shift.items() if value > SHIFTED]
    if moved:
        reasons.append(f"inputs moved: {', '.join(moved)}")
    return reasons
