import numpy as np
import pandas as pd

from anuman.evaluate import backtest, difference, errors, summary
from anuman.monitor import reasons_to_retrain, stability


def test_errors_are_averaged_by_day():
    rows = pd.DataFrame({"issued": ["a", "a", "b"], "demand": [10, 10, np.nan], "f": [12, 9, 5]})
    assert errors(rows, "f").to_dict() == {"a": 1.5}


def test_a_clear_win_and_a_tie_are_told_apart():
    days = pd.RangeIndex(120)
    random = np.random.default_rng(0)
    theirs = pd.Series(random.normal(700, 80, 120), days)
    assert difference(theirs - 100 + random.normal(0, 30, 120), theirs)["high"] < 0
    tie = difference(theirs + random.normal(0, 80, 120), theirs)
    assert tie["low"] < 0 < tie["high"]


def test_a_short_history_gives_no_range():
    assert difference(pd.Series([1.0, 2.0]), pd.Series([2.0, 2.0]))["low"] is None


def test_the_backtest_never_trains_on_what_it_forecasts(monkeypatch, feeds):
    from anuman import evaluate
    from anuman.features import build

    rows = build(feeds, [d.date() for d in pd.date_range("2026-01-01", "2026-04-30")])
    seen = []

    class Spy:
        @staticmethod
        def train(kind, past):
            seen.append(past["time"].max())
            return Spy

        @staticmethod
        def predict(future):
            assert seen[-1] < pd.Timestamp(future["issued"].min(), tz="UTC") + pd.Timedelta(hours=9)
            return pd.DataFrame({"forecast": 1.0}, index=future.index)

    monkeypatch.setattr(evaluate, "Model", Spy)
    assert backtest("own", rows, 56)["issued"].nunique() == 56
    assert len(seen) == 2


def test_coverage_counts_answers_inside_the_range():
    rows = pd.DataFrame(
        {"issued": 1, "demand": [5.0, 50.0], "forecast": 5.0, "low": 4.0, "high": 6.0}
    )
    assert summary(rows)["coverage"] == 50.0


def test_stability_is_low_for_the_same_data_and_high_for_a_shift():
    random = np.random.default_rng(2)
    a, b = pd.Series(random.normal(0, 1, 5000)), pd.Series(random.normal(0, 1, 5000))
    assert stability(a, b) < 0.02
    assert stability(a, b + 1) > 0.25


def test_each_reason_to_retrain():
    good, bad = pd.Series([500.0] * 10), pd.Series([800.0] * 10)
    assert reasons_to_retrain(good, 500, {"wind": 0.1}, 5) == []
    assert "days old" in reasons_to_retrain(good, 500, {}, 30)[0]
    assert "errors" in reasons_to_retrain(bad, 500, {}, 5)[0]
    assert "wind" in reasons_to_retrain(good, 500, {"wind": 0.4}, 5)[0]
