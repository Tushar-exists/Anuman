from datetime import date

import numpy as np
import pandas as pd

from anuman.clock import deadline, target_times
from anuman.features import FEATURES, build

from .conftest import TODAY


def test_a_forecast_covers_the_same_half_hours_as_the_operators():
    times = target_times(date(2026, 12, 24))
    assert (len(times), str(times[0])) == (48, "2026-12-25 05:00:00+00:00")
    assert str(target_times(date(2026, 7, 1))[0]) == "2026-07-02 04:00:00+00:00"


def test_nothing_after_the_deadline_can_reach_a_feature(feeds):
    """Change every reading taken after the deadline. The features must stay the same."""
    issued = date(2026, 3, 10)
    tampered = {name: feed.copy() for name, feed in feeds.items()}
    tampered["demand"].loc[tampered["demand"].index > deadline(issued), "demand"] = 1.0
    before, after = build(feeds, [issued]), build(tampered, [issued])
    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
    assert not before["demand"].equals(after["demand"])


def test_half_hours_follow_local_time_when_the_clocks_change(feeds):
    rows = build(feeds, [date(2026, 3, 27)]).set_index("time")
    assert rows.loc["2026-03-29T00:30Z", "half_hour"] == 1
    assert rows.loc["2026-03-29T01:00Z", "half_hour"] == 4  # 01:00 to 02:00 doesn't exist


def test_christmas_is_marked_in_ordinary_and_leap_years(feeds):
    for year in (2025, 2024):
        rows = build(feeds, [date(year, 12, 23)])
        day = rows[rows["time"].dt.day == 25]
        assert (day["from_christmas"] == 0).all() and (day["holiday"] == 1).all()


def test_the_future_has_no_answer_yet(feeds):
    rows = build(feeds, [TODAY])
    assert rows["demand"].isna().all()
    assert not rows[FEATURES].isna().any().any()
    assert np.isfinite(rows["operator"]).all()
