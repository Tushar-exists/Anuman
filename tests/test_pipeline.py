import json
from datetime import timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from anuman import checks
from anuman.api import create_app
from anuman.model import Model
from anuman.pipeline import Pipeline
from anuman.registry import Registry

from .conftest import TODAY, make_feeds


@pytest.fixture
def first_day(tmp_path, quick):
    return tmp_path, Pipeline(tmp_path, TODAY).daily()


def test_the_first_run_trains_promotes_and_forecasts(first_day):
    root, state = first_day
    assert state["registry"]["champion"] == "v1"
    assert len(state["forecast"]["points"]) == 48
    scores = state["backtest"]["scores"]
    assert scores["own"]["mae"] < scores["last-week"]["mae"]
    assert 70 < scores["with-operator"]["coverage"] < 90
    assert (root / "registry/v1/middle.txt").exists()
    json.dumps(state, allow_nan=False)


def test_forecasts_are_judged_once_the_answer_arrives(first_day):
    root, state = first_day
    assert state["live"]["ours"] is None
    later = Pipeline(root, TODAY + timedelta(days=3)).daily()
    assert later["live"]["ours"]["days"] == 1
    assert later["live"]["daily"][0]["operator"] > 0


def test_a_second_run_never_rewrites_a_forecast(first_day):
    root, _ = first_day
    path = root / "forecasts" / f"{TODAY}.json"
    before = path.read_text()
    Pipeline(root, TODAY).daily()
    assert path.read_text() == before


def test_an_old_model_is_challenged_and_a_worse_one_is_not_promoted(first_day, monkeypatch):
    root, _ = first_day
    honest = Model.train.__func__

    def train_badly(cls, kind, rows):
        return honest(cls, kind, rows.assign(demand=rows["demand"] + 5_000))

    monkeypatch.setattr(Model, "train", classmethod(train_badly))
    state = Pipeline(root, TODAY + timedelta(days=30)).daily()
    attempt = state["registry"]["versions"][-1]
    assert attempt["challenger_mae"] > attempt["champion_mae"]
    assert attempt["promoted"] is False
    assert state["registry"]["champion"] == "v1"


def test_a_silent_operator_gives_a_warning_not_a_gap(first_day, monkeypatch):
    root, _ = first_day
    day = TODAY + timedelta(days=1)
    feeds = make_feeds(day)
    feeds["operator"] = feeds["operator"][feeds["operator"]["issued"] != day]
    monkeypatch.setattr("anuman.store.Store.update", lambda self, today: feeds)
    state = Pipeline(root, day).daily()
    assert any("operator" in w for w in state["checks"]["warnings"])
    assert all(p["forecast"] and p["operator"] is None for p in state["forecast"]["points"])


def test_an_impossible_operator_value_is_ignored_with_a_warning(feeds):
    broken = {name: feed.copy() for name, feed in feeds.items()}
    broken["operator"].iloc[-1, 0] = 0.0
    cleaned, warnings = checks.clean(broken)
    assert cleaned["operator"]["operator"].isna().sum() == 1
    assert "impossible" in warnings[0]
    assert checks.clean(feeds)[1] == []


def test_impossible_readings_stop_the_forecast(feeds):
    broken = {name: feed.copy() for name, feed in feeds.items()}
    broken["demand"].iloc[-1] = 900_000
    with pytest.raises(checks.BadData, match="demand"):
        checks.check(broken, TODAY)
    stale = {**feeds, "demand": feeds["demand"].iloc[:-100]}
    with pytest.raises(checks.BadData, match="last reading"):
        checks.check(stale, TODAY)
    assert checks.check(feeds, TODAY) == []


def test_the_registry_keeps_every_decision_but_only_recent_files(tmp_path, first_day):
    root, _ = first_day
    registry = Registry(root / "registry")
    model = registry.champion()
    for _ in range(4):
        registry.add(model, {"why": []}, promote=True)
    registry.add(model, {"why": []}, promote=False)
    assert registry.champion_name() == "v5"
    assert len(registry.history()) == 6
    assert sorted(p.name for p in (root / "registry").glob("v*")) == ["v3", "v4", "v5"]


def test_the_api_serves_what_the_job_wrote(first_day):
    root, state = first_day
    client = TestClient(create_app(root))
    assert client.get("/health").json() == {"status": "ok", "latest": str(TODAY)}
    assert client.get("/forecasts/latest").json() == state["forecast"]
    assert client.get("/forecasts/2020-01-01").status_code == 404
    assert client.get("/forecasts/..%2Fregistry").status_code in (404, 422)
    assert client.get("/models").json()["champion"] == "v1"


def test_reloading_a_saved_model_gives_the_same_numbers(first_day, feeds):
    root, _ = first_day
    pipeline = Pipeline(root, TODAY)
    rows = pipeline.rows(feeds).tail(48)
    champion = pipeline.registry.champion()
    pd.testing.assert_frame_equal(
        champion.predict(rows), pipeline.registry.champion().predict(rows)
    )
