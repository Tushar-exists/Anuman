"""The two jobs that run in production: `daily` every morning, and `train` when it is needed."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from . import checks, monitor
from .clock import target_times
from .evaluate import backtest, difference, errors, summary
from .features import build
from .model import Model
from .registry import Registry
from .store import FIRST_DAY, Feeds, Store

KINDS = ("own", "with-operator")
WARM_UP = pd.Timedelta(days=21)  # the first features look back two weeks
BACKTEST_DAYS = 180
HOLDOUT_DAYS = 28
RETRAIN_COOLDOWN = 7


class Pipeline:
    def __init__(self, root: Path = Path("."), today: date | None = None):
        self.today = today or datetime.now(UTC).date()
        self.store = Store(root / "data")
        self.registry = Registry(root / "registry")
        self.forecasts = root / "forecasts"
        self.site = root / "site"
        self.backtest_file = root / "registry" / "backtest.json"

    def daily(self) -> dict:
        feeds, warnings = checks.clean(self.store.update(self.today))
        warnings += checks.check(feeds, self.today)
        rows = self.rows(feeds)
        live = self.judge(feeds)
        shift = monitor.inputs(rows)
        reasons = self.retraining(live, shift)
        if reasons:
            self.train(rows, reasons)
        self.forecast(rows)
        state = self.state(feeds, warnings, shift)
        self.site.mkdir(parents=True, exist_ok=True)
        (self.site / "state.json").write_text(json.dumps(state, indent=1) + "\n")
        return state

    def rows(self, feeds: Feeds) -> pd.DataFrame:
        first = pd.Timestamp(FIRST_DAY) + WARM_UP
        return build(feeds, [day.date() for day in pd.date_range(first, self.today)])

    def forecast(self, rows: pd.DataFrame) -> None:
        """Write today's forecast once. A second run on the same day never changes it."""
        path = self.forecasts / f"{self.today}.json"
        if path.exists():
            return
        champion = self.registry.champion()
        today = rows[rows["issued"] == self.today]
        # Without the operator's numbers the mixed model has nothing to correct.
        if champion.kind == "with-operator" and today["operator"].isna().any():
            champion = Model.train("own", rows)
            champion.card["version"] = "fallback"
        points = today[["time", "operator"]].join(champion.predict(today))
        points["time"] = points["time"].dt.strftime("%Y-%m-%dT%H:%MZ")
        numbers = points.drop(columns="time").round(0)
        points = points[["time"]].join(numbers.astype(object).where(numbers.notna(), None))
        self.forecasts.mkdir(exist_ok=True)
        content = {
            "issued": str(self.today),
            "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": champion.card["version"],
            "points": points.to_dict("records"),
        }
        path.write_text(json.dumps(content, indent=1) + "\n")

    def judge(self, feeds: Feeds) -> pd.DataFrame:
        """Every forecast ever issued beside what then happened."""
        tables = []
        for path in sorted(self.forecasts.glob("*.json")):
            made = json.loads(path.read_text())
            table = pd.DataFrame(made["points"]).assign(issued=made["issued"], model=made["model"])
            tables.append(table)
        if not tables:
            return pd.DataFrame(columns=["time", "issued", "forecast", "operator", "demand"])
        live = pd.concat(tables, ignore_index=True)
        live["time"] = pd.to_datetime(live["time"], utc=True)
        demand = feeds["demand"]["demand"]
        live["demand"] = demand[~demand.index.duplicated()].reindex(live["time"]).to_numpy()
        number = ["forecast", "low", "high", "operator"]
        return live.astype({name: float for name in number})

    def retraining(self, live: pd.DataFrame, shift: dict[str, float]) -> list[str]:
        champion = self.registry.champion()
        if champion is None:
            return ["there is no model yet"]
        attempts = self.registry.history()
        since = (self.today - date.fromisoformat(attempts[-1]["to"])).days
        if since < RETRAIN_COOLDOWN:
            return []
        age = (self.today - date.fromisoformat(champion.card["to"])).days
        return monitor.reasons_to_retrain(
            errors(live, "forecast"), champion.card["expected_mae"], shift, age
        )

    def train(self, rows: pd.DataFrame, reasons: list[str]) -> bool:
        """Backtest both kinds of model, then let the better one challenge the champion."""
        tests = {kind: backtest(kind, rows, BACKTEST_DAYS) for kind in KINDS}
        # "with-operator" can't forecast the days the operator missed, so compare common ones.
        shared = tests["with-operator"].dropna(subset=["forecast", "demand"]).index
        scores = {kind: summary(test.loc[shared]) for kind, test in tests.items()}
        kind = min(KINDS, key=lambda k: scores[k]["mae"])

        decision = {"why": reasons, "expected_mae": scores[kind]["mae"]} | self._challenge(
            kind, rows
        )
        final = Model.train(kind, rows)
        final.card |= {"expected_mae": scores[kind]["mae"], "importance": final.importance()}
        self.registry.add(final, decision, decision["passed"])
        if decision["passed"]:
            self._write_backtest(tests, shared, scores, kind)
        return decision["passed"]

    def _challenge(self, kind: str, rows: pd.DataFrame) -> dict:
        """The challenger and the champion both forecast the last four finished weeks.

        The champion may have trained on some of those days, which helps it, so a win is a real win.
        """
        finished = rows.groupby("issued")["demand"].apply(lambda d: d.notna().all())
        held = sorted(finished[finished].index)[-HOLDOUT_DAYS:]
        test = rows[rows["issued"].isin(held)]
        ready = pd.Timestamp(held[0]) - pd.Timedelta(days=2)
        past = rows[pd.to_datetime(rows["issued"]) <= ready]
        challenger = errors(test.join(Model.train(kind, past).predict(test)), "forecast")
        champion = self.registry.champion()
        rival = (
            errors(test.join(champion.predict(test)), "forecast")
            if champion
            else errors(test, "week_ago")
        )
        return {
            "against": self.registry.champion_name() or "last week's demand",
            "challenger_mae": round(float(challenger.mean()), 1),
            "champion_mae": round(float(rival.mean()), 1),
            "passed": bool(challenger.mean() <= rival.mean()),
        }

    def _write_backtest(self, tests, shared, scores, kind) -> None:
        both = {name: test.loc[shared] for name, test in tests.items()}
        base = both["own"]
        operator = errors(base, "operator")
        lines = {
            "own": errors(both["own"], "forecast"),
            "with-operator": errors(both["with-operator"], "forecast"),
            "operator": operator,
            "last-week": errors(base, "week_ago"),
        }
        content = {
            "chosen": kind,
            "scores": scores
            | {"operator": summary(base, "operator"), "last-week": summary(base, "week_ago")},
            "against_operator": {name: difference(lines[name], operator) for name in KINDS},
            "daily": [
                {"day": str(day)}
                | {name: round(float(line[day]), 1) for name, line in lines.items()}
                for day in operator.index
            ],
        }
        self.backtest_file.write_text(json.dumps(content, indent=1) + "\n")

    def state(self, feeds: Feeds, warnings: list[str], shift: dict[str, float]) -> dict:
        """Everything the dashboard and the API show."""
        live = self.judge(feeds)
        judged = live.dropna(subset=["demand"])
        recent = feeds["demand"]["demand"].iloc[-48 * 3 :]
        latest = json.loads(max(self.forecasts.glob("*.json")).read_text())
        ours, theirs = errors(live, "forecast"), errors(live, "operator")
        return {
            "updated": datetime.now(UTC).isoformat(timespec="seconds"),
            "forecast": latest,
            "actual": [
                {"time": f"{time:%Y-%m-%dT%H:%MZ}", "demand": value}
                for time, value in recent.dropna().items()
            ],
            "live": {
                "ours": summary(judged) if len(judged) else None,
                "operator": summary(judged, "operator") if len(judged) else None,
                "difference": difference(ours, theirs) if len(judged) else None,
                "daily": [
                    {"day": day, "ours": round(ours[day], 1), "operator": _maybe(theirs.get(day))}
                    for day in ours.index
                ],
            },
            "backtest": json.loads(self.backtest_file.read_text()),
            "registry": {
                "champion": self.registry.champion_name(),
                "versions": self.registry.history(),
            },
            "checks": {
                "warnings": warnings,
                "shift": shift,
                "newest": {
                    name: f"{feed.dropna().index.max():%Y-%m-%dT%H:%MZ}"
                    for name, feed in feeds.items()
                },
                "expected": len(target_times(self.today)),
            },
        }


def _maybe(value: float | None) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), 1)
