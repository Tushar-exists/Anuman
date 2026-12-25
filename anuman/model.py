import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURES

SETTINGS = {
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_data_in_leaf": 60,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": 7,
    "deterministic": True,
    "force_row_wise": True,
}
ROUNDS = 400
QUANTILES = {"low": 0.1, "high": 0.9}
COVERAGE = 0.8
CALIBRATION_DAYS = 60


@dataclass
class Model:
    """Three small tree models: the forecast, and the ends of an 80% range.

    Each one predicts a correction to a simple starting point, because trees can't go beyond the
    values they were trained on. The starting point is last week's demand ("own"), or the
    operator's forecast ("with-operator").

    The range is then widened by `margin`. Trees fit their own past too closely, so on new days the
    raw range caught the answer only about half the time instead of 80%.
    """

    kind: str
    trees: dict[str, lgb.Booster]
    card: dict = field(default_factory=dict)
    margin: float = 0.0

    @property
    def start(self) -> str:
        return {"own": "week_ago", "with-operator": "operator"}[self.kind]

    @classmethod
    def train(cls, kind: str, rows: pd.DataFrame) -> "Model":
        rows = rows.dropna(subset=["demand", cls(kind, {}).start])
        days = sorted(rows["issued"].unique())
        recent = rows["issued"].isin(days[-CALIBRATION_DAYS:])
        trial = cls(kind, {})
        trial._fit(rows[~recent], list(QUANTILES))
        model = cls(kind, {}, margin=trial._margin(rows[recent]))
        model._fit(rows, ["middle", *QUANTILES])
        model.card = {
            "kind": kind,
            "margin": round(model.margin, 1),
            "trained_on": len(rows),
            "from": str(rows["issued"].min()),
            "to": str(rows["issued"].max()),
        }
        return model

    def _fit(self, rows: pd.DataFrame, names: list[str]) -> None:
        data = lgb.Dataset(self._inputs(rows), rows["demand"] - rows[self.start])
        for name in names:
            level = QUANTILES.get(name)
            goal = {"objective": "quantile", "alpha": level} if level else {"objective": "l1"}
            self.trees[name] = lgb.train(SETTINGS | goal, data, ROUNDS)

    def _margin(self, rows: pd.DataFrame) -> float:
        """How far the range must grow for 80% of days it never saw to land inside it."""
        inputs, start = self._inputs(rows), rows[self.start]
        below = start + self.trees["low"].predict(inputs) - rows["demand"]
        above = rows["demand"] - start - self.trees["high"].predict(inputs)
        return float(np.quantile(np.maximum(below, above), COVERAGE))

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        inputs, start = self._inputs(rows), rows[self.start].to_numpy()
        found = {name: start + tree.predict(inputs) for name, tree in self.trees.items()}
        # The three are trained separately, so nothing else stops them from crossing.
        low = np.minimum(found["low"] - self.margin, found["middle"])
        high = np.maximum(found["high"] + self.margin, found["middle"])
        return pd.DataFrame(
            {"forecast": found["middle"], "low": low, "high": high}, index=rows.index
        )

    def importance(self) -> dict[str, float]:
        gain = self.trees["middle"].feature_importance("gain")
        names = self.trees["middle"].feature_name()
        order = np.argsort(-gain)
        return {names[i]: round(float(gain[i] / gain.sum()), 3) for i in order}

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, tree in self.trees.items():
            tree.save_model(folder / f"{name}.txt")
        (folder / "card.json").write_text(json.dumps(self.card, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> "Model":
        card = json.loads((folder / "card.json").read_text())
        trees = {
            name: lgb.Booster(model_file=folder / f"{name}.txt") for name in ("middle", *QUANTILES)
        }
        return cls(card["kind"], trees, card, card["margin"])

    def _inputs(self, rows: pd.DataFrame) -> pd.DataFrame:
        extra = ["operator"] if self.kind == "with-operator" else []
        return rows[FEATURES + extra].astype(float)
