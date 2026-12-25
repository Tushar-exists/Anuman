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


@dataclass
class Model:
    """Three small tree models: the forecast, and the ends of an 80% range.

    Each one predicts a correction to a simple starting point, because trees can't go beyond the
    values they were trained on. The starting point is last week's demand ("own"), or the
    operator's forecast ("with-operator").
    """

    kind: str
    trees: dict[str, lgb.Booster]
    card: dict = field(default_factory=dict)

    @property
    def start(self) -> str:
        return {"own": "week_ago", "with-operator": "operator"}[self.kind]

    @classmethod
    def train(cls, kind: str, rows: pd.DataFrame) -> "Model":
        model = cls(kind, {})
        rows = rows.dropna(subset=["demand", model.start])
        inputs, change = model._inputs(rows), rows["demand"] - rows[model.start]
        goals = {"middle": {"objective": "regression_l1"}} | {
            name: {"objective": "quantile", "alpha": level} for name, level in QUANTILES.items()
        }
        for name, goal in goals.items():
            data = lgb.Dataset(inputs, change)
            model.trees[name] = lgb.train(SETTINGS | goal, data, ROUNDS)
        model.card = {
            "kind": kind,
            "trained_on": len(rows),
            "from": str(rows["issued"].min()),
            "to": str(rows["issued"].max()),
        }
        return model

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        inputs, start = self._inputs(rows), rows[self.start].to_numpy()
        found = {name: start + tree.predict(inputs) for name, tree in self.trees.items()}
        # The three are trained separately, so nothing else stops them from crossing.
        low = np.minimum(found["low"], found["middle"])
        high = np.maximum(found["high"], found["middle"])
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
        return cls(card["kind"], trees, card)

    def _inputs(self, rows: pd.DataFrame) -> pd.DataFrame:
        extra = ["operator"] if self.kind == "with-operator" else []
        return rows[FEATURES + extra].astype(float)
