<p align="center">
  <a href="https://tushar-exists.github.io/Anuman/"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/story-dark.svg">
    <img src="assets/story-light.svg" alt="Anuman: the forecast for Britain's electricity demand on 26 December 2026, drawn half hour by half hour. 2.9% average error, against 3.1% for the grid operator." width="86%">
  </picture></a>
</p>

<p align="center">
  <a href="https://github.com/Tushar-exists/Anuman/actions/workflows/ci.yml"><img src="https://github.com/Tushar-exists/Anuman/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-16181d?style=flat-square" alt="Python">
  <img src="https://img.shields.io/badge/LightGBM-16181d?style=flat-square" alt="LightGBM">
  <img src="https://img.shields.io/badge/FastAPI-16181d?style=flat-square" alt="FastAPI">
  <img src="https://img.shields.io/badge/GitHub%20Actions-16181d?style=flat-square" alt="GitHub Actions">
</p>

<p align="center">
  <b>Anuman</b> (अनुमान, "inference") forecasts Great Britain's electricity demand every morning.<br>
  The next day it is scored against what happened, and against the grid operator's own forecast.
</p>

<p align="center">
  <a href="https://tushar-exists.github.io/Anuman/"><b>Today's forecast</b></a> &nbsp;·&nbsp;
  <a href="docs/DESIGN.md"><b>Design notes</b></a> &nbsp;·&nbsp;
  <a href="forecasts"><b>Every past forecast</b></a>
</p>

## How good is it?

| Average miss over 175 days | MW | % |
|---|---|---|
| **Anuman** | **706** | **2.9%** |
| Grid operator | 740 | 3.1% |
| Anuman without the operator's numbers | 1,039 | 4.3% |
| Same as last week | 1,924 | 7.7% |

Anuman is 34 MW better than the operator, with a 95% range of 2 to 55 MW. That is a small edge, and it comes from correcting the operator's forecast, not replacing it. Without the operator's numbers it is clearly worse.

These figures come from a backtest up to 18 December 2026: each month was forecast by a model that had only seen earlier ones. Live results build up on the site from 25 December 2026. Every forecast is [committed here](forecasts) before the day it describes, so the record can't be edited afterwards without Git showing it.

## What runs every day

```
09:17 UTC  GitHub Actions
  1 fetch      demand and the operator's forecast (Elexon), weather forecasts (Open-Meteo)
  2 check      ranges, gaps and freshness. Bad data stops the run or removes one source
  3 judge      score every past forecast that now has an answer
  4 watch      input drift and growing errors
  5 retrain    only with a reason. A challenger must beat the current model to replace it
  6 forecast   48 half hours with an 80% range, written once and committed
  7 publish    dashboard, JSON and model history
```

| Part of MLOps | Where it is |
|---|---|
| Data validation | [`checks.py`](anuman/checks.py) |
| Features with no future data | [`features.py`](anuman/features.py), proved by a test that changes the future and expects no difference |
| Training and calibration | [`model.py`](anuman/model.py), LightGBM |
| Backtest and paired comparison | [`evaluate.py`](anuman/evaluate.py) |
| Model registry, promotion and rollback | [`registry.py`](anuman/registry.py), [`registry/`](registry) |
| Drift and error monitoring | [`monitor.py`](anuman/monitor.py) |
| Serving | [`api.py`](anuman/api.py), Docker |
| Schedule and delivery | [`daily.yml`](.github/workflows/daily.yml) |

<details>
<summary><b>Run it</b></summary>

<br>

```bash
pip install -e '.[dev]'
pytest -q
python -m anuman daily      # downloads about three years of data the first time
python -m anuman serve      # http://localhost:8000/docs
```

</details>

<details>
<summary><b>Limits, stated plainly</b></summary>

<br>

- It depends on the operator publishing on time. When that fails, it uses its own weaker model, as it did on its very first day.
- Two kinds of model were compared on the same 175 days that are reported, which flatters the winner slightly. The live record has no such problem.
- Weather comes from six cities, forecast two days ahead. Fresher forecasts exist but would leak information past the deadline in the backtest.
- GitHub's scheduler can start late. The forecast still comes out many hours before the day it covers, using only readings from before 08:00.

The decisions and the mistakes are in [docs/DESIGN.md](docs/DESIGN.md).

</details>

---

<p align="center"><sub>Built by <a href="https://github.com/Tushar-exists">Tushar Kumar Bhushan</a> · MIT licence · Data from Elexon and Open-Meteo · Not affiliated with the grid operator</sub></p>
