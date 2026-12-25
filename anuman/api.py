import json
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException


def create_app(root: Path = Path(".")) -> FastAPI:
    """Serves forecasts the daily job has already made, so a request never waits for a model."""
    app = FastAPI(title="Anuman", description="Day-ahead electricity demand for Great Britain")

    def read(path: Path) -> dict:
        if not path.exists():
            raise HTTPException(404, "There is no forecast for that day")
        return json.loads(path.read_text())

    @app.get("/health")
    def health():
        made = sorted((root / "forecasts").glob("*.json"))
        return {"status": "ok" if made else "empty", "latest": made[-1].stem if made else None}

    @app.get("/forecasts/latest")
    def latest():
        made = sorted((root / "forecasts").glob("*.json"))
        return read(made[-1] if made else root / "none")

    @app.get("/forecasts/{issued}")
    def on_day(issued: date):
        return read(root / "forecasts" / f"{issued}.json")

    @app.get("/models")
    def models():
        return read(root / "registry" / "registry.json")

    return app
