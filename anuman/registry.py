import json
import shutil
from pathlib import Path

from .model import Model


class Registry:
    """Model versions as folders in Git, with a file that names the one in use.

    Git already gives history, review and rollback, so this needs no server.
    """

    def __init__(self, folder: Path):
        self.folder = folder
        self._index = folder / "registry.json"

    def history(self) -> list[dict]:
        return json.loads(self._index.read_text())["versions"] if self._index.exists() else []

    def champion(self) -> Model | None:
        name = self.champion_name()
        return Model.load(self.folder / name) if name else None

    def champion_name(self) -> str | None:
        return json.loads(self._index.read_text())["champion"] if self._index.exists() else None

    def add(self, model: Model, decision: dict, promote: bool) -> str:
        """Record every attempt. Only promoted models keep their files."""
        versions = self.history()
        name = f"v{len(versions) + 1}"
        model.card |= {"version": name}
        versions.append({**model.card, **decision, "promoted": promote})
        champion = name if promote else self.champion_name()
        if promote:
            model.save(self.folder / name)
            kept = [v["version"] for v in versions if v["promoted"]][-3:]
            for old in self.folder.glob("v*"):
                if old.name not in kept:
                    shutil.rmtree(old)
        self.folder.mkdir(parents=True, exist_ok=True)
        content = {"champion": champion, "versions": versions}
        self._index.write_text(json.dumps(content, indent=2) + "\n")
        return name
