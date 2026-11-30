"""Read the single business coordinate file; IDs resolve to original XYZ."""
from copy import deepcopy
import json
from pathlib import Path



class SceneCatalog:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self._points = sorted(payload["points"],
                              key=lambda p: (p["scene_id"], p["group_id"], p["config_id"]))
        self._by_id = {p["id"]: p for p in self._points}
        if len(self._by_id) != len(self._points):
            raise ValueError("Duplicate coordinate ID")

    def get(self, identifier):
        return deepcopy(self._by_id[identifier])

    def _select(self, kind, scene_id, bounds):
        if kind not in ("gather", "investigation"):
            raise ValueError(kind)
        for point in self._points:
            if point["scene_id"] != scene_id or point["kind"] != kind:
                continue
            if bounds is not None:
                x0, z0, x1, z1 = bounds
                if not (x0 <= point["x"] <= x1 and z0 <= point["z"] <= z1):
                    continue
            yield point

    def objects(self, kind, *, scene_id=3, bounds=None):
        return [deepcopy(p) for p in self._select(kind, scene_id, bounds)]

    def materials(self, name=None, *, item_id=None, scene_id=3, bounds=None, initial_only=True):
        if (name is None) == (item_id is None):
            raise ValueError("Specify exactly one material name or game item_id")
        return [deepcopy(p) for p in self._select("gather", scene_id, bounds)
                if (p["name"] == name if name is not None else p["item_id"] == item_id)
                and (not initial_only or p["initial"])]
