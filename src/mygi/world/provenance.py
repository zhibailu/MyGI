"""Resolve preserved source identities through an explicit relocation registry."""
import json
from pathlib import Path
from mygi.config import Settings


def source_path(original: str, settings: Settings) -> Path:
    registry = settings.project / "docs/resource-locations.json"
    locations = json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    if original in locations:
        path = (settings.preparation_resources / locations[original]).resolve()
        if not path.is_relative_to(settings.preparation_resources.resolve()):
            raise ValueError("Resource location escaped configured resources")
        return path
    return settings.preparation_source(original)
