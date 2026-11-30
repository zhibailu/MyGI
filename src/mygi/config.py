"""Explicit application paths; algorithms never derive resources from __file__."""
from dataclasses import dataclass
import os
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Settings:
    project: Path
    resources: Path
    data: Path
    state: Path
    runs: Path
    frontend: Path
    map_features: Path
    host: str = "127.0.0.1"
    port: int = 8767
    observation_max_age: float = 1.0
    movement_lease: float = 0.7
    heartbeat_timeout: float = 3.0
    ocr_assets: Path | None = None
    preparation: Path | None = None

    @property
    def preparation_resources(self) -> Path:
        return self.preparation / "resources" if self.preparation else self.resources

    @property
    def preparation_state(self) -> Path:
        return self.preparation / "state" if self.preparation else self.state

    @property
    def surface_graphs(self) -> Path:
        return (self.preparation / "data" if self.preparation else self.data) / "navigation/surface-graphs"

    def preparation_source(self, original: str | Path) -> Path:
        """Relocate recorded inputs without rewriting their provenance bytes."""
        path = Path(original)
        if not self.preparation:
            return path
        mappings = [(self.resources / name, self.preparation_resources / name)
                    for name in ("client-data", "world-facts", "world-heightfields", "geometry", "world-display")]
        mappings += [(self.data / "navigation/surface-graphs", self.surface_graphs)]
        for source, target in mappings:
            if path.is_relative_to(source):
                return target / path.relative_to(source)
        return path

    @property
    def dotnet(self) -> Path:
        return self.resources / "tools/dotnet-sdk10/dotnet.exe"

    @property
    def nav_probe(self) -> Path:
        return self.project / "artifacts/tools/nav-builder/NavProbe.dll"

    @property
    def client_probe(self) -> Path:
        return self.project / "artifacts/tools/client-probe/ClientProbe.dll"


def load_settings(project: Path | None = None) -> Settings:
    root = Path(project or os.environ.get("MYGI_HOME", Path.cwd())).resolve()
    defaults = root / "config/defaults.toml"
    if not defaults.is_file():
        raise FileNotFoundError(f"MYGI_HOME must identify the project containing config/defaults.toml: {root}")
    values = tomllib.loads(defaults.read_text(encoding="utf-8"))
    local = root / "config/local.toml"
    if local.exists():
        for section, fields in tomllib.loads(local.read_text(encoding="utf-8")).items():
            values.setdefault(section, {}).update(fields)
    paths = values["paths"]
    def path(name: str) -> Path:
        return (root / Path(paths[name])).resolve()
    server = values.get("server", {})
    if server.get("host", "127.0.0.1") not in {"127.0.0.1", "::1"}:
        raise ValueError("This application serves the local machine only")
    control = values.get("control", {})
    settings = Settings(root, path("resources"), path("data"), path("state"), path("runs"),
                        path("frontend"), path("map_features"),
                        ocr_assets=path("ocr_assets") if "ocr_assets" in paths else None,
                        preparation=path("preparation") if "preparation" in paths else None, **server, **control)
    if min(settings.observation_max_age, settings.movement_lease, settings.heartbeat_timeout) <= 0:
        raise ValueError("Runtime timeouts must be positive")
    return settings
