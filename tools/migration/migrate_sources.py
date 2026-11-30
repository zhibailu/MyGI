"""Explicit source relocation map; retained code imports only the new package."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
BASE = {
    "capture": "adapters.windows.capture", "window": "adapters.windows.window",
    "native_input": "adapters.windows.native_input", "keyboard": "adapters.windows.keyboard",
    "mouse": "adapters.windows.mouse", "camera_sector": "perception.camera_sector",
    "vision": "perception.vision", "position": "perception.position",
    "flowers": "perception.flowers", "ocr": "perception.ocr", "prompt": "perception.prompt",
    "movement": "control.sustained", "pickup": "control.pickup", "teleport": "control.teleport",
    "routing": "world.landmarks", "scene_catalog": "world.catalog",
    "artifacts": "runtime.files", "visits": "tasks.visits",
}
TERRAIN = {
    "client_geometry": "world.geometry", "geometry": "world.coordinates",
    "heightfield": "world.heightfield", "water": "world.water",
    "scene_instances": "world.instances", "scene_resources": "world.resources",
    "scene_registry": "world.registry", "navigation": "navigation.ground",
    "climbing": "navigation.climbing", "localization": "perception.localization",
    "motion": "perception.motion", "tracking": "perception.tracking",
    "flower_vision": "perception.flower_vision", "plant_map": "perception.plant_map",
    "cluster_visits": "tasks.clusters", "assets": "world.downloads",
}
MODULES = {**{"modules_base."+k: "mygi."+v for k,v in BASE.items()},
           **{"terrain_lab."+k: "mygi."+v for k,v in TERRAIN.items()}}


def translate(text: str, package: str) -> str:
    lines = text.splitlines(keepends=True)
    edits = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom):
            source = package+"."+(node.module or "") if node.level else node.module
            if source in MODULES:
                start = sum(len(x) for x in lines[:node.lineno-1])+node.col_offset
                end = sum(len(x) for x in lines[:node.end_lineno-1])+node.end_col_offset
                names = ", ".join(a.name+(" as "+a.asname if a.asname else "") for a in node.names)
                edits.append((start,end,"from "+MODULES[source]+" import "+names))
    for start,end,value in sorted(edits, reverse=True):
        text = text[:start]+value+text[end:]
    return text


def main():
    manifest=[]
    for package,folder,mapping in [("modules_base","modules-base/modules_base",BASE),
                                   ("terrain_lab","terrain-lab/terrain_lab",TERRAIN)]:
        for stem,target in mapping.items():
            source=ROOT/folder/(stem+".py")
            destination=ROOT/"src"/Path(*("mygi."+target).split(".")).with_suffix(".py")
            if destination.exists():raise FileExistsError(destination)
            destination.parent.mkdir(parents=True,exist_ok=True)
            text=translate(source.read_text(encoding="utf-8"),package)
            if stem=="assets":text=text.replace("ROOT = Path(__file__).resolve().parents[2]", "")
            destination.write_text(text,encoding="utf-8")
            manifest.append(dict(source=str(source.relative_to(ROOT)),target=str(destination.relative_to(ROOT)),
                                 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    for folder in (ROOT/"src/mygi").rglob("*"):
        if folder.is_dir() and not (folder/"__init__.py").exists():
            (folder/"__init__.py").write_text('"""'+folder.name+' capabilities."""\n',encoding="utf-8")
    for name,target in [("client-probe","client-probe"),("nav-probe","nav-builder")]:
        folder=ROOT/"tools"/target
        folder.mkdir(parents=True,exist_ok=True)
        for source in (ROOT/"terrain-lab"/name).iterdir():
            if source.is_file() and source.suffix in {".cs",".csproj"}:
                shutil.copyfile(source,folder/source.name)
    # Frozen regression inputs are preserved; tests can move without old packages.
    for name,key in [("modules-base","base"),("terrain-lab","terrain")]:
        shutil.copytree(ROOT/name/"tests/fixtures",ROOT/"tests/fixtures"/key,dirs_exist_ok=False)
    (ROOT/"docs/source-migration.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"Migrated {len(manifest)} capability files")


if __name__=="__main__":main()
