"""One-time, verified relocation of retained exploration resources.

No recursive deletion, overwrites or source-tree traversal outside the workspace.
The complete pre-move SHA256 manifest and post-move verification are retained.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path


def migrate(root: Path) -> dict:
    root = root.resolve(strict=True)
    destinations = [
        (root / "terrain-lab/assets", root / "resources"),
        (root / "modules-base/assets", root / "resources/vision"),
        (root / "modules-base/state", root / "state"),
        (root / "modules-base/evidence", root / "artifacts/legacy/base-evidence"),
        (root / "terrain-lab/evidence", root / "artifacts/legacy/terrain-evidence"),
    ]
    jobs = []
    for source, destination in destinations:
        source, destination = source.resolve(), destination.resolve()
        if not source.is_relative_to(root) or not destination.is_relative_to(root):
            raise ValueError("Migration path escaped the workspace")
        if not source.exists():
            continue
        if source.name == "assets" and destination == root / "resources":
            jobs.extend((p, destination / p.name) for p in source.iterdir())
        else:
            jobs.append((source, destination))
    manifest_dir = root / "artifacts/migration"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / "resources.jsonl"
    if manifest.exists():
        raise FileExistsError("An existing migration must be inspected before rerunning")
    files = []
    for source, destination in jobs:
        if destination.exists():
            raise FileExistsError(destination)
        for folder, directories, names in os.walk(source, followlinks=False):
            if any((Path(folder)/name).is_symlink() for name in directories):
                raise ValueError(f"Directory links require explicit handling: {folder}")
            for name in names:
                path = Path(folder)/name
                files.append((path, destination/path.relative_to(source)))
    print(f"Discovered {len(files)} retained files", flush=True)
    def fingerprint(pair):
        path, target = pair
        if path.is_symlink():
            raise ValueError(f"File links require explicit handling: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return dict(source=str(path.relative_to(root)), target=str(target.relative_to(root)),
                    bytes=path.stat().st_size, sha256=digest)
    entries = []
    partial = manifest.with_suffix('.partial.jsonl')
    with ThreadPoolExecutor(max_workers=12) as pool, partial.open("x", encoding="utf-8") as stream:
        for offset in range(0, len(files), 4096):
            for entry in pool.map(fingerprint, files[offset:offset+4096]):
                entries.append(entry)
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Hashed {len(entries)}/{len(files)}", flush=True)
    partial.rename(manifest)
    for source, destination in jobs:
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Same-volume rename; complete directory content, including tool source history.
        source.rename(destination)
        print(f"Relocated {source.name} -> {destination.relative_to(root)}", flush=True)
    def verify(entry):
        path = root / entry['target']
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
            raise ValueError(f"Post-migration verification failed: {path}")
    with ThreadPoolExecutor(max_workers=12) as pool:
        for offset in range(0, len(entries), 4096):
            list(pool.map(verify, entries[offset:offset+4096]))
            print(f"Verified {min(offset+4096,len(entries))}/{len(entries)}", flush=True)
    summary = dict(files=len(entries), bytes=sum(e["bytes"] for e in entries),
                   manifest=str(manifest.relative_to(root)), verified=True,
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (root / "docs/resource-migration.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    print(json.dumps(migrate(parser.parse_args().project), indent=2))
