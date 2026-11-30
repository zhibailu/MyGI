"""Reclaim production stage payloads after a self-contained baseline is selected."""
from pathlib import Path
import re
import shutil

from .baseline import FORMAT,read,verify
from .store import owned,write_json

STAGES={'states','actions','checks','media','costs','worlds','water','imports','summaries',
        'departures','flights','indexes'}


def reclaim(settings,source):
    source=owned(Path(source),settings.surface_graphs).resolve();block=source.parent.parent
    if source.parent.name!='baselines' or block.parent!=settings.surface_graphs.resolve():
        raise ValueError('Expected an owned compact baseline')
    meta=verify(source)
    if meta.get('format')!=FORMAT:raise ValueError('Only self-contained baselines permit stage reclamation')
    selected={source}
    config=settings.project/'config/surface-build.json'
    if config.is_file():
        for relative in read(config).get('sources',[]):
            p=settings.preparation_source(settings.project/relative).resolve()
            if not p.is_relative_to(block):continue
            if read(p/'manifest.json').get('format')!=FORMAT:
                return []  # The old configured source must be switched first.
            selected.add(p)
    # A pending writer has ownership until it commits or exits. Callers only
    # reclaim after their worker has completed, never during layer generation.
    if any(p.name.startswith(('.pending-','.update-')) for p in source.parent.iterdir()):
        raise ValueError('Cannot reclaim while a baseline writer is pending')
    write_json(block/'baseline.json',dict(source=str(source),build_inputs=meta.get('build_inputs')))
    targets=[p for p in block.iterdir() if p.is_dir() and (p.name in STAGES or re.fullmatch('[0-9a-f]{64}',p.name))]
    targets.extend(p for p in source.parent.iterdir() if p.is_dir() and p.resolve() not in selected)
    removed=[]
    for p in targets:
        p=owned(p,block)
        children=list(p.rglob('*'))
        for child in children:owned(child,block)
        size=sum(child.stat().st_size for child in children if child.is_file())
        shutil.rmtree(p);removed.append(dict(path=str(p),bytes=size))
    return removed
