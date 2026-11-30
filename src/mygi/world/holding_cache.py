"""Rule identities for display surfaces, independent of submission policy."""
import ast
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def read_record(directory):
    """Compressed storage is preferred; corruption is never a legacy fallback."""
    directory=Path(directory)
    try:
        with gzip.open(directory/'surfaces.json.gz','rt',encoding='utf-8') as stream:
            return json.load(stream)
    except FileNotFoundError:
        path=directory/'surfaces.json'
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def write_record(directory,record):
    """Commit one complete compressed record before retiring its legacy name."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    temporary=directory/'surfaces.json.gz.tmp'
    try:
        with gzip.open(temporary,'wt',encoding='utf-8',compresslevel=6) as stream:
            stream.write(json.dumps(record,ensure_ascii=False,separators=(',',':')))
        temporary.replace(directory/'surfaces.json.gz')
        (directory/'surfaces.json').unlink(missing_ok=True)
    finally:temporary.unlink(missing_ok=True)


def compress_record(directory):
    """Offline conversion: verify original bytes before removing the old file.

    The cache owner must have stopped its writers. Only one block is buffered
    at a time in bounded byte chunks; decoded triangle lists are not needed.
    """
    directory=Path(directory);source=directory/'surfaces.json'
    if not source.is_file():return None
    compressed=directory/'surfaces.json.gz';temporary=directory/'surfaces.json.gz.tmp'
    def signature(stream):
        sha=hashlib.sha256();size=0
        while chunk:=stream.read(1024*1024):sha.update(chunk);size+=len(chunk)
        return sha.digest(),size
    try:
        if compressed.exists():
            with source.open('rb') as stream:original,size=signature(stream)
            with gzip.open(compressed,'rb') as stream:restored,_=signature(stream)
            if restored!=original:raise ValueError('Compressed and legacy holding records are different')
        else:
            sha=hashlib.sha256();size=0
            with source.open('rb') as incoming,gzip.open(temporary,'wb',compresslevel=6) as outgoing:
                while chunk:=incoming.read(1024*1024):
                    sha.update(chunk);size+=len(chunk);outgoing.write(chunk)
            with gzip.open(temporary,'rb') as stream:restored,_=signature(stream)
            if restored!=sha.digest():raise ValueError('Holding compression changed original bytes')
            original=sha.digest()
            temporary.replace(compressed)
        source.unlink()
        return dict(path=str(compressed),original_bytes=size,compressed_bytes=compressed.stat().st_size,
                    sha256=original.hex())
    finally:temporary.unlink(missing_ok=True)


def symbols(path, *names, exclude_methods=()):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    selected={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in names:
                    selected[target.id]=ast.dump(node,include_attributes=False)
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            if isinstance(node,ast.ClassDef):
                node.body=[child for child in node.body if not (
                    isinstance(child,ast.FunctionDef) and child.name in exclude_methods)]
            selected[node.name]=ast.dump(node,include_attributes=False)
    if set(selected)!=set(names):raise ValueError('Missing holding dependency in '+str(path))
    return selected


def identity(source, model):
    root=Path(__file__).parent
    rules=dict(
        surfaces=symbols(root/'holding_surfaces.py','MODES','clip_polygon','standing_patches','patches','patch_batches','patch_water_overlap','build'),
        capsule=symbols(root/'holding_batches.py','capsule_axes','clearance_mask'),
        geometry=symbols(root/'geometry.py','TriangleScene','SurfaceHit',exclude_methods=('query_batch_size',)),
        files={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
            'holding.py','surface_tags.py','collision_policy.py','water.py','prepared.py')})
    value=dict(schema=2,source=source,rules=rules,body=asdict(model.body),
               climb_tags=sorted(model.permissions.climb_tags),model_source=model.source_identity,
               numpy=np.__version__,trimesh=trimesh.__version__)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def current_compute(record):
    compute=record.get('compute')
    if compute is None:return True
    # Source hashes can be checked on CPU-only installations without initializing
    # CUDA or importing CuPy. Submission/timing policy does not change the proof.
    from .geometry_backend import GeometryExecution
    return compute==GeometryExecution('cuda:0').identity
