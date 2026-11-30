"""Immutable stage identities and atomic completion records."""
import hashlib
import ast
import json
import time
from pathlib import Path
import numpy as np
from contextvars import ContextVar
from functools import wraps

_audit = ContextVar('preparation_content_audit',default=None)


def audited(function):
    """Deduplicate content reads within one operation, never across operations."""
    @wraps(function)
    def run(*args,**kwargs):
        if _audit.get() is not None:return function(*args,**kwargs)
        token=_audit.set({})
        try:return function(*args,**kwargs)
        finally:_audit.reset(token)
    return run


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def owned(path,root):
    """Resolve destructive targets within their owner, rejecting directory links."""
    # Compare the same lexical form first. Windows TEMP can use an 8.3 alias,
    # whereas resolve() expands it; mixing the two rejects valid owned paths.
    path,root=Path(path).absolute(),Path(root).absolute()
    if not path.is_relative_to(root) or path==root:raise ValueError('Cleanup target escaped its owned root')
    for part in (path,*path.parents):
        if part==root:break
        if part.is_symlink() or part.is_junction():raise ValueError('Cleanup target traverses a link')
    physical,owner=path.resolve(),root.resolve()
    if physical==owner or not physical.is_relative_to(owner):raise ValueError('Resolved cleanup target escaped its owned root')
    return path


def array_digest(value):
    a = np.ascontiguousarray(value)
    return digest([str(a.dtype),list(a.shape),hashlib.sha256(a.tobytes()).hexdigest()])


def file_digest(path):
    path=Path(path).resolve();before=path.stat()
    key=(str(path),before.st_size,before.st_mtime_ns,before.st_ctime_ns,before.st_ino)
    cache=_audit.get()
    if cache is not None and key in cache:return cache[key]
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ctime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns,after.st_ino):
        raise ValueError('Input changed during content audit: '+str(path))
    value=h.hexdigest()
    if cache is not None:cache[key]=value
    return value


def rules(project, *names):
    return {name:file_digest(Path(project)/'src/mygi'/name) for name in names}


def function_rules(project,name,*symbols):
    tree=ast.parse((Path(project)/'src/mygi'/name).read_text(encoding='utf-8'))
    selected={node.name:ast.dump(node,include_attributes=False) for node in tree.body
              if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in symbols}
    if set(selected)!=set(symbols):raise ValueError('Missing dependency symbol in '+name)
    return {name:digest(selected)}


def write_json(path, value):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt==7:raise
            time.sleep(.05*2**attempt)


def complete(directory, inputs, files, **extra):
    directory = Path(directory)
    record = dict(identity=directory.name,inputs=inputs,
                  files={name:file_digest(directory/name) for name in files},**extra)
    write_json(directory/'manifest.json',record)
    return record


def reusable(directory, inputs):
    directory = Path(directory);path = directory/'manifest.json'
    if not path.is_file():return False
    record = verify_stage(directory)
    return digest(record['inputs']) == digest(inputs)


def compute_inputs(root, inputs, execution):
    """Prefer a sealed CPU proof; bind new CUDA work to its implementation.

    A device choice never discards an existing canonical CPU stage. Fresh CUDA
    stages cannot masquerade as CPU stages, and kernel edits invalidate their
    descendants through the ordinary dependency graph, without manual state.
    """
    if execution is None or execution.index is None:
        return inputs
    if reusable(Path(root)/digest(inputs), inputs):
        return inputs
    return dict(inputs, compute=execution.identity)


def verify_stage(directory):
    """One content audit for cache use and independent source compilation."""
    directory = Path(directory).resolve()
    record = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if record['identity'] != directory.name or digest(record['inputs']) != record['identity']:
        raise ValueError('Stage identity mismatch')
    for name, checksum in record['files'].items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_digest(path)!=checksum:
            raise ValueError('Damaged immutable stage: '+str(directory/name))
    return record

