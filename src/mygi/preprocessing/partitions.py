"""Stable domain-local state numbers; global numbering belongs to assembly."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .capabilities import STATE_MODES
from .storage import save
from .store import digest, array_digest, reusable, complete, compute_inputs

FIELDS = ('points','contacts','normals','modes','triangles')


@dataclass
class StatePartition:
    name: str
    directory: Path
    arrays: dict
    original_ids: np.ndarray
    reused: bool


def partition_states(root, arrays, world, meta, domains, sources=(), *, execution=None):
    result = {}
    supplied = {source.domain:source for source in sources}
    if len(supplied) != len(sources) or set(supplied)-set(domains):
        raise ValueError('Duplicate or unused state source')
    for name in domains:
        if name in supplied:
            source = supplied[name]
            inputs = compute_inputs(root/'states'/name,dict(domain=name, source=source.inputs),execution)
            directory = root/'states'/name/digest(inputs)
            reused = reusable(directory, inputs)
            if reused:
                from .storage import load
                data = load(directory/'graph.npz')
            else:
                data = source.generate()
                if set(data) != set(FIELDS) or any(len(v)!=len(data['points']) for v in data.values()):
                    raise ValueError('Incomplete state domain: '+name)
                if not np.all(data['modes']==STATE_MODES[name]):
                    raise ValueError('State domain code mismatch')
                directory.mkdir(parents=True, exist_ok=True)
                save(directory/'graph.npz', data)
                complete(directory, inputs, ['graph.npz'])
            result[name] = StatePartition(name, directory, data, np.empty(0,np.int64), reused)
            continue
        if name == 'float':
            raise ValueError('Missing floating state source')
        ids = np.flatnonzero(arrays['modes'] == STATE_MODES[name])
        data = {field: arrays[field][ids] for field in FIELDS}
        inputs = dict(domain=name, world=world, body=meta['body'], spacing=meta['spacing'],
                      arrays={key: array_digest(value) for key,value in data.items()})
        directory = root/'states'/name/digest(inputs)
        reused = reusable(directory, inputs)
        if not reused:
            directory.mkdir(parents=True, exist_ok=True)
            save(directory/'graph.npz', data)
            complete(directory, inputs, ['graph.npz'])
        result[name] = StatePartition(name, directory, data, ids, reused)
    return result


def local_states(partitions, pair, original_count):
    names = tuple(name for name in sorted(STATE_MODES,key=STATE_MODES.get) if name in pair)
    data = {field: np.concatenate([partitions[name].arrays[field] for name in names]) for field in FIELDS}
    mapping = np.full(original_count, -1, dtype=np.int64)
    base = 0
    for name in names:
        p = partitions[name]
        if len(p.original_ids):
            mapping[p.original_ids] = np.arange(len(p.arrays['points']))+base
        base += len(p.arrays['points'])
    return names, data, mapping
