"""Centimetre coordinate storage with exact contact recovery and shared points.

Rounding capsule contacts can move them into their supporting surface. The
centimetre grid therefore carries an exact residual per unique coordinate;
runtime geometry recovers the original points instead of relaxing clearance.
"""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

STEP_METRES = .01
FIELDS = ('points', 'contacts', 'paths')
FORMAT = 'centimetre-shared-coordinates-v1'
DESCRIPTION = dict(format=FORMAT, step_metres=STEP_METRES,
                   exact_contact_residuals=True, shared_coordinates=True)


def row_table(points):
    """Exact lexicographic finite row table using native column sorts.

    Structured row comparison in unique(axis=0) is expensive for the repeated
    contact/path tables. Column sorting preserves its numerical table and
    inverse without Python comparisons or a compiled extension dependency.
    Inputs are finite, as checked by encode().
    """
    if not len(points):return points,np.empty(0,np.int64)
    order=np.lexsort(tuple(points[:,axis] for axis in range(points.shape[1]-1,-1,-1)))
    ordered=points[order]
    fresh=np.r_[True,np.any(ordered[1:]!=ordered[:-1],axis=1)]
    inverse=np.empty(len(points),np.int64)
    inverse[order]=np.cumsum(fresh)-1
    return ordered[fresh],inverse


def encode(arrays):
    names = [name for name in FIELDS if name in arrays]
    if not names:raise ValueError('Graph has no coordinates')
    values = [np.asarray(arrays[name]) for name in names]
    if any(a.ndim < 2 or a.shape[-1] != 3 or not np.isfinite(a).all() for a in values):
        raise ValueError('Graph coordinates must be finite XYZ arrays')
    unique, inverse = row_table(np.concatenate([a.reshape(-1, 3) for a in values]))
    if not len(unique):return dict(arrays)  # A primitive can have no accepted connections.
    origin = np.rint((unique.min(axis=0) + unique.max(axis=0)) / (2 * STEP_METRES)) * STEP_METRES
    grid = np.rint((unique - origin) / STEP_METRES)
    dtype = np.int16 if grid.min() >= -32768 and grid.max() <= 32767 else np.int32
    if grid.min() < np.iinfo(dtype).min or grid.max() > np.iinfo(dtype).max:
        raise ValueError('Graph coordinate range exceeds centimetre storage')
    grid = grid.astype(dtype)
    base = origin + grid.astype(np.float64) * STEP_METRES
    residual = unique - base
    if not np.array_equal(base + residual, unique):
        raise ValueError('Coordinate encoding cannot recover exact contacts')
    result = {name: value for name, value in arrays.items() if name not in names}
    result.update(_coordinate_format=np.asarray(FORMAT), _coordinate_origin=origin,
                  _coordinate_grid=grid, _coordinate_residual=residual)
    cursor = 0
    for name, value in zip(names, values):
        count = value.size // 3
        result['_coordinate_index_' + name] = inverse[cursor:cursor + count].reshape(value.shape[:-1]).astype(np.int32)
        cursor += count
    return result


def decode(arrays):
    if '_coordinate_format' not in arrays:return arrays  # Existing full-precision artifacts.
    if str(arrays['_coordinate_format']) != FORMAT:raise ValueError('Unsupported graph coordinate format')
    grid = arrays['_coordinate_grid'];origin = arrays['_coordinate_origin'];residual = arrays['_coordinate_residual']
    if grid.ndim != 2 or grid.shape[1] != 3 or origin.shape != (3,) or residual.shape != grid.shape:
        raise ValueError('Invalid graph coordinate table')
    if not np.issubdtype(grid.dtype, np.integer):raise ValueError('Invalid coordinate grid type')
    points = origin + grid.astype(np.float64) * STEP_METRES + residual
    if not np.isfinite(points).all():raise ValueError('Nonfinite graph coordinates')
    result = {name: value for name, value in arrays.items() if not name.startswith('_coordinate_')}
    for name in FIELDS:
        key = '_coordinate_index_' + name
        if key not in arrays:continue
        index = arrays[key]
        if not np.issubdtype(index.dtype, np.integer) or np.any(index < 0) or np.any(index >= len(points)):
            raise ValueError('Graph coordinate reference out of range')
        result[name] = points[index]
    if not any(name in result for name in FIELDS):raise ValueError('Missing coordinate references')
    return result


def load(path, fields=None):
    with np.load(path, allow_pickle=False) as data:
        if fields is None:return decode({name:data[name] for name in data.files})
        names=set(fields);selected={name:data[name] for name in names if name in data.files}
        indices=['_coordinate_index_'+name for name in names if '_coordinate_index_'+name in data.files]
        if indices:
            for name in ('_coordinate_format','_coordinate_origin','_coordinate_grid','_coordinate_residual',*indices):
                selected[name]=data[name]
            return decode(selected)
        return selected


def save(path, arrays):
    path = Path(path)
    temporary = path.with_name(path.stem + '.pending.npz')
    np.savez_compressed(temporary, **encode(arrays))
    temporary.replace(path)


def repack(directory):
    """Make a new artifact; keep the source and active selection untouched."""
    directory = Path(directory).resolve()
    meta = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    original = directory / 'graph.npz'
    source_sha256 = hashlib.sha256(original.read_bytes()).hexdigest()
    codec_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = hashlib.sha256(json.dumps([meta['identity'], source_sha256, codec_sha256, DESCRIPTION],
                                         sort_keys=True).encode()).hexdigest()
    output = directory.parent / identity
    output.mkdir(exist_ok=True)
    arrays = load(original)
    save(output / 'graph.npz', arrays)
    restored = load(output / 'graph.npz')
    if arrays.keys() != restored.keys() or any(not np.array_equal(value, restored[name]) for name, value in arrays.items()):
        raise ValueError('Graph repack changed runtime arrays')
    for name in ('world.npz', 'world-index.json', 'air-validation.npz', 'air-demo.json', 'audit.json'):
        if (directory / name).is_file():shutil.copyfile(directory / name, output / name)
    # Exact runtime arrays allow the existing geometry certificates to carry over.
    # Source build provenance is inherited, while storage migration is explicit.
    meta.update(identity=identity, parent=meta['identity'], storage=DESCRIPTION,
                storage_source=dict(identity=meta['identity'], graph_sha256=source_sha256,
                                    codec_sha256=codec_sha256))
    (output / 'manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return output
