"""Lossless numeric array storage; queries consume the original dtype and bits.

The NPZ envelope retains NumPy's CRC checking and disables object deserialization.
Transforms only rearrange bytes or difference integers modulo their own width.
Older plain NPZ files remain readable at this single storage boundary.
"""
import json
import math
import zlib

import numpy as np


FORMAT = 'numeric-arrays-v1'
_METADATA = '__mygi_array_codec__'


def save(path, arrays):
    """Choose the smallest reversible representation independently per array."""
    if _METADATA in arrays:
        raise ValueError('Reserved array codec metadata name')
    payload = {}
    records = {}
    for name, value in arrays.items():
        a = np.asarray(value)
        if a.dtype.kind not in 'biufc':
            raise ValueError('Array codec requires numeric arrays: ' + name)
        raw = a.tobytes(order='C')
        width = a.dtype.itemsize
        candidates = [('raw', raw)]
        if width > 1 and a.size:
            byte_rows = np.frombuffer(raw, np.uint8).reshape(-1, width)
            candidates.append(('shuffle', byte_rows.T.copy().tobytes()))
            if a.dtype.kind in 'iu':
                flat = np.frombuffer(raw, a.dtype)
                delta = flat.copy()
                delta[1:] = flat[1:] - flat[:-1]
                candidates.append(('delta-shuffle', delta.view(np.uint8).reshape(-1, width).T.copy().tobytes()))
        transform, data = min(candidates, key=lambda row: len(zlib.compress(row[1], 6)))
        payload[name] = np.frombuffer(data, np.uint8)
        records[name] = dict(dtype=a.dtype.str, shape=list(a.shape), transform=transform)
    description = json.dumps(dict(format=FORMAT, arrays=records), sort_keys=True, separators=(',', ':')).encode('utf-8')
    payload[_METADATA] = np.frombuffer(description, np.uint8)
    np.savez_compressed(path, **payload)


def load(path):
    """Decode to normal arrays, preserving shape, signed zeros and NaN payloads."""
    with np.load(path, allow_pickle=False) as data:
        if _METADATA not in data.files:
            return {name: data[name] for name in data.files}
        metadata = data[_METADATA]
        if metadata.dtype != np.uint8 or metadata.ndim != 1:
            raise ValueError('Invalid array codec metadata')
        description = json.loads(metadata.tobytes().decode('utf-8'))
        if description.get('format') != FORMAT:
            raise ValueError('Unsupported array codec format')
        records = description['arrays']
        if set(records) != set(data.files) - {_METADATA}:
            raise ValueError('Array codec member mismatch')
        result = {}
        for name, record in records.items():
            dtype = np.dtype(record['dtype'])
            shape = record['shape']
            if dtype.kind not in 'biufc' or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError('Invalid array codec dtype or shape')
            encoded = data[name]
            if (encoded.dtype != np.uint8 or encoded.ndim != 1
                    or encoded.size != math.prod(shape) * dtype.itemsize):
                raise ValueError('Array codec payload size mismatch: ' + name)
            transform = record['transform']
            if transform == 'raw':
                decoded = encoded.view(dtype).copy()
            elif transform in ('shuffle', 'delta-shuffle'):
                decoded = encoded.reshape(dtype.itemsize, -1).T.copy().reshape(-1).view(dtype)
                if transform == 'delta-shuffle':
                    if dtype.kind not in 'iu':
                        raise ValueError('Integer delta codec requires an integer dtype')
                    decoded = np.cumsum(decoded, dtype=dtype)
            else:
                raise ValueError('Unsupported array transform: ' + str(transform))
            result[name] = decoded.reshape(shape)
        return result
