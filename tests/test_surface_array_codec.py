"""Bit-exact storage, legacy reads, and explicit rejection of bad envelopes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from mygi.navigation.surface.array_codec import load, save


class ArrayCodecChecks(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_round_trip_preserves_all_bits_shapes_and_dtypes(self):
        rng = np.random.default_rng(321)
        arrays = {}
        for dtype in ('i1', 'u1', '<i2', '>i2', 'u2', 'i4', 'u4', 'i8', 'u8', 'f4', 'f8', 'c16'):
            a = np.frombuffer(rng.bytes(4096 * np.dtype(dtype).itemsize), dtype=dtype).reshape(64, 64)
            arrays[dtype] = a
        arrays.update(scalar=np.array(-0.), empty=np.empty((0, 3)),
                      strided=np.arange(120).reshape(10, 12)[:, ::2], boolean=np.array([True, False]),
                      monotone=np.arange(20000, dtype=np.int32),
                      overflow=np.resize(np.array([2**64-1, 0, 1], np.uint64), 20000),
                      negative=np.resize(np.array([-2**63, 2**63-1, 0], np.int64), 20000))
        path = self.root/'encoded.npz'
        save(path, arrays)
        actual = load(path)
        self.assertEqual(set(actual), set(arrays))
        for name, before in arrays.items():
            after = actual[name]
            self.assertEqual(before.dtype.str, after.dtype.str, name)
            self.assertEqual(before.shape, after.shape, name)
            self.assertEqual(before.tobytes(), after.tobytes(), name)

    def test_legacy_npz_and_unsupported_metadata(self):
        path = self.root/'legacy.npz'
        np.savez_compressed(path, seconds=np.array([1., -0.]))
        self.assertEqual(load(path)['seconds'].tobytes(), np.array([1., -0.]).tobytes())
        bad = np.frombuffer(json.dumps(dict(format='future', arrays={})).encode(), np.uint8)
        np.savez_compressed(path, __mygi_array_codec__=bad)
        with self.assertRaisesRegex(ValueError, 'Unsupported array codec'):
            load(path)

    def test_size_member_and_transform_errors_fail_explicitly(self):
        path = self.root/'bad.npz'
        for shape, transform, pattern in (([2], 'raw', 'size mismatch'), ([1], 'unknown', 'Unsupported array transform')):
            meta = dict(format='numeric-arrays-v1', arrays=dict(a=dict(dtype='<i4', shape=shape, transform=transform)))
            np.savez_compressed(path, a=np.zeros(4, np.uint8),
                                __mygi_array_codec__=np.frombuffer(json.dumps(meta).encode(), np.uint8))
            with self.assertRaisesRegex(ValueError, pattern):
                load(path)
        with self.assertRaisesRegex(ValueError, 'numeric arrays'):
            save(path, dict(a=np.array(['object'], object)))
