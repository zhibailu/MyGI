"""Storage precision must not invalidate tangential physical contacts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
import trimesh
from mygi.preprocessing import storage
from mygi.world.path_checks import swept_clear
from mygi.world.holding import HoldingBody
from test_combined_navigation import scene_for


def fixture():
    points = np.array([[1751.939036945, 238.325623871, -871.8],
                       [1752.005, 238.329, -871.81234567]])
    return dict(points=points, contacts=points - [0, .2, 0],
                paths=points[np.array([[0, 0, 1, 1]])],
                modes=np.zeros(2, np.uint8), edges=np.array([[0, 1]]),
                seconds=np.array([.123456789]), kinds=np.array([0], np.uint8))


class SurfaceStorageChecks(TestCase):
    def test_column_table_matches_original_row_sort_with_ties_and_empty_input(self):
        rng=np.random.default_rng(20261130)
        for dtype in (np.float32,np.float64):
            rows=(rng.integers(-8,9,(3000,3))/4).astype(dtype)
            rows=np.concatenate([rows,rows[::-1],np.zeros((2,3),dtype=dtype)])
            rows[-1]=-0.
            expected=np.unique(rows,axis=0,return_inverse=True)
            actual=storage.row_table(rows)
            for a,b in zip(expected,actual):np.testing.assert_array_equal(a,b)
        table,inverse=storage.row_table(np.empty((0,3)))
        self.assertEqual(table.shape,(0,3));self.assertEqual(inverse.shape,(0,))

    def test_exact_roundtrip_shares_repeated_points_and_retains_other_arrays(self):
        arrays = fixture();packed = storage.encode(arrays);restored = storage.decode(packed)
        self.assertEqual(packed['_coordinate_grid'].dtype, np.int16)
        self.assertLess(len(packed['_coordinate_grid']), sum(arrays[k].size // 3 for k in storage.FIELDS))
        self.assertEqual(arrays.keys(), restored.keys())
        for name in arrays:np.testing.assert_array_equal(arrays[name], restored[name])
        self.assertLessEqual(float(np.abs(packed['_coordinate_residual']).max()), .0050000001)

    def test_centimetre_rounding_breaks_floor_contact_but_encoded_storage_preserves_it(self):
        floor = trimesh.creation.box([10, .2, 10]);floor.apply_translation([0, -.1 + .0049, 0])
        scene = scene_for(floor)
        body = HoldingBody(1.56, .2, 52.5, 125, .7, .7)
        points = np.array([[0., .0049, 0.], [2., .0049, 0.]])
        arrays = dict(points=points, paths=points[None, :, :])
        self.assertTrue(swept_clear(scene, arrays['paths'], body)[0])
        self.assertFalse(swept_clear(scene, np.round(arrays['paths'], 2), body)[0])
        restored = storage.decode(storage.encode(arrays))
        self.assertTrue(swept_clear(scene, restored['paths'], body)[0])

    def test_large_windows_use_int32_without_overflow(self):
        points = np.array([[-1000., 1., 0.], [1000., 1., 0.]])
        arrays = dict(points=points, paths=points[None, :, :])
        packed = storage.encode(arrays)
        self.assertEqual(packed['_coordinate_grid'].dtype, np.int32)
        np.testing.assert_array_equal(storage.decode(packed)['points'], points)

    def test_invalid_coordinate_references_and_unknown_versions_are_rejected(self):
        packed = storage.encode(fixture())
        packed['_coordinate_index_paths'][0, 0] = len(packed['_coordinate_grid'])
        with self.assertRaisesRegex(ValueError, 'reference out of range'):storage.decode(packed)
        packed['_coordinate_format'] = np.asarray('future')
        with self.assertRaisesRegex(ValueError, 'Unsupported'):storage.decode(packed)

    def test_repack_keeps_original_and_preserves_world_and_validated_geometry(self):
        with TemporaryDirectory() as temp:
            original = Path(temp) / 'old';original.mkdir()
            np.savez_compressed(original / 'graph.npz', **fixture())
            (original / 'manifest.json').write_text(json.dumps(dict(identity='old', selection='fixture')), encoding='utf-8')
            (original / 'world.npz').write_bytes(b'world')
            (original / 'world-index.json').write_bytes(b'{}')
            np.savez_compressed(original / 'air-validation.npz', status=np.array([1], np.uint8))
            source = (original / 'graph.npz').read_bytes()
            output = storage.repack(original)
            self.assertNotEqual(original, output)
            self.assertEqual((original / 'graph.npz').read_bytes(), source)
            for name in ('world.npz', 'world-index.json', 'air-validation.npz'):
                self.assertEqual((original / name).read_bytes(), (output / name).read_bytes())
            for name, value in fixture().items():np.testing.assert_array_equal(storage.load(output / 'graph.npz')[name], value)
            self.assertEqual(json.loads((output / 'manifest.json').read_text(encoding='utf-8'))['storage'], storage.DESCRIPTION)
