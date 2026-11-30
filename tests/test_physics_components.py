"""Static native-layout evidence, including custom flags absent from stock Unity."""
import struct
import unittest

from mygi.world.importers.physics_components import decode_collider, UNITY_VERSION


class PhysicsComponentTests(unittest.TestCase):
    def decode(self, raw, kind):
        return decode_collider(raw, kind, unity_version=UNITY_VERSION)

    def test_actual_traveler_capsule_includes_local_angle_and_custom_flags(self):
        # 06703886.blk, CAB-2a6edf74695704f4ab7f681cacc02302, -8280645796003035309.
        raw = bytes.fromhex('00000000c65f443445b0fe54030000001c8d403384bf0d6500010000'
                            '00000000000000000100000001000000cdcc4c3e9a99993f01000000'
                            '000000000000803f00000000000000000000000000000000')
        result = self.decode(raw, 'CapsuleCollider')
        self.assertAlmostEqual(result['radius'], .2)
        self.assertAlmostEqual(result['height'], 1.2)
        self.assertEqual(result['center'], [0, 1, 0])
        self.assertEqual(result['local_angle'], [0, 0, 0])
        self.assertTrue(result['enabled'])
        self.assertFalse(result['is_trigger'])
        self.assertTrue(result['is_scene_query'])
        self.assertEqual(result['material']['m_FileID'], 3)

    def test_actual_terrain_has_no_serialized_trigger_byte(self):
        # 00815597.blk, CAB-baeccb8a84a64296d4f1604335e36b96, 7245757743225442204.
        raw = bytes.fromhex('00000000273b7f9695c7b56100000000000000000000000001000000'
                            '0000000000000000010000000100000002000000117d62481adb8a4800')
        result = self.decode(raw, 'TerrainCollider')
        self.assertTrue(result['enabled'])
        self.assertFalse(result['is_trigger'])
        self.assertEqual(result['terrain_data']['m_FileID'], 2)
        self.assertFalse(result['enable_tree_colliders'])

    def test_mesh_reference_is_schema_field_not_any_matching_pointer(self):
        # A material and a mesh may both resolve to cataloged addresses. Only the
        # native m_Mesh slot is geometry; range records retain per-part semantics.
        raw = struct.pack('<iqiqBB2xiiB3xB3xB3xif iqB3xi4i',
                          0, -99, 1, 77, 0, 1, 8, 3, 1, 0, 0, 14, .01,
                          2, 88, 1, 1, 12, 1, 3, 7)
        result = self.decode(raw, 'MeshCollider')
        self.assertEqual(result['mesh'], dict(m_FileID=2, m_PathID=88))
        self.assertEqual(result['climb_surface_type'], 3)
        self.assertEqual(result['range_infos'], [dict(range_end=12, walk_run_surface_type=1,
                                                     climb_surface_type=3, tag=7)])

    def test_unknown_build_invalid_boolean_and_extra_tail_fail(self):
        raw = bytes.fromhex('00000000c356add25f32cc3200000000000000000000000000010000'
                            '080000000800000001000000000000000000803f0000803f0000803f'
                            '000000000000000000000000000000000000000000000000')
        self.assertEqual(self.decode(raw, 'BoxCollider')['size'], [1, 1, 1])
        with self.assertRaisesRegex(ValueError, 'build'):
            decode_collider(raw, 'BoxCollider', unity_version='2017.4.30f1')
        for bad in (raw[:-1], raw+b'\0', raw[:24]+b'\2'+raw[25:]):
            with self.subTest(raw=bad), self.assertRaises(ValueError):
                self.decode(bad, 'BoxCollider')
