from mygi.config import load_settings
from mygi.world.holding import HoldingModel
import unittest

from mygi.world.surface_tags import ColliderTagTable


class SurfaceTagChecks(unittest.TestCase):
    def test_segment_tag_overrides_climbable_object(self):
        table = ColliderTagTable(20006, True, (10, 20), (20004, 20020))
        self.assertEqual(table.at(9).value, 20004)
        self.assertIsNone(HoldingModel.load(load_settings().project).permissions.climbable(table.at(9)))
        self.assertEqual(table.at(10).value, 20020)
        self.assertTrue(HoldingModel.load(load_settings().project).permissions.climbable(table.at(10)))

    def test_exclusive_end_and_invalid_hit_fall_back(self):
        table = ColliderTagTable(20007, True, (10, 20), (20004, 20020))
        for index in (-1, 20, 100):
            self.assertEqual(table.at(index).value, 20007)
            self.assertEqual(table.at(index).source, 'game_object')

    def test_disabled_ranges_and_empty_table_fall_back(self):
        self.assertEqual(ColliderTagTable(20006, False, (10,), (20004,)).at(0).value, 20006)
        self.assertEqual(ColliderTagTable(20006, True).at(0).value, 20006)

    def test_original_triangle_ids_survive_noncontiguous_crop(self):
        table = ColliderTagTable(20006, True, (10, 20), (20004, 20020))
        self.assertEqual([table.at(i).value for i in (1, 11, 21)], [20004, 20020, 20006])

    def test_unknown_is_not_promoted_to_denied(self):
        self.assertIsNone(HoldingModel.load(load_settings().project).permissions.climbable(ColliderTagTable(20000).at(0)))
        self.assertIsNone(ColliderTagTable(None).at(0).value)


if __name__ == '__main__':
    unittest.main()
