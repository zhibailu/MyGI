"""Loading follows world geometry, independent of fixed storage windows."""
from unittest import TestCase
from mygi.navigation.world_query import WorldLoading, segment_box


def loading(keys, size=10.):
    return WorldLoading(dict(scope=dict(block_size=size),blocks=[
        dict(key=k,status='built_candidate',layers=dict(ground=dict(polygons=1))) for k in keys]))


class WorldLoadingChecks(TestCase):
    def test_collision_only_block_is_loaded_even_without_walkable_polygons(self):
        world=loading(['0_0','1_0','2_0'])
        world.blocks['1_0']['layers']['ground']['polygons']=0
        result=world.corridor((1,0,5),(29,0,5),0.)
        self.assertEqual(result.keys,('0_0','1_0','2_0'))
        self.assertFalse(result.missing)
        self.assertEqual(world.next_batch({'0_0'},(1,0,5),(29,0,5),float('inf')),('1_0',))

    def test_first_batch_spans_every_intersected_cell_without_top_k(self):
        world=loading([f'{x}_0' for x in range(50)])
        result=world.corridor((1,0,5),(499,80,5),0.)
        self.assertEqual(set(result.keys),set(world.blocks))
        self.assertFalse(result.missing)

    def test_diagonal_corner_and_body_clearance_are_included(self):
        world=loading(['0_0','0_1','1_0','1_1'])
        self.assertEqual(set(world.corridor((5,0,5),(15,0,15),0.).keys),set(world.blocks))
        self.assertEqual(set(world.corridor((5,0,9.8),(15,0,9.8),.3).keys),set(world.blocks))

    def test_missing_geometry_is_reported_instead_of_becoming_empty_air(self):
        result=loading(['0_0','2_0']).corridor((1,0,5),(29,0,5),0.)
        self.assertEqual(result.missing,('1_0',))

    def test_detour_loading_uses_geometric_bound_not_number_of_blocks(self):
        world=loading(['0_0','1_0','2_0','0_1','1_1','2_1'])
        self.assertEqual(world.next_batch({'0_0','1_0','2_0'},(1,0,5),(29,0,5),0.),())
        self.assertTrue(world.next_batch({'0_0','1_0','2_0'},(1,0,5),(29,0,5),float('inf')))

    def test_segment_box_does_not_select_a_cell_merely_in_the_bounding_box(self):
        self.assertFalse(segment_box([0,0],[10,10],[0,8],[2,10]))
