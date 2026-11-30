"""Unloaded original geometry requests loading; it is never empty air."""
from unittest import TestCase
from unittest.mock import patch
from mygi.navigation.coverage import CoveredScene
from mygi.world.geometry import SurfaceHit


class ModelCoverageChecks(TestCase):
    def scene(self,available=('0_0','1_0')):
        scene=CoveredScene.__new__(CoveredScene)
        scene.configure_coverage(dict(scope=dict(block_size=10.),blocks=[
            dict(key=k,status='built_candidate',layers=dict(ground=dict(polygons=1))) for k in available]),['0_0'])
        return scene

    def test_a_wall_ray_requests_the_adjacent_source_without_a_ground_seam(self):
        scene=self.scene()
        with patch('mygi.world.geometry.TriangleScene.segments',return_value=[[]]):
            self.assertEqual(scene.segments([[9.,2.,5.]],[[11.,2.,5.]]),[[]])
        self.assertEqual(scene.coverage_requests,{'1_0'})
        self.assertFalse(scene.missing_blocks)

    def test_unknown_sources_are_visible_and_cannot_prove_clearance(self):
        scene=self.scene(('0_0',))
        self.assertFalse(scene.capsules_clear([[9.8,1.,5.]],[[9.8,2.,5.]],.4))
        self.assertEqual(scene.missing_blocks,{'1_0'})

    def test_local_queries_do_not_load_a_fixed_halo(self):
        scene=self.scene()
        self.assertTrue(scene.require_segments([[4.,0.,5.]],[[6.,2.,5.]],.4))
        self.assertFalse(scene.coverage_requests)

    def test_an_unavailable_probe_does_not_erase_independent_contacts(self):
        scene=self.scene(('0_0',))
        with patch('mygi.world.geometry.TriangleScene.segments',return_value=[['contact'],[]]) as query:
            self.assertEqual(scene.segments([[5.,1.,5.],[9.,1.,5.]],
                                           [[6.,1.,5.],[11.,1.,5.]]),[['contact'],[]])
            self.assertEqual(len(query.call_args.args[0]),2)
            query.return_value=[['contact']]
            self.assertEqual(scene.segments([[5.,1.,5.]],[[6.,1.,5.]]),[['contact']])
        self.assertEqual(scene.missing_blocks,{'1_0'})

    def test_known_first_collision_does_not_load_the_tail_of_a_glide_ray(self):
        scene=self.scene(('0_0','1_0','2_0'))
        hit=SurfaceHit((7.,1.,5.),(-1.,0.,0.),2.,'collision','fixture',0)
        with patch('mygi.world.geometry.TriangleScene.segments',return_value=[[hit]]):
            self.assertEqual(scene.segments([[5.,1.,5.]],[[29.,1.,5.]]),[[hit]])
        self.assertFalse(scene.coverage_requests)

    def test_collision_beyond_unknown_space_cannot_hide_the_gap(self):
        scene=self.scene(('0_0','1_0','2_0'))
        hit=SurfaceHit((25.,1.,5.),(-1.,0.,0.),20.,'collision','fixture',0)
        with patch('mygi.world.geometry.TriangleScene.segments',return_value=[[hit]]):
            self.assertEqual(scene.segments([[5.,1.,5.]],[[29.,1.,5.]]),[[]])
        self.assertEqual(scene.coverage_requests,{'1_0'})
