"""Continuous original-triangle support must detect gaps between point probes."""
from unittest import TestCase

import numpy as np
import trimesh

from mygi.navigation.transitions import TransitionGeometry
from test_combined_navigation import scene_for


def floor(left=-2.,right=2.,y=0.):
    return trimesh.Trimesh([[left,y,-2],[left,y,2],[right,y,2],[right,y,-2]],
                           [[0,1,2],[0,2,3]],process=False)


class ContinuousSupportChecks(TestCase):
    def test_subcell_hole_between_old_probe_positions_is_rejected(self):
        scene=scene_for(trimesh.util.concatenate([floor(right=.06),floor(left=.14)]))
        # Both endpoints and the old 0.2m-spaced ray positions have support.
        probes=np.array([[0.,0.,0.],[.2,0.,0.]])
        self.assertTrue(all(scene.segments(probes+[0,.78,0],probes-[0,.78,0])))
        self.assertFalse(scene.ground_support_mask([[0,0,0]],[[.2,0,0]],.78,52.5)[0])
        geometry=TransitionGeometry(scene,dict(radius=.2,height=1.56,maxSlope=52.5))
        self.assertFalse(geometry.ground_join(*probes))

    def test_steep_first_surface_cannot_borrow_lower_floor(self):
        sliver=trimesh.Trimesh([[.06,.02,-1],[.06,.02,1],[.14,.2,1],[.14,.2,-1]],
                              [[0,1,2],[0,2,3]],process=False)
        scene=scene_for(trimesh.util.concatenate([floor(),sliver]))
        self.assertFalse(scene.ground_support_mask([[0,0,0]],[[.2,0,0]],.78,52.5)[0])

    def test_shared_triangle_edges_points_and_reversal_retain_support(self):
        scene=scene_for(floor())
        starts=np.array([[-1,0,0],[1,0,0],[-1,0,-1],[0,0,0]])
        ends=np.array([[1,0,0],[-1,0,0],[1,0,1],[0,0,0]])
        np.testing.assert_array_equal(scene.ground_support_mask(starts,ends,.78,52.5),True)
        # World placement must not manufacture a gap at a shared triangle seam.
        shift=np.array([2600.,200.,-800.])
        mesh=floor();mesh.apply_translation(shift)
        translated=scene_for(mesh)
        np.testing.assert_array_equal(translated.ground_support_mask(starts+shift,ends+shift,.78,52.5),True)

    def test_association_band_preserves_floor_layer(self):
        scene=scene_for(floor(y=-2.))
        self.assertFalse(scene.ground_support_mask([[-1,0,0]],[[1,0,0]],.78,52.5)[0])

    def test_source_tiles_are_combined_before_first_hit_selection(self):
        scene=scene_for(floor())
        roof=floor(y=.4);roof.faces=roof.faces[:,::-1]
        tile=dict(file='roof',bounds=roof.bounds.tolist(),pieces=[dict(name='roof',triangles=2)])
        scene.index['tiles'].append(tile);scene.loaded['roof']=roof
        self.assertFalse(scene.ground_support_mask([[-1,0,0]],[[1,0,0]],.78,52.5)[0])

    def test_batched_order_and_partitioning_do_not_change_results(self):
        scene=scene_for(trimesh.util.concatenate([floor(right=.06),floor(left=.14)]))
        rng=np.random.default_rng(20261127)
        starts=np.column_stack([rng.uniform(-1,1,300),np.zeros(300),rng.uniform(-1,1,300)])
        ends=starts+rng.uniform(-.3,.3,(300,3));ends[:,1]=0
        expected=scene.ground_support_mask(starts,ends,.78,52.5)
        order=rng.permutation(len(starts))
        np.testing.assert_array_equal(scene.ground_support_mask(starts[order],ends[order],.78,52.5),expected[order])
        partitioned=np.concatenate([scene.ground_support_mask(starts[i:i+17],ends[i:i+17],.78,52.5)
                                    for i in range(0,len(starts),17)])
        np.testing.assert_array_equal(partitioned,expected)
