"""Closed source solids must not create standable spaces in their interiors."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import trimesh
from test_combined_navigation import scene_for
from mygi.world.body import swept_body_clear
from mygi.navigation.transitions import TransitionGeometry


def source_scene(parts):
    scene=scene_for(trimesh.util.concatenate(parts))
    scene.index['tiles'][0]['pieces']=[dict(name=str(i),triangles=len(p.faces)) for i,p in enumerate(parts)]
    return scene


class SourceSolidChecks(TestCase):
    def test_containment_is_batch_independent_without_random_retries(self):
        box=trimesh.creation.box([12.,12.,12.])
        scene=source_scene([box])
        points=np.array([[0,0,0],[7,0,0],[5.8,5.8,5.8],[0,6.1,0],[-4,1,2]])
        expected=np.array([True,False,True,False,True])
        with patch('trimesh.util.random_generator',side_effect=AssertionError('random containment retry')):
            np.testing.assert_array_equal(scene.solid_mask(points),expected)
            np.testing.assert_array_equal(np.concatenate([scene.solid_mask([p]) for p in points]),expected)

    def test_ray_disagreement_uses_closed_surface_winding(self):
        box=trimesh.creation.box([12.,12.,12.])
        scene=source_scene([box]);solid=scene._solids[0][0]
        with patch.object(type(scene),'_solid_ray_owners',return_value=np.array([0,1])):
            np.testing.assert_array_equal(scene._inside_solid(solid,np.array([[0,0,0],[7,0,0]])),[True,False])

    def test_batched_solid_rays_preserve_original_shared_face_hit_counts(self):
        box=trimesh.creation.box([12.,12.,12.]);scene=source_scene([box])
        points=np.vstack((box.triangles.mean(axis=1),box.vertices,[[0,0,0],[7,0,0]]))
        directions=np.tile([1.,np.sqrt(2.),np.sqrt(3.)],(len(points),1))
        origins=np.vstack((points,points));directions=np.vstack((directions,-directions))
        _,original,_=box.ray.intersects_location(origins,directions)
        actual=scene._solid_ray_owners(box,origins,directions)
        np.testing.assert_array_equal(np.bincount(actual,minlength=len(origins)),
                                      np.bincount(original,minlength=len(origins)))

    def test_body_inside_rock_is_blocked_even_without_surface_intersection(self):
        rock=trimesh.creation.box([12.,12.,12.])
        scene=source_scene([rock])
        self.assertFalse(swept_body_clear(scene,[[0,0,0],[1,0,0]],.2,1.56))
        self.assertTrue(swept_body_clear(scene,[[8,0,0],[9,0,0]],.2,1.56))

    def test_a_real_floor_inside_a_rock_is_not_standing_support(self):
        rock=trimesh.creation.box([12.,12.,12.])
        floor=trimesh.creation.box([20.,.2,20.]);floor.apply_translation([0.,-.1,0.])
        scene=source_scene([rock,floor])
        profile=dict(radius=.2,height=1.56,cellSize=.2,cellHeight=.05,maxClimb=.5,maxSlope=52.5)
        geometry=TransitionGeometry(scene,profile)
        self.assertFalse(geometry.ground_join([0,0,0],[0,0,0]))
        self.assertTrue(geometry.ground_join([8,0,0],[8,0,0]))

    def test_overlapping_colliders_are_a_union_not_a_parity_cancellation(self):
        a=trimesh.creation.box([6.,6.,6.]);b=a.copy();b.apply_translation([1.,0.,0.])
        scene=source_scene([a,b])
        self.assertTrue(scene.solid_mask([[0,0,0]])[0])

    def test_open_surface_does_not_close_a_cave_or_create_a_solid(self):
        box=trimesh.creation.box([12.,12.,12.])
        open_mesh=trimesh.Trimesh(box.vertices,box.faces[:-2],process=False)
        scene=source_scene([open_mesh])
        self.assertFalse(scene.solid_mask([[0,0,0]])[0])
        self.assertTrue(swept_body_clear(scene,[[0,0,0],[1,0,0]],.2,1.56))

    def test_air_beneath_closed_bridge_is_preserved(self):
        roof=trimesh.creation.box([10.,1.,10.]);roof.apply_translation([0,4,0])
        scene=source_scene([roof])
        self.assertTrue(swept_body_clear(scene,[[0,0,0],[1,0,0]],.2,1.56))

    def test_exact_duplicate_seam_vertices_still_define_a_closed_source(self):
        box=trimesh.creation.box([12.,12.,12.])
        split=trimesh.Trimesh(box.triangles.reshape(-1,3),np.arange(len(box.faces)*3).reshape(-1,3),process=False)
        self.assertFalse(split.is_watertight)
        self.assertTrue(source_scene([split]).solid_mask([[0,0,0]])[0])
