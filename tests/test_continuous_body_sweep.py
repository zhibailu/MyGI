"""Continuous body sweeps must preserve tangency and detect between-pose walls."""
from unittest import TestCase
import numpy as np
import trimesh
from test_combined_navigation import scene_for


class ContinuousBodySweepChecks(TestCase):
    def test_tangent_floor_and_wall_are_traversable_without_body_lift(self):
        floor=trimesh.creation.box([10,.2,10]);floor.apply_translation([0,-.1,0])
        wall=trimesh.creation.box([.2,10,10]);wall.apply_translation([-.3,3,0])
        scene=scene_for(trimesh.util.concatenate([floor,wall]))
        self.assertTrue(scene.swept_capsules_clear_mask([[0,0,-2]],[[0,0,2]],.2,1.56)[0])
        self.assertTrue(scene.swept_capsules_clear_mask([[0,0,0]],[[0,3,0]],.2,1.56)[0])

    def test_thin_intermediate_obstacle_blocks_clear_endpoints(self):
        wall=trimesh.creation.box([.002,4,3]);wall.apply_translation([.031,2,0])
        scene=scene_for(wall)
        self.assertTrue(scene.capsules_clear([[-1,.2,0],[1,.2,0]],[[-1,1.36,0],[1,1.36,0]],.2))
        self.assertFalse(scene.swept_capsules_clear_mask([[-1,0,0]],[[1,0,0]],.2,1.56)[0])

    def test_sloping_contact_and_low_ceiling(self):
        floor=trimesh.Trimesh([[-4,-2,-4],[-4,-2,4],[4,2,4],[4,2,-4]],[[0,1,2],[0,2,3]],process=False)
        normal=floor.face_normals[0]
        a=np.array([-1.,-.5,0])+normal*.2-[0,.2,0]
        b=np.array([1.,.5,0])+normal*.2-[0,.2,0]
        self.assertTrue(scene_for(floor).swept_capsules_clear_mask([a],[b],.2,1.56)[0])
        roof=trimesh.creation.box([.01,.1,4]);roof.apply_translation([0,1.5,0])
        self.assertFalse(scene_for(roof).swept_capsules_clear_mask([[-1,0,0]],[[1,0,0]],.2,1.56)[0])

    def test_closed_solid_interior_rejected(self):
        self.assertFalse(scene_for(trimesh.creation.box([10,10,10])).swept_capsules_clear_mask([[0,0,0]],[[1,0,0]],.2,1.56)[0])
