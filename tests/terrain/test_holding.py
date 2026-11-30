from mygi.config import load_settings
import unittest
from pathlib import Path

import numpy as np
import trimesh

from mygi.world.geometry import TriangleScene
from mygi.world.holding import HoldingModel, surface_pose, body_clear


def scene_from(mesh):
    scene = TriangleScene.__new__(TriangleScene)
    scene.directory = Path('.')
    scene.kind = 'test'
    scene.index = dict(tiles=[dict(file='mesh', bounds=mesh.bounds.tolist(),
        pieces=[dict(name='test', triangles=len(mesh.faces))])])
    scene.loaded = {'mesh': mesh}
    return scene


class HoldingChecks(unittest.TestCase):
    def test_narrow_support_does_not_require_full_body_footprint(self):
        platform = trimesh.creation.box(extents=[.12, .1, .12])
        mode, root = surface_pose([0, .05, 0], [0, 1, 0], HoldingModel.load(load_settings().project).body)
        self.assertEqual(mode, 'stand')
        self.assertTrue(body_clear(scene_from(platform), root, HoldingModel.load(load_settings().project).body))

    def test_real_headroom_collision(self):
        floor = trimesh.creation.box(extents=[4, .1, 4])
        ceiling = floor.copy()
        ceiling.apply_translation([0, 1.4, 0])
        _, root = surface_pose([0, .05, 0], [0, 1, 0], HoldingModel.load(load_settings().project).body)
        self.assertFalse(body_clear(scene_from(floor+ceiling), root, HoldingModel.load(load_settings().project).body))

    def test_climb_requires_explicit_permission(self):
        self.assertEqual(surface_pose([0, 0, 0], [1, 0, 0], HoldingModel.load(load_settings().project).body)[0], 'unknown_attribute')
        mode, root = surface_pose([0, 0, 0], [1, 0, 0], HoldingModel.load(load_settings().project).body, climbable=True)
        self.assertEqual(mode, 'climb')
        np.testing.assert_allclose(root, [.2, -.78, 0])

    def test_slope_tangent_is_not_eroded(self):
        n = np.array([.5, np.sqrt(.75), 0.])
        _, root = surface_pose([0, 0, 0], n, HoldingModel.load(load_settings().project).body)
        center = root+np.array([0, .2, 0])
        self.assertAlmostEqual(float(center@n), .2)

    def test_climb_contacts_the_finite_triangle_at_the_requested_point(self):
        body=HoldingModel.load(load_settings().project).body
        for ny in (.2,-.2):
            n=np.array([np.sqrt(1-ny*ny),ny,0.])
            p=np.array([0.,0.,0.]);tangent=np.array([-ny,n[0],0.])
            vertices=np.array([p-.05*tangent-[0,0,.05],
                               p+.05*tangent-[0,0,.05],p+[0,0,.05]])
            scene=scene_from(trimesh.Trimesh(vertices,[[0,1,2]],process=False))
            mode,root=surface_pose(p,n,body,climbable=True)
            self.assertEqual(mode,'climb')
            cap=root+[0,body.radius if ny>0 else body.height-body.radius,0]
            nearest=trimesh.triangles.closest_point(vertices[None],cap[None])[0]
            np.testing.assert_allclose(nearest,p,atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(cap-nearest),body.radius)
            self.assertTrue(body_clear(scene,root,body))
            # A real protrusion on the character's side must still block it.
            obstacle=trimesh.creation.box([.1,.1,.1]);obstacle.apply_translation(cap)
            self.assertFalse(body_clear(scene_from(scene.loaded['mesh']+obstacle),root,body))


if __name__ == '__main__':
    unittest.main()
