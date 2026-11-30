"""Finite source queries match an independent ray intersection implementation."""
from unittest import TestCase
import numpy as np
import trimesh
from test_combined_navigation import scene_for


class FiniteSegmentsChecks(TestCase):
    def test_finite_rays_match_trimesh_without_rebuilding_query_meshes(self):
        mesh=trimesh.creation.icosphere(subdivisions=2,radius=3.)
        scene=scene_for(mesh)
        rng=np.random.default_rng(726)
        starts=rng.normal(size=(200,3))*6
        ends=rng.normal(size=(200,3))*6
        lengths=np.linalg.norm(ends-starts,axis=1)
        directions=(ends-starts)/lengths[:,None]
        points,rays,_=mesh.ray.intersects_location(starts,directions,multiple_hits=True)
        expected=[[] for _ in starts]
        for point,ray in zip(points,rays):
            distance=float((point-starts[ray])@directions[ray])
            if -1e-8<=distance<=lengths[ray]+1e-8:expected[ray].append(distance)
        for actual,old in zip(scene.segments(starts,ends),expected):
            np.testing.assert_allclose(sorted(set(round(h.distance,7) for h in actual)),
                                       sorted(set(round(d,7) for d in old)),atol=1e-6)

    def test_shared_face_edge_and_segment_end_are_preserved(self):
        scene=scene_for(trimesh.creation.box((2,2,2)))
        hits=scene.segments([(0,3,0)],[(0,1,0)])[0]
        self.assertTrue(hits)
        self.assertTrue(all(abs(h.distance-2)<1e-8 for h in hits))
        self.assertFalse(scene.segments([(0,3,0)],[(0,2,0)])[0])
