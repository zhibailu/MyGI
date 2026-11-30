"""Intersection transport preserves owners, source metadata and exact fallbacks."""
import importlib.util
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import trimesh

from mygi.world.geometry_backend.segments import SegmentHits, TileHits, materialize, first_contacts
from mygi.world.geometry_backend.dispatcher import DeviceService, DeviceClient
from test_geometry_backends import scene_for


class SegmentColumnsChecks(TestCase):
    def test_first_contact_columns_match_ordering_ties_missing_and_resolved_rows(self):
        source=scene_for([trimesh.creation.box([4,1,4]),trimesh.creation.box([4,1,4])])
        starts=np.array([[0,3,0],[.2,3,.1],[10,3,0],[.3,3,.2]],float);ends=starts-[0,6,0]
        exact=source.segments(starts,ends)
        hits=SegmentHits(4,[TileHits(0,np.array([0,0,3]),np.array([4,6,4]),np.array([2.5,3.5,2.5])),
            TileHits(1,np.array([0]),np.array([4]),np.array([2.5]))],{1:exact[1]})
        expected=materialize(source,starts,ends,hits)
        from mygi.world.geometry import SurfaceContacts
        expected=SurfaceContacts.from_rows(expected)
        with patch('mygi.world.geometry_backend.segments.SurfaceHit',side_effect=AssertionError('unneeded object constructed')):
            actual=first_contacts(source,starts,ends,hits)
        np.testing.assert_array_equal(actual.positions,expected.positions)
        np.testing.assert_array_equal(actual.normals,expected.normals)
        rng=np.random.default_rng(3761)
        a=rng.uniform([-3,1,-3],[3,5,3],(512,3));a[:2]=[[0,.5-1e-9,0],[0,.5+1e-9,0]]
        b=a-[0,7,0]
        reference=SurfaceContacts.from_rows(source.segments(a,b));native=source.first_contacts(a,b)
        np.testing.assert_array_equal(native.positions,reference.positions)
        np.testing.assert_array_equal(native.normals,reference.normals)
        self.assertEqual(source.first_contacts([],[]).positions.shape,(0,3))

    def test_native_ray_bounds_match_independent_trimesh_for_source_boxes(self):
        from trimesh.ray.ray_triangle import ray_bounds
        from mygi.world.geometry import TriangleScene
        rng=np.random.default_rng(1427)
        origins=rng.uniform(-1e6,1e6,(2100,3));vectors=rng.normal(size=origins.shape)
        vectors[:3]=np.eye(3);vectors[3:6]=-np.eye(3);vectors[6]=0
        low=rng.uniform(-2e6,1e6,(21,3));boxes=np.stack((low,low+rng.uniform(.01,1e6,(21,3))),axis=1)
        ids=np.arange(len(origins))%len(boxes);expected=np.empty((len(origins),6))
        for i,box in enumerate(boxes):
            chosen=ids==i;expected[chosen]=ray_bounds(origins[chosen],vectors[chosen],box)
        np.testing.assert_array_equal(TriangleScene._ray_bounds(origins,vectors,boxes[ids]),expected)
        np.testing.assert_array_equal(TriangleScene._ray_bounds(origins,vectors,boxes[0]),
                                      ray_bounds(origins,vectors,boxes[0]))

    def test_column_ties_across_tiles_refine_before_creating_discarded_objects(self):
        source=scene_for([trimesh.creation.box([4,1,4]),trimesh.creation.box([4,1,4])])
        starts=np.array([[0,3,0],[.2,3,.1],[10,3,0]],float);ends=starts-[0,6,0]
        expected=source.segments(starts,ends)
        # Equal clamped distances, ties spanning separate tile batches, and an
        # already CPU-resolved row must all retain original provenance/order.
        hits=SegmentHits(3,[TileHits(0,np.array([0]),np.array([0]),np.array([-1e-9])),
                            TileHits(1,np.array([0]),np.array([0]),np.array([1e-9]))],{1:expected[1]})
        with patch('mygi.world.geometry_backend.segments.SurfaceHit',side_effect=AssertionError('discarded hit constructed')):
            actual=materialize(source,starts,ends,hits)
        self.assertEqual(actual,expected)

    def test_split_and_recombine_preserve_sparse_owners_and_resolved_rows(self):
        original=SegmentHits(7,[TileHits(2,np.array([0,2,2,6]),np.array([8,4,7,1]),np.array([1.,2.,2.,3.]))],
                             {3:['exact CPU result']})
        parts=[original.slice(a,b) for a,b in ((0,2),(2,2),(2,5),(5,7))]
        combined=SegmentHits.concatenate(parts)
        self.assertEqual(combined.rows,7);self.assertEqual(combined.resolved,original.resolved)
        for name in ('owners','faces','distances'):
            np.testing.assert_array_equal(np.concatenate([getattr(t,name) for t in combined.tiles]),getattr(original.tiles[0],name))
        self.assertTrue(all(t.tile==2 for t in combined.tiles))

    def test_out_of_memory_keeps_exact_cpu_results_when_splitting_raw_queries(self):
        from types import SimpleNamespace
        class OutOfMemory(Exception):pass
        def reject(*args):raise OutOfMemory()
        source=scene_for([trimesh.creation.box([4,1,4])])
        starts=np.array([[0,3,0],[10,3,0]],float);ends=starts-[0,6,0]
        service=DeviceService.__new__(DeviceService)
        service.cp=SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=OutOfMemory),
            get_current_stream=lambda:SimpleNamespace(synchronize=lambda:None)),
            get_default_memory_pool=lambda:SimpleNamespace(free_all_blocks=lambda:None))
        service.metrics=dict(memory_refinements=0,cpu_exact_fallbacks=0)
        hits=service._evaluate(SimpleNamespace(segment_hits=reject,cpu=source),'segment_hits',(starts,ends),(),{})
        self.assertEqual(hits.rows,2)
        self.assertEqual(hits.resolved,dict(enumerate(source.segments(starts,ends))))
        self.assertEqual(service.metrics['cpu_exact_fallbacks'],2)


@skipUnless(importlib.util.find_spec('cupy'),'CUDA dependency not installed')
class SegmentProducerChecks(TestCase):
    def test_local_and_remote_first_contacts_equal_full_scalar_hits(self):
        from mygi.world.geometry_backend.cuda import CudaScene
        from mygi.world.geometry import SurfaceContacts
        floor=trimesh.creation.box([20,.2,20]);floor.apply_translation([0,-.1,0])
        source=scene_for([floor,trimesh.creation.box([2,2,2])])
        rng=np.random.default_rng(6314)
        starts=rng.uniform([-12,2,-12],[12,6,12],(513,3));starts[:2]=[[0,3,0],[1,3,1]]
        ends=starts-[0,8,0]
        expected=SurfaceContacts.from_rows(source.segments(starts,ends))
        local=CudaScene(source,0)
        try:
            result=local.first_contacts(starts,ends)
            np.testing.assert_array_equal(result.positions,expected.positions)
            np.testing.assert_array_equal(result.normals,expected.normals)
        finally:local.close()
        with DeviceService(0,1,1024**3) as service:
            client=DeviceClient(service.endpoint())
            try:
                remote=client.scene(source);client.batch_rows=17
                result=remote.first_contacts(starts,ends)
                np.testing.assert_array_equal(result.positions,expected.positions)
                np.testing.assert_array_equal(result.normals,expected.normals)
                self.assertEqual(remote.first_contacts([],[]).positions.shape,(0,3))
                client.release()
            finally:client.close()

    def test_remote_batch_boundaries_preserve_every_field_and_coincident_face_order(self):
        source=scene_for([trimesh.creation.box([4,1,4])])
        starts=np.array([[0,3,0],[.2,3,.1],[10,3,0]],float);ends=starts-[0,6,0]
        expected=source.segments(starts,ends)
        with DeviceService(0,1,1024**3) as service:
            client=DeviceClient(service.endpoint())
            try:
                scene=client.scene(source);client.batch_rows=1
                self.assertEqual(scene.segments(starts,ends),expected)
                self.assertGreater(client.evidence()[0]['coincident_rays_refined'],0)
                self.assertEqual(scene.segments([],[]),[])
                client.release();self.assertEqual(client.result_metrics,{})
            finally:client.close()
