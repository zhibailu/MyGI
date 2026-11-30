from concurrent.futures import ThreadPoolExecutor
import importlib.util
from threading import Barrier, Event, BoundedSemaphore
from contextlib import closing
from unittest import TestCase, skipUnless
from types import SimpleNamespace

import numpy as np
import trimesh

from mygi.world.geometry_backend.dispatcher import DeviceService, DeviceClient, QueryBudget, describe, restore, scene_key
from test_geometry_backends import scene_for


class SceneTransportChecks(TestCase):
    def pipeline_client(self,exchange):
        client=DeviceClient.__new__(DeviceClient)
        client.batch_rows=2;client.executor=ThreadPoolExecutor(1);client.slots=BoundedSemaphore(2)
        client._exchange=exchange
        self.addCleanup(client.executor.shutdown,wait=True)
        return client

    def test_prefetch_runs_next_query_during_consumer_work_and_preserves_order(self):
        second=Event();release=Event();seen=[]
        def exchange(message):
            values=message[3][0];seen.extend(values[:,0].tolist())
            if len(seen)>2:second.set();release.wait(2)
            return values[:,0].copy(),2
        client=self.pipeline_client(exchange);values=np.arange(15).reshape(5,3)
        with closing(client.batches('scene','solid_mask',(values,),(),{})) as batches:
            begin,end,result=next(batches)
            self.assertEqual((begin,end),(0,2));np.testing.assert_array_equal(result,[0,3])
            try:self.assertTrue(second.wait(2),'lookahead must execute before the consumer asks for another result')
            finally:release.set()
            parts=[result]+[v for _,_,v in batches]
        self.assertEqual(seen,values[:,0].tolist())
        np.testing.assert_array_equal(np.concatenate(parts),values[:,0])

    def test_consumer_failure_drains_lookahead_before_scene_release(self):
        active=Event();release=Event();drained=Event()
        def exchange(message):
            values=message[3][0]
            if values[0,0]==6:active.set();release.wait(2);drained.set()
            return np.ones(len(values),bool),2
        client=self.pipeline_client(exchange);values=np.arange(12).reshape(4,3)
        with ThreadPoolExecutor(1) as pool:
            def consume():
                with closing(client.batches('scene','solid_mask',(values,),(),{})) as batches:
                    next(batches);self.assertTrue(active.wait(2));raise ValueError('consumer failed')
            task=pool.submit(consume)
            try:
                self.assertTrue(active.wait(2));self.assertFalse(task.done())
            finally:release.set()
            with self.assertRaisesRegex(ValueError,'consumer failed'):task.result(timeout=2)
        self.assertTrue(drained.is_set())
        self.assertTrue(client.slots.acquire(blocking=False));self.assertTrue(client.slots.acquire(blocking=False))
        client.slots.release();client.slots.release()

    def test_prefetch_propagates_query_error_and_submits_empty_input_once(self):
        seen=[]
        def exchange(message):
            values=message[3][0];seen.append(len(values))
            if len(values):raise RuntimeError('predicate rejected input')
            return np.empty(0,bool),2
        client=self.pipeline_client(exchange)
        self.assertEqual(len(list(client.batches('scene','solid_mask',(np.empty((0,3)),),(),{}))),1)
        with self.assertRaisesRegex(RuntimeError,'predicate rejected'):
            list(client.batches('scene','solid_mask',(np.zeros((3,3)),),(),{}))
        self.assertEqual(seen,[0,2])

    def test_cold_operation_cannot_be_starved_by_later_warm_queries(self):
        import time
        pool=SimpleNamespace(used_bytes=lambda:0)
        budget=QueryBudget(lambda:100,10,lambda p:None,Event());budget.observed['warm']=20
        budget.acquire('a','warm',pool);cold=Event();warm=Event();finish_cold=Event()
        def next_query():
            budget.acquire('b','cold',pool);cold.set();finish_cold.wait(2);budget.release('b','cold',20)
        def later_query():
            budget.acquire('c','warm',pool);warm.set();budget.release('c','warm',20)
        with ThreadPoolExecutor(2) as executor:
            first=executor.submit(next_query)
            deadline=time.monotonic()+2
            while not budget.snapshot()['waiting'] and time.monotonic()<deadline:time.sleep(.005)
            second=executor.submit(later_query)
            self.assertFalse(warm.wait(.05))
            budget.release('a','warm',20)
            self.assertTrue(cold.wait(2));self.assertFalse(warm.is_set())
            finish_cold.set();first.result(timeout=2);second.result(timeout=2)
        self.assertTrue(warm.is_set())

    def test_workspace_credit_waits_and_is_released_without_holding_a_phase_peak(self):
        pool=SimpleNamespace(used_bytes=lambda:0)
        budget=QueryBudget(lambda:100,10,lambda p:None,Event())
        budget.observed['segments']=60
        budget.acquire('a','segments',pool)
        entered=Event()
        def next_query():
            budget.acquire('b','segments',pool);entered.set();budget.release('b','segments',60)
        with ThreadPoolExecutor(1) as executor:
            future=executor.submit(next_query)
            self.assertFalse(entered.wait(.05))
            budget.release('a','segments',60)
            future.result(timeout=2)
        self.assertTrue(entered.is_set());self.assertEqual(budget.snapshot()['active'],0)

    def test_workspace_already_allocated_is_not_reserved_a_second_time(self):
        used=[0];free=[100]
        pool=SimpleNamespace(used_bytes=lambda:used[0])
        budget=QueryBudget(lambda:free[0],10,lambda p:None,Event());budget.observed['rays']=40
        budget.acquire('a','rays',pool);used[0]=40;free[0]=60
        other=SimpleNamespace(used_bytes=lambda:0)
        budget.acquire('b','rays',other)
        self.assertEqual(budget.snapshot()['reserved_future_bytes'],40)
        budget.release('b','rays',40);budget.release('a','rays',40)

    def test_workspace_reclaims_idle_cache_and_exits_on_service_shutdown(self):
        free=[0];stopped=Event();pool=SimpleNamespace(used_bytes=lambda:0)
        def reclaim(p):free[0]=100
        budget=QueryBudget(lambda:free[0],10,reclaim,stopped)
        self.assertEqual(budget.acquire('a','unknown',pool),0)
        self.assertEqual(budget.snapshot()['reserved_future_bytes'],90)
        budget.release('a','unknown',30)
        stopped.set()
        with self.assertRaisesRegex(RuntimeError,'stopped'):budget.acquire('b','unknown',pool)
        self.assertEqual(budget.snapshot()['waiting'],0)

    def test_memory_pressure_splits_every_row_and_records_exact_fallback(self):
        class OutOfMemory(Exception):pass
        def reject(*args):raise OutOfMemory()
        def exact(points):return points[:,0]>0
        service=DeviceService.__new__(DeviceService)
        service.cp=SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=OutOfMemory),
            get_current_stream=lambda:SimpleNamespace(synchronize=lambda:None)),
            get_default_memory_pool=lambda:SimpleNamespace(free_all_blocks=lambda:None))
        service.metrics=dict(memory_refinements=0,cpu_exact_fallbacks=0)
        points=np.array([[-1,0,0],[2,0,0],[0,0,0]],float)
        scene=SimpleNamespace(solid_mask=reject,cpu=SimpleNamespace(solid_mask=exact))
        np.testing.assert_array_equal(service._evaluate(scene,'solid_mask',(points,),(),{}),exact(points))
        self.assertEqual(service.metrics['cpu_exact_fallbacks'],3)
        self.assertEqual(service.metrics['memory_refinements'],5)

    def test_transport_preserves_source_geometry_and_provenance(self):
        source=scene_for([trimesh.creation.box([4,1,4])])
        description=describe(source);copy=restore(description)
        self.assertEqual(scene_key(description),scene_key(describe(copy)))
        np.testing.assert_array_equal(source.loaded['0'].vertices,copy.loaded['0'].vertices)
        np.testing.assert_array_equal(source.loaded['0'].faces,copy.loaded['0'].faces)
        before=scene_key(description)
        changed=describe(copy);changed[3]['0'][0][0,0]+=1
        self.assertNotEqual(before,scene_key(changed))


@skipUnless(importlib.util.find_spec('cupy'),'CUDA dependency not installed')
class DeviceDispatcherChecks(TestCase):
    def test_scene_owned_pools_exclude_unrelated_memory_and_trim_only_cached_bytes(self):
        import cupy as cp
        source=scene_for([trimesh.creation.box([4,1,4])])
        unrelated=cp.empty(16*1024**2,cp.uint8)
        with DeviceService(0,1,1024**3) as service:
            client=DeviceClient(service.endpoint())
            try:
                scene=client.scene(source)
                np.testing.assert_array_equal(scene.solid_mask([[0,3,0]]),[False])
                evidence=client.evidence()[0]
                self.assertEqual(evidence['pool_accounting'],'scene-pools-v1')
                self.assertLess(evidence['peak_pool_bytes'],unrelated.nbytes)
                key=scene.key
                with cp.cuda.Device(0),service.streams[key],cp.cuda.using_allocator(service.pools[key].malloc):
                    scratch=cp.empty(8*1024**2,cp.uint8);del scratch
                    service.streams[key].synchronize()
                before=service.snapshot();reclaimed=service.trim();after=service.snapshot()
                self.assertGreaterEqual(reclaimed,8*1024**2)
                self.assertEqual(after['pool_used_bytes'],before['pool_used_bytes'])
                self.assertEqual(before['pool_bytes']-after['pool_bytes'],reclaimed)
                self.assertEqual(sum(v['allocated_bytes'] for v in after['producers'].values()),after['pool_bytes'])
                np.testing.assert_array_equal(scene.solid_mask([[0,3,0]]),[False])
                client.release();self.assertEqual(service.snapshot()['pool_bytes'],0)
            finally:client.close()
        del unrelated

    def test_different_scenes_execute_concurrently_on_independent_streams(self):
        from pathlib import Path
        from unittest.mock import patch
        sources=[scene_for([trimesh.creation.box([4,1,4])]) for _ in range(2)]
        for i,source in enumerate(sources):source.directory=Path('different-scene-'+str(i))
        barrier=Barrier(2)
        with DeviceService(0,2,1024**3) as service:
            # Calibrate the operation before measuring independent warm streams.
            client=DeviceClient(service.endpoint())
            scene=client.scene(sources[0]);scene.solid_mask([[0,3,0]]);client.release();client.close()
            evaluate=service._evaluate
            def synchronized(*args):barrier.wait(timeout=10);return evaluate(*args)
            def produce(source):
                client=DeviceClient(service.endpoint())
                try:
                    scene=client.scene(source)
                    np.testing.assert_array_equal(scene.solid_mask([[0,3,0]]),[False])
                    client.release()
                finally:client.close()
            with patch.object(service,'_evaluate',side_effect=synchronized):
                with ThreadPoolExecutor(2) as pool:list(pool.map(produce,sources))
            self.assertEqual(service.snapshot()['max_active_queries'],2)
            self.assertEqual(service.snapshot()['scenes'],0)

    def test_multiple_producers_complete_same_queries_and_release_every_scene(self):
        floor=trimesh.creation.box([20,.2,20]);floor.apply_translation([0,-.1,0])
        source=scene_for([floor,trimesh.creation.box([2,2,2])])
        rng=np.random.default_rng(73)
        points=rng.uniform([-7,0,-7],[7,5,7],(2048,3));ends=points+[0,1,0]
        expected=source.capsules_clear_mask(points,ends,.2)
        expected_solids=source.solid_mask(points)
        original=source.segments(points,ends)
        barrier=Barrier(4)
        with DeviceService(0,4,1024**3) as service:
            def produce(i):
                client=DeviceClient(service.endpoint())
                try:
                    scene=client.scene(source);barrier.wait()
                    for _ in range(3):
                        np.testing.assert_array_equal(scene.capsules_clear_mask(points,ends,.2),expected)
                    rays=scene.segments(points,ends)
                    self.assertEqual([[h.face for h in hits] for hits in rays],[[h.face for h in hits] for hits in original])
                    np.testing.assert_array_equal(scene.solid_mask(points),expected_solids)
                    client.batch_rows=17
                    np.testing.assert_array_equal(scene.capsules_clear_mask(points,ends,.2),expected)
                    client.release()
                finally:client.close()
            with ThreadPoolExecutor(4) as pool:list(pool.map(produce,range(4)))
            snapshot=service.snapshot()
            self.assertEqual(snapshot['scenes'],0)
            self.assertEqual(snapshot['pool_bytes'],0)
            self.assertEqual(snapshot['max_scenes'],1)
            self.assertGreaterEqual(snapshot['rows'],4*len(points)*6)

    def test_invalid_request_is_a_failure_and_service_remains_usable(self):
        source=scene_for([trimesh.creation.box([4,1,4])])
        with DeviceService(0,1,1024**3) as service:
            client=DeviceClient(service.endpoint())
            try:
                scene=client.scene(source)
                with self.assertRaisesRegex(RuntimeError,'positive and finite'):
                    scene.segments([[0,0,0]],[[0,0,0]])
                self.assertEqual(len(scene.solid_mask([[0,3,0]])),1)
                client.release()
            finally:client.close()
