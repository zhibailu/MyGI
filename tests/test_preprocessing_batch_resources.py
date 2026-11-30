from unittest import TestCase
from mygi.preprocessing.batch.resources import GIB,estimate_peak,admission_room,process_memory,device_peak


class BatchResources(TestCase):
    def test_device_probe_intersects_allocator_and_global_physical_headroom(self):
        from types import SimpleNamespace
        from unittest.mock import patch,Mock
        from mygi.preprocessing.batch.resources import cuda_memory
        device=SimpleNamespace(mem_info=(8*GIB,16*GIB),pci_bus_id='0000:05:00.0')
        cupy=SimpleNamespace(cuda=SimpleNamespace(Device=Mock(return_value=device)))
        api=Mock()
        api.nvmlInit_v2.return_value=api.nvmlShutdown.return_value=0
        api.nvmlDeviceGetHandleByPciBusId_v2.return_value=0
        def physical(handle,pointer):
            pointer._obj.free=3*GIB;pointer._obj.total=10*GIB;return 0
        api.nvmlDeviceGetMemoryInfo.side_effect=physical
        with patch.dict('sys.modules',cupy=cupy),patch('ctypes.CDLL',return_value=api):
            self.assertEqual(cuda_memory(2),dict(free_bytes=3*GIB,total_bytes=10*GIB))
            cupy.cuda.Device.assert_called_once_with(2)
            self.assertEqual(api.nvmlDeviceGetHandleByPciBusId_v2.call_args.args[0],b'0000:05:00.0')
            api.nvmlShutdown.assert_called_once()
            api.nvmlDeviceGetMemoryInfo.side_effect=lambda *args:1
            with self.assertRaisesRegex(RuntimeError,'NVML status 1'):cuda_memory(2)
            self.assertEqual(api.nvmlShutdown.call_count,2)

    def test_device_peak_adds_context_once_to_process_wide_pool_peak(self):
        result=dict(execution=dict(device='cuda:0',scenes=[dict(peak_pool_bytes=GIB),dict(peak_pool_bytes=2*GIB)]))
        self.assertEqual(device_peak(result,GIB),3*GIB)
        self.assertIsNone(device_peak(dict(execution=dict(device='cpu')),GIB))
    def test_future_growth_is_reserved_even_when_processes_are_currently_small(self):
        self.assertEqual(admission_room(20*GIB,6*GIB,[(6*GIB,GIB),(6*GIB,GIB)]),4*GIB)
        self.assertEqual(admission_room(10*GIB,6*GIB,[(6*GIB,8*GIB)]),4*GIB)

    def test_measurements_distinguish_large_and_small_blocks(self):
        samples={'heavy':dict(polygons=7000,peak_private_bytes=5*GIB),
                 'water':dict(polygons=0,peak_private_bytes=GIB)}
        self.assertEqual(estimate_peak(0,samples,8*GIB),GIB)
        self.assertEqual(estimate_peak(7000,samples,8*GIB),5*GIB)
        self.assertEqual(estimate_peak(14000,samples,8*GIB),9*GIB)
        self.assertEqual(estimate_peak(1,{},8*GIB),8*GIB)
        self.assertEqual(estimate_peak(7000,{'tiny':dict(polygons=1,peak_private_bytes=GIB//5)},8*GIB),8*GIB)

    def test_actual_interpreter_has_nonzero_counters(self):
        result=process_memory()
        self.assertGreater(result['private_bytes'],0)
        self.assertGreater(result['peak_private_bytes'],0)
        self.assertGreater(result['resident_bytes'],0)
        self.assertGreaterEqual(result['peak_resident_bytes'],result['resident_bytes'])
        self.assertIsNone(process_memory(started=0))

    def test_same_block_uses_its_observed_peak_instead_of_other_scenes_envelope(self):
        samples={'known':dict(polygons=1000,triangles=1000,peak_private_bytes=2*GIB),
                 'dense':dict(polygons=1000,triangles=2000,peak_private_bytes=4*GIB),
                 'wide':dict(polygons=2000,triangles=1000,peak_private_bytes=4*GIB)}
        self.assertEqual(estimate_peak(1000,samples,8*GIB,triangles=1000,observation_key='known'),2*GIB)
        self.assertGreaterEqual(estimate_peak(2000,samples,8*GIB,triangles=1000,observation_key='known'),4*GIB)

    def test_resident_prediction_reads_only_the_named_peak_metric(self):
        samples={'known':dict(polygons=1000,peak_resident_bytes=GIB,peak_private_bytes=4*GIB)}
        self.assertEqual(estimate_peak(1000,samples,8*GIB,observation_key='known',peak_field='peak_resident_bytes'),GIB)

    def test_fixed_overhead_is_not_extrapolated_as_per_polygon_growth(self):
        samples={str(p):dict(polygons=p,peak_private_bytes=int(g*GIB))
                 for p,g in [(0,.7),(196,1.19),(894,1.47),(1604,1.68),(6123,3.16)]}
        for s in samples.values():
            self.assertGreaterEqual(estimate_peak(s['polygons'],samples,8*GIB,3368)+1,s['peak_private_bytes'])
        # The previous fixed-1GiB model predicted >7 GiB at the measured 3.16 GiB block.
        self.assertLess(estimate_peak(6123,samples,8*GIB,3368),4*GIB)

    def test_mesh_density_does_not_inflate_all_other_jobs(self):
        samples={str(p):dict(polygons=p,triangles=t,peak_private_bytes=int(g*GIB))
                 for p,t,g in [(0,0,.7),(196,42312,1.19),(291,244244,3.76),(6123,132265,3.16)]}
        for s in samples.values():
            self.assertGreaterEqual(estimate_peak(s['polygons'],samples,8*GIB,3368,
                triangles=s['triangles'],mean_triangles=100000)+4096,s['peak_private_bytes'])
        self.assertLess(estimate_peak(196,samples,8*GIB,3368,triangles=42312,mean_triangles=100000),2*GIB)

    def test_observed_size_uses_a_covering_fit_for_the_requested_block(self):
        # A navigation-heavy scene and a mesh-heavy scene need not have their
        # independent extrapolated costs added to every middle-sized scene.
        samples={'small':dict(polygons=0,triangles=0,peak_private_bytes=GIB),
                 'nav':dict(polygons=6000,triangles=10000,peak_private_bytes=3*GIB),
                 'mesh':dict(polygons=1000,triangles=100000,peak_private_bytes=3*GIB)}
        local=estimate_peak(5000,samples,8*GIB,triangles=5000)
        average=estimate_peak(5000,samples,8*GIB,mean_polygons=7000/3,
                              triangles=5000,mean_triangles=110000/3)
        self.assertLess(local,average)
        self.assertLessEqual(local,3*GIB+1)
        for sample in samples.values():
            self.assertGreaterEqual(estimate_peak(sample['polygons'],samples,8*GIB,
                triangles=sample['triangles'])+4096,sample['peak_private_bytes'])
        # Unknown larger jobs retain the old extrapolation, not a constant cap.
        self.assertEqual(estimate_peak(12000,samples,8*GIB,triangles=200000),
            estimate_peak(12000,samples,8*GIB,mean_polygons=7000/3,
                          triangles=200000,mean_triangles=110000/3))
        self.assertEqual(estimate_peak(5000,samples,8*GIB,triangles=90000),
            estimate_peak(5000,samples,8*GIB,mean_polygons=7000/3,
                          triangles=90000,mean_triangles=110000/3))


class BatchConcurrency(TestCase):
    def test_unusable_scratch_blocks_dispatch_without_losing_the_queue(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from mygi.preprocessing.batch import run
        from mygi.config import load_settings
        from mygi.preprocessing.capabilities import Target
        block=dict(key='0_0',status='built_candidate',ground_polygons=1)
        request=dict(line='build',actions=['walk'],selected=['0_0'],blocks=[block])
        with TemporaryDirectory() as temporary:
            record=Path(temporary)
            with (patch('mygi.preprocessing.batch.controller.inventory',return_value=request),
                  patch('mygi.preprocessing.batch.controller.RegionalScenes') as scenes,
                  patch('mygi.preprocessing.batch.controller.free_memory',return_value=dict(physical_bytes=20*GIB,commit_bytes=20*GIB)),
                  patch('mygi.preprocessing.batch.controller.release_scratch',side_effect=ValueError('link')),
                  patch('mygi.preprocessing.batch.controller.subprocess.Popen') as launch):
                scenes.return_value.ground.return_value=dict(blocks=[dict(block,layers={})])
                self.assertEqual(run(load_settings(),record,1,0.,target=Target(('walk',))),2)
                launch.assert_not_called()
            state=json.loads((record/'status.json').read_text(encoding='utf-8'))
            self.assertEqual(state['state'],'storage_cleanup_blocked')
            self.assertEqual(state['pending'],1)

    def dispatch(self,device,*,device_free=8*GIB,host_free=20*GIB,workers=2,old_cpu_peak=None,
                 physical_free=None,commit_free=None,resident_peak=None,usage=None,old_device_peak=None,idle_cache=0,expect_reclaim=True):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from mygi.preprocessing.batch import run
        from mygi.config import load_settings
        from mygi.preprocessing.store import digest,write_json
        from mygi.preprocessing.capabilities import Target

        blocks=[dict(key=str(i)+'_0',status='built_candidate',ground_polygons=1) for i in range(3)]
        request=dict(line='build',actions=['walk'],selected=[b['key'] for b in blocks],blocks=blocks)
        active=set();maximum=0;launched=[];reclaimed=0
        def host_memory():
            return dict(physical_bytes=host_free if physical_free is None else physical_free,
                        commit_bytes=(host_free if commit_free is None else commit_free)+reclaimed)
        def trim():
            nonlocal reclaimed
            result=idle_cache-reclaimed;reclaimed+=result;return result
        with TemporaryDirectory() as temporary:
            record=Path(temporary)
            if old_device_peak:
                write_json(record/'device-memory-profile.json',{b['key']:dict(polygons=1,peak_private_bytes=old_device_peak) for b in blocks})
            if old_cpu_peak:
                write_json(record/'memory-profile.json',dict(old_cpu=dict(polygons=1,peak_private_bytes=old_cpu_peak)))
            if resident_peak is not None:
                prefix='cuda-' if device.startswith('cuda:') else ''
                host_name='cuda-host-memory-profile.json' if prefix else 'memory-profile.json'
                write_json(record/host_name,{b['key']:dict(polygons=1,peak_private_bytes=2*GIB) for b in blocks})
                write_json(record/(prefix+'resident-memory-profile.json'),
                    {b['key']:dict(polygons=1,peak_resident_bytes=resident_peak) for b in blocks})
            class Process:
                def __init__(self,args,**kwargs):
                    nonlocal maximum
                    self.key=args[args.index('--block')+1];self.pid=100+len(launched);self.polls=0
                    launched.append(self.key);active.add(self.key);maximum=max(maximum,len(active))
                    self.path=record/'blocks'/self.key/'result.json'
                    write_json(self.path,dict(block=self.key,state='running',pid=self.pid,started=1.,request_id=digest(request)))
                def poll(self):
                    self.polls+=1
                    if self.polls<3:return None
                    active.discard(self.key)
                    write_json(self.path,dict(block=self.key,state='complete',request_id=digest(request)))
                    return 0
            with (patch('mygi.world.geometry_backend.GeometryExecution'),
                  patch('mygi.preprocessing.batch.controller.DeviceService') as device_service,
                  patch('mygi.preprocessing.batch.controller.HardwareSampler') as hardware,
                  patch('mygi.preprocessing.batch.controller.inventory',return_value=request),
                  patch('mygi.preprocessing.batch.controller.RegionalScenes') as scenes,
                  patch('mygi.preprocessing.batch.controller.free_memory',side_effect=host_memory),
                  patch('mygi.preprocessing.batch.controller.os.process_cpu_count',return_value=3),
                  patch('mygi.preprocessing.batch.controller.process_memory',return_value=usage),
                  patch('mygi.preprocessing.batch.controller.cuda_memory',return_value=dict(free_bytes=device_free,total_bytes=16*GIB)) as probe,
                  patch('mygi.preprocessing.batch.controller.subprocess.Popen',side_effect=Process),
                  patch('mygi.preprocessing.batch.controller.time.sleep')):
                scenes.return_value.ground.return_value=dict(blocks=[dict(b,layers={}) for b in blocks])
                device_service.return_value.__enter__.return_value=device_service.return_value
                device_service.return_value.snapshot.side_effect=lambda:dict(pool_cached_bytes=idle_cache-reclaimed)
                device_service.return_value.trim.side_effect=trim
                device_service.return_value.endpoint.return_value={}
                hardware.return_value.__enter__.return_value.sample.return_value={}
                result=run(load_settings(),record,workers,0.,memory_reserve_gib=1.,target=Target(('walk',)),device=device,
                    worker_memory_gib=2.,launch_interval_seconds=0.)
                self.assertEqual(result,0)
                self.assertEqual(len(launched),3)
                state=json.loads((record/'status.json').read_text(encoding='utf-8'))
                self.assertEqual(state['counts'],dict(complete=3))
                self.assertEqual(state['workers'],workers or 3)
                if idle_cache:
                    self.assertEqual(state.get('host_pressure_device_cache_reclaimed_bytes',0)>0,expect_reclaim)
                if device=='cpu':probe.assert_not_called()
            return maximum

    def test_cuda_honors_concurrency_instead_of_forcing_one_worker(self):
        self.assertEqual(self.dispatch('cuda:0'),2)

    def test_auto_workers_use_available_cpu_count_subject_to_resource_gates(self):
        self.assertEqual(self.dispatch('cuda:0',workers=0),3)

    def test_cuda_host_admission_does_not_inherit_cpu_spatial_memory_peaks(self):
        self.assertEqual(self.dispatch('cuda:0',old_cpu_peak=100*GIB),2)

    def test_cpu_input_workers_do_not_reserve_separate_cuda_contexts(self):
        self.assertEqual(self.dispatch('cuda:0',device_free=int(2.5*GIB)),2)

    def test_shared_global_historical_pool_cannot_block_cpu_preparation(self):
        self.assertEqual(self.dispatch('cuda:0',old_device_peak=100*GIB),2)

    def test_host_headroom_is_required_even_when_device_has_room(self):
        self.assertEqual(self.dispatch('cuda:0',host_free=3*GIB),1)

    def test_cpu_keeps_parallel_dispatch_without_a_device_probe(self):
        self.assertEqual(self.dispatch('cpu'),2)

    def test_private_commit_peak_does_not_replace_the_observed_resident_peak(self):
        usage=dict(private_bytes=int(1.5*GIB),peak_private_bytes=2*GIB,
                   resident_bytes=GIB//4,peak_resident_bytes=GIB)
        self.assertEqual(self.dispatch('cpu',physical_free=3*GIB,commit_free=10*GIB,
            resident_peak=GIB,usage=usage),2)

    def test_commit_headroom_can_limit_workers_despite_free_physical_ram(self):
        usage=dict(private_bytes=int(1.5*GIB),peak_private_bytes=2*GIB,
                   resident_bytes=GIB//4,peak_resident_bytes=GIB)
        self.assertEqual(self.dispatch('cpu',physical_free=20*GIB,commit_free=3*GIB,
            resident_peak=GIB,usage=usage),1)

    def test_host_commit_pressure_reclaims_idle_device_cache_before_blocking_producers(self):
        self.assertEqual(self.dispatch('cuda:0',physical_free=20*GIB,commit_free=3*GIB),1)
        self.assertEqual(self.dispatch('cuda:0',physical_free=20*GIB,commit_free=3*GIB,idle_cache=2*GIB),2)

    def test_small_idle_pool_is_not_repeatedly_destroyed_without_enabling_work(self):
        self.assertEqual(self.dispatch('cuda:0',physical_free=20*GIB,commit_free=3*GIB,
            idle_cache=GIB//8,expect_reclaim=False),1)
