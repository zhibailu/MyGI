import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from mygi.preprocessing.batch.admission import Demand, PhaseAdmission, growth, calibration_order
from mygi.preprocessing.store import write_json
from mygi.preprocessing.batch.resources import GIB


class PhaseAdmissionChecks(TestCase):
    def test_action_forecasts_do_not_charge_another_actions_peak(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1,b=1),dict(a=1,b=1),800,0,
                                     actions=('walk','swim'))
            def sample(n):return dict(polygons=1,triangles=1,commit=n,resident=n,device=0)
            admission.samples={name:{k:sample(n) for k in ('a','b')} for name,n in
                [('connections',10),('connections:walk',100),('connections:swim',500),('connections:seal',20)]}
            self.assertEqual(admission.progress_demand('a').commit,500)
            self.assertEqual(admission.demand('a','connections').commit,10)
            self.assertEqual(admission.demand('a','connections:walk').commit,100)
            def row(phase,pid):return (dict(request_id='request',pid=pid,started=1.,sequence=1,phase=phase),
                                     dict(private_bytes=50,resident_bytes=50),False)
            admission.live=dict(a=row('connections:walk',1),b=row('connections:swim',2))
            granted,room=admission.grant(Demand(300,300,0),storage_ready=True)
            self.assertEqual(granted,['a']);self.assertEqual(room,Demand(250,250,0))

    def test_input_progress_lane_keeps_unmeasured_action_growth_reserved(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1),dict(a=1),800,0,
                                     actions=('walk','swim'))
            def sample(n):return dict(polygons=1,triangles=1,commit=n,resident=n,device=0)
            admission.samples={name:dict(a=sample(10)) for name in
                               ('connections','connections:walk','connections:seal')}
            self.assertEqual(admission.progress_demand('a').commit,800)
            self.assertEqual(admission.demand('a','connections').commit,10)
            self.assertEqual(admission.demand('a','connections:walk').commit,10)

    def test_connection_entry_does_not_reserve_later_actions_again(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1),dict(a=1),800,0,
                                     actions=('walk','swim'))
            sample=dict(polygons=1,triangles=1,commit=50,resident=50,device=0)
            admission.samples={'connections':dict(a=sample)}
            phase=dict(request_id='request',pid=1,started=1.,sequence=1,phase='connections')
            admission.live=dict(a=(phase,dict(private_bytes=50,resident_bytes=50),False))
            self.assertEqual(admission.progress_demand('a').commit,800)
            granted,room=admission.grant(Demand(100,100,0),storage_ready=True)
            self.assertEqual(granted,['a']);self.assertEqual(room,Demand(100,100,0))

    def test_short_action_finishing_between_polls_still_records_its_boundary(self):
        with TemporaryDirectory() as temporary:
            record=Path(temporary);path=record/'blocks/a/phase.json'
            token=dict(request_id='request',pid=123,started=1.,sequence=2,phase='connections:walk')
            usage=dict(private_bytes=10,resident_bytes=10)
            write_json(path,dict(token,state='waiting'))
            write_json(path.with_name('result.json'),dict(pid=123,request_id='request',state='running'))
            admission=PhaseAdmission(record,'request',dict(a=1),dict(a=1),100,0)
            admission.live=dict(a=(token,usage,False))
            self.assertEqual(admission.grant(Demand(1000,1000,1000),storage_ready=True)[0],['a'])
            write_json(path,dict(token,sequence=3,phase='connections:swim',state='waiting',
                completed=dict(phase='connections:walk',memory=dict(private_bytes=40,resident_bytes=35))))
            with patch('mygi.preprocessing.batch.admission.process_memory',return_value=usage):
                admission.scan({'a':None})
            self.assertEqual(admission.samples['connections:walk']['a']['commit'],40)
            self.assertEqual(admission.samples['connections:walk']['a']['resident'],35)

    def test_uncovered_downstream_size_is_calibrated_before_prefilling_more_inputs(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1,b=2,c=1),dict(a=1,b=20,c=1),8*GIB,0)
            sample=dict(polygons=1,triangles=1,commit=8*GIB,resident=8*GIB,device=0)
            admission.samples=dict(audit=dict(small=sample),inputs=dict(a=dict(sample,commit=2*GIB,resident=2*GIB)))
            def row(phase,pid,granted=False):return (dict(request_id='request',pid=pid,started=1.,sequence=1,phase=phase),
                dict(private_bytes=GIB,resident_bytes=GIB),granted)
            admission.live=dict(a=row('inputs',1),b=row('audit',2),c=row('connections',3,True))
            self.assertFalse(admission.calibrated('b','audit'))
            self.assertEqual(admission.grant(Demand(4*GIB,4*GIB,10),storage_ready=True)[0],[])
            admission.samples['audit']['large']=dict(sample,polygons=3,triangles=30)
            self.assertTrue(admission.calibrated('b','audit'))
            self.assertEqual(admission.grant(Demand(4*GIB,4*GIB,10),storage_ready=True)[0],['a'])

    def test_phase_forecast_has_no_fixed_one_gib_floor(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=10,b=5),dict(a=10,b=5),8*GIB,0)
            admission.samples=dict(audit=dict(a=dict(polygons=10,triangles=10,commit=GIB//2,resident=GIB//3)))
            demand=admission.demand('b','audit')
            self.assertLessEqual(demand.commit,GIB//2)
            self.assertLessEqual(demand.resident,GIB//3)
            # An unseen larger input still needs cold calibration.
            self.assertEqual(admission.demand('a','connections').commit,8*GIB)

    def test_host_safety_margin_learns_input_context_without_charging_lifecycle_peak(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1),dict(a=1),8*GIB,0)
            self.assertEqual(admission.memory_reserve(),8*GIB)
            admission.samples={'connections':{'a':dict(commit=6*GIB,resident=5*GIB)}}
            self.assertEqual(admission.memory_reserve(),8*GIB)
            admission.samples['inputs']={'a':dict(commit=2*GIB,resident=GIB),
                                         'b':dict(commit=GIB,resident=2*GIB)}
            self.assertEqual(admission.memory_reserve(),2*GIB)
            admission.samples['inputs']['c']=dict(commit=GIB,resident=GIB//2)
            self.assertEqual(admission.memory_reserve(),GIB)

    def test_cold_dispatch_calibrates_both_axes_before_small_work(self):
        from mygi.preprocessing.batch.resources import estimate_peak
        polygons=dict(a=3,b=4,c=8,d=5)
        triangles=dict(a=4,b=5,c=6,d=10)
        ordered=calibration_order(polygons,polygons,triangles)
        self.assertEqual(set(ordered),set(polygons))
        self.assertEqual(len(ordered),len(polygons))
        # Either covering scene can teach admission about a and b; a lexical
        # first scene teaches neither. Disjoint size axes still need calibration.
        first=ordered[0]
        self.assertIn(first,('c','d'))
        samples={first:dict(polygons=polygons[first],triangles=triangles[first],peak_private_bytes=2*GIB)}
        for key in ('a','b'):
            self.assertLess(estimate_peak(polygons[key],samples,8*GIB,triangles=triangles[key]),8*GIB)
        self.assertEqual(calibration_order(reversed(ordered),polygons,triangles),ordered)

    def test_uncovered_mesh_frontier_precedes_already_covered_navigation_work(self):
        polygons=dict(cover=10,medium=9,small=8,dense=3)
        triangles=dict(cover=10,medium=9,small=8,dense=20)
        ordered=calibration_order(polygons,polygons,triangles)
        self.assertEqual(ordered[:2],['cover','dense'])
        self.assertEqual(set(ordered),set(polygons))

    def test_prefetch_reserves_one_progress_lane_across_controller_polls(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',{k:1 for k in 'abcd'},{k:1 for k in 'abcd'},2,0)
            def sample(n):return dict(polygons=1,triangles=1,commit=n,resident=n,device=0)
            admission.samples=dict(inputs={k:sample(2) for k in 'abcd'},connections={k:sample(6) for k in 'abcd'})
            admission.live={k:(dict(request_id='request',pid=i,started=1.,sequence=1,phase='inputs'),
                               dict(private_bytes=0,resident_bytes=0),False) for i,k in enumerate('abcd')}
            granted,room=admission.grant(Demand(10,10,0),storage_ready=True)
            self.assertEqual(granted,list('abc'));self.assertEqual(room,Demand(4,4,0))
            for k in granted:
                phase,_,_=admission.live[k];admission.live[k]=(phase,dict(private_bytes=2,resident_bytes=2),True)
            self.assertEqual(admission.grant(room,storage_ready=True)[0],[])
            phase,usage,_=admission.live['a'];phase=dict(phase,phase='connections',sequence=2)
            admission.live['a']=(phase,usage,False)
            self.assertEqual(admission.grant(room,storage_ready=True)[0],['a'])

    def test_unstarted_large_task_does_not_block_smaller_input_prefetch(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1,b=1),dict(a=1,b=1),2,0)
            def sample(n):return dict(polygons=1,triangles=1,commit=n,resident=n,device=0)
            admission.samples=dict(inputs=dict(a=sample(2),b=sample(2)),connections=dict(a=sample(100),b=sample(3)))
            admission.live={k:(dict(request_id='request',pid=i,started=1.,sequence=1,phase='inputs'),
                               dict(private_bytes=0,resident_bytes=0),False) for i,k in enumerate('ab')}
            granted,room=admission.grant(Demand(4,4,0),storage_ready=True)
            self.assertEqual(granted,['b']);self.assertEqual(room,Demand(2,2,0))

    def test_shared_service_owns_query_workspace_instead_of_reserving_phase_peaks(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1),dict(a=1),GIB,GIB,shared_device=True)
            admission.samples=dict(connections=dict(a=dict(polygons=1,triangles=1,commit=GIB,resident=GIB,
                device=10*GIB,device_accounting='scene-pools-v1')))
            self.assertEqual(admission.demand('a','connections'),Demand(GIB,GIB,0))

    def test_cpu_audit_progresses_when_gpu_future_reservations_exceed_free_memory(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1,b=1),dict(a=1,b=1),GIB,GIB)
            usage=dict(private_bytes=GIB,resident_bytes=GIB)
            admission.live={k:(dict(request_id='request',pid=i,started=1.,sequence=1,phase=phase),usage,False)
                            for i,(k,phase) in enumerate((('a','audit'),('b','connections')))}
            granted,room=admission.grant(Demand(4*GIB,4*GIB,-GIB),storage_ready=True)
            self.assertEqual(granted,['a']);self.assertEqual(room.device,-GIB)

    def test_cpu_input_prefetch_does_not_reserve_future_cuda_growth(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1,b=1),dict(a=1,b=1),GIB,GIB)
            usage=dict(private_bytes=GIB,resident_bytes=GIB,device_bytes=0)
            admission.live={k:(dict(request_id='request',pid=i,started=1.,sequence=1,phase=phase),usage,False)
                            for i,(k,phase) in enumerate((('a','inputs'),('b','connections')))}
            granted,room=admission.grant(Demand(4*GIB,4*GIB,-GIB),storage_ready=True)
            self.assertEqual(granted,['a']);self.assertEqual(room.device,-GIB)
            self.assertFalse((admission.record/'blocks/b/grant.json').exists())

    def test_device_growth_deducts_existing_scene_allocations_and_still_blocks_excess(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1,b=1),dict(a=1,b=1),GIB,GIB)
            admission.samples=dict(connections={k:dict(polygons=1,triangles=1,commit=GIB,resident=GIB,
                device=6*GIB,device_accounting='scene-pools-v1') for k in ('a','b')})
            usage=dict(private_bytes=GIB,resident_bytes=GIB,device_bytes=5*GIB)
            admission.live={k:(dict(request_id='request',pid=i,started=1.,sequence=1,phase='connections'),usage,False)
                            for i,k in enumerate(('a','b'))}
            granted,room=admission.grant(Demand(4*GIB,4*GIB,GIB),storage_ready=True)
            self.assertEqual(granted,['a']);self.assertEqual(room.device,0)

    def test_legacy_device_samples_are_not_scene_owned_measurements(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1),dict(a=1),GIB,GIB)
            admission.samples=dict(connections=dict(a=dict(polygons=1,triangles=1,commit=GIB,resident=GIB,device=100*GIB)))
            self.assertEqual(admission.demand('a','connections').device,GIB)

    def test_future_growth_and_independent_resource_constraints(self):
        self.assertEqual(growth(Demand(8,4,3),Demand(3,6,1)),Demand(5,0,2))
        self.assertFalse(Demand(2,4,1).fits(Demand(8,3,8)))
        self.assertFalse(Demand(2,4,9).fits(Demand(8,8,8)))

    def test_downstream_progress_precedes_new_preparation(self):
        with TemporaryDirectory() as temporary:
            record=Path(temporary)
            admission=PhaseAdmission(record,'request',dict(a=1,b=1),dict(a=1,b=1),4,0)
            def sample(commit):return dict(polygons=1,triangles=1,commit=commit,resident=commit,device=0)
            admission.samples=dict(inputs=dict(a=sample(2),b=sample(2)),
                                   connections=dict(a=sample(4),b=sample(4)))
            def row(phase,pid):return (dict(request_id='request',pid=pid,started=1.,sequence=1,phase=phase),
                dict(private_bytes=1,resident_bytes=1),False)
            admission.live=dict(a=row('inputs',1),b=row('connections',2))
            granted,room=admission.grant(Demand(5,5,10),storage_ready=True)
            self.assertEqual(granted,['b','a'])
            self.assertEqual(room,Demand(1,1,10))
            self.assertTrue((record/'blocks/a/grant.json').exists())
            self.assertEqual(json.loads((record/'blocks/b/grant.json').read_text())['token']['phase'],'connections')

    def test_running_connection_is_already_the_reserved_progress_lane(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',{k:1 for k in 'abcd'},
                                     {k:1 for k in 'abcd'},8,0)
            def sample(n):return dict(polygons=1,triangles=1,commit=n,resident=n,device=0)
            admission.samples=dict(inputs={k:sample(2) for k in 'abcd'})
            admission.live={k:(dict(request_id='request',pid=i,started=1.,sequence=1,
                                   phase='connections' if k=='a' else 'inputs'),
                               dict(private_bytes=2 if k=='a' else 0,
                                    resident_bytes=2 if k=='a' else 0),k=='a') for i,k in enumerate('abcd')}
            # The controller has already deducted a's predicted eight-byte
            # connection peak. These six bytes can preload three inputs.
            granted,room=admission.grant(Demand(6,6,0),storage_ready=True)
            self.assertEqual(granted,list('bcd'))
            self.assertEqual(room,Demand(0,0,0))

    def test_disk_backpressure_stops_preparation_but_finishes_admitted_blocks(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1,b=1),dict(a=1,b=1),4,0)
            usage=dict(private_bytes=1,resident_bytes=1)
            admission.live={k:(dict(request_id='request',pid=i,started=1.,sequence=1,phase=p),usage,False)
                            for i,(k,p) in enumerate((('a','inputs'),('b','compile')))}
            granted,_=admission.grant(Demand(30,30,30),storage_ready=False)
            self.assertEqual(granted,['b'])

    def test_stale_grant_cannot_authorize_the_next_phase(self):
        with TemporaryDirectory() as temporary:
            record=Path(temporary);path=record/'blocks/a/phase.json'
            token=dict(request_id='request',pid=123,started=1.,sequence=2,phase='connections')
            write_json(path,dict(token,state='waiting'))
            write_json(path.with_name('result.json'),dict(pid=123,request_id='request',state='running'))
            write_json(path.with_name('grant.json'),dict(token=dict(token,sequence=1)))
            admission=PhaseAdmission(record,'request',dict(a=1),dict(a=1),4,0)
            with patch('mygi.preprocessing.batch.admission.process_memory',return_value=dict(private_bytes=1,resident_bytes=1)):
                admission.scan({'a':None})
            self.assertFalse(admission.live['a'][2])
            self.assertEqual(admission.reservation('a',10,10),(1,1,0))
            self.assertEqual(admission.samples,{})

    def test_phase_boundary_does_not_inherit_process_lifetime_peak(self):
        with TemporaryDirectory() as temporary:
            record=Path(temporary);path=record/'blocks/a/phase.json'
            admission=PhaseAdmission(record,'request',dict(a=1),dict(a=1),100,0)
            token=dict(request_id='request',pid=123,started=1.,sequence=1,phase='holding')
            write_json(path,dict(token,state='running'))
            write_json(path.with_name('result.json'),dict(pid=123,request_id='request',state='running'))
            write_json(path.with_name('grant.json'),dict(token=token))
            usage=dict(private_bytes=3,resident_bytes=4,peak_private_bytes=100,peak_resident_bytes=100)
            with patch('mygi.preprocessing.batch.admission.process_memory',return_value=usage):
                admission.scan({'a':None})
                write_json(path,dict(token,sequence=2,phase='compile',state='waiting',
                    completed=dict(phase='holding',memory=dict(usage,private_bytes=5,resident_bytes=6))))
                admission.scan({'a':None})
            observed=admission.samples['holding']['a']
            self.assertEqual(observed['commit'],5);self.assertEqual(observed['resident'],6)

    def test_unknown_downstream_gets_calibrated_before_more_upstream_residency(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',{k:1 for k in 'abc'},
                                     {k:1 for k in 'abc'},8,0)
            admission.samples=dict(inputs=dict(a=dict(polygons=1,triangles=1,commit=2,resident=2,device=0)))
            def row(phase,pid,granted=False):return (dict(request_id='request',pid=pid,started=1.,sequence=1,phase=phase),
                dict(private_bytes=1,resident_bytes=1),granted)
            admission.live=dict(a=row('inputs',1),b=row('audit',2),c=row('connections',3,True))
            granted,_=admission.grant(Demand(4,4,10),storage_ready=True)
            self.assertEqual(granted,[])
            # Completed observations restore ordinary best-fitting admission.
            admission.samples['audit']=dict(b=dict(polygons=1,triangles=1,commit=8,resident=8,device=0))
            granted,_=admission.grant(Demand(4,4,10),storage_ready=True)
            self.assertEqual(granted,['a'])

    def test_oversize_prediction_can_run_exclusively_instead_of_deadlocking(self):
        with TemporaryDirectory() as temporary:
            admission=PhaseAdmission(Path(temporary),'request',dict(a=1),dict(a=1),100,0)
            admission.live=dict(a=(dict(request_id='request',pid=1,started=1.,sequence=1,phase='connections'),
                                  dict(private_bytes=1,resident_bytes=1),False))
            granted,room=admission.grant(Demand(5,5,5),storage_ready=True)
            self.assertEqual(granted,['a']);self.assertEqual(room,Demand(0,0,0))
