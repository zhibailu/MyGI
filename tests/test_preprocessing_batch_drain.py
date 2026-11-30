"""Draining is a lifecycle operation, never a new build or publication."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from mygi.config import load_settings
from mygi.preprocessing.batch import run
from mygi.preprocessing.capabilities import Target
from mygi.preprocessing.store import digest, write_json


class DrainChecks(TestCase):
    def test_restart_resumes_acknowledged_drain_but_honors_new_request(self):
        request=dict(line='build',actions=['walk'],selected=['0_0'],rules={},
                     blocks=[dict(key='0_0',status='built_candidate',ground_polygons=1)])
        for requested,expected in ((1.,'prepared'),(3.,'drained')):
            with self.subTest(requested=requested),TemporaryDirectory() as temporary:
                record=Path(temporary)
                write_json(record/'status.json',dict(state='drained',finished=2.,active={}))
                write_json(record/'control.json',dict(drain=True,requested=requested))
                def launch(*args,**kwargs):
                    write_json(record/'blocks/0_0/result.json',dict(block='0_0',state='complete',request_id=digest(request)))
                    return SimpleNamespace(pid=123,poll=lambda:0)
                with (patch('mygi.preprocessing.batch.controller.inventory',return_value=request),
                      patch('mygi.preprocessing.batch.controller.RegionalScenes') as scenes,
                      patch('mygi.preprocessing.batch.controller.subprocess.Popen',side_effect=launch) as started,
                      patch('mygi.preprocessing.batch.controller.free_memory',return_value=dict(commit_bytes=64*1024**3,physical_bytes=64*1024**3)),
                      patch('mygi.preprocessing.batch.controller.time.sleep')):
                    scenes.return_value.ground.return_value=dict(blocks=[dict(key='0_0',layers={})])
                    self.assertEqual(run(load_settings(),record,1,0.,target=Target(('walk',)),memory_reserve_gib=0.),0)
                    self.assertEqual(started.call_count,int(expected=='prepared'))
                self.assertEqual(json.loads((record/'status.json').read_text(encoding='utf-8'))['state'],expected)

    def test_live_cli_drain_signals_owner_without_opening_second_controller(self):
        from mygi.preprocessing.batch.controller import main
        with TemporaryDirectory() as temporary:
            record=Path(temporary)
            write_json(record/'status.json',dict(pid=123,started=1.,state='running'))
            with patch('sys.argv',['batch','build','--record',str(record),'--drain']), \
                 patch('mygi.preprocessing.batch.controller.process_memory',return_value={'private_bytes':1}), \
                 patch('mygi.preprocessing.batch.controller.run') as run:
                self.assertEqual(main(),0);run.assert_not_called()
            self.assertTrue(json.loads((record/'control.json').read_text())['drain'])

    def test_controller_failure_records_failure_instead_of_staying_running(self):
        import os
        from mygi.preprocessing.batch.controller import main
        with TemporaryDirectory() as temporary:
            record=Path(temporary)
            def fail(*args,**kwargs):
                write_json(record/'status.json',dict(pid=os.getpid(),state='running'))
                raise RuntimeError('device service failed')
            with patch('sys.argv',['batch','build','--record',str(record)]), \
                 patch('mygi.preprocessing.batch.controller.run',side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,'device service failed'):main()
            self.assertEqual(json.loads((record/'status.json').read_text())['state'],'controller_failed')

    def drain(self, *, active=False, exit_code=0, stale=False):
        blocks=[dict(key=f'{i}_0',status='built_candidate',ground_polygons=1) for i in range(2)]
        request=dict(line='build',actions=['walk'],selected=[b['key'] for b in blocks],blocks=blocks,rules={})
        with TemporaryDirectory() as temporary:
            record=Path(temporary)
            write_json(record/'inventory.json',request)
            path=record/'blocks/0_0/result.json'
            if active:
                write_json(path,dict(block='0_0',state='running',started=1.,pid=123,
                                    request_id='previous' if stale else digest(request)))
                write_json(record/'status.json',dict(active={'0_0':123}))

            class Existing:
                pid=123
                polls=0

                def poll(self):
                    self.polls+=1
                    if self.polls==1:return None
                    result=json.loads(path.read_text(encoding='utf-8'))
                    result.update(state='complete')
                    write_json(path,result)
                    return exit_code

            with (patch('mygi.preprocessing.batch.controller.inventory',return_value=request),
                  patch('mygi.preprocessing.batch.controller.RegionalScenes') as scenes,
                  patch('mygi.preprocessing.batch.controller.ExistingWorker',return_value=Existing()) as adopted,
                  patch('mygi.preprocessing.batch.controller.subprocess.Popen') as launch,
                  patch('mygi.preprocessing.batch.controller.free_memory') as host,
                  patch('mygi.preprocessing.batch.controller.cuda_memory') as device,
                  patch('mygi.world.geometry_backend.GeometryExecution') as execution,
                  patch('mygi.preprocessing.batch.controller.release_scratch') as scratch,
                  patch('mygi.preprocessing.batch.controller.time.sleep'),
                  patch('mygi.preprocessing.package.compile_package') as package):
                scenes.return_value.ground.return_value=dict(blocks=[dict(b,layers={}) for b in blocks])
                code=run(load_settings(),record,2,0.,target=Target(('walk',)),
                         device='cuda:0',drain=True,publish_result=True)
                launch.assert_not_called()
                host.assert_not_called()
                device.assert_not_called()
                execution.assert_not_called()
                package.assert_not_called()
                self.assertEqual(adopted.call_count,int(active))
                self.assertEqual(scratch.call_count,int(active))
            return code,json.loads((record/'status.json').read_text(encoding='utf-8'))

    def test_no_active_work_retains_the_whole_queue(self):
        code,state=self.drain()
        self.assertEqual(code,0)
        self.assertEqual(state['state'],'drained')
        self.assertEqual(state['pending'],2)
        self.assertEqual(state['counts'],{})
        self.assertEqual(state['active'],{})

    def test_existing_work_finishes_without_dispatch_or_publication(self):
        code,state=self.drain(active=True)
        self.assertEqual(code,0)
        self.assertEqual(state['state'],'drained')
        self.assertEqual(state['pending'],1)
        self.assertEqual(state['counts'],dict(complete=1))
        self.assertEqual(state['active'],{})
        self.assertEqual(state['failures'],[])

    def test_failed_worker_is_reported_even_if_it_wrote_success(self):
        code,state=self.drain(active=True,exit_code=1)
        self.assertEqual(code,1)
        self.assertEqual(state['state'],'drained')
        self.assertEqual(state['counts'],dict(failed=1))
        self.assertEqual(state['failures'],['0_0'])
        self.assertEqual(state['pending'],1)

    def test_worker_for_a_previous_request_remains_pending(self):
        code,state=self.drain(active=True,stale=True)
        self.assertEqual(code,0)
        self.assertEqual(state['counts'],{})
        self.assertEqual(state['pending'],2)
