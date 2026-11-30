"""Device lifecycle failures must not leave a reusable worker completion."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from mygi.preprocessing.batch.worker import worker
from mygi.preprocessing.store import digest, write_json


class WorkerLifecycleChecks(TestCase):
    def test_initialization_and_shutdown_failures_are_durable_failures(self):
        for phase in ('initialization', 'shutdown', 'work'):
            with self.subTest(phase=phase), TemporaryDirectory() as temporary:
                record=Path(temporary);request=dict(line='build',actions=['walk'])
                write_json(record/'inventory.json',request)
                path=record/'blocks/fixture/result.json'
                settings=SimpleNamespace(surface_graphs=record/'graphs',data=record/'data',preparation_state=record/'state')
                write_json(path,dict(state='complete',request_id='old',source='old-source'))
                with (patch('mygi.preprocessing.batch.worker.ScheduledExecution') as execution,
                      patch('mygi.preprocessing.batch.worker._worker') as work):
                    def complete(*args):
                        write_json(path,dict(state='complete',request_id=digest(request),source='new-source'))
                        return 0
                    work.side_effect=complete
                    if phase=='initialization':execution.return_value.__enter__.side_effect=RuntimeError(phase)
                    if phase=='shutdown':execution.return_value.__exit__.side_effect=RuntimeError(phase)
                    if phase=='work':work.side_effect=RuntimeError(phase)
                    self.assertEqual(worker(settings,'fixture',record,'cuda:0'),1)
                result=json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(result['state'],'failed')
                self.assertEqual(result['request_id'],digest(request))
                self.assertIn('RuntimeError: '+phase,result['lifecycle_error'])
                if phase!='shutdown':self.assertNotIn('source',result)

    def test_success_keeps_pipeline_return_value(self):
        with TemporaryDirectory() as temporary:
            record=Path(temporary);write_json(record/'inventory.json',dict(line='build',actions=['walk']))
            settings=SimpleNamespace(surface_graphs=record/'graphs',data=record/'data',preparation_state=record/'state')
            with (patch('mygi.preprocessing.batch.worker.ScheduledExecution'),
                  patch('mygi.preprocessing.batch.worker._worker',return_value=0)):
                self.assertEqual(worker(settings,'fixture',record,'cpu'),0)
