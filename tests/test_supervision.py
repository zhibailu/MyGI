"""Supervised actions need fresh visual decisions and never infer arrival from time."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest
from fastapi.testclient import TestClient

from mygi.app import create_app
from mygi.config import load_settings

from mygi.records import RunRecord, RunStore
from mygi.tasks.supervise import SupervisedRequest, SupervisedTask, Supervision, VisualDecision
from test_calibration import TestSession


class SupervisionChecks(unittest.TestCase):
    def test_each_permission_needs_new_recent_delivered_evidence(self):
        control = Supervision(); control.update('paused')
        with self.assertRaises(ValueError): control.submit(VisualDecision('forward', 1, 'wall visible'))
        control.deliver(SimpleNamespace(sequence=1, captured=perf_counter()-31))
        with self.assertRaises(ValueError): control.submit(VisualDecision('forward', 1, 'old wall'))
        control.deliver(SimpleNamespace(sequence=2, captured=perf_counter()))
        control.submit(VisualDecision('forward', 2, 'wall and stamina visible'))
        control.take()
        with self.assertRaises(ValueError): control.submit(VisualDecision('forward', 2, 'same frame'))
        control.submit(VisualDecision('pause', 1, 'stop even without fresh evidence'))
        self.assertEqual(control.take().action, 'pause')

    def execute(self, *, finish=True):
        session = TestSession()
        class Stream:
            closed = Event()
            def wait_pose(self, *a, **kw): return session.wait_pose(*a, **kw)
            @property
            def pose(self): return session.pose
        session.observations = Stream()
        control = Supervision(); failures = []
        with TemporaryDirectory() as temporary:
            record = RunRecord(Path(temporary), Path.cwd(), 'supervise', {})
            def run():
                try:
                    SupervisedTask(load_settings()).execute(
                        SupervisedRequest((0., 0.), 0., 'climb and stand on top',
                                          max_seconds=8 if finish else 1), session, record, control)
                except Exception as exc: failures.append(exc)
            thread = Thread(target=run); thread.start()
            deadline = perf_counter()+4
            while control.snapshot()['state'] != 'paused' and perf_counter() < deadline: sleep(.01)
            control.deliver(SimpleNamespace(sequence=10, captured=perf_counter()))
            control.submit(VisualDecision('forward', 10, 'short wall, full stamina'))
            if finish:
                sleep(2.3)
                self.assertIn('W', session.keys)  # No arbitrary two-second cutoff.
                control.deliver(SimpleNamespace(sequence=20, captured=perf_counter()))
                control.submit(VisualDecision('pause', 20, 'at top, verify without input'))
                sleep(.15)
                self.assertNotIn('W', session.keys)
                control.deliver(SimpleNamespace(sequence=21, captured=perf_counter()))
                control.submit(VisualDecision('reached', 21, 'standing on top after release'))
            thread.join(6)
            self.assertFalse(thread.is_alive())
            self.assertFalse(session.keys)
            record.finish('failed' if failures else 'succeeded')
            events = RunStore(Path(temporary)).timeline(record.id)
        return events, failures

    def test_continuous_forward_ends_on_visual_decision_with_evidence(self):
        events, failures = self.execute()
        self.assertFalse(failures, failures)
        result = next(e for e in events if e['kind'] == 'supervision_result')
        self.assertEqual(result['outcome'], 'reached')
        self.assertFalse(result['automatic_arrival_confirmed'])
        self.assertFalse(result['parameters_promoted'])
        holds = [e for e in events if e['kind'] == 'input_segment' and e['keys'] == ['W']]
        self.assertEqual(len(holds), 1)
        self.assertGreater(holds[0]['end']-holds[0]['start'], 2)

    def test_protection_timeout_cannot_become_success(self):
        events, failures = self.execute(finish=False)
        self.assertTrue(any('timed out' in str(error) for error in failures))
        self.assertFalse(any(e['kind'] == 'supervision_result' for e in events))

    def test_dash_failure_releases_forward_key(self):
        session = TestSession()
        original = session.press
        def press(key):
            if key == 'SHIFT': raise RuntimeError('modifier rejected')
            original(key)
        session.press = press
        class Stream:
            closed = Event()
            def wait_pose(self, *a, **kw): return session.wait_pose(*a, **kw)
            @property
            def pose(self): return session.pose
        session.observations = Stream()
        control = Supervision(); control.update('paused')
        control.deliver(SimpleNamespace(sequence=1, captured=perf_counter()))
        control.submit(VisualDecision('dash', 1, 'clear ground ahead'))
        with TemporaryDirectory() as temporary:
            record = RunRecord(Path(temporary), Path.cwd(), 'supervise', {})
            with self.assertRaisesRegex(RuntimeError, 'modifier rejected'):
                SupervisedTask(load_settings()).execute(
                    SupervisedRequest((0.,0.),0.,'stamina sampling'), session, record, control)
            record.finish('failed', 'expected input rejection')
        self.assertIn(('down','W'),session.calls)
        self.assertIn(('up','W'),session.calls)
        self.assertFalse(session.keys)

    def test_http_owner_run_identity_and_stop_share_runtime(self):
        with TemporaryDirectory() as temporary:
            app = create_app(replace(load_settings(), runs=Path(temporary), heartbeat_timeout=10))
            sessions = []
            class Session(TestSession):
                @property
                def pose(self):
                    return replace(super().pose, completed=perf_counter())
            def factory(*a, **kw):
                session = Session(*a, **kw)
                class Stream:
                    closed = Event()
                    def wait_pose(self, *a, **kw): return session.wait_pose(*a, **kw)
                    @property
                    def pose(self): return session.pose
                    @property
                    def frame(self):
                        return SimpleNamespace(sequence=10, captured=perf_counter(), jpeg=b'frame')
                session.observations = Stream(); sessions.append(session)
                return session
            app.state.manager.session_factory = factory
            with TestClient(app) as client:
                headers = {'x-mygi-token': client.get('/api/session').json()['token']}
                payload = dict(owner='test-owner', command='test-command', expected_xz=[0,0],
                               expected_heading=0, objective='climb short wall')
                started = client.post('/api/supervise', headers=headers, json=payload)
                self.assertEqual(started.status_code, 200, started.text)
                run_id = started.json()['run_id']
                deadline = perf_counter()+5
                while perf_counter() < deadline:
                    state = client.get('/api/status').json()
                    if state['supervision']['state'] == 'paused': break
                    sleep(.01)
                self.assertEqual(state['supervision']['state'], 'paused', state)
                self.assertEqual(client.get(f'/api/supervise/{run_id}/frame').content, b'frame')
                decision = dict(owner='test-owner', run_id=run_id, action='forward', frame=10, note='wall visible')
                self.assertEqual(client.post('/api/supervise/decision', headers=headers,
                                             json={**decision,'owner':'wrong-owner'}).status_code, 400)
                self.assertEqual(client.post('/api/supervise/decision', headers=headers,
                                             json={**decision,'run_id':'wrong-run'}).status_code, 400)
                self.assertEqual(client.post('/api/supervise/decision', headers=headers, json=decision).status_code, 200)
                deadline = perf_counter()+1
                while 'W' not in sessions[0].keys and perf_counter() < deadline: sleep(.01)
                self.assertIn('W', sessions[0].keys)
                client.post('/api/stop', headers=headers, json={'owner':'test-owner'})
                app.state.manager.thread.join(3)
                self.assertFalse(sessions[0].keys)
                self.assertTrue(sessions[0].closed)
                self.assertEqual(client.get('/api/status').json()['status'], 'cancelled')


if __name__ == '__main__': unittest.main()
