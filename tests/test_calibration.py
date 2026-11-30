"""Supervised measurements reject stale evidence and release actual input ownership."""
from state_fixture import state, Progress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest

from fastapi.testclient import TestClient

from mygi.app import create_app
from mygi.config import load_settings
from mygi.errors import Cancelled
from mygi.records import RunRecord, RunStore
from mygi.tasks.calibrate import CalibrationRequest, CalibrationTask


class TestSession:
    def __init__(self, settings=None, record=None, check=lambda:None, *, control=True):
        self.control, self.check, self.closed = control, check, False
        self.keys, self.calls = set(), []
        self.stale = self.cancel_moving = False
        self.x = 0.; self.updated = perf_counter()
        self.keyboard = self
        self.observations = self

    def start(self): pass
    def acquire_control(self): pass
    def press(self, key): self.keys.add(key); self.calls.append(('down',key))
    def release(self, key):
        if key in self.keys: self.calls.append(('up',key))
        self.keys.discard(key)
    def release_all(self):
        for key in tuple(self.keys): self.release(key)
    def guard(self):
        self.check()
        if self.cancel_moving and 'W' in self.keys: raise Cancelled('operator F12')
    @property
    def pose(self):
        now=perf_counter()
        if 'W' in self.keys: self.x += (now-self.updated)*2
        self.updated=now
        return state(frame=int(now*1000),captured=now-(2 if self.stale and 'W' in self.keys else 0),
            x=self.x,z=0.,heading=0.,position_reason=None,heading_reason=None,motion='unknown')
    def wait_pose(self, after=0., timeout=8):
        while perf_counter() <= after: sleep(.005)
        return self.pose
    def close(self): self.keys.clear(); self.closed=True


class CalibrationChecks(unittest.TestCase):
    def execute(self, session, request=CalibrationRequest((0.,0.),0.,.2)):
        with TemporaryDirectory() as temporary:
            record=RunRecord(Path(temporary),Path.cwd(),'calibrate',{})
            # Runtime's real input worker remains active; only capture is synthetic.
            class Stream:
                closed=Event()
                def wait_pose(self,*args,**kwargs): return session.wait_pose(*args,**kwargs)
                @property
                def pose(self): return session.pose
            session.observations=Stream()
            try:
                CalibrationTask(load_settings()).execute(request,session,record)
            finally:
                record.finish('succeeded')
                self.events=RunStore(Path(temporary)).timeline(record.id)

    def test_one_continuous_forward_hold_is_evidence_not_accepted_motion(self):
        session=TestSession(); self.execute(session)
        self.assertFalse(session.keys)
        self.assertEqual(session.calls,[('down','1'),('up','1'),('down','W'),('up','W')])
        result=next(e for e in self.events if e['kind']=='calibration_result')
        self.assertEqual(result['input_segments'],1)
        self.assertFalse(result['landing_confirmed'])
        self.assertFalse(result['parameters_promoted'])
        self.assertEqual(result['verdict'],'needs_visual_review')
        self.assertFalse(result['y_measured'])

    def test_changed_reviewed_position_rejects_before_any_input(self):
        session=TestSession(); session.x=20
        with self.assertRaisesRegex(RuntimeError,'reviewed calibration position'): self.execute(session)
        self.assertFalse(session.calls)

    def test_cold_start_waits_for_fresh_capture_before_input(self):
        class ColdStart(TestSession):
            first = True
            def wait_pose(self, after=0., timeout=8):
                pose = super().wait_pose(after, timeout)
                if self.first:
                    self.first = False
                    self.assert_no_input = not self.calls
                    pose = replace(pose,captured=pose.captured-4)
                return pose
        session = ColdStart(); self.execute(session)
        self.assertTrue(session.assert_no_input)
        self.assertTrue(any(e['kind']=='calibration_result' for e in self.events))

    def test_expired_localization_releases_forward_without_success(self):
        session=TestSession(); session.stale=True
        with self.assertRaisesRegex(RuntimeError,'Character state expired'): self.execute(session)
        self.assertFalse(session.keys)
        self.assertIn(('up','W'),session.calls)
        self.assertFalse(any(e['kind']=='calibration_result' for e in self.events))

    def test_camera_changed_after_actor_selection_rejects_before_forward(self):
        class ChangedCamera(TestSession):
            @property
            def pose(self):
                pose = super().pose
                if ('up', '1') in self.calls:
                    pose = replace(pose,heading=90.)
                return pose
        session = ChangedCamera()
        with self.assertRaisesRegex(RuntimeError, 'Camera changed during actor selection'):
            self.execute(session)
        self.assertEqual(session.calls, [('down', '1'), ('up', '1')])
        self.assertFalse(session.keys)

    def test_cancel_releases_forward_and_preserves_failure_evidence(self):
        session=TestSession(); session.cancel_moving=True
        with self.assertRaisesRegex(Cancelled,'operator F12'): self.execute(session)
        self.assertFalse(session.keys)
        self.assertTrue(any(e['kind']=='input_segment' and e['keys']==['W'] for e in self.events))
        self.assertFalse(any(e['kind']=='calibration_result' for e in self.events))

    def test_http_calibration_uses_shared_manager_and_validates_bounds(self):
        with TemporaryDirectory() as temporary:
            settings=replace(load_settings(),runs=Path(temporary),heartbeat_timeout=10)
            app=create_app(settings); sessions=[]
            def factory(*args,**kwargs):
                session=TestSession(*args,**kwargs)
                class Stream:
                    closed=Event()
                    def wait_pose(self,*a,**kw): return session.wait_pose(*a,**kw)
                    @property
                    def pose(self): return session.pose
                session.observations=Stream(); sessions.append(session); return session
            app.state.manager.session_factory=factory
            with TestClient(app) as client:
                token={'x-mygi-token':client.get('/api/session').json()['token']}
                payload=dict(owner='test-owner',command='test-command',expected_xz=[0,0],expected_heading=0,seconds=.2)
                self.assertEqual(client.post('/api/calibrate',headers=token,json={**payload,'seconds':30}).status_code,422)
                self.assertFalse(sessions)
                response=client.post('/api/calibrate',headers=token,json=payload)
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(response.json()['kind'],'calibrate')
                app.state.manager.thread.join(6)
                self.assertEqual(app.state.manager.snapshot()['status'],'succeeded',app.state.manager.snapshot())
                self.assertTrue(sessions[0].control)
                self.assertTrue(sessions[0].closed)
                self.assertFalse(sessions[0].keys)


if __name__=='__main__': unittest.main()
