"""Run ownership, evidence, stale frames and native-process failure contracts."""
from mygi.perception.state import VisualStateProvider
from mygi.perception.stamina import StaminaReader
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest

import numpy as np

from mygi.config import load_settings
from mygi.control.sustained import ForwardMotion
from mygi.navigation.bridge import JsonProcess
from mygi.errors import Cancelled
from mygi.runtime.manager import RunManager
from mygi.runtime.observations import ObservationStream
from mygi.records import RunRecord, RunStore
from mygi.world.scenes import SceneRepository


class Keyboard:
    def __init__(self): self.held = set(); self.calls = []
    def press(self, key): self.held.add(key); self.calls.append(('down', key))
    def release(self, key):
        if key in self.held: self.calls.append(('up', key))
        self.held.discard(key)


class RuntimeChecks(unittest.TestCase):
    def test_renewal_is_one_hold_and_expiry_releases_without_controller(self):
        keys = Keyboard()
        with ForwardMotion(keys, lambda: None, max_blind_seconds=.12) as motion:
            for _ in range(6): motion.advance(.12); sleep(.03)
            self.assertEqual(keys.calls, [('down', 'W')])
            sleep(.2)
            self.assertFalse(keys.held)
        self.assertEqual(keys.calls, [('down', 'W'), ('up', 'W')])
        self.assertEqual(len(motion.segments), 1)

    def test_independent_guard_releases_and_preserves_cancellation(self):
        keys, cancelled = Keyboard(), Event()
        def guard():
            if cancelled.is_set(): raise Cancelled('F12')
        with self.assertRaisesRegex(Cancelled, 'F12'):
            with ForwardMotion(keys, guard) as motion:
                motion.advance(.7)
                deadline = perf_counter()+1
                while not keys.held and perf_counter()<deadline: sleep(.005)
                self.assertTrue(keys.held)
                cancelled.set()
                deadline = perf_counter()+1
                while keys.held and perf_counter()<deadline: sleep(.005)
                self.assertFalse(keys.held)

    def test_timeout_terminates_native_tool_and_flood_cannot_leak_reader(self):
        process = JsonProcess([sys.executable, '-u', '-c', 'import time; time.sleep(10)'], timeout=.1)
        with self.assertRaises(TimeoutError): process.read()
        self.assertIsNotNone(process.child.poll())
        self.assertFalse(process.stdout_worker.is_alive())
        flood = JsonProcess([sys.executable, '-u', '-c', 'while True: print("{}")'])
        sleep(.1); flood.close()
        self.assertFalse(flood.stdout_worker.is_alive())
        self.assertFalse(flood.stderr_worker.is_alive())

    def test_ownership_idempotency_disconnect_cleanup_and_terminal_record(self):
        with TemporaryDirectory() as tmp:
            settings = replace(load_settings(), runs=Path(tmp), heartbeat_timeout=.15)
            sessions = []
            class Session:
                def __init__(self, settings, record, check, **kwargs):
                    self.observations = SimpleNamespace(pose=None)
                    self.closed=False; sessions.append(self)
                def start(self): pass
                def guard(self): pass
                def close(self): self.closed=True
            manager = RunManager(settings, SceneRepository(settings), Session)
            first=manager.start('owner-one', 'command-one', max_seconds=10)
            second=manager.start('owner-one', 'command-one', max_seconds=10)
            self.assertEqual(first['run_id'], second['run_id'])
            with self.assertRaises(ValueError): manager.start('owner-two', 'command-two')
            with self.assertRaises(ValueError): manager.stop(owner='owner-two')
            manager.thread.join(2)
            self.assertFalse(manager.thread.is_alive())
            self.assertEqual(manager.snapshot()['status'], 'cancelled')
            self.assertIn('disconnected', manager.snapshot()['error'])
            self.assertTrue(sessions[0].closed)
            manifest=RunStore(Path(tmp)).list()[0]
            self.assertTrue(manifest['input_sha256'])
            self.assertEqual(manifest['status'], 'cancelled')
            self.assertEqual(RunStore(Path(tmp)).timeline(first['run_id'])[-1]['kind'], 'finished')
            manager.close()

    def test_capture_identity_survives_slow_perception_without_frame_backlog(self):
        with TemporaryDirectory() as tmp:
            record=RunRecord(Path(tmp),Path.cwd(),'observe',{})
            heading=SimpleNamespace(reason=None,hud_score=1.,camera_compass_degrees=90.)
            def position(image):
                sleep(.16)
                return SimpleNamespace(x=float(image[0,0,0]),z=2.,reason=None)
            counter=[0]
            def capture():
                counter[0]+=1
                return SimpleNamespace(started_monotonic=perf_counter(),bgr=np.full((32,32,3),counter[0],np.uint8))
            stream=ObservationStream(capture,VisualStateProvider(SimpleNamespace(measure_heading=lambda _:heading),
                SimpleNamespace(measure=position),SimpleNamespace(measure=lambda _:SimpleNamespace(candidate='unknown')),
                StaminaReader()),record)
            stream.start()
            try:
                pose=stream.wait_pose(perf_counter(),timeout=2)
                self.assertEqual(pose.x,float(pose.frame))
                self.assertGreaterEqual(stream.frame.sequence,pose.frame)
                self.assertFalse(pose.y_measured)
                self.assertLess(perf_counter()-pose.captured,.5)
            finally: stream.close(); record.finish('succeeded')
            timeline=RunStore(Path(tmp)).timeline(record.id)
            self.assertTrue(any(e['kind']=='frame' and e['frame']==pose.frame for e in timeline))


if __name__=='__main__': unittest.main()
