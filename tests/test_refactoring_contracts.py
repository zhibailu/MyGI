"""Cross-boundary failures that motivated the architecture refactor."""
from mygi.perception.state import VisualStateProvider
from mygi.perception.stamina import StaminaReader
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json
import subprocess
import sys

import numpy as np

from mygi.config import load_settings
from mygi.records import RunRecord, RunStore
from mygi.runtime.ownership import InputOwnership
from mygi.runtime.observations import ObservationStream, FrameRef
from mygi.movement.climbing.model import vertical_step, wall_keys
from mygi.movement.climbing.execution import ClimbProgress
from mygi.movement.capabilities import validate_action
from mygi.movement.recovery import reconnect_ground
from mygi.movement.types import ActionPhase
from mygi.navigation.ground import GroundRoute
from mygi.tasks.navigate import NavigateRequest
from mygi.runtime.manager import RunManager
from test_navigation_execution import segment, profile, scene
from mygi.navigation.planner import RoutePlan, TeleportOrigin
from mygi.navigation.route import NavigationRoute
from mygi.movement.resources import route_budgets
from tools.migration.migrate_navigation_cache import merge_facts


class RefactoringContracts(TestCase):
    def test_offline_capabilities_do_not_load_runtime_or_windows(self):
        code = '''
import sys
from mygi.movement.capabilities import resource_cost, validate_action
from mygi.movement.climbing.geometry import SurfaceClimbs
assert not any(n.startswith(('mygi.runtime', 'mygi.adapters', 'mygi.navigation')) for n in sys.modules)
'''
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True)

    def test_wall_prediction_and_controls_share_camera_independent_basis(self):
        n = np.array([-.8,.6,0.])
        step = vertical_step([0,0,0],n,1.)
        self.assertAlmostEqual(float(step@n),0.)
        self.assertAlmostEqual(step[0],.75)
        self.assertEqual(wall_keys(step,n),('W',))
        self.assertEqual(wall_keys(-step,n),('S',))

    def test_unknown_phase_is_rejected_before_any_execution(self):
        action = replace(segment('climb',(0,0,0),(0,4,0)),
                         phases=(ActionPhase('ceiling_walk',((0,0,0),(0,4,0))),))
        with self.assertRaisesRegex(ValueError,'supported'):
            validate_action(action)

    def test_climb_cannot_complete_by_elapsed_time_or_xz_proximity(self):
        progress = ClimbProgress(segment('climb',(0,0,0),(0,4,0)))
        progress.observe('unknown',True)
        self.assertEqual(progress.phase,'attach')
        progress.observe('climbing',False)
        self.assertEqual(progress.phase,'ascend')
        progress.observe('climbing',True)
        self.assertFalse(progress.landing_candidate)
        progress.observe('unknown',True)
        self.assertTrue(progress.landing_candidate)

    def test_climb_phase_owns_wall_keys_and_rejects_opposing_inputs(self):
        action=segment('climb',(0,0,0),(0,4,0))
        phases=list(action.phases)
        phases[1]=replace(phases[1],keys=('A',))
        progress=ClimbProgress(replace(action,phases=tuple(phases)))
        self.assertEqual(progress.keys,('W',))
        progress.observe('climbing',False)
        self.assertEqual(progress.keys,('A',))
        phases[1]=replace(phases[1],keys=('A','D'))
        with self.assertRaisesRegex(ValueError,'input'):
            validate_action(replace(action,phases=tuple(phases)))

    def test_cache_migration_unions_facts_and_refuses_conflicting_truth(self):
        a=dict(revision='fixture',fingerprint='same-map',climbs={'a':None},air={})
        b=dict(revision='fixture',fingerprint='same-map',climbs={'b':None},air={})
        self.assertEqual(set(merge_facts(a,b)['climbs']),{'a','b'})
        b['climbs']['a']=['different']
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            merge_facts(a,b)

    def test_invalid_phase_geometry_is_rejected_before_execution(self):
        action = segment('climb',(0,0,0),(0,4,0))
        for point in ((0,float('nan'),0),(0,1),(0,float('inf'),0)):
            phases = list(action.phases)
            phases[1] = replace(phases[1],points=(phases[1].points[0],point,phases[1].points[-1]))
            with self.subTest(point=point), self.assertRaisesRegex(ValueError,'finite XYZ'):
                validate_action(replace(action,phases=tuple(phases)))

    def test_teleport_discards_inflight_old_region_observation(self):
        entered,release=Event(),Event()
        count=[0]
        def position(image):
            count[0]+=1
            value=count[0]
            if value==1:entered.set();release.wait(2)
            return SimpleNamespace(x=float(value),z=0.,reason=None)
        capture=lambda:SimpleNamespace(started_monotonic=perf_counter(),bgr=np.zeros((16,16,3),np.uint8))
        vision=SimpleNamespace(measure_heading=lambda image:SimpleNamespace(reason=None,hud_score=1.,camera_compass_degrees=0.))
        stream=ObservationStream(capture,VisualStateProvider(vision,SimpleNamespace(measure=position,prior=None),
            SimpleNamespace(measure=lambda image:SimpleNamespace(candidate='unknown')),StaminaReader()),Mock())
        stream.start()
        try:
            self.assertTrue(entered.wait(1))
            stream.relocated()
            barrier=stream.not_before
            release.set()
            pose=stream.wait_pose(barrier,timeout=2)
            self.assertGreater(pose.x,1.)
            observed,frame=stream.snapshot()
            self.assertEqual(observed.frame,frame.sequence)
            self.assertGreater(frame.captured,barrier)
        finally:
            release.set();stream.close()

    def test_recovery_preserves_later_corners(self):
        original = GroundRoute('complete',((0,0,0),(2,0,0),(4,0,0)),0.,4.,False,
                               corners=((0,0,0),(2,0,0),(4,0,0)))
        local = GroundRoute('complete',((1,0,1),(1,0,0),(2,0,0)),0.,2.,False,
                            corners=((1,0,1),(1,0,0),(2,0,0)))
        nav = Mock(); nav.route.return_value = local
        result, _ = reconnect_ground(nav,(1,0,1),original,1)
        self.assertEqual(result.corners[1:],((1,0,0),(2,0,0),(4,0,0)))
        self.assertEqual(nav.route.call_args.args[1],(2,0,0))

    def test_os_input_owner_excludes_other_process_and_releases(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'input.owner'
            owner = InputOwnership(path)
            code = 'from pathlib import Path; from mygi.runtime.ownership import InputOwnership; InputOwnership(Path('+repr(str(path))+')).close()'
            try:
                blocked = subprocess.run([sys.executable,'-c',code],capture_output=True)
                self.assertNotEqual(blocked.returncode,0)
                self.assertIn(b'Another process owns',blocked.stderr)
            finally: owner.close()
            subprocess.run([sys.executable,'-c',code],check=True,capture_output=True)

    def test_slow_record_writer_does_not_block_observations_and_overflow_is_visible(self):
        with TemporaryDirectory() as tmp:
            record = RunRecord(Path(tmp),Path.cwd(),'experiment',{},queue_size=1)
            entered, release = Event(), Event()
            def encode():
                entered.set(); release.wait(3); return b'image'
            try:
                record.frame(1,perf_counter(),encode)
                self.assertTrue(entered.wait(1))
                record.event('input',keys=['W'])
                with self.assertRaisesRegex(RuntimeError,'queue full'):
                    record.event('input',keys=[])
            finally:
                release.set()
                with self.assertRaisesRegex(RuntimeError,'queue full'):
                    record.finish('succeeded')
            manifest = RunStore(Path(tmp)).list()[0]
            self.assertEqual(manifest['status'],'failed')
            self.assertFalse(manifest['evidence_complete'])
            self.assertFalse(record.worker.is_alive())

    def test_record_preserves_real_inputs_and_parent_link(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); project = root/'project'
            (project/'src').mkdir(parents=True)
            source = project/'src/test.py'; source.write_text('print(1)',encoding='utf-8')
            record = RunRecord(root/'records',project,'plan',{'goal':[1,2,3]},parent_id='experiment')
            record.output('plan',{'conditional':True})
            record.finish('succeeded')
            source.write_text('print(2)',encoding='utf-8')
            manifest = RunStore(root/'records').list()[0]
            blob = root/'records/_inputs'/manifest['input_sha256']['src/test.py']
            self.assertEqual(blob.read_text(encoding='utf-8'),'print(1)')
            self.assertEqual(manifest['parent_id'],'experiment')
            self.assertEqual(manifest['acceptance'],'unreviewed')

    def test_legacy_run_remains_readable_without_moving_it(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); directory=root/'runs/old'
            directory.mkdir(parents=True)
            (directory/'manifest.json').write_text(json.dumps({'id':'old','kind':'navigate'}),encoding='utf-8')
            store=RunStore(root/'records',legacy_roots=(root/'runs',))
            self.assertEqual(store.list()[0]['id'],'old')
            self.assertEqual(store.directory('old'),directory)

    def test_teleport_and_navigation_share_one_record_and_session(self):
        with TemporaryDirectory() as tmp:
            settings=replace(load_settings(),runs=Path(tmp)/'records',state=Path(tmp)/'state')
            action=segment('walk',(0,0,0),(2,0,0))
            route=NavigationRoute('complete',(action,),'complete',0.,{},execution_accepted=True)
            budgets,_=route_budgets(route,profile())
            plan=RoutePlan('plan-parent',scene(),(0,0,0),(2,0,0),route,budgets,(),profile(),TeleportOrigin(1,'fixture',(0,0,0)))
            session=Mock();session.observations.pose=None
            factory=Mock(return_value=session)
            manager=RunManager(settings,Mock(),factory)
            manager.task=Mock();manager.task.validate.return_value=scene()
            manager.travel=Mock()
            order=[]
            manager.travel.execute.side_effect=lambda req,s,r:order.append(('teleport',s,r))
            manager.task.execute.side_effect=lambda req,s,r:order.append(('navigate',s,r))
            try:
                manager.start('fixture-owner','fixture-command',NavigateRequest(plan))
                manager.thread.join(3)
                self.assertEqual(manager.snapshot()['status'],'succeeded')
                self.assertEqual([v[0] for v in order],['teleport','navigate'])
                self.assertIs(order[0][1],order[1][1])
                self.assertIs(order[0][2],order[1][2])
                factory.assert_called_once()
                self.assertEqual(RunStore(settings.runs).list()[0]['parent_id'],'plan-parent')
            finally:manager.close()
