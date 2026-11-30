"""Preview identity, action budgets and climbing stall failure boundaries."""
from state_fixture import state, Progress
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np

from mygi.app import create_app
from mygi.config import load_settings
from mygi.movement.traversal import TraversalController
from mygi.movement.resources import MotionProfile, ActionBudget, route_budgets
from mygi.navigation.planner import Planner, RoutePlan, TeleportOrigin
from mygi.navigation.route import NavigationRoute
from mygi.movement.types import ActionSegment, ActionPhase
from mygi.tasks.navigate import NavigateRequest, NavigateTask
from mygi.world.scenes import SceneRef


def profile():
    # Synthetic bounds only. No fixture profile is installed in production.
    return MotionProfile(('fixture-evidence',), 1., 3., 5., 3., 200., 10., 2., 20., 3., 1.)


def scene():
    return SceneRef('fixture','fixture','metadata','geometry','nav',((0,0,0),(10,10,10)),
                    'test_fixture',(),(),{},True,{})


def segment(mode, start, end, *, corners=None):
    points = tuple(corners or (start,end))
    if mode in ('drop', 'glide'):
        points = (start, tuple((np.asarray(start)+end)/2), end)
    phases = ()
    if mode == 'climb':
        phases = (ActionPhase('attach',(start,)),ActionPhase('ascend',(start,end),
                    normals=((1.,0.,0.),)*2),ActionPhase('mantle',(end,)))
    return ActionSegment(mode, points, points, float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
                         requirements={'required_glide_ratio':1.}, phases=phases)


class NavigationExecutionChecks(TestCase):
    def test_trial_profile_does_not_supply_production_calibration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config').mkdir()
            (root/'evidence.md').write_text('Experimental assumptions only', encoding='utf-8')
            source = (load_settings().project/'config/traveler-motion-trial.toml').read_text(encoding='utf-8')
            source = source.replace('docs/navigation-field-trial.md', 'evidence.md')
            (root/'config/traveler-motion-trial.toml').write_text(source,encoding='utf-8')
            self.assertIsNone(MotionProfile.load(root))
            self.assertFalse(MotionProfile.load(root,field_trial=True).calibrated)
            (root/'config/traveler-motion.toml').write_text(source,encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'not calibrated'):
                MotionProfile.load(root)

    def test_trial_needs_explicit_field_execution_and_keeps_resource_validation(self):
        route = NavigationRoute('conditional',(segment('climb',(0,0,0),(1,2,0)),),'blocked',0.,{})
        motion = replace(profile(), calibrated=False)
        budgets, _ = route_budgets(route,motion)
        plan = RoutePlan('trial',scene(),(0,0,0),(1,2,0),route,budgets,(),motion,
                         TeleportOrigin(1,'fixture',(0,0,0)),True)
        task = NavigateTask(load_settings(),Mock(get=Mock(return_value=scene())))
        with self.assertRaisesRegex(ValueError,'explicit scene verification'):
            task.validate(NavigateRequest(plan))
        with patch('mygi.tasks.navigate.MotionProfile.load',return_value=motion):
            task.validate(NavigateRequest(plan,verify_scene=True))
            changed = replace(motion,stamina_capacity=1.)
            with patch('mygi.tasks.navigate.MotionProfile.load',return_value=changed):
                with self.assertRaisesRegex(ValueError,'stamina'):
                    task.validate(NavigateRequest(plan,verify_scene=True))

    def test_removed_shortcut_and_coordinate_only_navigation_never_acquire_game(self):
        with TemporaryDirectory() as directory:
            app = create_app(replace(load_settings(),runs=Path(directory)))
            app.state.manager.session_factory = Mock(side_effect=AssertionError('Game acquired'))
            with TestClient(app) as client:
                h = {'x-mygi-token':client.get('/api/session').json()['token']}
                self.assertNotIn('/api/approach', client.get('/openapi.json').json()['paths'])
                self.assertEqual(client.post('/api/approach',headers=h,json={}).status_code,405)
                self.assertEqual(client.post('/api/navigate',headers=h,json={
                    'owner':'fixture-owner','command':'fixture-command','scene_id':'fixture',
                    'goal':[0,0,0],'reference_y':0}).status_code,422)
                self.assertEqual(client.post('/api/navigate',headers=h,json={
                    'owner':'fixture-owner','command':'fixture-command','plan_id':'missing'}).status_code,400)
            app.state.manager.session_factory.assert_not_called()

    def test_plan_cache_cannot_be_mutated_through_preview_result(self):
        planner = Planner(load_settings(),Mock())
        route = NavigationRoute('complete',(segment('walk',(0,0,0),(2,0,0)),),'complete',0.,{'fixture':1})
        planner.scenes.get.return_value = scene()
        with patch('mygi.navigation.planner.GroundNavigator'), \
                patch('mygi.navigation.planner.NavigationMap'), \
                patch('mygi.navigation.planner.plan_combined',return_value=route):
            plan = planner.plan('fixture',(0,0,0),(2,0,0))
        plan.route.search['fixture'] = 99
        stored = planner.get(plan.id)
        self.assertEqual(stored.route.search['fixture'],1)
        self.assertFalse(stored.route.execution_accepted)
        changed = replace(scene(),geometry_sha256='changed')
        task = NavigateTask(load_settings(),Mock(get=Mock(return_value=changed)))
        with self.assertRaisesRegex(ValueError,'Scene changed'):
            task.validate(NavigateRequest(stored))

    def test_teleport_origin_overrides_arbitrary_start_and_preview_cannot_execute(self):
        planner = Planner(load_settings(),Mock())
        planner.scenes.get.return_value = scene()
        route = NavigationRoute('complete',(segment('walk',(0,0,0),(2,0,0)),),'complete',0.,{})
        with patch('mygi.navigation.planner.GroundNavigator'), \
                patch('mygi.navigation.planner.NavigationMap'), \
                patch('mygi.navigation.planner.plan_combined',return_value=route) as search:
            plan = planner.plan('fixture',(999,999,999),(2,0,0),portal_id=44)
            self.assertEqual(search.call_args.args[1],(1679.7822,263.5595,-887.194))
            self.assertEqual(plan.origin.portal_id,44)
            self.assertEqual(plan.document()['origin']['landing'],plan.requested_start)
            preview = planner.plan('fixture',(0,0,0),(2,0,0))
        with self.assertRaisesRegex(ValueError,'explicit teleport'):
            NavigateTask(load_settings(),planner.scenes).validate(NavigateRequest(preview,verify_scene=True))

    def test_stamina_cost_and_duration_come_from_entire_action_length(self):
        small = NavigationRoute('conditional',(segment('climb',(0,0,0),(1,2,0)),),'blocked',0.,{})
        large = replace(small,segments=(segment('climb',(0,0,0),(1,30,0)),))
        a, errors = route_budgets(small,profile())
        self.assertFalse(errors)
        b, errors = route_budgets(large,profile())
        self.assertGreater(b[0].max_seconds,a[0].max_seconds)
        self.assertGreater(b[0].stamina_required,a[0].stamina_required)
        self.assertTrue(any('stamina' in e for e in errors))
        _, errors = route_budgets(small,None)
        self.assertTrue(errors)

    def test_dispatch_preserves_all_previewed_segments_and_walk_detour(self):
        pieces = (segment('walk',(0,0,0),(2,0,2),corners=((0,0,0),(0,0,2),(2,0,2))),
                  segment('climb',(2,0,2),(3,3,2)),segment('drop',(3,3,2),(4,1,2)),
                  segment('glide',(4,1,2),(6,0,2)))
        route = NavigationRoute('conditional',pieces,'blocked',0.,{},execution_accepted=True)
        budgets, _ = route_budgets(route,profile())
        plan = RoutePlan('locked-plan',scene(),(0,0,0),(6,0,2),route,budgets,(),profile(),TeleportOrigin(1,'fixture',(0,0,0)))
        scenes = Mock(get=Mock(return_value=scene()))
        task = NavigateTask(load_settings(),scenes)
        walker = Mock()
        walker.walk.return_value = (2.,0.,2.)
        walker.fresh.side_effect = [SimpleNamespace(x=0.,z=0.),state(x=6.,z=2.,frame=9)]
        nav = Mock(); nav.follow_ground.return_value = SimpleNamespace(xyz=(6.,0.,2.))
        scenes.navigator.return_value=MagicMock()
        scenes.navigator.return_value.__enter__.return_value=nav
        record = Mock(manifest={'configuration':{'scene':asdict(scene())}})
        session = Mock()
        with patch('mygi.tasks.navigate.MotionProfile.load',return_value=profile()), \
                patch('mygi.tasks.navigate.perception_blockers',return_value=()), \
                patch('mygi.tasks.navigate.GroundWalker',return_value=walker), \
                patch('mygi.tasks.navigate.TraversalController') as controller:
            controller.return_value.execute.side_effect = [(3.,3.,2.),(4.,1.,2.),(6.,0.,2.)]
            task.execute(NavigateRequest(plan),session,record)
        fixed = walker.walk.call_args.kwargs['route']
        self.assertEqual(fixed.corners,pieces[0].corners)
        self.assertEqual([call.args[0] for call in controller.return_value.execute.call_args_list],list(pieces[1:]))
        completed = [c.kwargs['index'] for c in record.event.call_args_list if c.args[0]=='action_completed']
        self.assertEqual(completed,[0,1,2,3])
        self.assertEqual(nav.follow_ground.call_args.args[0], (6.,0.,2.))

    def test_climbing_posture_cannot_disable_stall_detection(self):
        self.check_stalled_climb({'moving':False,'pixels':0.,'features':30}, 'blocked in live view')

    def test_wall_start_jumps_once_with_w_held_and_attachment_resets_stall(self):
        self.check_stalled_climb({'moving':False,'pixels':0.,'features':30},
                                 'blocked in live view', attach_frames=10)

    def test_landing_within_position_tolerance_stops_w_and_verifies_floor(self):
        self.check_landing((.8,4.,0.))

    def test_jump_before_contact_uses_full_action_without_claiming_attachment(self):
        from mygi.movement.climbing.execution import ClimbProgress
        action = segment('climb',(0,0,0),(3,4,0))
        progress = ClimbProgress(action)
        self.assertFalse(progress.observe('unknown',True,(2.8,0.)))
        self.assertEqual(progress.corridor,action.points)
        self.assertEqual(progress.phase,'attach')
        self.assertFalse(progress.landing_candidate)
        self.assertFalse(progress.observe('unknown',True,(2.8,0.),attachment_jump=True))
        self.assertTrue(progress.observe('unknown',True,(3.1,0.),attachment_jump=True))
        self.assertTrue(progress.landing_candidate)

    def test_landing_rejects_disconnected_or_wrong_floor(self):
        for xyz in (None, (.8,0.,0.)):
            with self.subTest(xyz=xyz):
                self.check_landing(xyz)

    def test_off_center_landing_uses_connected_platform_instead_of_stopping_at_centerline(self):
        self.check_landing((.8,4.,2.5), landing_z=2.5)

    def check_landing(self, supported_xyz, *, landing_z=0.):
        clock = [10.]
        class Stream:
            index = 0
            def __init__(self): self.closed = self
            def wait(self, seconds): clock[0] += .2; self.index += 1
            def snapshot(self): return self.pose, self.frame
            @property
            def pose(self):
                return state(x=.8 if self.index >= 3 else 0., z=landing_z if self.index >= 3 else 0., heading=0.,
                    captured=clock[0], frame=self.index,  position_reason=None,
                    heading_reason=None, motion='climbing' if 0 < self.index < 3 else 'unknown', progress=Progress(False,.2,pixels=0.,features=30))
            @property
            def frame(self):
                return SimpleNamespace(sequence=self.index, captured=clock[0], image=np.zeros((10,10,3),np.uint8))
        stream = Stream()
        class Motion:
            def __init__(self,*args,**kwargs): self.down=False; self.segments=[]
            def __enter__(self): return self
            def renew(self,*args): self.down=True
            def keys_at(self,*args): return ('W',) if self.down else ()
            def stop(self,*args): self.down=False
            def __exit__(self,*args): self.stop()
        record, nav = Mock(), Mock()
        nav.support_layers.return_value = [0.,4.]
        nav.follow_ground.return_value = SimpleNamespace(xyz=supported_xyz)
        nav.route.return_value = SimpleNamespace(status='complete')
        session = SimpleNamespace(observations=stream,keyboard=Mock(),mouse=Mock(),guard=lambda:None)
        with patch('mygi.movement.traversal.GroundWalker'), \
                patch('mygi.movement.traversal.KeyMotion',Motion), \
                patch('mygi.movement.traversal.perf_counter',lambda:clock[0]):
            controller = TraversalController(session,nav,record,load_settings(),profile())
            controller.walker.fresh.return_value = stream.pose
            controller.checkpoint = Mock()
            if supported_xyz is None or supported_xyz[1] != 4.:
                with self.assertRaisesRegex(RuntimeError,'destination floor'):
                    controller.execute(segment('climb',(0,0,0),(2,4,0)),ActionBudget(25,10),100.)
            else:
                result = controller.execute(segment('climb',(0,0,0),(2,4,0)),ActionBudget(25,10),100.)
                self.assertEqual(result,supported_xyz)
                self.assertTrue(any(c.args[0]=='action_landed' for c in record.event.call_args_list))
        nav.support_layers.assert_called_once()

    def test_climb_faces_contact_normal_after_recovery_despite_anchor_overshoot(self):
        session = SimpleNamespace(observations=Mock(),keyboard=Mock(),mouse=Mock(),guard=lambda:None)
        controller = TraversalController(session,Mock(),Mock(),load_settings(),profile())
        controller.pose = Mock(return_value=SimpleNamespace(x=-.6,z=0.,motion='unknown'))
        order = []
        controller.checkpoint = Mock(side_effect=lambda *args:order.append('recovery'))
        controller.walker.fresh = Mock(side_effect=lambda *args:
            (order.append('settled') or SimpleNamespace(x=-.6,z=.12)))
        controller.walker.turn = Mock(side_effect=lambda *args:order.append('turn'))
        # No movement budget remains: verify approach choice before any W input.
        with self.assertRaises(TimeoutError):
            controller.execute(segment('climb',(0,0,0),(-.2,4,.12)),ActionBudget(20,10),0.)
        from mygi.world.heading import bearing
        self.assertEqual(order,['recovery','settled','turn'])
        controller.walker.turn.assert_called_once_with(bearing([-.6,.12],[-1.6,.12]))
        session.keyboard.press.assert_not_called()

    def test_missing_flow_cannot_authorize_unobserved_climbing(self):
        self.check_stalled_climb(None, 'progress unavailable')

    def test_attached_lateral_phase_uses_a_without_requiring_camera_heading(self):
        self.check_stalled_climb({'moving':False,'pixels':0.,'features':30},
                                 'blocked in live view', keys=('A',))

    def test_missing_wall_contact_data_is_rejected_before_any_input(self):
        session=SimpleNamespace(observations=Mock(),keyboard=Mock(),mouse=Mock(),guard=Mock())
        controller=TraversalController(session,Mock(),Mock(),load_settings(),profile())
        action=segment('climb',(0,0,0),(0,4,0))
        action=replace(action,phases=(action.phases[0],replace(action.phases[1],normals=()),action.phases[2]))
        with self.assertRaisesRegex(ValueError,'collision-face normals'):
            controller.execute(action,ActionBudget(25,10),100.)
        session.keyboard.press.assert_not_called()
        session.mouse.move_relative.assert_not_called()

    def test_floor_query_preserves_overlapping_layers(self):
        from mygi.navigation.ground import GroundNavigator
        nav = GroundNavigator.__new__(GroundNavigator)
        nav.topology = Mock(return_value=[{'vertices':[(0,y,0),(2,y,0),(2,y,2),(0,y,2)]}
                                         for y in (0.,4.)])
        self.assertEqual(nav.support_layers([1.,1.]),[0.,4.])
        self.assertEqual(nav.support_layers([3.,3.]),[])

    def check_stalled_climb(self, evidence, message, *, keys=('W',), attach_frames=0):
        clock = [10.]
        class Stream:
            index = 0
            def __init__(self): self.closed = self
            def wait(self, seconds): clock[0] += .2; self.index += 1
            def snapshot(self): return self.pose, self.frame
            @property
            def pose(self):
                return state(x=0.,z=0.,heading=None if self.index > attach_frames else 0.,captured=clock[0],frame=self.index,
                    position_reason=None,heading_reason=None,
                    motion='climbing' if self.index > attach_frames else 'unknown', progress=None if evidence is None else Progress(seconds=.2,**evidence))
            @property
            def frame(self):
                return SimpleNamespace(sequence=self.index,captured=clock[0],image=np.zeros((10,10,3),np.uint8))
        stream = Stream()
        held = set()
        commands = []
        class Motion:
            def __init__(self,*args,**kwargs): self.down=False; self.segments=[]
            def __enter__(self): return self
            def renew(self,keys,*args): self.down=True; held.update(keys); commands.append(keys)
            def keys_at(self,captured): return commands[-1] if self.down else ()
            def stop(self,*args): self.down=False; held.clear()
            def __exit__(self,*args): self.stop()
        record = Mock()
        session = SimpleNamespace(observations=stream,keyboard=Mock(),mouse=Mock(),guard=lambda:None)
        session.keyboard.press.side_effect = lambda key:self.assertIn('W', held)
        with patch('mygi.movement.traversal.GroundWalker'), \
                patch('mygi.movement.traversal.KeyMotion',Motion), \
                patch('mygi.movement.traversal.perf_counter',lambda:clock[0]):
            controller = TraversalController(session,Mock(),record,load_settings(),profile())
            controller.walker.fresh.return_value = stream.pose
            controller.checkpoint = Mock()
            action = segment('climb',(0,0,0),(2,4,0))
            action = replace(action, phases=(action.phases[0],replace(action.phases[1],keys=keys),action.phases[2]))
            with self.assertRaisesRegex(RuntimeError,message):
                controller.execute(action,ActionBudget(25,10),100.)
            controller.walker.turn.assert_called_once()
        self.assertIn(keys, commands)
        self.assertFalse(held)
        self.assertLess(clock[0]-10,5.+attach_frames*.2)
        if attach_frames:
            session.keyboard.press.assert_called_once_with('SPACE')
            session.keyboard.release.assert_called_once_with('SPACE')
            # The stationary approach must not spend the ascent stall interval.
            self.assertGreater(clock[0]-10,attach_frames*.2+3.)
        self.assertFalse(any(c.args[0]=='action_landed' for c in record.event.call_args_list))
