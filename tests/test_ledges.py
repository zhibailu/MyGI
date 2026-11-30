"""Solid short ledges, body clearance and observed completion without a game."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
import trimesh

from mygi.movement import ledges
from mygi.movement.capabilities import validate_action, validate_execution, action_progress
from mygi.movement.resources import action_budget
from mygi.navigation.atlas import NavigationMap
from mygi.navigation.combined import plan_combined
from mygi.navigation.ground import GroundNavigator, build_region, AgentShape
from mygi.navigation.limits import SearchLimits
from mygi.navigation.ledge_layer import LedgeLayer
from mygi.navigation.route import Connection
from mygi.world.geometry import GeometryRegion, TriangleScene
from test_navigation_execution import profile
from test_combined_navigation import scene_for
from state_fixture import state, Progress
from mygi.config import load_settings
from mygi.movement.traversal import TraversalController


def fixture(roof=False, gap=False):
    floor=trimesh.creation.box([6.,.2,6.]);floor.apply_translation([-3.,-.1,0.])
    ledge=trimesh.creation.box([4.,.65,6.]);ledge.apply_translation([2.,.325,0.])
    if gap:ledge.apply_translation([2.,0.,0.])
    parts=[floor,ledge]
    if roof:
        ceiling=trimesh.creation.box([8.,.2,6.]);ceiling.apply_translation([0.,2.15,0.]);parts.append(ceiling)
    return trimesh.util.concatenate(parts)


class LedgeChecks(TestCase):
    def test_cancellation_before_first_cursor_commit_marks_new_connection_dirty(self):
        atlas=NavigationMap.__new__(NavigationMap)
        atlas.ledges=LedgeLayer();atlas.dirty=False
        atlas.boundaries=Mock();atlas.geometry=Mock()
        action=ledges.propose(scene_for(fixture()),[-.7,0,0],[.7,.65,0],vars(AgentShape()))
        link=Connection(0,1,action)
        def interrupted(*args,**kwargs):
            atlas.ledges.connections.append(link)
            raise InterruptedError('first launch interrupted')
        with patch.object(atlas.ledges,'prepare',side_effect=interrupted):
            with self.assertRaisesRegex(InterruptedError,'first launch'):
                atlas.prepare_climbs(Mock(),[],10.)
        self.assertEqual(atlas.ledges.cursor,0)
        self.assertFalse(atlas.ledges.completed)
        self.assertTrue(atlas.dirty)
        self.assertEqual(LedgeLayer(atlas.ledges.document()).connections,[link])

    def test_interrupted_first_launch_persists_completed_links_and_replays_without_duplicates(self):
        mesh=fixture()
        with TemporaryDirectory() as temporary:
            base=Path(temporary);directory=base/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-7,-1,-4],[5,4,4]]),
                         'fixture',('short-ledge',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                atlas=NavigationMap(nav,SearchLimits(),base/'cache')
                propose=ledges.propose
                def interrupt_after_link(*args,**kwargs):
                    if atlas.ledges.connections:
                        raise InterruptedError('cancelled inside launch')
                    return propose(*args,**kwargs)
                with patch('mygi.movement.ledges.propose',side_effect=interrupt_after_link):
                    with self.assertRaisesRegex(InterruptedError,'inside launch'):
                        atlas.prepare_climbs(nav,[],10.)
                self.assertTrue(atlas.ledges.connections)
                self.assertTrue(atlas.dirty)
                self.assertIsNone(atlas.ledges.work)
                saved=tuple(atlas.ledges.connections)
                atlas.flush()
                restored=NavigationMap(nav,SearchLimits(),base/'cache')
                self.assertEqual(tuple(restored.ledges.connections),saved)
                self.assertTrue(restored.prepare_climbs(nav,[],10.)['ledges_completed'])
                keys=[(c.source,c.target,c.action.points) for c in restored.ledges.connections]
                self.assertEqual(len(keys),len(set(keys)))

    def test_execution_holds_forward_then_jumps_once_and_verifies_destination_floor(self):
        for supported_y in (0.,.65):
            with self.subTest(supported_y=supported_y):
                clock=[10.];held=set()
                class Stream:
                    index=0
                    def __init__(self):self.closed=self
                    def wait(self,seconds):clock[0]+=.2;self.index+=1
                    @property
                    def pose(self):
                        return state(x=.8 if self.index>=3 else -.7,z=0.,heading=0.,
                            captured=clock[0],frame=self.index,position_reason=None,heading_reason=None,
                            motion='unknown',progress=Progress(False,.2,pixels=0.,features=30))
                class Motion:
                    def __init__(self,*a,**kw):self.down=False;self.segments=[]
                    def __enter__(self):return self
                    def renew(self,keys,*args):self.down=True;held.update(keys)
                    def keys_at(self,*a):return ('W',) if self.down else ()
                    def stop(self,*a):self.down=False;held.clear()
                    def __exit__(self,*a):self.stop()
                stream=Stream();keyboard=Mock()
                keyboard.press.side_effect=lambda key:self.assertIn('W',held)
                nav=Mock();nav.support_layers.return_value=[0.,.65]
                nav.follow_ground.return_value=SimpleNamespace(xyz=(.8,supported_y,0.))
                nav.route.return_value=SimpleNamespace(status='complete' if supported_y else 'blocked')
                session=SimpleNamespace(observations=stream,keyboard=keyboard,mouse=Mock(),guard=lambda:None)
                action=ledges.propose(scene_for(fixture()),[-.7,0,0],[.7,.65,0],vars(AgentShape()))
                motion_profile=replace(profile(),jump_rise_lower=.8)
                budget,_=action_budget(action,motion_profile)
                with patch('mygi.movement.traversal.GroundWalker'), \
                     patch('mygi.movement.traversal.KeyMotion',Motion), \
                     patch('mygi.movement.traversal.perf_counter',lambda:clock[0]):
                    controller=TraversalController(session,nav,Mock(),load_settings(),motion_profile)
                    controller.walker.fresh.return_value=stream.pose
                    if supported_y==0.:
                        with self.assertRaisesRegex(RuntimeError,'destination floor'):
                            controller.execute(action,budget,100.)
                    else:
                        self.assertEqual(controller.execute(action,budget,100.),(.8,.65,0.))
                keyboard.press.assert_called_once_with('SPACE')
                keyboard.release.assert_called_once_with('SPACE')
                self.assertFalse(held)

    def test_short_ledge_has_real_jump_phases_and_no_climbing_stamina(self):
        mesh=fixture();scene=scene_for(mesh)
        action=ledges.propose(scene,[-.7,0,0],[.7,.65,0],vars(AgentShape()))
        self.assertIsNotNone(action)
        validate_action(action)
        validate_execution(action)
        self.assertEqual(tuple(p.kind for p in action.phases),('jump','land'))
        budget,errors=action_budget(action,replace(profile(),jump_rise_lower=.8))
        self.assertFalse(errors);self.assertEqual(budget.stamina_required,0.)
        self.assertFalse(action_budget(action,profile())[1])
        self.assertIn('short ledge jump bound unavailable',
                      action_budget(action,replace(profile(),jump_rise_lower=None))[1])
        self.assertIn('short ledge exceeds evidenced jump rise',
                      action_budget(action,replace(profile(),jump_rise_lower=.5))[1])
        progress=action_progress(action)
        self.assertFalse(progress.observe('grounded',True,[.7,0],attachment_jump=False))
        self.assertFalse(progress.observe('grounded',True,[.2,0],attachment_jump=True))
        self.assertTrue(progress.observe('grounded',True,[.8,0],attachment_jump=True))
        self.assertTrue(progress.landing_candidate)

    def test_overhang_and_empty_gap_are_not_short_ledge_connections(self):
        for mesh in (fixture(roof=True),fixture(gap=True)):
            action=ledges.propose(scene_for(mesh),[-.7,0,0],[.7,.65,0],vars(AgentShape()))
            self.assertIsNone(action)

    def test_native_preparation_new_endpoints_and_disk_reload_share_short_ledge(self):
        mesh=fixture()
        with TemporaryDirectory() as temporary:
            base=Path(temporary);directory=base/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-7,-1,-4],[5,4,4]]),
                         'fixture',('short-ledge',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                self.assertNotEqual(nav.route([-3,0,0],[2,.65,0]).status,'complete')
                atlas=NavigationMap(nav,SearchLimits(),base/'cache')
                report=atlas.prepare_climbs(nav,[],10.)
                self.assertTrue(report['ledges_completed'])
                self.assertGreater(report['ledge_connections'],0)
                self.assertNotEqual(nav.route([-.85,.1,.05],[.95,.7,.05],
                    horizontal_tolerance=.25,vertical_tolerance=.1).status,'complete')
                atlas.flush()
                restored=NavigationMap(nav,SearchLimits(),base/'cache')
                with patch('mygi.movement.ledges.propose',side_effect=AssertionError('Repeated bake')):
                    route=plan_combined(nav,[-4,0,1],[2,.65,1],('walk','climb'),navigation_map=restored)
                self.assertEqual(route.status,'conditional')
                self.assertTrue(any(ledges.matches(s) for s in route.segments))
                self.assertGreater(route.search['climb_cache_hits'],0)

    def test_cold_online_query_discovers_the_same_short_step_without_a_bake(self):
        mesh=fixture()
        with TemporaryDirectory() as temporary:
            directory=Path(temporary)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-7,-1,-4],[5,4,4]]),
                'fixture',('online-short-step',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                atlas=NavigationMap(nav,SearchLimits())
                self.assertFalse(atlas.ledges.connections)
                route=plan_combined(nav,[-3,0,0],[2,.65,0],('walk','climb'),
                    limits=SearchLimits(seconds=5.),navigation_map=atlas)
                self.assertEqual(route.status,'conditional')
                self.assertTrue(any(ledges.matches(s) for s in route.segments))
                self.assertTrue(atlas.ledges.connections)
