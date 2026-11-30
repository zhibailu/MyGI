"""Replay measured positions through the current walker; no game adapters."""
from state_fixture import state, Progress
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mygi.movement.walking import GroundWalker
from mygi.navigation.ground import GroundRoute, SurfaceEstimate
from mygi.errors import Cancelled


class WalkingChecks(unittest.TestCase):
    def test_stop_observation_starts_at_key_up_and_tracks_motion_until_stable(self):
        walker = GroundWalker(Mock(),Mock(),Mock(),lambda:None,Mock())
        first = state(frame=1,captured=10.01,x=9.5,z=0.)
        moving = state(frame=2,captured=10.12,x=10.1,z=0.)
        stopped = state(frame=3,captured=10.23,x=10.15,z=0.)
        walker.fresh = Mock(side_effect=[first,moving,stopped])
        with patch('mygi.movement.walking.perf_counter',return_value=10.):
            self.assertIs(walker.stationary_pose(10.),stopped)
        self.assertEqual([call.args[0] for call in walker.fresh.call_args_list],
                         [10.,10.01,10.12])
        self.assertTrue(all(call.kwargs == {'require_heading':False}
                            for call in walker.fresh.call_args_list))

    def test_stationary_heading_scan_requires_a_new_measured_heading(self):
        mouse, keyboard, record = Mock(), Mock(), Mock()
        walker = GroundWalker(Mock(),keyboard,mouse,lambda:None,record)
        good = SimpleNamespace(heading=80.,heading_reason=None,frame=2)
        walker.fresh = Mock(side_effect=[SimpleNamespace(heading=None,
            heading_reason='camera_sector_edges_missing',frame=1),good])
        self.assertIs(walker.heading_pose(),good)
        mouse.move_relative.assert_called_once()
        keyboard.press.assert_not_called()

    def replay(self, positions, corners, *, failure=None, incoming_support=None, lose_heading=False, settle_advance=False):
        clock=[10.]; events=[]; targets=[]; turns=[]
        class Observations:
            def __init__(self):
                self.index=0; self.closed=self
            @property
            def pose(self):
                x,z=positions[min(self.index,len(positions)-1)]
                missing=lose_heading and self.index>1
                return state(frame=self.index+1,captured=clock[0],x=x,z=z,heading=None if missing else 0.,
                    motion='walking',position_reason=None,heading_reason='camera_sector_edges_missing' if missing else None)
            def wait(self, seconds):
                clock[0]+=.2; self.index+=1
                if self.index>50: raise AssertionError('Walk failed to terminate')
            def wait_pose(self, after, *, timeout=1.):
                if settle_advance and after >= clock[0]: self.index += 1
                clock[0]=max(clock[0],after+.01)
                return self.pose
        obs=Observations()
        record=SimpleNamespace(event=lambda kind,**data:events.append(dict(kind=kind,**data)))
        class Walker(GroundWalker):
            def turn(self, desired): turns.append(desired)
        class Surface:
            def follow_ground(self,previous,xz,**kwargs):
                return SurfaceEstimate('ground_surface_estimate',(xz[0],previous[1],xz[1]))
            def route(self,start,target,**kwargs):
                targets.append(tuple(target))
                return GroundRoute('complete',(tuple(start),tuple(target)),0.,length=1.,direct_walk=True)
        class Motion:
            def __init__(self,*args,**kwargs): self.down=False;self.segments=[];self.renewals=0
            def __enter__(self): return self
            def advance(self,*args):
                self.down=True;self.renewals+=1
                if failure and obs.index>=2: raise Cancelled(failure)
            def stop(self,reason):
                if self.down:self.segments.append(dict(start=10.,end=clock[0],keys=['W'],reason=reason))
                self.down=False
            def finish(self):self.stop('arrived')
            def __exit__(self,*args):self.stop('exit')
        route=GroundRoute('complete',tuple(corners),0.,length=30.,corners=tuple(corners))
        walker=Walker(obs,object(),object(),lambda:None,record)
        with patch('mygi.movement.walking.ground_entry',return_value=(corners[0],route)), \
             patch('mygi.movement.walking.ForwardMotion',Motion), \
             patch('mygi.movement.walking.perf_counter',lambda:clock[0]):
            if failure:
                with self.assertRaisesRegex(Cancelled,failure):walker.walk(Surface(),corners[-1],0.)
            else:walker.walk(Surface(),corners[-1],0.,route=route if incoming_support else None,support=incoming_support)
        return events,targets,turns

    def test_straight_leg_has_one_alignment_and_records_stationary_arrival(self):
        events,targets,turns=self.replay([(0,0),(2,0),(4,0),(6,0),(8,0),(9.5,0)],[(0,0,0),(10,0,0)])
        self.assertEqual(len(turns),1)
        self.assertEqual([e['kind'] for e in events].count('arrived'),1)
        segments=[e for e in events if e['kind']=='input_segment']
        self.assertEqual(len(segments),1)
        self.assertTrue(all(not e['y_measured'] for e in events if e['kind']=='path_observation'))

    def test_stop_drift_realigns_same_leg_instead_of_aborting_route(self):
        events,targets,turns=self.replay([(0,0),(8,0),(9.5,0),(11.7,0),(11.7,0),(10.2,0),(10.2,0)],
            [(0,0,0),(10,0,0)],settle_advance=True)
        corrections=[e for e in events if e['kind']=='arrival_correction']
        self.assertEqual(len(corrections),1)
        self.assertAlmostEqual(corrections[0]['remaining'],1.7)
        self.assertEqual(len(turns),2)
        self.assertTrue(any(e['kind']=='arrived' for e in events))
        self.assertTrue(all(target == (10,0,0) for target in targets))

    def test_incoming_landing_support_reconnects_off_center_without_resetting_layer(self):
        events,_,_=self.replay([(2.5,0),(4,0),(6,0),(8,0),(9.5,0)],
            [(0,4,0),(10,4,0)],incoming_support=(2.5,4,0))
        self.assertTrue(any(e['kind']=='arrived' for e in events))
        self.assertTrue(all(e['model_ground_xyz'][1]==4 for e in events if e['kind']=='path_observation'))
        self.assertEqual(next(e for e in events if e['kind']=='ground_assumption')['source'],
                         'previous_action_model_support')

    def test_aligned_leg_and_stationary_arrival_need_position_without_visible_heading(self):
        events,_,turns=self.replay([(0,0),(2,0),(4,0),(6,0),(8,0),(9.5,0)],
            [(0,0,0),(10,0,0)],lose_heading=True)
        self.assertEqual(len(turns),1)
        self.assertTrue(any(e['kind']=='arrived' for e in events))

    def test_near_goal_cannot_skip_remaining_corners(self):
        events,targets,turns=self.replay([(19.5,10),(15,5),(10,.1),(10,4),(10,9.5),(14,10),(19.5,10)],
            [(19.5,0,10),(10,0,0),(10,0,10),(20,0,10)])
        self.assertEqual(len(turns),3)
        self.assertIn((10,0,0),targets)
        arrival=next(e for e in events if e['kind']=='arrived')
        self.assertGreater(arrival['frame'],1)

    def test_passing_goal_sideways_stops_and_realigns_instead_of_walking_away(self):
        events,_,turns=self.replay([(0,0),(8,1.1),(10.2,1.1),(10,.3)],[(0,0,0),(10,0,0)])
        self.assertEqual(len(turns),2)
        self.assertTrue(any(e.get('reason')=='passed_target' for e in events if e['kind']=='input_segment'))
        self.assertTrue(any(e['kind']=='arrived' for e in events))

    def test_passed_corner_advances_when_outgoing_body_path_is_clear(self):
        events,targets,turns=self.replay([(0,0),(8,1.1),(10.2,1.1),(10,5),(10,9.5)],
            [(0,0,0),(10,0,0),(10,0,10)])
        self.assertEqual(len(turns),2)
        self.assertIn((10,0,10),targets)
        self.assertTrue(any(e['kind']=='arrived' for e in events))

    def test_cancelled_walk_keeps_held_key_evidence(self):
        events,_,_=self.replay([(0,0),(2,0),(4,0)],[(0,0,0),(10,0,0)],failure='operator stop')
        segments=[e for e in events if e['kind']=='input_segment']
        self.assertTrue(segments)
        self.assertEqual(segments[-1]['reason'],'exit')
        self.assertFalse(any(e['kind']=='arrived' for e in events))


if __name__=='__main__': unittest.main()
