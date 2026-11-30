"""Execute a collision-checked action; HUD posture alone never proves progress."""
from math import hypot
from dataclasses import asdict
from time import perf_counter

import numpy as np

from mygi.control.sustained import KeyMotion
from mygi.movement.walking import GroundWalker, WalkingSettings
from mygi.world.heading import bearing
from mygi.movement.resources import stamina_checkpoint
from .capabilities import validate_execution, action_progress
from . import gliding


class TraversalController:
    def __init__(self, session, nav, record, settings, profile):
        self.session, self.nav, self.record, self.settings = session, nav, record, settings
        self.profile = profile
        self.obs = session.observations
        self.walker = GroundWalker(self.obs, session.keyboard, session.mouse, session.guard, record,
                                   WalkingSettings(observation_max_age=settings.observation_max_age))

    def pose(self, pose=None, *, position=True, heading=None, stamina=False):
        self.session.guard()
        if pose is None: pose = self.obs.pose
        if pose is None:
            raise RuntimeError('Action requires fresh gameplay localization')
        pose.require(perf_counter(),self.settings.observation_max_age,position=position,
                     heading=pose.motion != 'climbing' if heading is None else heading,stamina=stamina)
        return pose

    def execute(self, segment, budget, deadline):
        validate_execution(segment)
        climb = action_progress(segment) if segment.mode == 'climb' else None
        if budget is None:
            raise ValueError('Action has no accepted resource/time budget')
        start, goal = np.array(segment.points[0]), np.array(segment.points[-1])
        initial = self.pose()
        if initial.motion in ('climbing', 'gliding') or hypot(initial.x-start[0], initial.z-start[2]) > 1.5:
            raise RuntimeError('Action approach does not match the previewed route')
        self.checkpoint(budget, deadline)
        # Recovery and post-walk settling precede alignment. A pose captured
        # before the last walking input has settled is not the approach origin.
        initial = self.walker.fresh(perf_counter()+.25)
        if hypot(initial.x-start[0], initial.z-start[2]) > 1.5:
            raise RuntimeError('Settled action approach left the previewed route')
        direction = next((p for p in segment.points[1:] if
                          hypot(p[0]-start[0], p[2]-start[2]) > .15), segment.points[-1])
        approach_from = [initial.x, initial.z]
        # Wall attachment faces the contact plane, not a point whose separation
        # is smaller than localization uncertainty and can reverse direction.
        approach_to = (np.asarray(approach_from)+climb.attachment_direction[[0,2]]).tolist() if climb else [direction[0], direction[2]]
        self.walker.turn(bearing(approach_from, approach_to))
        self.record.event('action_alignment', actual_xz=approach_from,
                          target_xz=approach_to, model_start=start.tolist())
        last_sequence = -1
        wall_response = None
        moved = deployed = gliding_seen = False
        attachment_jump = False
        blocked_since = settled_since = None
        last_progress_at = perf_counter()
        active_deadline = min(deadline, last_progress_at+budget.max_seconds)
        motion = KeyMotion(self.session.keyboard, self.session.guard,
                               max_blind_seconds=self.settings.movement_lease)
        try:
            with motion:
                while perf_counter() < active_deadline:
                    pose = self.pose()
                    actual = np.array([pose.x, pose.z])
                    near = float(np.linalg.norm(actual-goal[[0, 2]])) <= 1.5
                    if climb and climb.observe(pose.motion, near, actual, attachment_jump=attachment_jump):
                        # A new observed phase/input run starts its own stall
                        # interval; stationary approach is not stalled ascent.
                        blocked_since = None
                        self.record.event('action_phase', phase=climb.phase, frame=pose.frame,
                                          planned_points=climb.corridor, keys=climb.keys)
                    evidence = None
                    if pose.sequence != last_sequence:
                        last_sequence = pose.sequence
                        evidence = asdict(pose.progress) if pose.progress is not None else None
                        if climb and climb.phase == 'ascend':
                            response = climb.feedback.observe(actual, pose.sequence, keys=motion.keys_at(pose.captured),
                                moving=evidence['moving'] if evidence else None, position_tolerance=1.5)
                            if response:
                                wall_response = response
                                self.record.event('wall_response', **asdict(response))
                                if response.response == 'opposite_to_wall_input':
                                    motion.stop('wall_response_mismatch')
                                    raise RuntimeError('Observed movement opposes the modeled wall input')
                                if response.response == 'localization_visual_conflict':
                                    motion.stop('wall_observation_conflict')
                                    raise RuntimeError('Progress evidence and position disagree; relocalization required')
                    if climb and climb.phase == 'ascend' and wall_response is not None:
                        residual = wall_response.corridor_residual
                    else:
                        path = np.asarray(climb.corridor if climb else segment.points)[:, [0, 2]]
                        if len(path) == 1:
                            residual = float(np.linalg.norm(actual-path[0]))
                        else:
                            vectors = path[1:]-path[:-1]
                            fractions = np.clip(np.sum((actual-path[:-1])*vectors, axis=1)/
                                                np.maximum(np.sum(vectors*vectors, axis=1), 1e-9), 0, 1)
                            residual = float(np.min(np.linalg.norm(actual-(path[:-1]+fractions[:, None]*vectors), axis=1)))
                    # Attached travel is constrained by actual game contact.
                    # Centerline error is diagnostic; it is not evidence of
                    # lost contact or blocked motion. Landing uses topology.
                    if residual > 1.5 and (climb is None or climb.attaching):
                        raise RuntimeError('Action left the previewed collision-checked corridor')
                    now = perf_counter()
                    if climb and climb.attaching and motion.down and not attachment_jump:
                        # Start each wall with W already held, then jump once.
                        # HUD evidence, not this input, confirms attachment.
                        began = perf_counter()
                        try:
                            self.session.guard()
                            self.session.keyboard.press('SPACE')
                            self.obs.closed.wait(.08)
                            self.session.guard()
                        finally:
                            self.session.keyboard.release('SPACE')
                            self.record.event('input_segment', start=began, end=perf_counter(),
                                              keys=['SPACE'], reason='climb_attachment_jump')
                        attachment_jump = True
                    gliding_seen |= pose.motion == 'gliding'
                    if evidence is not None:
                        last_progress_at = now
                        moved |= evidence['moving']
                        self.record.event('action_progress', frame=pose.frame, actual_xz=actual.tolist(),
                                          mode=segment.mode, progress=evidence, motion=pose.motion,
                                          corridor_residual=residual, y_measured=pose.y_measured, measured_y=pose.y)
                        if not evidence['moving'] and motion.down:
                            blocked_since = blocked_since or now
                        elif evidence['moving']:
                            blocked_since = None
                    if motion.down and now-last_progress_at > 3:
                        motion.stop('action_unobservable')
                        self.record.event('action_unobservable', frame=pose.frame, mode=segment.mode)
                        raise RuntimeError('Action progress unavailable in live view; movement stopped')
                    if blocked_since is not None and now-blocked_since > 3:
                        motion.stop('action_blocked')
                        self.record.event('action_blocked', frame=pose.frame, actual_xz=actual.tolist(),
                                          mode=segment.mode, replanning_required=True)
                        raise RuntimeError('Action blocked in live view; stop and replan from confirmed state')
                    if segment.mode == 'glide' and not deployed:
                        # The launch lies beyond the eroded ledge. Deploy only
                        # after observed movement reaches it, never at the start.
                        if gliding.departed(segment, actual):
                            began = perf_counter()
                            try:
                                self.session.keyboard.press('SPACE')
                                self.obs.closed.wait(.08)
                                self.session.guard()
                            finally:
                                self.session.keyboard.release('SPACE')
                                self.record.event('input_segment', start=began, end=perf_counter(),
                                                  keys=['SPACE'], reason='planned_glider_deployment')
                            deployed = True
                    transitioned = climb.landing_candidate if climb else moved
                    if (climb is not None or near) and transitioned and pose.motion not in ('climbing', 'gliding'):
                        motion.stop('landing_candidate')
                        if evidence is not None:
                            settled_since = (settled_since or now) if not evidence['moving'] else None
                        if evidence is not None and settled_since is not None and now-settled_since >= .8:
                            if segment.mode == 'glide' and not (deployed and gliding_seen):
                                raise RuntimeError('Glider deployment was not observed in the action sequence')
                            layers = self.nav.support_layers(actual)
                            # The observed action transition carries a floor
                            # hypothesis. Continue the destination's connected
                            # surface rather than discarding it at an overlap.
                            support = self.nav.follow_ground(goal, actual, grounded=True,
                                                             max_distance=4., max_residual=1.5)
                            if (support.xyz is None or abs(support.xyz[1]-goal[1]) > 1. or
                                    pose.y is not None and abs(pose.y-support.xyz[1]) > 1.):
                                raise RuntimeError('Observed landing does not connect to the action destination floor')
                            # A sub-metre rise can separate two different floors.
                            # Height proximity alone must never accept the lower
                            # floor as successful completion of a short ledge.
                            connected = self.nav.route(support.xyz,goal,
                                horizontal_tolerance=.25,vertical_tolerance=.1)
                            if connected.status != 'complete':
                                raise RuntimeError('Observed landing does not connect to the action destination floor')
                            self.record.event('action_landed', frame=pose.frame, mode=segment.mode,
                                              actual_xz=actual.tolist(), model_ground_xyz=list(support.xyz),
                                              candidate_layers=layers,
                                              evidence='observed_transition_stationary_view_and_destination_topology',
                                              y_measured=pose.y_measured, measured_y=pose.y)
                            return support.xyz
                    else:
                        settled_since = None
                        motion.renew(climb.keys if climb else ('W',), self.settings.movement_lease)
                    self.obs.closed.wait(.03)
                raise TimeoutError('Action exhausted the route-specific time budget')
        finally:
            for interval in motion.segments:
                self.record.event('input_segment', **interval)

    def checkpoint(self, budget, deadline):
        if not budget.stamina_required:
            return
        pose=self.pose(position=False,heading=False,stamina=True)
        decision = stamina_checkpoint(budget.stamina_required, pose.stamina, self.profile)
        self.record.event('stamina_checkpoint', frame=pose.frame, state_sequence=pose.sequence,
                          current_fraction=decision.current_fraction, required=decision.required,
                          current=pose.stamina.current, maximum=pose.stamina.maximum,
                          usable=decision.usable, decision=decision.decision,
                          wait_seconds=decision.wait_seconds, reading_reason=pose.stamina_reason)
        if perf_counter()+decision.wait_seconds+budget.max_seconds > deadline:
            raise TimeoutError('Run has insufficient time for the checkpoint and action budget')
        if decision.wait_seconds:
            self.record.event('action_recovery', seconds=decision.wait_seconds,
                              stamina_required=budget.stamina_required)
            self.recover_stamina(min(deadline,perf_counter()+decision.wait_seconds+self.settings.observation_max_age))

    def recover_stamina(self, deadline):
        # The checkpoint selects refill once; fresh state confirms completion.
        while perf_counter() < deadline:
            pose=self.pose(position=False,heading=False)
            if pose.motion in ('climbing','gliding'):
                raise RuntimeError('Recovery requires a grounded character')
            if pose.stamina is not None and pose.stamina.is_full:
                self.record.event('stamina_recovered',state_sequence=pose.sequence,frame=pose.frame,
                                  stamina=asdict(pose.stamina))
                return
            self.obs.closed.wait(.03)
        raise TimeoutError('Full stamina was not observed within the recovery bound')
