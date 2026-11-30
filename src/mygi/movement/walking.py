"""Ground walking owns fixed legs; observation updates do not move their targets."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from mygi.navigation.ground import GroundNavigator, ground_entry, ground_support, GroundRoute
from mygi.state.types import ActorState, StateStream
from mygi.records import RunRecord
from mygi.control.sustained import ForwardMotion
from .recovery import reconnect_ground
from mygi.world.heading import bearing, angle_delta



@dataclass(frozen=True)
class WalkingSettings:
    arrival_radius: float = 1.0
    heading_tolerance: float = 1.5
    max_cross_track: float = 1.5
    mouse_degrees_per_pixel: float = .11
    observation_max_age: float = 1.0
    movement_lease: float = .7
    max_seconds: float = 180.0


class GroundWalker:
    def __init__(self, observations: StateStream, keyboard, mouse, guard,
                 record: RunRecord, settings=WalkingSettings()):
        self.observations, self.keyboard, self.mouse = observations, keyboard, mouse
        self.guard, self.record, self.settings = guard, record, settings
        self.gain = settings.mouse_degrees_per_pixel

    def fresh(self, after=0., *, require_heading=True) -> ActorState:
        deadline = perf_counter()+5.
        while perf_counter() < deadline:
            self.guard()
            pose = self.observations.wait_pose(after, timeout=max(.01,deadline-perf_counter()))
            self.guard()
            try:
                pose.require(perf_counter(),self.settings.observation_max_age,heading=require_heading)
            except RuntimeError:
                after=pose.captured
                continue
            if pose.motion == 'climbing':
                raise RuntimeError('Observed climbing requires a separately validated movement capability')
            return pose
        raise RuntimeError("Fresh position/heading unavailable after waiting stationary")

    def stationary_pose(self, after):
        """Observe from key-up immediately; motion, not a timer, confirms stopping."""
        deadline = perf_counter()+5.
        previous = self.fresh(after, require_heading=False)
        while perf_counter() < deadline:
            current = self.fresh(previous.captured, require_heading=False)
            displacement = np.hypot(current.x-previous.x, current.z-previous.z)
            if displacement <= .2:
                return current
            previous = current
        raise TimeoutError('Position did not stabilize after walking key-up')

    def heading_pose(self, after=0.):
        """Reobserve an occluded minimap cone while the character is stopped."""
        for attempt in range(9):
            pose = self.fresh(after, require_heading=False)
            if pose.heading is not None and not pose.heading_reason:
                return pose
            if attempt == 8:
                break
            self.guard()
            self.mouse.move_relative(round(45/self.gain))
            after = perf_counter()+.25
            self.record.event('camera_reobserve', frame=pose.frame, reason=pose.heading_reason)
        raise RuntimeError('Camera heading unavailable after stationary observation scan')

    def turn(self, desired: float):
        pose = self.heading_pose()
        for _ in range(8):
            error = angle_delta(desired, pose.heading)
            if abs(error) <= self.settings.heading_tolerance:
                return
            dx = int(np.clip(round(error/self.gain), -900, 900))
            self.guard()
            self.mouse.move_relative(dx)
            barrier = perf_counter()+.25
            after = self.heading_pose(barrier)
            measured_gain = angle_delta(after.heading, pose.heading)/dx
            if abs(dx) >= 150 and .02 < measured_gain < .3:
                self.gain = .3*self.gain+.7*measured_gain
            self.record.event("turn", desired=desired, before=pose.heading, after=after.heading,
                              dx=dx, gain=self.gain, frame=after.frame)
            pose = after
        raise RuntimeError("Camera alignment did not converge")

    def walk(self, nav: GroundNavigator, goal, reference_y: float, *, route: GroundRoute | None = None, support=None):
        initial = self.fresh()
        if route is None:
            pose, route = ground_entry(nav, nav, [initial.x, reference_y, initial.z], goal)
        else:
            if route.status != 'complete' or not route.points or not route.corners:
                raise ValueError('Previewed walking route is empty or incomplete')
            if support is None:
                pose = ground_support(nav, [initial.x, reference_y, initial.z])
                if np.linalg.norm(np.array(pose)-np.array(route.points[0])) > 1.5:
                    raise RuntimeError('Observed start no longer matches the previewed walking segment')
            else:
                estimate = nav.follow_ground(support, [initial.x, initial.z], grounded=True,
                                            max_distance=4., max_residual=1.5)
                if estimate.xyz is None:
                    raise RuntimeError('Incoming action support cannot continue to the observed walking start')
                pose = estimate.xyz
            connector = nav.route(pose, route.corners[min(1, len(route.corners)-1)],
                                  horizontal_tolerance=.2, vertical_tolerance=.5)
            if connector.status != 'complete' or not connector.direct_walk:
                route, connector = reconnect_ground(nav, pose, route, min(1, len(route.corners)-1))
        if route.status != "complete" or not route.corners:
            raise RuntimeError("No complete route from observed start")
        if initial.y is not None and abs(initial.y-pose[1]) > 1.:
            raise RuntimeError('Measured altitude contradicts walking start support')
        self.record.event("model_route", corners=route.corners, points=route.points, support=pose,
                          start_observed_xz=[initial.x, initial.z], reference_y=reference_y,
                          y_measured=initial.y_measured, measured_y=initial.y, grounded_assumed=True)
        self.record.event("ground_assumption", source="previous_action_model_support" if support is not None else "operator_selected_start_layer", measured=False)
        started = perf_counter()
        previous = initial
        pose = np.array(pose)
        cursor = min(1, len(route.corners)-1)
        leg_start = leg_target = None
        progress_at = started
        progress_xz = np.array([initial.x, initial.z])
        motion = ForwardMotion(self.keyboard, self.guard, max_blind_seconds=self.settings.movement_lease)
        try:
            with motion:
                last_sequence = -1
                while perf_counter()-started < self.settings.max_seconds:
                    self.guard()
                    observed = self.observations.pose
                    now = perf_counter()
                    if observed is None or now-observed.captured > self.settings.observation_max_age:
                        motion.stop("stale_observation")
                        raise RuntimeError("Localization expired during walking")
                    if observed.sequence != last_sequence:
                        if (observed.x is None or observed.z is None or observed.position_reason):
                            motion.stop("await_localization")
                            leg_start = None
                        observed = self.fresh(require_heading=False)
                        last_sequence = observed.sequence
                        xz = np.array([observed.x, observed.z])
                        estimate = nav.follow_ground(pose, xz, grounded=True,
                                                    max_distance=max(4., 6*(observed.captured-previous.captured)+1.),
                                                    max_residual=1.5)
                        if estimate.xyz is None:
                            motion.stop("ground_hypothesis_rejected")
                            raise RuntimeError("Ground support rejected: " + estimate.status)
                        if observed.y is not None and abs(observed.y-estimate.xyz[1]) > 1.:
                            motion.stop('measured_floor_mismatch')
                            raise RuntimeError('Measured altitude contradicts walking support')
                        pose = np.array(estimate.xyz)
                        distance = float(np.linalg.norm(xz-np.array(goal)[[0, 2]]))
                        self.record.event("path_observation", frame=observed.frame, actual_xz=xz.tolist(),
                                          model_ground_xyz=pose.tolist(), y_measured=observed.y_measured, measured_y=observed.y,
                                          grounded_assumed=True, goal_distance=distance)
                        if cursor == len(route.corners)-1 and distance <= self.settings.arrival_radius:
                            motion.stop("arrival_candidate")
                            stopped = perf_counter()
                            final = self.stationary_pose(stopped)
                            remaining = float(np.linalg.norm(np.array([final.x, final.z])-np.array(goal)[[0, 2]]))
                            support = nav.follow_ground(pose, [final.x, final.z], grounded=True,
                                                        max_distance=4., max_residual=1.5)
                            if (support.xyz is None or
                                    final.y is not None and abs(final.y-support.xyz[1]) > 1.):
                                raise RuntimeError("Stationary ground support rejected")
                            if remaining > self.settings.arrival_radius+.5:
                                # A stop is a new observed position, not an arrival.
                                # Rejoin the same leg from there; keep later corners.
                                self.record.event('arrival_correction', frame=final.frame,
                                                  actual_xz=[final.x,final.z],remaining=remaining)
                                pose = np.array(support.xyz)
                                previous = final
                                leg_start = None
                                continue
                            motion.finish()
                            self.record.event("arrived", actual_xz=[final.x, final.z], remaining=remaining,
                                              frame=final.frame, y_measured=final.y_measured, measured_y=final.y)
                            return support.xyz
                        if np.linalg.norm(xz-progress_xz) > .6:
                            progress_at, progress_xz = now, xz
                        elif motion.down and now-progress_at > 4.:
                            motion.stop("stalled")
                            raise RuntimeError("No observed progress; obstacle recovery needs inspection")
                        target = np.array(route.corners[cursor])
                        if cursor < len(route.corners)-1:
                            # The observed sweep must approach the corner AND permit the outgoing body path.
                            a = np.array([previous.x, previous.z]); vector = xz-a
                            t = np.clip((target[[0, 2]]-a)@vector/max(1e-9, float(vector@vector)), 0, 1)
                            near = np.linalg.norm(a+t*vector-target[[0, 2]]) <= .8
                            if leg_start is not None:
                                leg = leg_target-leg_start
                                near |= float((xz-leg_target)@leg) >= 0
                            if near:
                                outgoing = nav.route(pose, route.corners[cursor+1], horizontal_tolerance=.2,
                                                     vertical_tolerance=.5)
                                if outgoing.status == "complete" and outgoing.direct_walk:
                                    motion.stop("corner")
                                    cursor += 1
                                    leg_start = None
                                    target = np.array(route.corners[cursor])
                                elif leg_start is not None:
                                    # Localization/heading error can miss the
                                    # corner sideways. Correct P -> B before
                                    # walking past B into the boundary ahead.
                                    v = leg_target-leg_start
                                    side = abs(float(np.cross(np.append(xz-leg_start,0),
                                        np.append(v,0))[2]))/max(.01,np.linalg.norm(v))
                                    if side > .4:
                                        motion.stop("corner_approach_correction")
                                        leg_start = None
                        if leg_start is not None:
                            v = leg_target-leg_start
                            residual = abs(float(np.cross(np.append(xz-leg_start, 0), np.append(v, 0))[2]))/max(.01, np.linalg.norm(v))
                            passed = float((xz-leg_target)@v) >= 0
                            if residual > self.settings.max_cross_track or passed:
                                motion.stop("passed_target" if passed else "cross_track")
                                leg_start = None
                        if leg_start is None:
                            motion.stop("align")
                            connection = nav.route(pose, target, horizontal_tolerance=.2, vertical_tolerance=.5)
                            if connection.status != "complete" or not connection.direct_walk:
                                route, connection = reconnect_ground(nav, pose, route, cursor)
                                self.record.event('local_reconnection', frame=observed.frame,
                                                  corners=connection.corners, remaining_corners=route.corners[cursor:])
                                target = np.array(route.corners[cursor])
                            leg_start, leg_target = xz.copy(), target[[0, 2]].copy()
                            self.turn(bearing(leg_start, leg_target))
                            progress_at = perf_counter()
                        previous = observed
                    # Renew a continuous key hold. No per-frame tiny-distance press/release budget.
                    motion.advance(self.settings.movement_lease)
                    self.observations.closed.wait(.03)
                else:
                    raise TimeoutError("Navigation task exceeded its duration limit")
        finally:
            for segment in motion.segments:
                self.record.event("input_segment", **segment)
