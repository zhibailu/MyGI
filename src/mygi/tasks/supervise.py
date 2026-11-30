"""Visually supervised traversal; operator judgments remain separate from navigation."""
from dataclasses import dataclass, asdict
from math import hypot, isfinite
from threading import RLock
from time import perf_counter

from mygi.control.sustained import ForwardMotion


@dataclass(frozen=True)
class SupervisedRequest:
    expected_xz: tuple[float, float]
    expected_heading: float
    objective: str
    max_seconds: float = 120.
    max_displacement: float = 12.


@dataclass(frozen=True)
class VisualDecision:
    action: str
    frame: int
    note: str
    dx: int = 0
    dy: int = 0


class Supervision:
    """One run's mailbox and short visual permission, independent of page heartbeat."""
    visual_lease = 8.
    decision_max_age = 30.

    def __init__(self):
        self.lock = RLock()
        self.delivered = {}
        self.last_decision_frame = 0
        self.pending = None
        self.state = 'preparing'
        self.until = 0.

    def deliver(self, frame):
        with self.lock:
            self.delivered[frame.sequence] = frame.captured
            self.delivered = dict(list(self.delivered.items())[-16:])

    def submit(self, decision):
        if decision.action not in {'forward', 'sprint', 'pause', 'camera', 'jump', 'dash', 'reached', 'not_reached'}:
            raise ValueError('Unknown supervised action')
        if not decision.note.strip() or abs(decision.dx) > 600 or abs(decision.dy) > 400:
            raise ValueError('A visual observation and bounded camera movement are required')
        if decision.action != 'camera' and (decision.dx or decision.dy):
            raise ValueError('Camera displacement only belongs to camera actions')
        with self.lock:
            if self.state in {'preparing', 'finished'}:
                raise ValueError('Supervised task is not accepting decisions')
            if self.pending is not None:
                raise ValueError('Previous visual decision has not been consumed')
            if decision.action != 'pause':
                captured = self.delivered.get(decision.frame)
                if (captured is None or perf_counter()-captured > self.decision_max_age or
                        decision.frame <= self.last_decision_frame):
                    raise ValueError('Refresh and inspect a new supervision frame before acting')
                self.last_decision_frame = decision.frame
            self.pending = decision

    def take(self):
        with self.lock:
            decision, self.pending = self.pending, None
            return decision

    def update(self, state, until=0.):
        with self.lock:
            self.state, self.until = state, until

    def snapshot(self):
        with self.lock:
            return dict(state=self.state, forward_seconds_left=max(0., self.until-perf_counter()),
                        last_decision_frame=self.last_decision_frame)


class SupervisedTask:
    def __init__(self, settings):
        self.settings = settings

    def validate(self, request):
        if (len(request.expected_xz) != 2 or
                not all(isfinite(v) for v in (*request.expected_xz, request.expected_heading,
                                              request.max_seconds, request.max_displacement)) or
                not 1 <= request.max_seconds <= 180 or not 1 <= request.max_displacement <= 100 or
                not 1 <= len(request.objective.strip()) <= 300):
            raise ValueError('Invalid supervised traversal request')

    def execute(self, request, session, record, supervision):
        self.validate(request)
        observations = session.observations

        def check(pose, *, heading=True):
            session.guard()
            if pose is None:
                raise RuntimeError('Supervised character state unavailable')
            pose.require(perf_counter(),self.settings.observation_max_age,heading=heading)
            if hypot(pose.x-request.expected_xz[0], pose.z-request.expected_xz[1]) > request.max_displacement:
                raise RuntimeError('Supervised traversal left the reviewed local area')
            return pose

        deadline = perf_counter()+8
        after = 0.
        while True:
            session.guard()
            pose = observations.wait_pose(after, timeout=max(.01, deadline-perf_counter()))
            if perf_counter()-pose.captured <= self.settings.observation_max_age:
                initial = check(pose, heading=False)
                break
            after = pose.captured
            if perf_counter() >= deadline:
                raise RuntimeError('Fresh initial localization unavailable')
        if hypot(initial.x-request.expected_xz[0], initial.z-request.expected_xz[1]) > 1.:
            raise RuntimeError('Player changed since visual review')
        # No movement is authorized by this request. The first command must
        # reference a fresh delivered frame after focus/actor selection, so an
        # idle-camera change before that review cannot invalidate the run.
        selected = perf_counter()
        try:
            session.keyboard.press('1')
            observations.closed.wait(.08)
        finally:
            session.keyboard.release('1')
            record.event('input_segment', start=selected, end=perf_counter(), keys=['1'], reason='select_actor')
        check(observations.wait_pose(perf_counter()+.35), heading=False)
        record.event('supervision_started', objective=request.objective, actor='traveler-slot-1',
                     scene_route_used=False, y_measured=False)
        motion = ForwardMotion(session.keyboard, session.guard, max_blind_seconds=self.settings.movement_lease)
        until, result = 0., None
        forward_keys = ('W',)
        deadline = perf_counter()+request.max_seconds
        supervision.update('paused')
        try:
            with motion:
                while perf_counter() < deadline:
                    session.guard()
                    decision = supervision.take()
                    if decision:
                        record.event('visual_decision', **asdict(decision), authority='operator_visual_review')
                        if decision.action in {'forward', 'sprint'}:
                            check(observations.pose)
                            forward_keys = ('W','SHIFT') if decision.action == 'sprint' else ('W',)
                            until = perf_counter()+supervision.visual_lease
                            supervision.update(decision.action, until)
                        else:
                            motion.stop(decision.action)
                            until = 0.
                            supervision.update('paused')
                            if decision.action in {'reached', 'not_reached'}:
                                result = decision
                                break
                            if decision.action == 'camera':
                                check(observations.pose, heading=False)
                                delivery = session.mouse.move_relative(decision.dx, decision.dy)
                                record.event('camera_input', frame=decision.frame, **delivery)
                            elif decision.action in {'jump', 'dash'}:
                                check(observations.pose)
                                started = perf_counter()
                                keys = ('SPACE',) if decision.action == 'jump' else ('W', 'SHIFT')
                                try:
                                    for key in keys:
                                        session.keyboard.press(key)
                                    observations.closed.wait(.08)
                                finally:
                                    session.keyboard.release_all()
                                    record.event('input_segment', start=started, end=perf_counter(),
                                                 keys=list(keys), reason='visual_'+decision.action)
                    if until:
                        check(observations.pose)
                        if perf_counter() < until:
                            motion.renew(forward_keys, min(self.settings.movement_lease, until-perf_counter()))
                        else:
                            motion.stop('visual_permission_expired')
                            until = 0.
                            supervision.update('paused')
                            record.event('supervision_paused', reason='visual_permission_expired')
                    observations.closed.wait(.02)
                motion.stop('supervision_complete' if result else 'protection_timeout')
            if result is None:
                raise RuntimeError('Supervised traversal timed out without an outcome judgment')
            record.event('supervision_result', outcome=result.action, note=result.note, frame=result.frame,
                         authority='operator_visual_review', automatic_arrival_confirmed=False,
                         y_measured=False, parameters_promoted=False,
                         held_seconds=sum(s['end']-s['start'] for s in motion.segments))
            until = perf_counter()+1.
            while perf_counter() < until:
                session.guard()
                observations.closed.wait(.02)
        finally:
            for segment in motion.segments:
                record.event('input_segment', **segment)
