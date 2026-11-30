"""Short, supervised input measurements, separate from scene route execution."""
from dataclasses import dataclass
from math import hypot, isfinite
from time import perf_counter

from mygi.control.sustained import ForwardMotion
from mygi.world.heading import angle_delta


@dataclass(frozen=True)
class CalibrationRequest:
    expected_xz: tuple[float, float]
    expected_heading: float
    seconds: float = .7
    purpose: str = 'baseline'


class CalibrationTask:
    def __init__(self, settings):
        self.settings = settings

    def validate(self, request):
        if (len(request.expected_xz) != 2 or
                not all(isfinite(v) for v in (*request.expected_xz, request.expected_heading, request.seconds)) or
                not .2 <= request.seconds <= 2. or request.purpose not in {'baseline', 'drop', 'climb'}):
            raise ValueError('Invalid supervised calibration request')

    def execute(self, request, session, record):
        self.validate(request)
        observations = session.observations

        def fresh(after=0.):
            deadline = perf_counter()+8
            while perf_counter() < deadline:
                session.guard()
                pose = observations.wait_pose(after, timeout=max(.01, deadline-perf_counter()))
                session.guard()
                if perf_counter()-pose.captured > self.settings.observation_max_age:
                    # Cold localization can finish on an old frame; wait for the
                    # next capture before any input, never during a W hold.
                    after = max(after, pose.captured)
                    continue
                check_pose(pose)
                return pose
            raise RuntimeError('Fresh calibration localization unavailable')

        def check_pose(pose):
            if pose is None:
                raise RuntimeError('Calibration state unavailable')
            pose.require(perf_counter(),self.settings.observation_max_age,heading=True)

        initial = fresh()
        if hypot(initial.x-request.expected_xz[0], initial.z-request.expected_xz[1]) > 1.:
            raise RuntimeError('Player moved from the visually reviewed calibration position')
        if abs(angle_delta(initial.heading, request.expected_heading)) > 8.:
            raise RuntimeError('Camera changed from the visually reviewed direction')
        if initial.motion == 'climbing':
            raise RuntimeError('Calibration must start from a visually reviewed standing position')
        record.event('calibration_preflight', purpose=request.purpose, actor='traveler-slot-1',
                     frame=initial.frame, actual_xz=[initial.x, initial.z], heading=initial.heading,
                     scene_route_used=False, y_measured=False, ground_state='operator_visual_review')
        # Character selection is explicit; delivery alone does not prove identity.
        session.guard()
        selected = perf_counter()
        try:
            session.keyboard.press('1')
            observations.closed.wait(.08)
            session.guard()
        finally:
            session.keyboard.release('1')
            record.event('input_segment', start=selected, end=perf_counter(), keys=['1'], reason='select_actor')
        initial = fresh(perf_counter()+.35)
        if hypot(initial.x-request.expected_xz[0], initial.z-request.expected_xz[1]) > 1.:
            raise RuntimeError('Player moved during actor selection')
        if abs(angle_delta(initial.heading, request.expected_heading)) > 8.:
            raise RuntimeError('Camera changed during actor selection')
        if initial.motion == 'climbing':
            raise RuntimeError('Player started climbing during actor selection')
        samples, last_sequence = [], -1
        motion = ForwardMotion(session.keyboard, session.guard, max_blind_seconds=self.settings.movement_lease)
        try:
            with motion:
                deadline = perf_counter()+request.seconds
                while perf_counter() < deadline:
                    session.guard()
                    pose = observations.pose
                    check_pose(pose)
                    if abs(angle_delta(pose.heading, initial.heading)) > 15.:
                        raise RuntimeError('Calibration camera changed during forward measurement')
                    if hypot(pose.x-initial.x, pose.z-initial.z) > 6.:
                        raise RuntimeError('Calibration exceeded the reviewed displacement window')
                    if pose.sequence != last_sequence:
                        last_sequence = pose.sequence
                        sample = dict(state_sequence=pose.sequence, frame=pose.frame, actual_xz=[pose.x, pose.z], heading=pose.heading,
                                      age_ms=(perf_counter()-pose.captured)*1000, motion=pose.motion)
                        samples.append(sample)
                        record.event('calibration_observation', **sample)
                    motion.advance(min(self.settings.movement_lease, max(0., deadline-perf_counter())))
                    observations.closed.wait(.02)
                motion.stop('measurement_window_complete')
        finally:
            for segment in motion.segments:
                record.event('input_segment', **segment)
        stopped = perf_counter()
        final = fresh(stopped+.7)
        displacement = hypot(final.x-initial.x, final.z-initial.z)
        held_seconds = sum(s['end']-s['start'] for s in motion.segments)
        record.event('calibration_result', purpose=request.purpose, actor='traveler-slot-1',
                     start_frame=initial.frame, end_frame=final.frame,
                     start_xz=[initial.x, initial.z], end_xz=[final.x, final.z],
                     displacement_xz=displacement, held_seconds=held_seconds,
                     input_segments=len(motion.segments), observations=len(samples),
                     max_observation_age_ms=max((s['age_ms'] for s in samples), default=None),
                     motion_candidates=sorted({s['motion'] for s in samples}),
                     verdict='needs_visual_review', landing_confirmed=False, y_measured=False,
                     parameters_promoted=False)
        # Preserve a final standing-view window for replay; no additional input.
        until = perf_counter()+1.
        while perf_counter() < until:
            session.guard()
            observations.closed.wait(.03)
