"""Short ledge clearance and observed jump/landing, separate from wall motion.

This is a conditional upright-body clearance envelope, not recovered jump
physics. It requires a solid riser; it never turns two nearby floors over a
hole into a jump link. The planned rise remains an explicit requirement.
"""
from math import ceil, isfinite
import numpy as np

from .types import ActionPhase, ActionSegment
from .jumping import JUMP_HEIGHT_METRES
from mygi.world.body import excluded_path, swept_body_clear

PHASES = ('jump', 'land')
REVISION = 'supported-short-boundaries-3-jump-1m'


def boundary_reach(profile):
    """Both raster-eroded floor margins plus one cell on either side."""
    cell = profile['cellSize']
    return 2*(ceil(profile['radius']/cell)*cell+cell)+1e-6


def matches(segment):
    return tuple(p.kind for p in segment.phases) == PHASES


def propose(scene, start, goal, profile, exclusions=()):
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    radius, height = profile['radius'], profile['height']
    delta = goal-start
    gap = float(np.linalg.norm(delta[[0, 2]]))
    # User-selected jump height; body clearance is checked independently.
    if not profile['maxClimb'] < delta[1] <= JUMP_HEIGHT_METRES:
        return None
    if not 0 < gap <= boundary_reach(profile):
        return None
    direction = delta[[0, 2]]/gap
    a, b = start.copy(), goal.copy()
    a[1] = b[1] = (start[1]+goal[1])/2
    hits = scene.segments([a], [b])[0]
    # A real opposing riser distinguishes stepping onto a ledge from jumping
    # across unsupported space. Its top is then checked with the full body.
    if not hits or np.dot(np.asarray(hits[0].normal)[[0, 2]], direction) >= -.5:
        return None
    lifted = start.copy(); lifted[1] = goal[1]
    points = np.array([start, lifted, goal])
    if (excluded_path(points, exclusions, radius, height) or
            not swept_body_clear(scene, points, radius, height)):
        return None
    points = tuple(map(tuple, points))
    return ActionSegment('climb', points, points,
        float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
        ('Short ledge jump rise and clearance envelope require game verification',),
        dict(height_change=float(delta[1]), horizontal_distance=gap,
             required_jump_rise=float(delta[1]), body_radius=radius, body_height=height),
        phases=(ActionPhase('jump', points[:2]), ActionPhase('land', points[1:])))


def validate(segment):
    if not matches(segment):
        raise ValueError('Short ledge requires jump / land phases')
    for phase in segment.phases:
        if len(phase.points) < 2 or phase.keys != ('W',) or phase.inputs or phase.normals:
            raise ValueError('Short ledge requires a forward jump and landing')
        if any(len(p) != 3 or not all(map(isfinite, p)) for p in phase.points):
            raise ValueError('Short ledge needs finite trajectory points')
    a, b = segment.phases
    if (a.points[0] != segment.points[0] or b.points[-1] != segment.points[-1]
            or a.points[-1] != b.points[0] or a.points[-1][1] <= a.points[0][1]):
        raise ValueError('Short ledge phases are discontinuous or nonascending')


def budget(segment, profile):
    validate(segment)
    # A grounded jump does not spend climbing stamina. Timing is only a bound;
    # observed landing and destination support still decide completion.
    bound = profile.jump_rise_lower
    errors = ('short ledge jump bound unavailable',) if bound is None else (
        ('short ledge exceeds evidenced jump rise',)
        if segment.requirements['required_jump_rise'] > bound else ())
    return profile.transition_seconds_upper, 0., errors


class LedgeProgress:
    def __init__(self, segment, *, position_tolerance=1.5):
        validate(segment)
        self.segment, self.phase = segment, 'jump'
        self.position_tolerance = position_tolerance

    @property
    def attaching(self):
        return self.phase == 'jump'

    @property
    def attachment_direction(self):
        direction = np.asarray(self.segment.points[-1])-self.segment.points[0]
        direction[1] = 0.
        return direction/np.linalg.norm(direction)

    def observe(self, motion, near_landing, actual_xz=None, *, attachment_jump=False):
        if not attachment_jump or actual_xz is None or not near_landing or motion in ('climbing', 'gliding'):
            return False
        goal = np.asarray(self.segment.points[-1])[[0, 2]]
        direction = self.attachment_direction[[0, 2]]
        if self.phase == 'jump' and (np.asarray(actual_xz)-goal) @ direction >= 0:
            self.phase = 'land'
            return True
        return False

    @property
    def landing_candidate(self):
        return self.phase == 'land'

    @property
    def corridor(self):
        return self.segment.points

    @property
    def keys(self):
        return ('W',)
