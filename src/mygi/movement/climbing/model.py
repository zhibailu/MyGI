"""Wall transform recovered from CN 7.2 native motion; timing stays observable."""
import numpy as np
from math import isfinite


PHASES = ('attach', 'ascend', 'mantle')


def control_runs(phase):
    """Contiguous edge commands; point indices are shared by plan and execution."""
    inputs = phase.inputs or (phase.keys,)*max(0, len(phase.points)-1)
    runs = []
    for edge, keys in enumerate(inputs):
        if runs and keys == runs[-1][2]:
            runs[-1] = (runs[-1][0], edge+1, keys)
        else:
            runs.append((edge, edge+1, keys))
    return tuple(runs)


def control_turns_observable(phase, position_tolerance):
    """XZ endpoints must be distinguishable before changing wall input."""
    points = np.asarray(phase.points)[:, [0, 2]]
    return all(np.linalg.norm(points[end]-points[start]) > 2*position_tolerance
               for start, end, _ in control_runs(phase)[:-1])


def wall_frame(normal):
    """Camera-independent wall right/up; exterior normal points to the actor.

    CN 7.2 RVA 0x1059ab40: ProjectOnPlane(worldUp, normal), then
    LookRotation(-normal, projectedUp). See tools/client-probe/native_annotations.json.
    This ports the transform, not attachment thresholds or animation speed.
    """
    normal = np.asarray(normal, float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-8:
        raise ValueError('Wall requires a finite nonzero normal')
    normal = normal / np.linalg.norm(normal)
    up = np.array([0., 1., 0.]) - normal[1]*normal
    if np.linalg.norm(up) < 1e-6:
        raise ValueError('A horizontal surface is not a climbing wall')
    up /= np.linalg.norm(up)
    right = np.cross(up, -normal)
    return right, up


def wall_motion(normal, local_delta):
    """Native wall rotation of local XYZ motion, preserving its magnitude.

    Local X is right, Y up, Z into the wall. Native motion is supplied by
    animation/state; this function does not manufacture it from held-key time.
    """
    delta = np.asarray(local_delta, float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError('Wall motion requires finite local XYZ')
    right, up = wall_frame(normal)
    return delta[0]*right + delta[1]*up + delta[2]*np.cross(right, up)


def wall_direction(keys, normal):
    """Unit direction only; key combinations do not establish native speed."""
    keys = set(keys)
    if not keys <= {'W','A','S','D'} or {'W','S'} <= keys or {'A','D'} <= keys:
        raise ValueError('Unsupported climbing input')
    direction = wall_motion(normal, [int('D' in keys)-int('A' in keys),
                                    int('W' in keys)-int('S' in keys), 0.])
    length = np.linalg.norm(direction)
    return direction/length if length else direction


def wall_displacement(normal, keys, distance):
    """Metric surface distance, never invented speed or elapsed-time altitude."""
    if not isfinite(distance) or distance < 0:
        raise ValueError('Wall distance must be finite and nonnegative')
    return wall_direction(keys, normal)*distance


def vertical_step(contact, normal, rise):
    direction = wall_direction(('W',) if rise >= 0 else ('S',), normal)
    return np.asarray(contact, float) + direction*abs(rise/direction[1])


def wall_keys(vector, normal):
    """World tangent to camera-independent wall WASD in Unity coordinates."""
    right, up = wall_frame(normal)
    vector = np.asarray(vector, float)
    tangent = float(vector @ up)*up + float(vector @ right)*right
    if np.linalg.norm(tangent) < .001:
        return ()
    candidates = (('W',),('S',),('A',),('D',),('W','A'),('W','D'),('S','A'),('S','D'))
    return max(candidates, key=lambda keys: float(wall_direction(keys, normal) @ tangent))


def budget(segment, profile):
    return (segment.length / profile.climb_speed_lower + profile.transition_seconds_upper,
            segment.length * profile.climb_stamina_per_meter_upper, ())


def validate(segment):
    if tuple(p.kind for p in segment.phases) != PHASES:
        raise ValueError('Climb requires supported attach / ascend / mantle phases')
    for phase in segment.phases:
        if not phase.points or any(len(p) != 3 or not all(map(isfinite, p)) for p in phase.points):
            raise ValueError('Climb phase requires finite XYZ trajectory')
        if phase.normals:
            if len(phase.normals) != len(phase.points):
                raise ValueError('Wall normals must match phase samples')
            for normal in phase.normals:
                wall_frame(normal)
        if phase.inputs and (phase.kind != 'ascend' or len(phase.inputs) != len(phase.points)-1):
            raise ValueError('Wall inputs must match ascent edges')
        if phase.inputs and not phase.normals:
            raise ValueError('Variable wall inputs require contact normals')
        for command in (phase.keys, *phase.inputs):
            keys = set(command)
            if not keys or not keys <= {'W','A','S','D'} or {'W','S'} <= keys or {'A','D'} <= keys:
                raise ValueError('Unsupported climbing input')
    if segment.phases[0].points[0] != segment.points[0] or segment.phases[-1].points[-1] != segment.points[-1]:
        raise ValueError('Climb phases do not match action endpoints')
    for a, b in zip(segment.phases, segment.phases[1:]):
        if np.linalg.norm(np.asarray(a.points[-1])-b.points[0]) > .1:
            raise ValueError('Climb phase handoff is discontinuous')
