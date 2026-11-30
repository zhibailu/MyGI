"""Gliding geometry and resource rules, independent of route search and I/O."""
from .flight import validate_phases


def budget(segment, profile):
    seconds = segment.length / profile.glide_speed_lower + profile.transition_seconds_upper
    errors = ('glide ratio exceeds evidenced capability',) if segment.requirements.get(
        'required_glide_ratio', float('inf')) > profile.glide_ratio_lower else ()
    return seconds, seconds * profile.glide_stamina_per_second_upper, errors


def departed(segment, actual):
    start, launch = np.asarray(segment.points[:2])[:, [0, 2]]
    direction = launch-start
    return float((actual-start) @ direction) >= float(direction @ direction)


def validate(segment):
    if len(segment.points) < 2 or segment.points[-1][1] >= segment.points[0][1]:
        raise ValueError('Unsupported glide trajectory or phases')
    if segment.phases:
        validate_phases(segment, 'glide')
        if segment.requirements.get('duration',-1)<0:
            raise ValueError('Forward glide requires propagated duration')
