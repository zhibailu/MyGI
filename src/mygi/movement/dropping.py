"""Directed departure and safe-drop conditions; no invented gravity model."""
from .flight import validate_phases


def budget(segment, profile):
    rise = segment.points[-1][1]-segment.points[0][1]
    errors = ('drop exceeds evidenced safe height',) if rise >= 0 or -rise > profile.safe_drop_height else ()
    return profile.transition_seconds_upper, 0., errors


def validate(segment):
    if len(segment.points) < 2 or segment.points[-1][1] >= segment.points[0][1]:
        raise ValueError('Unsupported drop trajectory or phases')
    if segment.phases:
        validate_phases(segment, 'drop')
