"""Explicit capability dispatch; importable without a game or runtime."""
from math import isfinite

from .climbing import model as climbing
from .climbing.execution import ClimbProgress
from . import dropping, gliding, ledges


def validate_action(segment):
    if not segment.points or any(len(p) != 3 or not all(map(isfinite, p)) for p in segment.points):
        raise ValueError('Action requires finite XYZ points')
    if segment.mode == 'climb':
        (ledges if ledges.matches(segment) else climbing).validate(segment)
    elif segment.mode == 'glide': gliding.validate(segment)
    elif segment.mode == 'drop': dropping.validate(segment)
    elif segment.mode != 'walk' or segment.phases:
        raise ValueError('Unsupported action mode or phases')


def resource_cost(segment, profile):
    if segment.mode == 'climb':
        return (ledges if ledges.matches(segment) else climbing).budget(segment, profile)
    if segment.mode == 'glide': return gliding.budget(segment, profile)
    if segment.mode == 'drop': return dropping.budget(segment, profile)
    raise ValueError('Unsupported resource capability: '+segment.mode)


def action_progress(segment):
    """Select observed progress without making sibling abilities own each other."""
    if segment.mode != 'climb':
        raise ValueError('Unsupported phased progress mode: '+segment.mode)
    return ledges.LedgeProgress(segment) if ledges.matches(segment) else ClimbProgress(segment)


def validate_execution(segment):
    """Executable action contract; wall contact data is not a jump requirement."""
    validate_action(segment)
    if segment.mode == 'climb' and not ledges.matches(segment) and not segment.phases[1].normals:
        raise ValueError('Climb execution requires collision-face normals; replan this preview')
