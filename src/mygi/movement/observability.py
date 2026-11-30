"""Action observation requirements are independent of image assets and sources."""
from mygi.state.types import StateCapabilities
from .climbing.model import control_turns_observable
from .ledges import matches as short_ledge

def action_perception_blockers(segment, capabilities: StateCapabilities):
    """Observation requirements belong to the action, before route selection."""
    blockers = []
    if segment.mode == 'glide' and not capabilities.gliding:
        blockers.append('Gliding observation unavailable; delivered input does not confirm deployment')
    if segment.mode == 'climb' and not short_ledge(segment) and not capabilities.altitude and not control_turns_observable(segment.phases[1], capabilities.xz_tolerance):
        blockers.append('wall input turn requires altitude or more precise position observation')
    return tuple(blockers)


def perception_blockers(route, capabilities: StateCapabilities):
    blockers = []
    for index, segment in enumerate(route.segments):
        blockers.extend(f'Segment {index+1}: {reason}' for reason in action_perception_blockers(segment, capabilities))
    return tuple(blockers)
