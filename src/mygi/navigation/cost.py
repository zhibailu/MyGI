"""Route preference, independent of movement geometry and resource feasibility."""
from mygi.movement.ledges import matches as is_ledge
from mygi.movement.types import ActionSegment

CLIMB_DISTANCE_WEIGHT = 2.5


def action_cost(action: ActionSegment):
    # User-selected approximation of quicker travel: 30 m climbing costs 75 m.
    # Keep the low-complexity distance objective for now; a sourced travel-time
    # objective can replace it when there is room for that additional complexity.
    # Jump/land actions use the historical climb label but are not wall climbing.
    return action.length * (CLIMB_DISTANCE_WEIGHT if action.mode == 'climb' and not is_ledge(action) else 1.)


def route_cost(actions):
    return sum(map(action_cost, actions))
