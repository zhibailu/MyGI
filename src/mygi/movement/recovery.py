"""Local ground reconnection, preserving the remaining task itinerary."""
from dataclasses import replace


def reconnect_ground(nav, position, route, cursor):
    """Find P -> next planned corner, without recomputing later corners."""
    target = route.corners[cursor]
    connection = nav.route(position, target, horizontal_tolerance=.2, vertical_tolerance=.5)
    if connection.status != 'complete' or not connection.corners:
        raise RuntimeError('Local ground reconnection has no complete body-clear path')
    prefix = connection.corners[1:] or (target,)
    corners = (*route.corners[:cursor], *prefix, *route.corners[cursor+1:])
    return replace(route, corners=corners), connection
