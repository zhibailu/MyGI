"""Typed preview itinerary. Geometric candidates do not authorize game actions."""
from dataclasses import dataclass, field
from typing import Literal
from collections.abc import Hashable

from .ground import GroundRoute
from .cost import route_cost

from mygi.movement.types import Actor, ActionSegment, MODES


@dataclass(frozen=True)
class Connection:
    source: Hashable
    target: Hashable
    action: ActionSegment


def walking_segment(route: GroundRoute) -> ActionSegment:
    if route.status != 'complete':
        raise ValueError('Cannot create a walking segment from an incomplete route')
    return ActionSegment('walk', route.points, route.corners, float(route.length))


@dataclass(frozen=True)
class NavigationRoute:
    status: str
    segments: tuple[ActionSegment, ...]
    ground_status: str
    query_ms: float
    search: dict
    actor: Actor = Actor()
    execution_accepted: bool = False

    @property
    def length(self):
        return sum(s.length for s in self.segments) if self.segments else None

    @property
    def cost(self):
        return route_cost(self.segments) if self.segments else None


def route_document(route: NavigationRoute) -> dict:
    """Explicit public representation, including derived display geometry."""
    from dataclasses import asdict
    return dict(**asdict(route), length=route.length, cost=route.cost,
        points=[p for segment in route.segments for p in segment.points],
        corners=[p for segment in route.segments for p in segment.corners],
        direct_walk=(len(route.segments) == 1 and route.segments[0].mode == 'walk'
                     and len(route.segments[0].corners) <= 2))
