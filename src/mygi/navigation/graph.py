"""Search completed directed actions, preserving distinct landing positions."""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from time import perf_counter
from typing import Callable, Iterable

import numpy as np

from .ground import GroundRoute
from .route import Connection, walking_segment
from mygi.movement.types import ActionSegment
from .cost import action_cost


def connection_route(connections: Iterable[Connection], start, goal, source: int, target: int,
                     walking: Callable[..., GroundRoute], deadline: float):
    itinerary = connection_itinerary(connections, start, goal, source, target,
                                     lambda region, a, b: walking(a, b), deadline)
    return None if itinerary is None else tuple(step.action for step in itinerary)


@dataclass(frozen=True)
class GraphStep:
    source: object
    action: ActionSegment


def connection_itinerary(connections, start, goal, source, target, walking, deadline):
    """A* on action landings with exact walking edges inside connected floors.

    A floor is not a search state: entering its far side may shorten the onward
    path despite a higher arrival cost. Euclidean distance is only a lower bound;
    the supplied ground planner validates every approach and its actual cost.
    """
    start,goal=np.asarray(start,float),np.asarray(goal,float)
    connections=tuple(connections)
    outgoing=defaultdict(list)
    incoming=defaultdict(set)
    for i,connection in enumerate(connections):
        outgoing[connection.source].append(i)
        incoming[connection.target].add(connection.source)
    # Topology alone can exclude dead branches before any Detour approach.
    # This is only the completed-action graph, not a claim of world reachability.
    can_finish={target};pending=[target]
    while pending:
        for previous in incoming[pending.pop()]:
            if previous not in can_finish:
                can_finish.add(previous);pending.append(previous)
    if source not in can_finish:
        return None
    serial=count()
    queue=[(float(np.linalg.norm(start-goal)),next(serial),'state',-1,0.,())]
    best={-1:0.}
    incumbent=float('inf')
    answer=None
    while queue and perf_counter()<deadline:
        bound,_,kind,node,cost,itinerary=heappop(queue)
        if bound>=incumbent:break
        if kind=='approach':
            previous,index=node
            if cost>best.get(previous,float('inf'))+1e-6:continue
            region=source if previous==-1 else connections[previous].target
            pose=start if previous==-1 else np.asarray(connections[previous].action.points[-1])
            action=connections[index].action
            approach=walking(region,pose,np.asarray(action.points[0]))
            if approach.status!='complete':continue
            total=cost+approach.length+action_cost(action)
            remaining=float(np.linalg.norm(np.asarray(action.points[-1])-goal))
            if total>=best.get(index,float('inf')) or total+remaining>=incumbent:continue
            best[index]=total
            heappush(queue,(total+remaining,next(serial),'state',index,total,
                (*itinerary,GraphStep(region,walking_segment(approach)),GraphStep(region,action))))
            continue
        if cost>best.get(node,float('inf'))+1e-6:continue
        region=source if node==-1 else connections[node].target
        pose=start if node==-1 else np.asarray(connections[node].action.points[-1])
        if region==target:
            finish=walking(region,pose,goal)
            if finish.status=='complete':
                total=cost+finish.length
                if total < incumbent:
                    incumbent=total
                    answer=(*itinerary,GraphStep(region,walking_segment(finish)))
        for i in outgoing[region]:
            if connections[i].target not in can_finish:continue
            action=connections[i].action
            lower=cost+np.linalg.norm(pose-np.asarray(action.points[0]))+action_cost(action)
            remaining=float(np.linalg.norm(np.asarray(action.points[-1])-goal))
            # A complete itinerary is an upper bound. Exclude proposals whose
            # optimistic total cannot improve it before any native path query.
            if lower>=best.get(i,float('inf')) or lower+remaining>=incumbent:continue
            # An approach is expensive work, not a reason to eagerly evaluate
            # every outgoing edge. Its Euclidean bound competes with all other
            # pending work before the native query is issued.
            heappush(queue,(lower+remaining,next(serial),'approach',(node,i),cost,itinerary))
    return answer
