"""Endpoint-independent known ports propose missing local map connections.

The coarse graph supplies lower bounds, never invented walkability. Each
proposal is checked by the existing local combined planner, which owns facts.
"""
from collections import defaultdict
from heapq import heappop, heappush
from itertools import count
from math import dist


def component_distances(edges,seeds,backward=False):
    graph=defaultdict(list)
    for c in edges:
        a,b=(c.target,c.source) if backward else (c.source,c.target)
        graph[a].append((b,c.action.length))
    serial=count();queue=[];best={}
    for seed in seeds:
        best[seed]=0.;heappush(queue,(0.,next(serial),seed))
    while queue:
        cost,_,node=heappop(queue)
        if cost>best[node]:continue
        for other,length in graph[node]:
            total=cost+length
            if total<best.get(other,float('inf')):
                best[other]=total;heappush(queue,(total,next(serial),other))
    return best


def local_gaps(edges,origins,target,goal,allowed,upper):
    """Rank every useful known-port pair; no fixed candidate-count cutoff.

    Coarse component costs omit approaches and therefore underestimate them.
    Endpoint distances strengthen that bound without assuming a straight walk.
    Different entrance poses remain distinct, even on the same pair of floors.
    """
    edges=tuple(edges)
    forward=component_distances(edges,[source for _,_,source in origins])
    backward=component_distances(edges,[target],True)
    starts=defaultdict(set);ends=defaultdict(set)
    for _,foot,source in origins:starts[source[0]].add((source,tuple(foot)))
    ends[target[0]].add((target,tuple(goal)))
    for c in edges:
        if c.target in forward:starts[c.target[0]].add((c.target,tuple(c.action.points[-1])))
        if c.source in backward:ends[c.source[0]].add((c.source,tuple(c.action.points[0])))
    serial=count();queue=[]
    for key in allowed:
        for source,a in starts[key]:
            prefix=max(forward[source],min(dist(foot,a) for _,foot,_ in origins))
            if prefix+dist(a,goal)>=upper:continue
            for destination,b in ends[key]:
                if source==destination:continue
                suffix=max(backward[destination],dist(b,goal))
                bound=prefix+dist(a,b)+suffix
                if bound<upper:heappush(queue,(bound,next(serial),key,a,b))
    while queue:
        bound,_,key,a,b=heappop(queue)
        yield bound,key,a,b
