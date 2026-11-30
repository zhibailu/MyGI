"""Bounded lazy search of walking legs and directed action connections."""
from dataclasses import asdict, dataclass, replace
from time import perf_counter
from collections import defaultdict

import numpy as np

from .atlas import NavigationMap
from .cost import CLIMB_DISTANCE_WEIGHT, action_cost, route_cost
from .candidates import CandidateIndex, PortalSet
from mygi.movement.planning import PlanningResources
from .route import Connection, NavigationRoute, walking_segment
from mygi.movement.types import MODES
from .limits import SearchLimits
from .work import SearchWork
from mygi.movement.climbing.geometry import SurfaceClimbs, WallLaunch


@dataclass(frozen=True)
class Frontier:
    region: int
    pose: np.ndarray
    cost: float
    itinerary: tuple
    backward: bool = False


@dataclass(frozen=True)
class PortalWork:
    state: Frontier
    destination: int
    candidates: PortalSet
    order: np.ndarray
    ranks: np.ndarray
    bounds: np.ndarray
    cursor: int = 0


def plan_combined(nav, start, goal, modes=MODES, *, limits=SearchLimits(), resources: PlanningResources | None = None,
                  navigation_map=None, action_blockers=None):
    """Find a complete itinerary, then refine its largest ground detours.

    Shortcut endpoints come only from supported joins of the computed route.
    Refinement uses the identical search and map, not a separate motion model
    or task-specific waypoints. Accepted replacements strictly reduce cost.
    """
    began=perf_counter();deadline=began+limits.seconds
    if not modes or 'walk' not in modes or set(modes)-set(MODES):
        raise ValueError('Navigation modes must include walk and contain only supported actions')
    if set(modes)=={'walk'}:
        return _search_combined(nav,start,goal,modes,limits=limits,resources=resources,
                                navigation_map=navigation_map,action_blockers=action_blockers)
    atlas=navigation_map or NavigationMap(nav,limits,resources=resources)
    work_counts={'candidates_checked':0,'expanded_states':0}
    def search(a,b,first=False):
        result=_search_combined(nav,a,b,modes,
            limits=replace(limits,seconds=max(0.,deadline-perf_counter()),
                max_candidates=None if limits.max_candidates is None else max(0,limits.max_candidates-work_counts['candidates_checked']),
                max_states=None if limits.max_states is None else max(0,limits.max_states-work_counts['expanded_states'])),
            resources=resources,navigation_map=atlas,action_blockers=action_blockers,
            stop_at_first=first)
        for key in work_counts:work_counts[key]+=result.search[key]
        return result
    route=search(start,goal,True)
    segments=list(route.segments);reviews=[]
    detours=sorted((s.length-float(np.linalg.norm(np.asarray(s.points[-1])-s.points[0])),i)
                  for i,s in enumerate(segments) if s.mode=='walk' and len(s.points)>1)
    replacements={}
    for excess,i in reversed(detours):
        if excess<=1e-5 or perf_counter()>=deadline:continue
        if limits.max_candidates is not None and work_counts['candidates_checked']>=limits.max_candidates:break
        if limits.max_states is not None and work_counts['expanded_states']>=limits.max_states:break
        leg=segments[i]
        candidate=search(leg.points[0],leg.points[-1])
        accepted=(bool(candidate.segments) and route_cost(candidate.segments)<action_cost(leg)-1e-6
                  and np.linalg.norm(np.asarray(candidate.segments[0].points[0])-leg.points[0])<1e-4
                  and np.linalg.norm(np.asarray(candidate.segments[-1].points[-1])-leg.points[-1])<1e-4)
        reviews.append(dict(original_length=leg.length,result_length=candidate.length,
                            accepted=bool(accepted),search=candidate.search))
        if accepted:replacements[i]=candidate.segments
    segments=tuple(piece for i,leg in enumerate(segments) for piece in replacements.get(i,(leg,)))
    status=('conditional' if any(s.mode!='walk' or s.conditions for s in segments) else 'complete') if segments else route.status
    return replace(route,status=status,segments=segments,query_ms=(perf_counter()-began)*1000,
                   search=dict(route.search,**work_counts,refinements=reviews,
                               upper_bound=route_cost(segments) if segments else None))


def _search_combined(nav, start, goal, modes=MODES, *, limits=SearchLimits(), resources: PlanningResources | None = None,
                     navigation_map=None, action_blockers=None, stop_at_first=False):
    if not modes or 'walk' not in modes or set(modes)-set(MODES):
        raise ValueError('Navigation modes must include walk and contain only supported actions')
    started = perf_counter()
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if start.shape != (3,) or goal.shape != (3,) or not np.isfinite([start, goal]).all():
        raise ValueError('Expected finite start/goal XYZ')
    ground = nav.route(start, goal)
    stats = dict(limits=asdict(limits), modes=list(modes), candidates_checked=0, expanded_states=0,
                 budget_exhausted=False, policy='combined landing-state search',
                 cost='weighted metres: surface climbing x2.5, other motion x1; resource limits independent',
                 planning_resources=asdict(resources) if resources is not None else None, coverage_verified=False,
                 ground_connected=ground.status == 'complete', cheap_candidates=0,
                 resource_pruned=0, exact_resource_pruned=0, perception_pruned=0,
                 candidate_policy='ranked directed portals; no permanent top-k truncation')

    def result(status, segments=()):
        if any(segment.mode != 'walk' for segment in segments):
            segments = tuple(segment for segment in segments if segment.mode != 'walk' or segment.length > 1e-5)
        return NavigationRoute(status, tuple(segments), ground.status,
                               (perf_counter()-started)*1000, stats)

    baseline = (walking_segment(ground),) if ground.status == 'complete' else ()
    if modes == ('walk',) or set(modes) == {'walk'}:
        return result(ground.status, baseline)
    supported = []
    for p in (start, goal):
        route = nav.route(p, p)
        if route.status != 'complete':
            return result('endpoint_not_on_surface')
        supported.append(np.array(route.points[0]))
    start, goal = supported
    if baseline and ground.length<=np.linalg.norm(goal-start)+1e-6:
        # A supported straight ground segment already meets the geometric
        # lower bound. No movement combination can shorten its 3D distance.
        stats.update(search_exhausted=True,upper_bound=ground.length,
                     sampled_frontier_bound=float(np.linalg.norm(goal-start)))
        return result('complete',baseline)
    atlas = navigation_map or NavigationMap(nav, limits,resources=resources)
    if (getattr(atlas.scene,'coverage_requests',None) or
            getattr(atlas.scene,'missing_blocks',None)):
        # Unknown contacts are query dependencies, not negative map facts.
        # Discard partial contact work after such a query; preserve sealed facts.
        atlas.scene.coverage_requests.clear()
        atlas.scene.missing_blocks.clear()
        atlas.climber=None
    if resources is None:resources=atlas.resources
    elif atlas.resources != resources:raise ValueError('Search and map must share one planning resource model')
    stats['planning_resources']=asdict(resources) if resources is not None else None
    boundaries, geometry = atlas.boundaries, atlas.geometry
    # Coverage is a query dependency, not a permanent rejection on the cached
    # model. Partial probes must be rebuilt after an interrupted coverage query.
    if getattr(geometry.scene,'coverage_requests',None) or getattr(geometry.scene,'missing_blocks',None):
        geometry.scene.coverage_requests.clear()
        geometry.scene.missing_blocks.clear()
        atlas.climber=None
    stats['unavailable_capabilities'] = ([] if geometry.glide_dynamics is not None else
        ['glide: sourced flight and deployment parameters unavailable; endpoint-line proposals excluded'])
    # The registered scene owns coverage, not an endpoint bounding rectangle.
    # A detour along a connected floor may leave that rectangle entirely.
    stats['query_bounds'] = nav.metadata.get('bounds')
    points, labels = atlas.points, atlas.labels
    if not len(points):
        return result('complete' if baseline else 'no_candidate_at_resolution', baseline)
    component_start, component_goal = boundaries.component(start), boundaries.component(goal)
    # Requested endpoints are floor-interior query points, not wall portals.
    # Only actual navmesh boundaries may propose attachment/mantle connectors.
    points, labels = np.asarray(points), np.asarray(labels)
    # Air trajectories still need two floor endpoints. Climbing does not:
    # follow a contacted wall and discover its next floor along the surface.
    index = CandidateIndex(points, labels, geometry, tuple(m for m in modes if m != 'climb' and (m != 'glide' or geometry.glide_dynamics is not None)),
                           departure_count=atlas.departure_count)
    if 'climb' in modes and atlas.climber is None:
        atlas.climber = SurfaceClimbs(nav, boundaries, geometry)
    climber = atlas.climber if 'climb' in modes else None
    climb_budget = float('inf') if resources is None else resources.climb_path_limit
    wall_rejections=set()
    wall_work={}
    if climber is not None:
        climber.nav = nav
        climber.launch_cache = atlas.launches
        stats['climb_path_budget_m'] = None if resources is None else climb_budget
        if resources is None:
            stats['unavailable_capabilities'].append('climb resource validation: calibrated cost per metre unavailable')
    stats['boundary_samples'] = atlas.departure_count
    stats['interior_landing_samples'] = len(points)-atlas.departure_count
    stats['candidate_policy'] = 'climb: contact-surface tracing with discovered landings; air: progressive boundary joins'
    stats['wall_launches'] = 0
    stats['surface_traces'] = 0
    stats['climb_cache_hits'] = 0
    stats['air_cache_hits'] = 0
    stats['atlas_revision'] = atlas.revision
    deadline = started+limits.seconds
    queue = SearchWork()
    reached = [defaultdict(dict),defaultdict(dict)]
    best = [{},{}]
    arrivals = [{},{}]
    snaps, walks, actions = {}, {}, {}
    batch_size=16
    incumbent = baseline
    upper = route_cost(incumbent) if incumbent else float('inf')
    # A ground-only incumbent is an upper bound, not evidence that motion
    # discovery has reached a useful landing. Keep goal-directed scheduling
    # until a validated combined itinerary improves it; otherwise unfinished
    # wall traces starve behind every cheaper, unvalidated attachment.
    stats.update(policy='bidirectional landing-state branch and bound; shared metric for all work',
                 bound_pruned=0, incumbent_updates=0, priority_batches=0, ground_batches=0,
                 ground_batch_queries=0, dominated_states=0)
    unfinished = float('inf')
    deferred_coverage,deferred_missing=set(),set()
    stats['scheduling']='goal-directed primitive discovery, then admissible-bound improvement'

    def push(priority, kind, payload, backward, *, estimate=None, refinement=0, preferred=False,lane=None):
        if priority>=upper-1e-6:
            stats['bound_pruned']+=1
            return
        queue.push(priority,kind,payload,bool(backward),
                   estimate=estimate,refinement=refinement,preferred=preferred,
                   lane=lane or ('wall' if kind in ('wall','wall_trace','wall_resume') else
                         'air' if kind in ('heading','pair','candidate') else 'ground'))

    def improve(segments):
        nonlocal incumbent,upper
        length=route_cost(segments)
        if length<upper-1e-6:
            if not incumbent:stats['first_solution_ms']=(perf_counter()-started)*1000
            incumbent,upper=segments,length
            stats['incumbent_updates']+=1
            queue.prioritize_bounds()

    def visited(state):
        return (state.region,tuple(state.pose))

    def snap(i):
        if i not in snaps:
            r = nav.route(points[i], points[i], horizontal_tolerance=.25, vertical_tolerance=.4)
            snaps[i] = np.array(r.points[0]) if r.status == 'complete' else None
        return snaps[i]

    def walking(a, b):
        key = (tuple(a), tuple(b))
        if key not in walks:
            walks[key] = nav.route(a, b, horizontal_tolerance=.25, vertical_tolerance=.4)
        return walks[key]

    def walking_batch(pairs):
        missing={}
        for a,b in pairs:
            key=(tuple(a),tuple(b))
            if key not in walks:missing[key]=(a,b)
        if missing:
            rows=nav.routes(missing.values(),horizontal_tolerance=.25,vertical_tolerance=.4)
            walks.update(zip(missing,rows))
            stats['ground_batches']+=1;stats['ground_batch_queries']+=len(missing)

    # Reuse actual directed connections as a graph, not just as a memo table
    # inside the optimistic discovery queue. Every landing is a distinct state:
    # two entries into one floor can have different onward walking costs.
    connections=tuple(atlas.connections(modes))
    stats['known_connections']=len(connections)
    eligible=[]
    for connection in connections:
        if action_blockers is not None and action_blockers(connection.action):
            stats['perception_pruned'] += 1
        elif resources is not None and not resources.accepts(connection.action):
            stats['exact_resource_pruned'] += 1
        else:
            eligible.append(connection)
    # Completed connections enter the SAME frontier below. Running a separate
    # graph optimizer first can consume the entire query budget before online
    # motion discovery gets its first turn.

    costs = index.region_costs(stats, deadline)
    if costs is None:
        stats['budget_exhausted'] = True
        return result(('conditional' if any(s.mode!='walk' or s.conditions for s in incumbent) else 'complete')
                      if incumbent else 'search_limit',incumbent)
    lows,highs = index.lows,index.highs
    source = int(np.flatnonzero(index.regions == component_start)[0])
    target = int(np.flatnonzero(index.regions == component_goal)[0])
    region_index={int(label):i for i,label in enumerate(index.regions)}
    cached_edges=[defaultdict(list),defaultdict(list)]
    coverage=defaultdict(list)
    for label,point,key in getattr(nav,'coverage_frontiers',()):
        coverage[label].append((np.asarray(point),key))
    for connection in eligible:
        cached_edges[0][connection.source].append(connection)
        cached_edges[1][connection.target].append(connection)
    stats['cached_connections_used']=0
    stats['short_step_connections']=0

    published={(c.source,c.target,c.action.mode,c.action.points) for c in eligible}

    def publish(source,destination,action):
        # A geometric primitive belongs to its supports, not to the arrival
        # which happened to discover it. Reuse it from EVERY reached landing.
        if resources is not None and not resources.accepts(action):return
        if action_blockers is not None and action_blockers(action):return
        source_label,target_label=map(lambda i:int(index.regions[i]),(source,destination))
        key=(source_label,target_label,action.mode,action.points)
        if key in published:return
        published.add(key)
        connection=Connection(source_label,target_label,action)
        cached_edges[0][source_label].append(connection)
        cached_edges[1][target_label].append(connection)
        for side,region,target_region in ((0,source,destination),(1,destination,source)):
            for state in reached[side][region].values():
                foot=np.asarray(action.points[-1 if side else 0])
                landing=np.asarray(action.points[0 if side else -1])
                endpoint=start if side else goal
                lower=state.cost+np.linalg.norm(foot-state.pose)+action_cost(action)
                push(lower+np.linalg.norm(landing-endpoint),'cached',
                     (state,target_region,action),bool(side),
                     estimate=np.linalg.norm(landing-endpoint),preferred=True)

    def accept(state, destination, before, action):
        if getattr(geometry.scene,'coverage_requests',None):return
        if action_blockers is not None and action_blockers(action):
            stats['perception_pruned'] += 1
            return
        if resources is not None and not resources.accepts(action):
            stats['exact_resource_pruned'] += 1
            return
        cost=state.cost+before.length+action_cost(action)
        identity=(destination,tuple(action.points[0 if state.backward else -1]))
        if cost>=arrivals[int(state.backward)].get(identity,float('inf')):return
        arrivals[int(state.backward)][identity]=cost
        itinerary=(action,walking_segment(before),*state.itinerary) if state.backward else (*state.itinerary,walking_segment(before),action)
        landing=np.array(action.points[0 if state.backward else -1])
        endpoint=start if state.backward else goal
        push(cost+np.linalg.norm(landing-endpoint),'state',
             Frontier(destination,landing,cost,itinerary,state.backward),state.backward,
             estimate=np.linalg.norm(landing-endpoint),preferred=True)

    def next_candidate(work):
        cursor=work.cursor
        while cursor < len(work.order):
            if work.bounds[work.order[cursor]]>=upper:
                stats['bound_pruned']+=1;cursor+=1;continue
            candidate=work.candidates[int(work.order[cursor])]
            far=points[candidate.source if work.state.backward else candidate.target]
            endpoint=start if work.state.backward else goal
            push(work.bounds[work.order[cursor]],'candidate',replace(work,cursor=cursor),work.state.backward,
                 estimate=float(work.ranks[work.order[cursor]]))
            return

    push(0.,'state',Frontier(source,start,0.,()),False,preferred=True)
    push(0.,'state',Frontier(target,goal,0.,(),True),True,preferred=True)
    while queue and perf_counter() < deadline and (not stop_at_first or not incumbent):
        # An unknown exploratory branch must not force unrelated model loads
        # before other motions in the known corridor have had a chance to run.
        # Keep its dependency; never promote its incomplete probe to a fact.
        deferred_coverage.update(getattr(geometry.scene,'coverage_requests',()))
        deferred_missing.update(getattr(geometry.scene,'missing_blocks',()))
        if hasattr(geometry.scene,'coverage_requests'):geometry.scene.coverage_requests.clear()
        if hasattr(geometry.scene,'missing_blocks'):geometry.scene.missing_blocks.clear()
        rank,_,kind,payload,side = queue.pop()
        side=int(side)
        if rank>=upper-1e-6:
            stats['bound_pruned']+=1
            continue
        if kind=='coverage':
            state,point,key=payload
            before=walking(point,state.pose) if state.backward else walking(state.pose,point)
            if before.status=='complete':
                endpoint=start if state.backward else goal
                refined=state.cost+before.length+np.linalg.norm(point-endpoint)
                if refined<upper:
                    deferred_coverage.add(key)
            continue
        if kind == 'state':
            state=payload
            identity=visited(state)
            if best[side].get(identity,float('inf'))<=state.cost:continue
            best[side][identity]=state.cost
            rivals=[other for other in reached[side][state.region].values()
                    if other.cost+np.linalg.norm(other.pose-state.pose)<=state.cost+1e-6]
            pairs=[(state.pose,other.pose) if state.backward else (other.pose,state.pose)
                   for other in rivals]
            walking_batch(pairs)
            if any(walks[(tuple(a),tuple(b))].status=='complete' and
                   other.cost+walks[(tuple(a),tuple(b))].length<=state.cost+1e-6
                   for other,(a,b) in zip(rivals,pairs)):
                stats['dominated_states']+=1
                continue
            stats['expanded_states'] += 1
            for other in reached[1-side][state.region].values():
                forward,backward=(other,state) if state.backward else (state,other)
                if forward.cost+backward.cost+np.linalg.norm(forward.pose-backward.pose)>=upper:continue
                bridge=walking(forward.pose,backward.pose)
                if bridge.status == 'complete':
                    improve((*forward.itinerary,walking_segment(bridge),*backward.itinerary))
            if limits.max_states is not None and sum(len(poses) for rows in reached for poses in rows.values()) >= limits.max_states:
                # A validated terminal landing can still complete the itinerary.
                after=walking(state.pose,goal) if not state.backward else walking(start,state.pose)
                if after.status == 'complete':
                    pieces=(*state.itinerary,walking_segment(after)) if not state.backward else (walking_segment(after),*state.itinerary)
                    improve(pieces)
                unfinished=rank
                break
            reached[side][state.region][tuple(state.pose)]=state
            for point,key in coverage[int(index.regions[state.region])]:
                endpoint=start if state.backward else goal
                push(state.cost+np.linalg.norm(point-state.pose)+np.linalg.norm(point-endpoint),
                     'coverage',(state,point,key),state.backward)
            # A partial baked graph is useful even when it cannot finish the
            # whole query. Traverse its validated actions before discovering
            # missing connections; do not restart discovery at the endpoints.
            for connection in cached_edges[side][int(index.regions[state.region])]:
                label=connection.source if state.backward else connection.target
                destination=region_index[label]
                foot=np.asarray(connection.action.points[-1 if state.backward else 0])
                landing=np.asarray(connection.action.points[0 if state.backward else -1])
                lower=state.cost+np.linalg.norm(foot-state.pose)+action_cost(connection.action)
                endpoint=start if state.backward else goal
                push(lower+np.linalg.norm(landing-endpoint),'cached',
                     (state,destination,connection.action),state.backward,
                     estimate=np.linalg.norm(landing-endpoint),preferred=True)
            if not state.backward and any(mode in modes for mode in ('drop','glide')):
                # A heading is enough to propagate flight. Do not require a
                # nominated lower floor: first collision may expose a useful
                # platform before the goal, followed by another primitive.
                departures=np.flatnonzero(labels[:atlas.departure_count]==index.regions[state.region])
                feet=points[departures]
                ranks=state.cost+np.linalg.norm(feet-state.pose,axis=1)+np.linalg.norm(feet-goal,axis=1)
                for i in np.flatnonzero(ranks<upper):
                    push(float(ranks[i]),'heading',(state,int(departures[i])),False,
                         estimate=float(ranks[i]),preferred=goal[1]<=state.pose[1])
            if climber is not None:
                endpoint = start if state.backward else goal
                component=int(index.regions[state.region])
                launches = climber.launches(component, state.backward)
                # Visibility-line crossings are exact geometric proposals, not
                # a manually supplied waypoint or a replacement for all rims.
                directed=boundaries.heading_launches(component,state.pose,endpoint)
                launches=tuple(WallLaunch(tuple(row[:3]),tuple(row[3:]),-1) for row in directed)+tuple(launches)
                stats['wall_launches'] += len(launches)
                feet=np.asarray([launch.foot for launch in launches]).reshape(-1,3)
                ranks=state.cost+np.linalg.norm(feet-state.pose,axis=1)+np.linalg.norm(feet-endpoint,axis=1)
                stats['priority_batches']+=1
                stats['bound_pruned']+=int(np.count_nonzero(ranks>=upper))
                for i in np.flatnonzero(ranks<upper):
                    launch=launches[i];priority=ranks[i]
                    key=atlas.climb_key(launch,int(index.regions[state.region]),state.backward)
                    if priority>=wall_work.get(key,float('inf')):continue
                    wall_work[key]=float(priority)
                    push(priority,'wall',(state,launch),state.backward,
                         estimate=np.linalg.norm(feet[i]-endpoint),refinement=launch.refinement,
                         preferred=launch.refinement<0)
            region_costs = costs[:,state.region] if state.backward else costs[state.region]
            destination_goal = start if state.backward else goal
            for destination in np.flatnonzero(np.isfinite(region_costs)):
                distance = np.linalg.norm(np.maximum(np.maximum(lows[destination]-state.pose,state.pose-highs[destination]),0.))
                remaining = np.linalg.norm(np.maximum(np.maximum(lows[destination]-destination_goal,destination_goal-highs[destination]),0.))
                # Flight can stop on an earlier platform. The nominated far
                # floor is a direction proposal, not an admissible cost bound.
                air_bound=(state.cost+distance+remaining if state.backward else
                           state.cost+np.linalg.norm(state.pose-destination_goal))
                push(air_bound,
                     'pair',(state,int(destination)),state.backward,
                     estimate=state.cost+distance+remaining)
            continue
        if kind == 'heading':
            state,i=payload
            before=walking(state.pose,points[i])
            if before.status!='complete':continue
            lower=state.cost+before.length+np.linalg.norm(points[i]-goal)
            if lower>=upper:continue
            for mode in ('drop','glide'):
                if mode not in modes:continue
                # Each alternative owns its coverage dependencies. A failed
                # drop must not poison an independently supported glide.
                deferred_coverage.update(getattr(geometry.scene,'coverage_requests',()))
                deferred_missing.update(getattr(geometry.scene,'missing_blocks',()))
                if hasattr(geometry.scene,'coverage_requests'):geometry.scene.coverage_requests.clear()
                if hasattr(geometry.scene,'missing_blocks'):geometry.scene.missing_blocks.clear()
                if limits.max_candidates is not None and stats['candidates_checked']>=limits.max_candidates:
                    unfinished=rank;break
                stats['candidates_checked']+=1
                action=geometry.connect(np.asarray(before.points[-1]),goal,mode,
                                        deadline=deadline,navigator=nav)
                if action is None:continue
                if (getattr(geometry.scene,'coverage_requests',None) or
                        getattr(geometry.scene,'missing_blocks',None)):continue
                if (resources is not None and not resources.accepts(action) or
                        action_blockers is not None and action_blockers(action)):continue
                destination=region_index[boundaries.component(action.points[-1])]
                publish(state.region,destination,action)
                if np.linalg.norm(np.asarray(action.points[-1])-goal)<1e-5:
                    improve((*state.itinerary,walking_segment(before),action))
                else:accept(state,destination,before,action)
            continue
        if kind == 'cached':
            state,destination,action=payload
            foot=np.array(action.points[-1 if state.backward else 0])
            landing=tuple(action.points[0 if state.backward else -1])
            lower=state.cost+np.linalg.norm(foot-state.pose)+action_cost(action)
            if lower>=arrivals[side].get((destination,landing),float('inf')):
                stats['dominated_states']+=1
                continue
            before=walking(foot,state.pose) if state.backward else walking(state.pose,foot)
            if before.status=='complete':
                stats['cached_connections_used']+=1
                stats['climb_cache_hits']+=int(action.mode=='climb')
                stats['air_cache_hits']+=int(action.mode in ('drop','glide'))
                accept(state,destination,before,action)
            continue
        if kind == 'wall':
            batch=[payload]
            while queue and len(batch)<batch_size and queue.peek()[2]=='wall':
                _,_,_,item,_=queue.pop();batch.append(item)
            for state,launch in batch:
                for connection in atlas.ledges.at_launch(nav,boundaries,geometry,
                        int(index.regions[state.region]),launch.foot,launch.direction,backward=state.backward):
                    destination=region_index[connection.source if state.backward else connection.target]
                    foot=connection.action.points[-1 if state.backward else 0]
                    before=walking(foot,state.pose) if state.backward else walking(state.pose,foot)
                    if before.status=='complete':
                        publish(destination,state.region,connection.action) if state.backward else publish(state.region,destination,connection.action)
                        accept(state,destination,before,connection.action)
                        stats['short_step_connections']+=1;atlas.dirty=True
            for backward in (False,True):
                launches=[launch for state,launch in batch if state.backward==backward]
                if launches:climber.probe_launches(launches,backward=backward)
            filtered=[]
            for state,launch in batch:
                key=atlas.climb_key(launch,int(index.regions[state.region]),state.backward)
                key=atlas.climb_aliases.get(key,key)
                if key in wall_rejections:continue
                if key in atlas.climbs and atlas.climbs[key] is None:
                    stats['climb_cache_hits']+=1
                    continue
                if next(climber.attachments(launch,backward=state.backward),None) is not None:
                    filtered.append((state,launch))
            batch=filtered
            missing={}
            for state,launch in batch:
                a,b=(launch.foot,state.pose) if state.backward else (state.pose,launch.foot)
                key=(tuple(a),tuple(b))
                if key not in walks:missing[key]=(a,b)
            if missing:
                began=perf_counter()
                rows=nav.routes(missing.values(),horizontal_tolerance=.25,vertical_tolerance=.4)
                walks.update(zip(missing,rows))
                stats['ground_batches']+=1;stats['ground_batch_queries']+=len(missing)
                elapsed=perf_counter()-began
                batch_size=max(1,min(128,int(len(missing)*.02/max(elapsed,.0001))))
            probes=[[],[]]
            for state,launch in batch:
                foot=np.array(launch.foot)
                before=walking(foot,state.pose) if state.backward else walking(state.pose,foot)
                if before.status!='complete':continue
                endpoint=start if state.backward else goal
                discovery_bound=state.cost+before.length+np.linalg.norm(foot-endpoint)
                if discovery_bound>=upper:
                    # An entrance reached only by a long ground detour cannot
                    # improve this itinerary. Check every other reached arrival
                    # before deferring the physical discovery; a later arrival
                    # may schedule it again, so this is never a negative fact.
                    alternatives=[]
                    for other in reached[int(state.backward)][state.region].values():
                        if other.cost+np.linalg.norm(foot-other.pose)+np.linalg.norm(foot-endpoint)>=upper:continue
                        approach=walking(foot,other.pose) if other.backward else walking(other.pose,foot)
                        if approach.status=='complete':
                            alternatives.append((other.cost+approach.length+np.linalg.norm(foot-endpoint),other,approach))
                    if alternatives:
                        discovery_bound,state,before=min(alternatives,key=lambda row:row[0])
                    if discovery_bound>=upper:
                        wall_work.pop(atlas.climb_key(launch,int(index.regions[state.region]),state.backward),None)
                        continue
                canonical=replace(launch,foot=before.points[0 if state.backward else -1])
                key=atlas.climb_key(canonical,int(index.regions[state.region]),state.backward)
                if key not in atlas.climbs:probes[int(state.backward)].append(canonical)
                push(discovery_bound,'wall_trace',(state,canonical),state.backward,
                     estimate=np.linalg.norm(foot-endpoint),refinement=canonical.refinement,
                         preferred=canonical.refinement<0)
            for backward,launches in enumerate(probes):
                if launches:climber.probe_launches(launches,backward=bool(backward))
            continue
        if kind in ('wall_trace', 'wall_resume'):
            state,launch=payload
            if kind == 'wall_trace':
                if limits.max_candidates is not None and stats['candidates_checked'] >= limits.max_candidates:
                    unfinished=rank
                    break
                stats['candidates_checked'] += 1
            found,cached,complete=atlas.advance_trace(nav,climber,launch,int(index.regions[state.region]),state.backward,deadline,
                max_length=climb_budget)
            stats['surface_traces'] += int(not cached and kind == 'wall_trace')
            stats['climb_cache_hits'] += int(cached)
            if not complete:
                # Scheduling penalty only; no wall or control is discarded.
                estimate,length,branching=climber.estimate(launch,int(index.regions[state.region]),state.backward,
                    start if state.backward else goal,max_length=climb_budget)
                foot=np.array(launch.foot)
                before=walking(foot,state.pose) if state.backward else walking(state.pose,foot)
                if estimate is not None:estimate+=state.cost+before.length+CLIMB_DISTANCE_WEIGHT*length
                # Resume from the actual contact point; do not restart the
                # wall prefix or confuse a scheduling yield with an obstruction.
                push(rank,'wall_resume',payload,state.backward,estimate=estimate,refinement=2,
                     preferred=launch.refinement<0 and not branching,lane='wall_branch' if branching else 'wall')
                continue
            if found is None:
                wall_rejections.add(atlas.climb_key(launch,int(index.regions[state.region]),state.backward))
                continue
            label,action=found
            destination=int(np.flatnonzero(index.regions == label)[0])
            if state.backward:
                publish(destination,state.region,action)
            else:
                publish(state.region,destination,action)
            foot=np.array(action.points[-1 if state.backward else 0])
            landing=tuple(action.points[0 if state.backward else -1])
            lower=state.cost+np.linalg.norm(foot-state.pose)+action_cost(action)
            if lower>=arrivals[side].get((destination,landing),float('inf')):
                stats['dominated_states']+=1
                continue
            before=walking(foot,state.pose) if state.backward else walking(state.pose,foot)
            if before.status != 'complete':continue
            accept(state,destination,before,action)
            continue
        if kind == 'pair':
            state,destination=payload[:2]
            source_region,target_region=(destination,state.region) if state.backward else (state.region,destination)
            batches=(payload[2] if len(payload) == 3 else
                     index.ranked_batches(index.regions[source_region],index.regions[target_region],
                        state.pose,start if state.backward else goal,state.backward))
            candidates=next(batches,None)
            if candidates is None:continue
            stats['cheap_candidates'] += len(candidates)
            rows=candidates.rows
            approaches,landings=points[rows[:,0].astype(int)],points[rows[:,1].astype(int)]
            near,far,endpoint=(landings,approaches,start) if state.backward else (approaches,landings,goal)
            ranks=state.cost+np.linalg.norm(near-state.pose,axis=1)+rows[:,3]+np.linalg.norm(far-endpoint,axis=1)
            # The globally sorted producer remains visible independently of
            # this batch's exact costs. Refinement/pruning cannot hide unseen
            # candidates with a smaller bound.
            push(rank,'pair',(state,destination,batches),state.backward,
                 estimate=float(np.max(ranks)))
            indices=np.unique(rows[:,:2].astype(int))
            missing=[int(i) for i in indices if int(i) not in snaps]
            walking_batch((points[i],points[i]) for i in missing)
            for i in missing:
                support=walks[(tuple(points[i]),tuple(points[i]))]
                snaps[i]=np.array(support.points[0]) if support.status=='complete' else None
            valid=[];pairs=[]
            for i,row in enumerate(rows):
                a,b=snaps[int(row[0])],snaps[int(row[1])]
                mode=('drop','glide')[int(row[2])]
                if a is None or b is None or geometry.kind(a,b,(mode,))!=mode:continue
                near,far=(b,a) if state.backward else (a,b)
                pairs.append((near,state.pose) if state.backward else (state.pose,near))
                valid.append(i)
            walking_batch(pairs)
            accepted=[];exact=[];safe_bounds=[]
            for i,pair in zip(valid,pairs):
                approach=walks[(tuple(pair[0]),tuple(pair[1]))]
                if approach.status!='complete':continue
                row=rows[i];a,b=snaps[int(row[0])],snaps[int(row[1])]
                far=a if state.backward else b
                exact.append(state.cost+approach.length+np.linalg.norm(a-b)+np.linalg.norm(far-endpoint))
                safe_bounds.append(state.cost+np.linalg.norm(a-state.pose)+np.linalg.norm(a-endpoint) if state.backward else
                    state.cost+approach.length+np.linalg.norm(a-endpoint))
                accepted.append(i)
            if not accepted:continue
            candidates=PortalSet(rows[accepted]);ranks=np.asarray(exact)
            next_candidate(PortalWork(state,destination,candidates,np.argsort(ranks,kind='stable'),ranks,np.asarray(safe_bounds)))
            continue
        work=payload;state=work.state
        row_id=int(work.order[work.cursor])
        candidate=work.candidates[row_id]
        next_candidate(replace(work,cursor=work.cursor+1))
        if limits.max_candidates is not None and stats['candidates_checked'] >= limits.max_candidates:
            unfinished=rank
            break
        key=(candidate.source,candidate.target,candidate.mode)
        fact_key=str(key)
        # A completed geometric rejection is independent of this query's
        # approach route. Discard it BEFORE snapping/walking native queries.
        if key in actions and actions[key] is None:
            continue
        if key not in actions and fact_key in atlas.air and atlas.air[fact_key] is None:
            actions[key]=None
            stats['air_cache_hits'] += 1
            stats['candidates_checked'] += 1
            continue
        a,b=snap(candidate.source),snap(candidate.target)
        if a is None or b is None or geometry.kind(a,b,(candidate.mode,)) != candidate.mode:continue
        before=walking(b,state.pose) if state.backward else walking(state.pose,a)
        if before.status != 'complete':continue
        if key not in actions:
            stats['candidates_checked'] += 1
            if fact_key in atlas.air:
                actions[key]=atlas.air[fact_key]
                stats['air_cache_hits'] += 1
            else:
                actions[key]=geometry.connect(a,b,candidate.mode,deadline=deadline,navigator=nav)
                if ((actions[key] is not None or perf_counter() < deadline) and
                        not getattr(geometry.scene,'coverage_requests',None) and not getattr(geometry.scene,'missing_blocks',None)):
                    atlas.air[fact_key]=actions[key]
                    atlas.dirty=True
        action=actions[key]
        if action is None:continue
        actual_source=boundaries.component(action.points[0])
        actual_target=boundaries.component(action.points[-1])
        if state.backward:
            if actual_target!=int(index.regions[state.region]):continue
            before=walking(action.points[-1],state.pose)
            destination=region_index[actual_source]
        else:
            if actual_source!=int(index.regions[state.region]):continue
            destination=region_index[actual_target]
        if before.status=='complete':
            if state.backward:
                publish(destination,state.region,action)
            else:
                publish(state.region,destination,action)
            accept(state,destination,before,action)
    deferred_coverage.update(getattr(geometry.scene,'coverage_requests',()))
    deferred_missing.update(getattr(geometry.scene,'missing_blocks',()))
    if hasattr(geometry.scene,'coverage_requests'):geometry.scene.coverage_requests.update(deferred_coverage)
    if hasattr(geometry.scene,'missing_blocks'):geometry.scene.missing_blocks.update(deferred_missing)
    if deferred_coverage or deferred_missing:
        stats['coverage_requests']=sorted(deferred_coverage)
        stats['missing_blocks']=sorted(deferred_missing)
    interrupted = bool(queue) or bool(np.isfinite(unfinished))
    stats['budget_exhausted'] = interrupted
    lower=min(queue.minimum,unfinished,upper)
    stats['sampled_frontier_bound']=float(lower) if np.isfinite(lower) else None
    stats['upper_bound']=upper if np.isfinite(upper) else None
    # These are sampled proposals and experimental motion envelopes, not a
    # continuous-world optimality certificate.
    stats['search_exhausted']=not interrupted
    if incumbent:
        return result('conditional' if any(s.mode!='walk' or s.conditions for s in incumbent) else 'complete',incumbent)
    return result('coverage_required' if stats.get('coverage_requests') else
                  'search_limit' if stats['budget_exhausted'] else 'no_candidate_at_resolution')
