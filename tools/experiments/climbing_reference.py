"""Historical wall-chart experiments, outside the production capability.

These are explicit climb actions, never hidden walking links. Landing height is
conditional on completing the climb; it is not a measured avatar altitude.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from heapq import heappop, heappush
from itertools import count
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import trimesh


@dataclass(frozen=True)
class ClimbTransition:
    approach: tuple[float,float,float]
    lower_edge: tuple[float,float,float]
    upper_edge: tuple[float,float,float]
    landing: tuple[float,float,float]
    heading: float
    rise: float
    wall_hits: tuple[tuple[float,float,float], ...]
    wall_path: tuple[tuple[float,float,float], ...]
    wall_normals: tuple[tuple[float,float,float], ...]
    field_verified: bool = False

    @property
    def route_cost(self):
        # Distance preference only; includes sideways/downward wall travel.
        points=np.array([self.approach,*self.wall_path,self.upper_edge,self.landing])
        return 3 * float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())


@dataclass(frozen=True)
class ClimbRoute:
    transitions: tuple[ClimbTransition, ...]
    walking_length: float
    goal: tuple[float,float,float]

    @property
    def route_cost(self):
        return self.walking_length + sum(t.route_cost for t in self.transitions)

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(ClimbTransition(**t) for t in data['transitions']),
                   data['walking_length'], tuple(data['goal']))


from mygi.navigation.boundaries import WalkBoundaries


def wall_path(scene, lower, upper, *, radius=.45, height=1.8,
              lateral_range=6., spacing=.5, inward=None, attached=False, deadline=float('inf'), allowed_keys=None):
    """A* on an exterior wall chart, with body/head clearance on every edge.

    Edges include up, down and lateral travel. A blocked vertical column is
    removed from this chart, not declared proof that the entire wall is closed.
    The chart is local and finite; it is not a globally optimal surface solver.
    """
    lower,upper=np.asarray(lower,float),np.asarray(upper,float)
    direction=np.array((upper-lower)[[0,2]] if inward is None else inward,dtype=float)
    if np.linalg.norm(direction)<.2 or upper[1]-lower[1]<(.1 if attached else .8):return None
    direction/=np.linalg.norm(direction)
    depth=float(np.dot((upper-lower)[[0,2]],direction))
    side=np.array([-direction[1],direction[0]])
    goal_offset=float(np.dot((upper-lower)[[0,2]],side))
    lateral_range=max(lateral_range,abs(goal_offset)+1.)
    columns=np.arange(-int(np.ceil(lateral_range/spacing)),int(np.ceil(lateral_range/spacing))+1)*spacing
    bottom=lower[1]-2. if attached else lower[1]+.2
    heights=np.linspace(bottom,upper[1]-.15,
                        max(2,int(np.ceil((upper[1]-.15-bottom)/.4))+1))
    shape=(len(heights),len(columns));center=len(columns)//2
    origins=np.repeat(lower[None,:],np.prod(shape),axis=0)
    origins[:,1]=np.repeat(heights,len(columns))
    origins[:,[0,2]]+=np.tile(columns,len(heights))[:,None]*side-direction*2.
    ends=origins.copy();ends[:,[0,2]]+=direction*(max(1.,depth)+3.)
    points=np.full((*shape,3),np.nan);normals=points.copy()
    populated=set()
    def populate(indices):
        indices=[i for i in indices if i not in populated]
        if not indices:return
        populated.update(indices)
        for i,hits in zip(indices,scene.segments(origins[indices],ends[indices])):
            outward=[h for h in hits if np.dot(np.array(h.normal)[[0,2]],direction)<-.25]
            if not outward:continue
            hit=outward[0]
            if not -.25<=hit.normal[1]<.85:continue
            r,c=divmod(i,len(columns))
            points[r,c]=hit.position
            outward=np.array(hit.normal)[[0,2]]
            horizontal_normal=np.linalg.norm(outward)
            outward/=horizontal_normal
            # Contact is a wall surface sample, not the capsule's foot axis.
            # Hanging below a slightly overhanging face places the body farther
            # outside so its head clears that SAME plane. A separate rock lip
            # must still pass the complete scene clearance test.
            offset=(radius+.08+max(0.,-hit.normal[1])*(height-radius))/horizontal_normal
            points[r,c,[0,2]]+=outward*offset
            normals[r,c]=hit.normal

    valid={};edges={}
    def clear(node):
        if node not in valid:
            p=points[node]
            valid[node]=bool(np.isfinite(p).all() and scene.capsules_clear(
                [p+[0,radius,0]],[p+[0,height-radius,0]],radius))
        return valid[node]

    def connected(a,b):
        key=(a,b) if allowed_keys is not None else tuple(sorted((a,b)))
        if key not in edges:
            p,q=points[a],points[b]
            delta=q-p
            # No jumping between detached wall sheets or through an overhang.
            inward=float(np.dot(delta[[0,2]],direction))
            vertical=delta[1]
            continuous=(np.linalg.norm(delta)<=1.5 and
                        (vertical*inward>=-.025 if abs(vertical)>.05 else abs(inward)<.5))
            if continuous and allowed_keys is not None:
                continuous = wall_keys(delta,normals[a]) in allowed_keys
            if continuous:
                span=np.linspace(p,q,max(3,int(np.ceil(np.linalg.norm(delta)/.12))+1))
                continuous=scene.capsules_clear(span+[0,radius,0],span+[0,height-radius,0],radius)
            edges[key]=bool(continuous)
        return edges[key]

    def swept(polyline):
        span=[]
        for a,b in zip(polyline,polyline[1:]):
            span.extend(np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/.12))+1)))
        span=np.array(span)
        return scene.capsules_clear(span+[0,radius,0],span+[0,height-radius,0],radius)

    # A body touches the wall at torso height before its feet leave the ground;
    # a ledge's final metre is a mantle. Demanding a wall exactly at both foot
    # heights rejects ordinary ramps/rounded ledges created by Recast erosion.
    # These short connectors still need full capsule clearance, not snap-through.
    starts=[];goals=set()
    goal_column=int(np.argmin(abs(columns-goal_offset)))
    start_row=int(np.argmin(abs(heights-lower[1])))
    populate([row*len(columns)+column for row,y in enumerate(heights)
              for column in {center,goal_column}
              if (row==start_row if attached else y-lower[1]<=1.2) or upper[1]-y<=1.2])
    for row,y in enumerate(heights):
        node=(row,center)
        if (row==start_row if attached else y-lower[1]<=1.2) and clear(node) and swept([lower,points[node]]):starts.append(node)
        node=(row,goal_column)
        if upper[1]-y<=1.2 and clear(node):
            lifted=points[node].copy();lifted[1]=upper[1]+.1
            if swept([points[node],lifted,upper]):goals.add(node)
    if not starts or not goals:return None
    populate(range(len(origins)))
    queue=[];cost={};previous={}
    for node in starts:
        g=float(np.linalg.norm(points[node]-lower))
        cost[node]=g;heappush(queue,(g+np.linalg.norm(points[node]-upper),g,node))
    while queue:
        if perf_counter()>=deadline:return None
        _,g,node=heappop(queue)
        if g!=cost[node]:continue
        if node in goals:
            route=[node]
            while route[-1] in previous:route.append(previous[route[-1]])
            route.reverse()
            # Retain surface samples; the controller derives wall-relative
            # directions and can follow curved contacts without camera turns.
            # A short ledge can share its attachment and mantle sample. Both
            # connectors were swept above; no wall-grid edge is needed then.
            return (tuple(tuple(points[n]) for n in route),
                    tuple(tuple(normals[n]) for n in route))
        r,c=node
        for dr,dc in ((1,0),(-1,0),(0,-1),(0,1),(1,-1),(1,1),(-1,-1),(-1,1)):
            other=(r+dr,c+dc)
            if not (0<=other[0]<shape[0] and 0<=other[1]<shape[1]):continue
            if not clear(other) or not connected(node,other):continue
            step=float(np.linalg.norm(points[other]-points[node]))
            trial=g+step
            if trial>=cost.get(other,float('inf')):continue
            cost[other]=trial;previous[other]=node
            heuristic=float(np.linalg.norm(points[other]-upper))
            heappush(queue,(trial+heuristic,trial,other))
    return None


def wall_evidence_batch(scene, lowers, uppers):
    """Identical three-ray wall evidence, batched across portal candidates."""
    lowers=np.asarray(lowers,float).reshape(-1,3)
    uppers=np.asarray(uppers,float).reshape(-1,3)
    if not len(lowers):return []
    delta=(uppers-lowers)[:,[0,2]]
    lengths=np.linalg.norm(delta,axis=1)
    usable=lengths>=.2
    directions=delta/np.maximum(lengths[:,None],.0001)
    sides=np.column_stack((-directions[:,1],directions[:,0]))
    starts=np.repeat(lowers[:,None,:],3,axis=1)
    ends=np.repeat(uppers[:,None,:],3,axis=1)
    offsets=np.array([-.35,0.,.35])[None,:,None]*sides[:,None,:]
    starts[:,:,[0,2]]+=offsets;ends[:,:,[0,2]]+=offsets
    heights=lowers[:,1]+np.minimum(1.,(uppers[:,1]-lowers[:,1])*.5)
    starts[:,:,1]=heights[:,None];ends[:,:,1]=heights[:,None]
    selected=np.flatnonzero(usable)
    results=[() for _ in lowers]
    if not len(selected):return results
    flat_starts=starts[selected].reshape(-1,3)
    flat_ends=ends[selected].reshape(-1,3)
    vectors=flat_ends-flat_starts
    vectors/=np.linalg.norm(vectors,axis=1)[:,None]
    rays=scene.segments(flat_starts,flat_ends)
    for j,i in enumerate(selected):
        samples=[]
        for k in range(3):
            ray=j*3+k
            valid=[h for h in rays[ray] if abs(h.normal[1])<.72 and abs(np.dot(h.normal,vectors[ray]))>.5]
            if not valid:break
            samples.append(min(valid,key=lambda h:h.distance).position)
        if len(samples)==3:results[int(i)]=tuple(samples)
    return results




def wall_evidence(scene, lower, upper):
    """Three torso-height rays must hit steep geometry across the ledge face."""
    return wall_evidence_batch(scene,[lower],[upper])[0]


def continuous_wall(scene, lower, upper, *, radius=.45, height=1.8, lateral_tolerance=.8):
    """Reject a ledge whose torso ray hides an air gap or an overhang above it.

    Sample the full ascent in XYZ. This establishes geometric wall continuity,
    not stamina sufficiency or a claim that game climbing has been verified.
    """
    direction=(upper-lower)[[0,2]]
    length=np.linalg.norm(direction)
    if length<.2:return False
    direction/=length
    side=np.array([-direction[1],direction[0]])
    heights=np.linspace(lower[1]+.15,upper[1]-.15,
                        max(2,int(np.ceil((upper[1]-lower[1])/.2))))
    starts=[];ends=[]
    for y in heights:
        for offset in (-lateral_tolerance,0.,lateral_tolerance):
            a=lower.copy();b=upper.copy()
            a[[0,2]]+=side*offset-direction*.5
            b[[0,2]]+=side*offset+direction*.5
            a[1]=b[1]=y;starts.append(a);ends.append(b)
    starts=np.array(starts);ends=np.array(ends)
    vectors=ends-starts;distances=np.linalg.norm(vectors,axis=1)
    vectors/=distances[:,None]
    selected=[]
    for vector,hits in zip(vectors,scene.segments(starts,ends)):
        # Outward-facing steep wall; downward-facing ceilings cannot be climbed.
        valid=[h for h in hits if -.25<=h.normal[1]<.85 and np.dot(h.normal,vector)<-.25]
        if not valid:return False
        selected.append(min(valid,key=lambda h:h.distance).position)
    wall=np.array(selected).reshape(-1,3,3)
    progress=np.einsum('ijk,k->ij',np.diff(wall[:,:,[0,2]],axis=0),direction)
    if not np.all(progress>=-.05):return False
    # The foot-level contact determines an exterior body axis. Test the full
    # upright capsule, including the head above that contact, across the XZ
    # observation corridor. Wall continuity alone says nothing about headroom.
    foot=wall.reshape(-1,3).copy()
    foot[:,[0,2]]-=direction*(radius+.05)
    bottom=foot.copy();top=foot.copy()
    bottom[:,1]+=radius;top[:,1]+=height-radius
    return scene.capsules_clear(bottom,top,radius)


class NoClimbRoute(ValueError):
    """A valid bounded search found no supported, competitive climb."""


from mygi.movement.climbing.model import wall_keys


class WallFollower:
    """Wall-relative control; lateral arrival is observed, vertical Y is a prior.

    Metric XZ anchors sloped/lateral travel. A purely vertical face has no such
    observability: active movement and image flow propagate a model hypothesis.
    Only the executor's supported landing check can complete the climb.
    """
    def __init__(self, points, normals, *, speed=1.5):
        self.points=np.asarray(points,float);self.normals=np.asarray(normals,float)
        if (self.points.ndim!=2 or self.points.shape[1]!=3 or
                self.normals.shape!=self.points.shape or not np.isfinite(self.points).all() or
                not np.isfinite(self.normals).all()):
            raise ValueError('Expected finite wall points and matching normals')
        self.distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.points,axis=0),axis=1))]
        if len(self.points)<2 or np.any(np.diff(self.distances)<=0):
            raise ValueError('A wall path needs distinct ordered surface samples')
        self.legs=[]
        for i,(a,b,n) in enumerate(zip(self.points,self.points[1:],self.normals)):
            keys=wall_keys(b-a,n)
            if not keys:raise ValueError('Wall path leaves its tangent surface')
            if self.legs and self.legs[-1][2]==keys:
                begin,_,_=self.legs[-1];self.legs[-1]=(begin,i+1,keys)
            else:self.legs.append((i,i+1,keys))
        self.leg=0;self.progress=0.;self.speed=speed
        self.last_captured=None

    def command(self, actual_xz, captured, *, moving=None, active_seconds=0.):
        if self.last_captured is not None and captured<=self.last_captured:
            raise ValueError('Wall observations must be ordered')
        dt=0. if self.last_captured is None else captured-self.last_captured
        self.last_captured=captured
        actual_xz=np.asarray(actual_xz,float)
        begin,end,keys=self.legs[self.leg]
        vertical=bool('W' in keys or 'S' in keys)
        anchored=False
        if vertical:
            if moving is not False:
                self.progress=min(self.distances[end],self.progress+self.speed*min(dt,active_seconds))
            candidates=np.arange(begin,end+1)
            errors=np.linalg.norm(self.points[candidates][:,[0,2]]-actual_xz,axis=1)
            near=candidates[errors<=max(.75,float(errors.min())+.15)]
            if len(near) and np.ptp(self.distances[near])<=1.5:
                nearest=near[np.argmin(np.linalg.norm(self.points[near][:,[0,2]]-actual_xz,axis=1))]
                self.progress=float(np.clip(self.distances[nearest],self.distances[begin],self.distances[end]))
                anchored=True
            reached=self.progress>=self.distances[end]-.05
        else:
            # Never finish lateral travel by elapsed input. A jammed A/D must
            # remain this leg even if the time prior predicts metres of travel.
            n=self.normals[end]
            right=np.array([-n[2],n[0]]);right/=np.linalg.norm(right)
            reached=abs((self.points[end,[0,2]]-actual_xz)@right)<=.55
            candidates=np.arange(begin,end+1)
            nearest=candidates[np.argmin(np.linalg.norm(self.points[candidates][:,[0,2]]-actual_xz,axis=1))]
            self.progress=float(self.distances[nearest]);anchored=True
        if reached and self.leg<len(self.legs)-1:
            self.progress=float(self.distances[end]);self.leg+=1
            begin,end,keys=self.legs[self.leg]
        index=min(end-1,max(begin,int(np.searchsorted(self.distances,self.progress,side='right')-1)))
        if 'W' not in keys and 'S' not in keys:
            target=self.points[end,[0,2]]-actual_xz
            correction=wall_keys([target[0],0.,target[1]],self.normals[index])
            keys=tuple(k for k in correction if k in ('A','D')) or keys
        fraction=np.clip((self.progress-self.distances[index])/
                         (self.distances[index+1]-self.distances[index]),0,1)
        estimate=self.points[index]+fraction*(self.points[index+1]-self.points[index])
        if 'W' in keys or 'S' in keys:
            n=self.normals[index]
            right=np.array([-n[2],n[0]]);right/=np.linalg.norm(right)
            sideways=float((estimate[[0,2]]-actual_xz)@right)
            if abs(sideways)>.8:
                keys=tuple(k for k in keys if k not in ('A','D'))+('D' if sideways>0 else 'A',)
        residual=float(np.min(np.linalg.norm(self.points[:,[0,2]]-actual_xz,axis=1)))
        return keys,dict(path_index=index,wall_leg=self.leg,progress=self.progress,
                         model_wall_xyz=estimate.tolist(),y_measured=False,
                         xz_anchor=anchored,xz_residual=residual)


class ClimbPlanner:
    """Own the static boundary index for one navigation/collision snapshot."""
    def __init__(self, nav, body):
        from mygi.world.geometry import TriangleScene
        self.nav,self.body=nav,body
        self.scene=TriangleScene.from_navigation(body.directory)

    @cached_property
    def boundaries(self):
        return WalkBoundaries(self.body)

    def plan(self, start, goal, *, max_rise=8., max_gap=4., max_cost=float('inf')):
        return _plan_climb(self, start, goal, max_rise=max_rise,
                           max_gap=max_gap, max_cost=max_cost)

    def recover(self, transition, model_wall_xyz, normal, observed_xz, *, excluded=(), seconds=8.):
        """Find another connected ledge exit after observed upward blockage.

        Height remains a model hypothesis. The changed wall path can include
        descending before moving sideways; its exit must still connect to the
        originally requested landing floor. No camera spin or timed wiggle.
        """
        from dataclasses import replace
        deadline=perf_counter()+seconds
        landing=np.array(transition.landing,float)
        boundary=self.boundaries.samples(self.boundaries.component(landing),spacing=1.)
        actual=np.asarray(observed_xz,float)
        normal=np.asarray(normal,float)
        right=np.array([normal[2],-normal[0]])
        right/=np.linalg.norm(right)
        candidates=[]
        for point in boundary:
            offset=point[[0,2]]-actual
            if not (2.5<=np.linalg.norm(offset)<=8. and abs(offset@right)>=2.):continue
            if abs(point[1]-landing[1])>2.:continue
            if any(np.linalg.norm(point[[0,2]]-np.asarray(p)[[0,2]])<2. for p in excluded):continue
            walk=self.nav.route(point,landing,horizontal_tolerance=.6,vertical_tolerance=.6)
            if walk.status!='complete':continue
            candidates.append((float(walk.length+np.linalg.norm(offset)),point,walk.points[0]))
        seed=np.array(model_wall_xyz,float)
        # XZ observes travel along the wall. The capsule's stand-off from its
        # contact plane differs from the avatar root; do not treat that normal
        # offset as an A/D error, or replan from a stale lateral position.
        seed[[0,2]]+=right*float((actual-seed[[0,2]])@right)
        for _,point,supported in sorted(candidates,key=lambda row:row[0]):
            if perf_counter()>=deadline:break
            if point[1]-seed[1]<.2:continue
            path=wall_path(self.scene,seed,point,radius=self.boundaries.profile['radius'],
                height=self.boundaries.profile['height'],inward=-normal[[0,2]],attached=True,
                deadline=deadline)
            if path is None:continue
            return replace(transition,lower_edge=tuple(seed),upper_edge=tuple(point),
                           landing=tuple(supported),rise=float(point[1]-seed[1]),
                           wall_path=path[0],wall_normals=path[1])
        raise NoClimbRoute('No supported alternate wall exit within 8m of the blockage')


def plan_climb(nav, body, start, goal, *, max_rise=8., max_gap=4.):
    """Find a walk/wall route; multiple climbs are ordinary graph edges."""
    return ClimbPlanner(nav, body).plan(
        start, goal, max_rise=max_rise, max_gap=max_gap)


def _plan_climb(planner, start, goal, *, max_rise, max_gap, max_cost):
    """Lazy A*: cheap geometric bounds first, actual walks and wall paths next.

    A state is a grounded landing, not merely a component: two different wall
    exits have different walking costs. Search stops at the first complete
    feasible route; no claim of a continuous globally shortest path is made.
    """
    from mygi.navigation.ground import ground_entry
    nav,body,scene=planner.nav,planner.body,planner.scene
    boundaries=planner.boundaries
    start,goal=np.asarray(start,float),np.asarray(goal,float)
    samples=[];labels=[]
    for component in np.unique(boundaries.labels):
        points=boundaries.samples(component,spacing=1.5)
        if not len(points):continue
        samples.extend(points);labels.extend([int(component)]*len(points))
    samples=np.asarray(samples);labels=np.asarray(labels)
    tree=cKDTree(samples[:,[0,2]])
    logging.getLogger(__name__).info('Indexed %d wall-boundary samples',len(samples))
    adjacency={};wall_cache={}

    def candidates(component):
        if component not in adjacency:
            pairs={}
            for ai in np.flatnonzero(labels==component):
                a=samples[ai]
                for bi in tree.query_ball_point(a[[0,2]],max_gap):
                    b=samples[bi];rise=b[1]-a[1]
                    gap=np.linalg.norm((b-a)[[0,2]])
                    if not .8<=rise<=max_rise or not .2<=gap<=rise:continue
                    bucket=tuple(np.floor(np.r_[a,b]/2.).astype(int))
                    # One spatial sample per 2m endpoint cell. This is an
                    # explicit resolution, not an arbitrary top-N candidate cap.
                    score=3*np.linalg.norm(b-a)
                    if bucket not in pairs or score<pairs[bucket][0]:
                        pairs[bucket]=(score,ai,bi)
            adjacency[component]=tuple(pairs.values())
            logging.getLogger(__name__).info('Component %d: %d candidate wall connections',component,len(pairs))
        return adjacency[component]

    counter=count();queue=[];best={};queried=0;expanded=0
    best_entry={}
    # (priority, serial, edge-or-state, payload)
    heuristic_weight=2.  # Feasible goal-directed route, explicitly not optimal A*.
    heappush(queue,(heuristic_weight*float(np.linalg.norm(goal-start)),next(counter),'state',
                    (start,0.,(),0.)))
    while queue:
        bound,_,kind,payload=heappop(queue)
        if kind=='edge':
            pose,g,transitions,walked,ai,bi=payload
            a,b=samples[ai],samples[bi]
            if best_entry.get((ai,bi),float('inf'))<=g+np.linalg.norm(a-pose):continue
            try:
                _,before=ground_entry(nav,body,pose,a,
                                     horizontal_tolerance=.6,vertical_tolerance=.6)
            except ValueError:continue
            entry_cost=g+before.length
            if best_entry.get((ai,bi),float('inf'))<=entry_cost:continue
            best_entry[(ai,bi)]=entry_cost
            lower_bound=g+before.length+3*np.linalg.norm(b-a)+np.linalg.norm(goal-b)
            if lower_bound>=max_cost:continue
            key=(ai,bi)
            if key not in wall_cache:
                queried+=1
                if queried%20==1:
                    logging.getLogger(__name__).info('Testing wall %d; expanded %d landings; queue %d',queried,expanded,len(queue))
                evidence=wall_evidence(scene,a,b)
                path=wall_path(scene,a,b,radius=boundaries.profile['radius'],
                               height=boundaries.profile['height']) if evidence else None
                wall_cache[key]=(evidence,path)
            evidence,path=wall_cache[key]
            if path is None:continue
            supported=body.route(b,b,horizontal_tolerance=.3,vertical_tolerance=.6)
            if supported.status!='complete':continue
            landing=tuple(supported.points[0])
            heading=float(np.degrees(np.arctan2(-(b[2]-a[2]),b[0]-a[0]))%360)
            transition=ClimbTransition(tuple(before.points[-1]),tuple(a),tuple(b),landing,
                heading,float(b[1]-a[1]),evidence,*path)
            next_g=g+before.length+transition.route_cost
            remaining=float(np.linalg.norm(goal-np.array(landing)))
            priority=next_g+heuristic_weight*remaining
            if next_g+remaining<max_cost:
                heappush(queue,(priority,next(counter),'state',
                    (np.array(landing),next_g,transitions+(transition,),walked+before.length)))
            continue
        pose,g,transitions,walked=payload
        component=boundaries.component(pose)
        key=(component,*np.round(pose/.75).astype(int))
        if g>=best.get(key,float('inf')):continue
        best[key]=g;expanded+=1
        after=nav.route(pose,goal,horizontal_tolerance=2.,vertical_tolerance=2.)
        if transitions and after.status=='complete' and g+after.length<max_cost:
            route=ClimbRoute(transitions,walked+after.length,tuple(after.points[-1]))
            return route,dict(queried_wall_paths=queried,expanded_landings=expanded,
                climbs=len(transitions),search_policy='first feasible lazy weighted A* (weight 2); 1.5m boundary / 2m pair resolution',
                cost_definition='walking length + 3 * wall path length; not calibrated time')
        for edge_cost,ai,bi in candidates(component):
            a,b=samples[ai],samples[bi]
            prefix=g+np.linalg.norm(a-pose)+edge_cost
            remaining=np.linalg.norm(goal-b)
            priority=prefix+heuristic_weight*remaining
            if prefix+remaining<max_cost:
                heappush(queue,(float(priority),next(counter),'edge',
                    (pose,g,transitions,walked,ai,bi)))
    raise NoClimbRoute(f'No supported walk/wall route at search resolution; '
                       f'{queried} wall paths checked, {expanded} landings expanded')
