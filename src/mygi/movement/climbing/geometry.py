"""Discover ascents by following contact geometry, never endpoint pairs.

The same upward path can be discovered from a lower floor or in reverse from
an upper rim. Reverse exploration is not permission to descend in execution.
Floor support, contact continuity and body clearance are separate checks.
None of the geometric resolutions below is a measured game trigger angle.
"""
from dataclasses import dataclass, replace
from time import perf_counter
from heapq import heappush, heappop
from itertools import count

import numpy as np
from scipy.spatial import cKDTree

from mygi.movement.types import ActionPhase, ActionSegment
from mygi.world.body import excluded_path, swept_body_clear
from .model import wall_displacement


def contact_steps(scene, contact, normal, commands, distance, *, reach=.9, standoff=0.):
    """Batch native motion-first / full-normal reacquisition for wall inputs.

    CN 7.2 RVA 0x1059ab40 supplies the probe order and directions. Our body
    standoff/reach remain geometric envelopes, not recovered game constants.
    Native corner fallback and slope configuration are separate from this rule.
    """
    normal = np.asarray(normal, float)
    contact = np.asarray(contact, float)
    predicted = np.array([contact+wall_displacement(normal,k,distance) for k in commands])
    outward = normal/np.linalg.norm(normal)
    origin = contact+outward*standoff
    motion_hits = scene.segments(np.repeat(origin[None,:],len(commands),axis=0),
                                 predicted+outward*standoff) if distance > 1e-8 else [[] for _ in commands]
    result, reacquire = [None]*len(commands), []
    for i, hits in enumerate(motion_hits):
        blocking = next((h for h in hits if h.distance > 1e-7 and
                         np.dot(h.normal,predicted[i]-contact) < -1e-7),None)
        if blocking is None:
            reacquire.append(i)
        elif np.linalg.norm(np.asarray(blocking.normal)[[0,2]]) > 1e-6 and np.dot(blocking.normal,outward) > 0:
            result[i] = blocking
    if reacquire:
        p = predicted[reacquire]
        crossings = scene.segments(p+outward*max(reach,standoff), p-outward*reach)
        for i,hits in zip(reacquire,crossings):
            if not hits:
                continue
            hit = hits[0]
            if (np.linalg.norm(np.asarray(hit.normal)[[0,2]]) > 1e-6 and
                    np.dot(hit.normal,outward) > 0 and
                    np.linalg.norm(np.asarray(hit.position)-contact) <= distance+reach):
                result[i] = hit
    return result


def contact_step(scene, contact, normal, keys, distance, *, reach=.9, standoff=0.):
    return contact_steps(scene,contact,normal,(keys,),distance,reach=reach,standoff=standoff)[0]


def bind_normals(scene, action):
    """Attach actual collision-face normals to a selected cached v6 W trace.

    Does not infer normals from XZ drift or mutate cached geometry facts.
    New traces already retain their original contact normals.
    """
    if action.mode != 'climb' or tuple(p.kind for p in action.phases) != ('attach','ascend','mantle') or action.phases[1].normals:
        return action
    attach, ascent, mantle = action.phases
    inward = (np.asarray(ascent.points[0])-attach.points[0])[[0, 2]]
    if np.linalg.norm(inward) < 1e-6:
        raise ValueError('Cached wall trace lacks an attachment direction')
    outward = -inward/np.linalg.norm(inward)
    height = action.requirements['contact_height']
    distance = action.requirements['wall_standoff']
    normals = []
    for point in ascent.points:
        a = np.asarray(point, float)+[0., height, 0.]
        b = a.copy()
        a[[0, 2]] += outward*.1
        b[[0, 2]] -= outward*(distance+.9)
        hits = scene.segments([a], [b])[0]
        if not hits or np.dot(np.asarray(hits[0].normal)[[0, 2]], outward) <= 0:
            raise ValueError('Cached wall trace cannot recover its contact surface')
        normal = np.asarray(hits[0].normal)
        outward = normal[[0, 2]]/np.linalg.norm(normal[[0, 2]])
        normals.append(tuple(normal))
    return replace(action, phases=(attach, replace(ascent, normals=tuple(normals)), mantle))


@dataclass(frozen=True)
class WallLaunch:
    foot: tuple
    direction: tuple
    refinement: int = 0


class SurfaceClimbs:
    def __init__(self, nav, boundaries, geometry):
        self.nav, self.boundaries, self.geometry = nav, boundaries, geometry
        self.scene = geometry.scene
        self.launch_cache = {}
        self.work = {}
        self.progress = {}
        self.branching = set()
        self.edges = {}
        self.clear_edges = {}
        self.supports = {}
        self.probes = {}
        self.step = .35
        # Geometric upright-body envelope, NOT a measured attachment distance.
        # A vertical wall sample starts at torso height. On an inward slope
        # the lowest capsule sphere becomes its support contact instead.
        # The axis retains one fixed horizontal wall standoff.
        # A roof must block the body instead of pushing its axis farther away.
        self.contact_height = geometry.height/2
        self.standoff = geometry.radius+.12+.08

    def launches(self, component, backward=False):
        """Cheap local launch directions; rays are evaluated only on expansion."""
        key = (component, backward)
        if key not in self.launch_cache:
            rows = self.boundaries.launches(component, spacing=self.geometry.limits.spacing)
            seeds = {}
            cell = self.boundaries.profile['cellSize']
            for row in rows:
                foot, outward = row[:3], row[3:]
                side = np.array([-outward[1], outward[0]])
                for angle in (-np.pi/4, 0., np.pi/4):
                    direction = outward*np.cos(angle)+side*np.sin(angle)
                    # Shared raster corners do not create new physical entries.
                    bucket = (*np.round(foot/cell).astype(int), *np.round(direction*4).astype(int))
                    seeds.setdefault(bucket, WallLaunch(tuple(foot), tuple(direction)))
            # Try spatially distinct approaches before refining raster corners.
            # Fine entries stay in the search queue: this is scheduling, never
            # a top-N discard or a declaration that a failed coarse cell is shut.
            coarse = self.geometry.limits.spacing
            representatives = {}
            for seed in seeds.values():
                position=np.array(seed.foot)/coarse
                bucket=(*np.floor(position).astype(int),*np.round(np.array(seed.direction)*4).astype(int))
                distance=float(np.linalg.norm(position-np.floor(position)-.5))
                if bucket not in representatives or distance < representatives[bucket][0]:
                    representatives[bucket]=(distance,seed)
            primary={seed for _,seed in representatives.values()}
            self.launch_cache[key] = tuple(WallLaunch(seed.foot,seed.direction,int(seed not in primary))
                                           for seed in seeds.values())
        return self.launch_cache[key]

    def trace(self, launch, component, *, backward=False, deadline=float('inf'), max_length=float('inf')):
        work = self.trace_steps(launch, component, backward=backward, max_length=max_length)
        while perf_counter() < deadline:
            try:
                next(work)
            except StopIteration as completed:
                return completed.value
        return None

    def advance(self, launch, component, *, backward=False,max_length=float('inf')):
        """One expansion per scheduler turn; unfinished work is not a rejection."""
        key = (launch, int(component), backward,max_length)
        if key not in self.work:
            self.work[key] = self.trace_steps(launch, component, backward=backward,max_length=max_length)
        try:
            self.progress[key]=next(self.work[key])
            return None, False
        except StopIteration as completed:
            del self.work[key]
            self.progress.pop(key,None)
            self.branching.discard(key)
            return completed.value, True

    def estimate(self,launch,component,backward,endpoint,*,max_length=float('inf')):
        key=(launch,int(component),backward,max_length)
        progress=self.progress.get(key)
        if progress is None:return None,0.,False
        point,length=progress
        return float(np.linalg.norm(np.asarray(point)-endpoint)),length,key in self.branching

    def probe_launches(self, launches, *, backward=False):
        """Batch the three attachment rays of independent wall entrances.

        Results contain original collision hits only. They do not assert body
        clearance, floor support, a traversable ascent, or a task destination.
        """
        missing=[launch for launch in dict.fromkeys(launches) if (launch,backward) not in self.probes]
        if not missing:return
        starts=[];ends=[]
        for launch in missing:
            a,b=self._probe_segments(launch,backward)
            starts.extend(a);ends.extend(b)
        hits=self.scene.segments(starts,ends)
        for i,launch in enumerate(missing):
            self.probes[(launch,backward)]=tuple(hits[3*i:3*i+3])

    def _probe_segments(self, launch, backward):
        foot, direction = np.array(launch.foot), np.array(launch.direction)
        starts, ends = [], []
        sign = -1 if backward else 1
        for local_height in (.35, .9, self.geometry.height-self.geometry.radius):
            offset = sign*local_height
            a, b = foot.copy(), foot.copy()
            a[1] += offset; b[1] += offset
            if backward:
                a[[0, 2]] += direction*1.8
                b[[0, 2]] -= direction*.8
            else:
                b[[0, 2]] += direction*2.
            starts.append(a); ends.append(b)
        return starts,ends

    def trace_steps(self, launch, component, *, backward=False, max_length=float('inf')):
        foot=np.array(launch.foot)
        attachments=tuple(self.attachments(launch,backward=backward))
        # Finish the deterministic control on every attachment before branching
        # around an obstruction on any one of them.
        for straight_only in (True,False):
            if not straight_only:self.branching.add((launch,int(component),backward,max_length))
            for hit,normal in attachments:
                found = yield from self._search_steps(foot,np.array(hit.position),normal,component,
                    backward=backward,max_length=max_length,target_component=None,
                    straight_only=straight_only)
                if found is not None:return found
        return None

    def attachments(self,launch,*,backward=False):
        """Cheap original-surface checks shared by scheduling and full tracing."""
        foot=np.asarray(launch.foot)
        starts,ends=self._probe_segments(launch,backward)
        self.probe_launches((launch,),backward=backward)
        for a, b, crossings in zip(starts, ends, self.probes[(launch,backward)]):
            for hit in crossings:
                normal = np.array(hit.normal)
                if normal@(b-a) >= -1e-6 or np.linalg.norm(normal[[0, 2]]) < 1e-6:
                    continue
                if normal[1] >= np.cos(np.radians(self.boundaries.profile['maxSlope'])):
                    continue
                axis = self.axis(hit.position, normal)
                if not backward and abs(axis[1]-foot[1]) > self.step:
                    continue
                if np.linalg.norm((axis-foot)[[0, 2]]) > 2.:
                    break
                yield hit,normal
                break

    def wall_face(self, normal):
        """Floor contacts cannot authorize an initial wall attachment."""
        return (np.linalg.norm(np.asarray(normal)[[0, 2]]) >= 1e-6 and
                normal[1] < np.cos(np.radians(self.boundaries.profile['maxSlope'])))

    def axis(self, contact, normal):
        normal = np.asarray(normal)
        horizontal = np.linalg.norm(normal[[0, 2]])
        p = np.array(contact, float)
        p[1] -= self.contact_height
        p[[0, 2]] += normal[[0, 2]]/horizontal*self.standoff
        if normal[1] > 1e-6:
            # Signed plane distance of the bottom capsule sphere must clear
            # its inflated radius. Raise the feet on an inward slope; never
            # move the body away from an outward roof to make it pass.
            minimum_y = (contact[1]+(self.geometry.radius+.08-horizontal*self.standoff)
                         /normal[1]-self.geometry.radius-.12)
            p[1] = max(p[1],minimum_y)
        return p

    def mantle(self, contact, normal, axis, landing):
        """One rim-crossing rule in execution order, for either search side."""
        g = self.geometry
        if not 0. <= landing[1]-axis[1] <= g.height-g.radius:
            return None
        outward = normal[[0,2]]/np.linalg.norm(normal[[0,2]])
        delta = (landing-contact)[[0,2]]
        inward = -float(delta@outward)
        lateral = abs(float(delta@np.array([-outward[1],outward[0]])))
        if not 0. < inward <= 2*g.radius+2*self.boundaries.profile['cellSize']:
            return None
        if lateral > g.radius:
            return None
        lifted = axis.copy(); lifted[1] = landing[1]+.12
        return [axis, lifted, landing]

    def _follow_steps(self, foot, contact, normal, component, *, backward=False,
                      max_length=float('inf'), target_component=None):
        # Prefer a continuous command whenever it reaches a supported floor.
        # Obstructed walls retain the complete eight-direction search; short
        # diagonal fragments must not replace an already valid simple ascent.
        for straight_only in (True, False):
            found = yield from self._search_steps(foot, contact, normal, component,
                backward=backward,max_length=max_length,target_component=target_component,
                straight_only=straight_only)
            if found is not None:
                return found
        return None

    def _search_steps(self, foot, contact, normal, component, *, backward,
                      max_length, target_component, straight_only):
        """Search wall-relative controls, with landings discovered from geometry.

        Length minus signed rise is a nonnegative edge cost: prefer climbing
        directly, retain sideways/downward alternatives without a top-N cutoff.
        Contact cells deduplicate only at the geometric sampling resolution.
        """
        sign = -1 if backward else 1
        g = self.geometry
        if not self.wall_face(normal) or not g.ground_join(foot, foot):
            return None
        first = self.axis(contact, normal)
        connector = self.mantle(contact, normal, first, foot) if backward else [foot, first]
        if connector is None or not swept_body_clear(self.scene, connector, g.radius, g.height):
            return None
        # contact, normal, body axis, path length, parent index, incoming keys
        nodes = [(contact, normal, first,
                  float(np.linalg.norm(np.diff(connector, axis=0), axis=1).sum()), -1, ())]
        pending, serial, best = [], count(), {}
        heappush(pending, (0., next(serial), 0))
        # Map-owned discovery must aim at supported exits, not merely maximize
        # elevation. On an overhang the latter expands whole wall ribbons before
        # trying the short lateral path to a real rim. These targets only order
        # work; no target task point or candidate cutoff enters the map fact.
        spans,_,labels,_=self.boundaries.landing_spans
        targets=spans.reshape(-1,3)
        eligible=sign*(targets[:,1]-foot[1])>=.8
        if target_component is not None:
            eligible &= np.repeat(labels,2)==target_component
        if np.isfinite(max_length):
            eligible &= np.linalg.norm(targets-foot,axis=1)<=max_length
        target_tree=cKDTree(targets[eligible]) if np.any(eligible) else None

        def bucket(point, face_normal):
            return (*np.round(point/(self.step*.6)).astype(int),
                    *np.round(face_normal*4).astype(int))

        best[bucket(contact, normal)] = nodes[0][3]
        while pending:
            _, _, index = heappop(pending)
            # Every contact step yields, including a straight W/S run. Source
            # geometry checks can be expensive; a tall ordinary wall must not
            # hide the query deadline inside one generator advancement.
            contact, normal, p, length, parent, _ = nodes[index]
            yield tuple(p),length
            identity = bucket(contact, normal)
            if index:
                if length >= best.get(identity,float('inf'))-1e-7:
                    continue
                previous = nodes[parent][2]
                edge = (*previous,*p)
                if edge not in self.clear_edges:
                    self.clear_edges[edge] = (swept_body_clear(self.scene,[previous,p],g.radius,g.height)
                                             and not excluded_path([previous,p],g.exclusions,g.radius,g.height))
                if not self.clear_edges[edge]:
                    continue
                best[identity] = length
            for _, label, b in self.boundaries.nearby_landings(p, 2.):
                if target_component is not None and label != target_component:
                    continue
                if sign*(b[1]-foot[1]) < .8:
                    continue
                if backward:
                    if not -.3 <= p[1]-b[1] <= self.step:
                        continue
                    exit_points = [b, p]
                else:
                    exit_points = self.mantle(contact, normal, p, b)
                    if exit_points is None:
                        continue
                if not swept_body_clear(self.scene, exit_points, g.radius, g.height):
                    continue
                support_key = tuple(b)
                if support_key not in self.supports:
                    support = self.nav.route(b, b, horizontal_tolerance=.25, vertical_tolerance=.4)
                    self.supports[support_key] = support.points[0] if support.status == 'complete' else None
                if self.supports[support_key] is None:
                    continue
                landing = np.array(self.supports[support_key])
                if not g.ground_join(landing, landing):
                    continue
                if backward:
                    # Reverse contact integration is not the inverse of the
                    # native motion-first probes on folded faces. It discovers
                    # an entrance only; acceptance always uses a fresh forward
                    # search, with the same controls and collision rules.
                    forward = yield from self._follow_steps(landing, contact, normal, label,
                        max_length=max_length, target_component=component)
                    if forward is not None:
                        return label, forward[1]
                    continue
                chain, at = [], index
                while at >= 0:
                    chain.append(nodes[at])
                    at = nodes[at][4]
                chain.reverse()
                path = [node[2] for node in chain]
                normals = [tuple(node[1]) for node in chain]
                inputs = [node[5] for node in chain[1:]]
                points = [foot, *path, *exit_points[1:-1], landing]
                attachment, mantle = connector, [*exit_points[:-1], landing]
                points = np.asarray(points)
                points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1)>1e-6]]
                total = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                if total > max_length or excluded_path(points, g.exclusions, g.radius, g.height):
                    continue
                if not swept_body_clear(self.scene, points, g.radius, g.height):
                    continue
                tuples = tuple(map(tuple, points))
                action=ActionSegment('climb', tuples, tuples, total,
                    ('Wall attachment and mantle require game verification',
                     'Body shape and motion parameters require calibration'),
                    dict(height_change=float(points[-1,1]-points[0,1]),
                         horizontal_distance=float(np.linalg.norm((points[-1]-points[0])[[0,2]])),
                         body_radius=g.radius, body_height=g.height,
                         foot_clearance=.12, surface_following=1.,
                         contact_height=self.contact_height, wall_standoff=self.standoff),
                    phases=(ActionPhase('attach', tuple(map(tuple, attachment))),
                            ActionPhase('ascend', tuple(map(tuple, path)),
                                        inputs[0] if inputs else ('W',), tuple(normals), tuple(inputs)),
                            ActionPhase('mantle', tuple(map(tuple, mantle)))))
                if g.resources is None or g.resources.accepts(action):
                    return label,action
            for keys, qcontact, qnormal, q, distance in self.neighbors(contact, normal):
                if straight_only and keys != (('S',) if backward else ('W',)):
                    continue
                cost = length+distance
                key = bucket(qcontact, qnormal)
                if cost >= best.get(key, float('inf'))-1e-7 or cost > max_length:
                    continue
                nodes.append((qcontact, qnormal, q, cost, index, keys))
                priority = cost+(float(target_tree.query(q)[0]) if target_tree is not None
                                 else -sign*(q[1]-first[1]))
                heappush(pending, (priority, next(serial), len(nodes)-1))
        return None

    def neighbors(self, contact, normal):
        """Map-owned geometric edges, shared across entries and query resumptions.

        This cache contains no task goal, stamina reading, search deadline or
        native speed assumption. Coordinates round at nanometre-scale noise.
        """
        identity = (*np.round(contact,8), *np.round(normal,8))
        if identity not in self.edges:
            g, result = self.geometry, []
            p = self.axis(contact, normal)
            commands = (('W',), ('S',), ('A',), ('D',),
                        ('W','A'), ('W','D'), ('S','A'), ('S','D'))
            hits = contact_steps(self.scene,contact,normal,commands,self.step,standoff=self.standoff)
            for keys,hit in zip(commands,hits):
                if hit is None:
                    continue
                qcontact, qnormal = np.array(hit.position), np.array(hit.normal)
                q = self.axis(qcontact, qnormal)
                distance = float(np.linalg.norm(q-p))
                if distance < self.step*.1 or distance > self.step*3:
                    continue
                result.append((keys,qcontact,qnormal,q,distance))
            self.edges[identity] = tuple(result)
        return self.edges[identity]
