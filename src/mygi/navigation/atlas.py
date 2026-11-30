"""Versioned map inputs and completed action checks shared across route queries.

No requested endpoint, stamina reading or open native process is retained here.
Map-owned unfinished wall checks resume across queries; they are not map facts.
"""
from dataclasses import asdict, replace
from collections import deque
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from mygi.world.geometry import TriangleScene
from .boundaries import WalkBoundaries
from .route import Connection
from .ledge_layer import LedgeLayer
from mygi.movement.types import ActionSegment
from .transitions import TransitionGeometry
from mygi.movement.climbing.geometry import SurfaceClimbs


class NavigationMap:
    # Change when contact validity, trajectory construction or required cache schema changes.
    # v10 prefers continuous ascents and verifies reverse proposals forward.
    revision = 'resource-bounded-forward-motion-20'

    def __init__(self, nav, limits, cache_directory: Path | None = None, *, boundaries=None, scene=None, connections=(), resources=None):
        self.resources=resources
        self.boundaries = boundaries if boundaries is not None else WalkBoundaries(nav)
        self.scene = scene if scene is not None else TriangleScene.from_navigation(nav.directory)
        self.seed_connections = tuple(connections)
        self.geometry = TransitionGeometry(self.scene, nav.metadata['profile'],
                                           nav.metadata.get('exclusions', []), limits, resources=resources)
        points, labels = [], []
        for component in np.unique(self.boundaries.labels):
            sample = self.boundaries.samples(component, spacing=limits.spacing)
            points.extend(sample)
            labels.extend([int(component)]*len(sample))
        self.points = np.asarray(points).reshape(-1,3)
        self.labels = np.asarray(labels, dtype=int)
        # Keep boundary indices stable for persisted air facts. Departures
        # stay on rims, but a landing may lie inside any convex Detour polygon.
        # Boundary-only landings miss clear ground beyond a cliff's obstructed
        # foot, even though the entire destination floor is walk-connected.
        self.departure_count = len(self.points)
        interiors,interior_labels=self.boundaries.interior_samples()
        self.points = np.vstack((self.points,interiors))
        self.labels = np.r_[self.labels,interior_labels]
        self.launches = {}
        self.climber = None
        self.climbs = {}
        self.climb_aliases = {}
        self.air = {}
        self.air_cursor = [0, 0]
        self.air_completed = False
        self.air_work = None
        self.climbs_completed = False
        self.climb_preparation = None
        self.actions_completed = False
        self.ledges = LedgeLayer()
        self.dirty = False
        self.path = None
        if cache_directory is not None:
            digest = self.fingerprint(nav.metadata, limits,resources)
            self.path = cache_directory/(digest+'.json')
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding='utf-8'))
                if data['revision'] != self.revision or data['fingerprint'] != digest:
                    raise ValueError('Traversal atlas version disagrees with map inputs')
                self.climbs = {k: None if v is None else (v[0], ActionSegment.from_document(v[1]))
                               for k,v in data['climbs'].items()}
                self.climb_aliases = data.get('climb_aliases',{})
                self.air = {k: None if v is None else ActionSegment.from_document(v)
                            for k,v in data['air'].items()}
                self.ledges = LedgeLayer(data.get('ledges'))
                self.air_cursor = data.get('air_cursor', [0, 0])
                self.air_completed = data.get('air_completed', False)
                self.climbs_completed = data.get('climbs_completed', False)
                self.actions_completed = data.get('actions_completed', False)

    @classmethod
    def prepared_connections(cls, metadata, limits, cache_directory, resources=None):
        """Read completed facts without loading collision geometry or a native process."""
        path = cache_directory/(cls.fingerprint(metadata, limits,resources)+'.json')
        if not path.exists():
            return (), False
        row = json.loads(path.read_text(encoding='utf-8'))
        if row['revision'] != cls.revision or row['fingerprint'] != path.stem:
            raise ValueError('Traversal atlas identity mismatch')
        # connections() only needs these completed, serialized fields.
        result = []
        for c in row.get('ledges', {}).get('connections', ()):
            result.append(Connection(c['source'], c['target'], ActionSegment.from_document(c['action'])))
        for key, value in row.get('climbs', {}).items():
            if value is None:
                continue
            component, backward, *_ = json.loads(key)
            label, action = value
            source, target = (label, component) if backward else (component, label)
            result.append(Connection(source, target, ActionSegment.from_document(action)))
        # Air labels are stored beside actions so readers need no sample mesh.
        for key, action in row.get('air', {}).items():
            if action is not None and key in row.get('air_components', {}):
                source, target = row['air_components'][key]
                result.append(Connection(source, target, ActionSegment.from_document(action)))
        result=[c for c in result if resources.accepts(c.action)] if resources is not None else [
            c for c in result if c.action.mode!='glide' or 'duration' in c.action.requirements]
        return tuple(result), bool(row.get('actions_completed', False))

    @classmethod
    def fact_revision(cls,resources=None):
        payload=json.dumps(asdict(resources) if resources else None,sort_keys=True,allow_nan=False)
        return cls.revision+':'+hashlib.sha256(payload.encode('utf-8')).hexdigest()

    @classmethod
    def fingerprint(cls, metadata, limits, resources=None):
        # Time and search-count budgets affect work scheduling, not map facts.
        spatial = {k:v for k,v in asdict(limits).items()
                   if k not in ('seconds','max_candidates','max_states','focal_factor')}
        inputs = {k:metadata[k] for k in ('geometry_sha256','navmesh_sha256',
                                          'exclusions_sha256','profile','bounds')}
        payload = json.dumps([cls.revision, inputs, spatial,asdict(resources) if resources else None], sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    @staticmethod
    def climb_key(launch, component, backward):
        # Preserve exact coordinates; rounding would merge different entrances.
        return json.dumps([int(component),bool(backward),list(map(float,launch.foot)),
                           list(map(float,launch.direction))])

    def trace(self, nav, climber, launch, component, backward, deadline):
        found, cached, _ = self._trace(nav, climber, launch, component, backward, deadline, False)
        return found, cached

    def advance_trace(self, nav, climber, launch, component, backward, deadline,*,max_length=float('inf')):
        return self._trace(nav, climber, launch, component, backward, deadline, True,max_length)

    def _trace(self, nav, climber, launch, component, backward, deadline, incremental,max_length=float('inf')):
        proposed = self.climb_key(launch, component, backward)
        key = self.climb_aliases.get(proposed,proposed)
        if key in self.climbs:
            return self.climbs[key], True, True
        # Entry support belongs to the map, not to an endpoint's approach
        # path. Resolve it once; rejected walls need no walking query at all.
        if proposed in self.climb_aliases:
            launch = replace(launch,foot=tuple(json.loads(key)[2]))
        else:
            support = nav.route(launch.foot,launch.foot,horizontal_tolerance=.25,vertical_tolerance=.4)
            if support.status != 'complete':
                self.climbs[proposed] = None
                self.dirty = True
                return None,False,True
            launch = replace(launch,foot=tuple(support.points[0]))
            key = self.climb_key(launch,component,backward)
            self.climb_aliases[proposed] = key
            self.dirty = True
        if key in self.climbs:
            return self.climbs[key],True,True
        if incremental:
            result, complete = climber.advance(launch, component, backward=backward,max_length=max_length)
        else:
            result = climber.trace(launch, component, backward=backward, deadline=deadline)
            complete = result is not None or perf_counter() < deadline
        # The atlas identity includes the fixed resource model. A rejection at
        # that full envelope is reusable; a tighter query bound is not.
        full_envelope=(max_length==float('inf') or self.resources is not None
                       and max_length==self.resources.climb_path_limit)
        if (complete and (result is not None or (full_envelope
                and not getattr(getattr(self,'scene',None),'coverage_requests',None)
                and not getattr(getattr(self,'scene',None),'missing_blocks',None)))):
            self.climbs[key] = result
            self.dirty = True
        return result, False, complete

    def connections(self, modes):
        """Completed directed actions; query costs and resources stay outside."""
        self.boundaries.prime_components(p for a in self.air.values() if a is not None
                                        for p in (a.points[0],a.points[-1]))
        seen=set()
        def unique(source,target,action):
            key=(source,target,action.mode,action.points)
            if action.mode=='glide' and 'duration' not in action.requirements:return None
            if self.resources is not None and not self.resources.accepts(action):return None
            if action.mode in modes and key not in seen:
                seen.add(key)
                return Connection(source,target,action)
        for c in self.seed_connections:
            connection=unique(c.source,c.target,c.action)
            if connection is not None:yield connection
        for c in self.ledges.connections:
            connection=unique(c.source,c.target,c.action)
            if connection is not None:yield connection
        for key,value in self.climbs.items():
            if value is None:continue
            component,backward,*_=json.loads(key)
            label,action=value
            source,target=(label,component) if backward else (component,label)
            connection=unique(source,target,action)
            if connection is not None:yield connection
        for key,action in self.air.items():
            if action is None:continue
            connection=unique(*self.air_components(action),action)
            if connection is not None:yield connection

    def air_components(self,action):
        """Actual propagated support layers, independent of proposed targets."""
        return tuple(self.boundaries.component(p) for p in (action.points[0],action.points[-1]))

    def prepare_climbs(self, nav, seeds, seconds, *, check=None, progress=None, resume=False):
        """Discover map connections even after a first query has found a route.

        Seeds are (ground component, reverse discovery) pairs. Each component
        keeps its full launch iterator; round-robin scheduling prevents a large
        boundary from starving newly found platforms. No candidate truncation,
        requested endpoint, resource reading or game input belongs to this bake.
        The caller commits completed facts with flush(), including on failure.
        """
        if not np.isfinite(seconds) or seconds<=0:
            raise ValueError('Preparation needs a positive finite time budget')
        started=perf_counter();deadline=started+seconds
        check = check or (lambda: None)
        progress = progress or (lambda **values: None)
        reported = started
        previous = (self.ledges.cursor, self.ledges.completed, len(self.ledges.connections))
        try:
            self.ledges.prepare(nav,self.boundaries,self.geometry,deadline,check=check,progress=progress)
        except BaseException:
            self.ledges.work = None
            raise
        finally:
            if previous != (self.ledges.cursor, self.ledges.completed, len(self.ledges.connections)):
                self.dirty = True
        if not self.ledges.completed:
            return dict(completed=False,ledge_launches=self.ledges.cursor,
                        ledge_connections=len(self.ledges.connections),ledges_completed=False,
                        checked=0,cache_hits=0,expansions=0,components=0,pending_components=0,
                        elapsed_ms=(perf_counter()-started)*1000)
        progress(ledge_launches=self.ledges.cursor,ledge_connections=len(self.ledges.connections),
                 ledges_completed=True)
        if self.climber is None:
            self.climber=SurfaceClimbs(nav,self.boundaries,self.geometry)
        climber=self.climber
        climber.nav=nav
        climber.launch_cache=self.launches
        if resume and self.climb_preparation is not None:
            pending,scheduled=self.climb_preparation
        else:
            pending,scheduled=deque(),set()
            if resume:
                self.climb_preparation=pending,scheduled
        known=set(map(int,self.boundaries.labels))
        def schedule(component,backward):
            check()
            pair=(int(component),bool(backward))
            if pair[0] not in known:raise ValueError('Unknown ground component')
            if pair not in scheduled:
                scheduled.add(pair)
                pending.append((pair,iter(climber.launches(*pair)),None))
        for component,backward in seeds:schedule(component,backward)
        checked=cache_hits=expansions=0
        while pending and perf_counter()<deadline:
            check()
            if perf_counter()-reported >= 1.:
                progress(checked=checked, cache_hits=cache_hits, expansions=expansions,
                         valid_connections=sum(v is not None for v in self.climbs.values()))
                reported = perf_counter()
            pair,launches,launch=pending.popleft()
            if launch is None:
                launch=next(launches,None)
                if launch is None:continue
                checked+=1
                pending.append((pair,launches,None))
            component,backward=pair
            found,cached,complete=self.advance_trace(nav,climber,launch,component,backward,deadline,
                max_length=self.resources.climb_path_limit if self.resources else float('inf'))
            expansions+=int(not cached);cache_hits+=int(cached)
            if not complete:pending.append((pair,None,launch))
            if found is not None:schedule(found[0],backward)
        return dict(completed=not pending,checked=checked,cache_hits=cache_hits,
                    ledge_launches=self.ledges.cursor,ledge_connections=len(self.ledges.connections),
                    ledges_completed=self.ledges.completed,
                    expansions=expansions,components=len(scheduled),
                    pending_components=len({task[0] for task in pending}),
                    elapsed_ms=(perf_counter()-started)*1000)

    def prepare_actions(self, nav, seconds, *, check=None, progress=None):
        """Endpoint-independent, resumable preparation of every basic motion mode.

        Air discovery uses spatial joins, not the Cartesian product of all floors.
        Time slices schedule work; they never turn unfinished checks into negatives.
        """
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError('Preparation needs a positive finite time budget')
        check = check or (lambda: None)
        progress = progress or (lambda **values: None)
        started = perf_counter()
        deadline = started+seconds
        if not self.climbs_completed:
            seeds = [(int(c), backward) for c in np.unique(self.boundaries.labels)
                     for backward in (False, True)]
            report = self.prepare_climbs(nav, seeds, seconds/2, check=check, progress=progress, resume=True)
            self.climbs_completed = report['completed']
        if not self.air_completed:
            self._prepare_air(nav, deadline, check)
        unavailable=[] if self.resources is not None and self.resources.glide is not None else ['glide']
        self.actions_completed = self.climbs_completed and self.air_completed and not unavailable
        self.dirty = True
        counts = {mode: 0 for mode in ('climb', 'drop', 'glide')}
        for connection in self.connections(counts):
            counts[connection.action.mode] += 1
        return dict(completed=self.actions_completed, climbs_completed=self.climbs_completed,
                    air_completed=self.air_completed, air_cursor=list(self.air_cursor),
                    connections=counts, unavailable_capabilities=unavailable,
                    elapsed_ms=(perf_counter()-started)*1000)

    def _prepare_air(self, nav, deadline, check):
        if self.air_work is None:
            self.air_work = cKDTree(self.points[:,[0,2]])
        # KD join uses XZ coverage; vertical differences are classified by the
        # physical envelope, never by a spatial search-height constant.
        radius = self.geometry.air_radius(('drop','glide'))
        snapped = {}

        def support(i):
            if i not in snapped:
                route = nav.route(self.points[i], self.points[i], horizontal_tolerance=.25,
                                  vertical_tolerance=.4)
                snapped[i] = route.points[0] if route.status == 'complete' else None
            return snapped[i]

        while self.air_cursor[0] < self.departure_count and perf_counter() < deadline:
            check()
            a, cursor = self.air_cursor
            nearby = np.asarray(sorted(self.air_work.query_ball_point(self.points[a,[0,2]], radius)), dtype=int)
            kinds = self.geometry.kinds(self.points[a], self.points[nearby], ('drop', 'glide'))
            targets = nearby[kinds != '']
            modes = kinds[kinds != '']
            while cursor < len(targets) and perf_counter() < deadline:
                check()
                b, mode = int(targets[cursor]), str(modes[cursor])
                key = str((a, b, mode))
                if key not in self.air:
                    first, last = support(a), support(b)
                    action = None
                    if first is not None and last is not None and self.geometry.kind(first, last, (mode,)) == mode:
                        action = self.geometry.connect(first, last, mode, deadline=deadline,navigator=nav)
                    if action is None and perf_counter() >= deadline:
                        break
                    # The cursor already records rejected offline proposals.
                    # Persisting millions of negative pairs wastes disk without
                    # adding a connection or improving resumability.
                    if action is not None:
                        self.air[key] = action
                    self.dirty = True
                cursor += 1
                self.air_cursor = [a, cursor]
            if cursor == len(targets):
                self.air_cursor = [a+1, 0]
            self.dirty = True
        self.air_completed = self.air_cursor[0] == self.departure_count

    def flush(self):
        if self.path is None or not self.dirty:
            return
        self.boundaries.prime_components(p for a in self.air.values() if a is not None
                                        for p in (a.points[0],a.points[-1]))
        self.path.parent.mkdir(parents=True,exist_ok=True)
        data = dict(revision=self.revision,fingerprint=self.path.stem,
                    ledges=self.ledges.document(),
                    climb_aliases=self.climb_aliases,
                    climbs={k:None if v is None else [v[0],asdict(v[1])]
                            for k,v in self.climbs.items()},
                    air={k:None if v is None else asdict(v) for k,v in self.air.items()})
        data.update(air_cursor=self.air_cursor, air_completed=self.air_completed,
                    climbs_completed=self.climbs_completed,
                    actions_completed=getattr(self, 'actions_completed', False),
                    air_components={key:self.air_components(action)
                        for key, action in self.air.items() if action is not None})
        # Independent processes may inspect the same map. Unique staging files
        # prevent them from stealing one another's atomic replacement source.
        with NamedTemporaryFile(mode='w',encoding='utf-8',dir=self.path.parent,
                                suffix='.tmp',delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(data,stream,allow_nan=False,separators=(',',':'))
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.dirty = False
