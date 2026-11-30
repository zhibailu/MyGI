"""Endpoint query orchestration; loading is separate from motion search."""
from collections import defaultdict, OrderedDict
from math import dist
from dataclasses import replace
import json
import numpy as np

from mygi.files import write_json
from .boundaries import WalkBoundaries
from threading import RLock
from time import perf_counter

from mygi.records import RunRecord
from .ground import GroundNavigator, ground_support
from .route import NavigationRoute, route_document
from .limits import SearchLimits
from .atlas import NavigationMap
from .neighborhood import window_keys
from mygi.movement.types import MODES


class RegionalRouter:
    def __init__(self, settings, regions, planner=None):
        self.settings, self.regions = settings, regions
        self.planner=planner
        self.lock = RLock()
        self.navigators = OrderedDict()
        self.identity = None
        self.topology_identity=None
        self.topology=None

    def close(self):
        with self.lock:
            for nav in self.navigators.values():
                nav.close()
            self.navigators.clear()

    def navigator(self, region, key):
        cache_key = (region, key)
        if cache_key not in self.navigators:
            directory, _ = self.regions.layer_directory(region, key)
            self.navigators[cache_key] = GroundNavigator(directory, settings=self.settings)
        self.navigators.move_to_end(cache_key)
        while len(self.navigators) > 8:
            _, old = self.navigators.popitem(last=False)
            old.close()
        return self.navigators[cache_key]

    def plan(self, region, goal, portal_id=None):
        record = RunRecord(self.settings.runs, self.settings.project, 'regional-plan',
                           dict(region=region, goal=list(goal), portal_id=portal_id))
        try:
            with self.lock:
                result,route,segment_blocks = self._plan(region, tuple(goal), portal_id)
                if self.planner is not None and route.status in ('complete','conditional'):
                    plan=self.planner.register_regional(record.id,route,
                        tuple(segment_blocks),result['origin']['id'],result['requested_goal'])
                    result['execution_blockers']=list(plan.execution_blockers)
            result['id'] = record.id
            record.output('plan', result)
        except Exception as error:
            record.finish('failed', str(error))
            raise
        record.finish('succeeded')
        return result

    def _index(self,region,ground,blocks,check=lambda:None,progress=lambda **values:None):
        if self.topology_identity==(region,ground['source_fingerprint']):
            return self.topology
        # Preserve every baked crossing, including separate heights. No top-k
        # candidate cutoff and no artificial endpoint-to-endpoint straight line.
        positions, membership, crossings = {}, defaultdict(list), {}
        adjacency = defaultdict(set)
        for index, seam in enumerate(ground['seams']):
            if seam['status'] != 'connected' or any(k not in blocks for k in seam['blocks']):
                continue
            a, b = seam['blocks']
            adjacency[a].add(b); adjacency[b].add(a)
            for j, portal in enumerate(seam['portals']):
                left, right = (a, index, j), (b, index, j)
                p, q = list(portal['xyz']), list(portal['xyz'])
                p[seam['axis']] -= .25; q[seam['axis']] += .25
                positions[left], positions[right] = tuple(p), tuple(q)
                membership[a].append(left); membership[b].append(right)
                crossings[left], crossings[right] = right, left
        # The hierarchy is ground *components*, not blocks. Seal the portal
        # membership once so online search does not repeatedly ask Detour about
        # thousands of pairs that are already topologically disconnected.
        cache_path=self.settings.state/'cache/regional'/(ground['source_fingerprint']+'-components-1.json')
        cache_path.parent.mkdir(parents=True,exist_ok=True)
        cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
        components={};outgoing=defaultdict(list)
        for number,(key,nodes) in enumerate(membership.items()):
            check()
            progress(stage='index-regional-ground',completed=number,total=len(membership),block=key)
            directory,build=self.regions.layer_directory(region,key)
            saved=cache.get(key)
            if saved is None or saved['sha256']!=build['navmesh_sha256'] or len(saved['labels'])!=len(nodes):
                boundaries=WalkBoundaries(self.navigator(region,key))
                _,_,faces=boundaries.surfaces[0].nearest.on_surface(np.asarray([positions[n] for n in nodes]))
                labels=boundaries.labels[boundaries.surfaces[1][faces]].tolist()
                saved=dict(sha256=build['navmesh_sha256'],labels=labels)
                cache[key]=saved
                write_json(cache_path,cache)
            for node,label in zip(nodes,saved['labels']):
                components[node]=(key,label)
                outgoing[(key,label)].append(node)
        self.topology_identity=(region,ground['source_fingerprint'])
        self.topology=positions,membership,crossings,adjacency,components,outgoing
        return self.topology

    def prepare_index(self,region,*,check,progress):
        with self.lock:
            ground=self.regions.ground(region)
            identity=(region,ground['source_fingerprint'])
            if identity!=self.identity:
                self.close()
                self.identity=identity
            blocks={b['key']:b for b in ground['blocks'] if b['status']=='built_candidate'
                    and b['layers']['ground']['polygons']}
            index=self._index(region,ground,blocks,check,progress)
            return dict(region=region,blocks=len(index[1]),crossing_sides=len(index[0]),
                        fingerprint=ground['source_fingerprint'])

    def prepare_actions(self,region,seconds,*,check,progress):
        """Build all basic movement layers; no route endpoint participates.

        Keep working on the current map across slices so unfinished wall traces
        survive in its atlas. Each slice releases ownership for live queries.
        """
        if self.planner is None:
            raise ValueError('Regional preparation needs the shared motion map owner')
        ground = self.regions.ground(region)
        keys = [b['key'] for b in ground['blocks'] if b['status']=='built_candidate'
                and b['layers']['ground']['polygons']]
        path = self.regions.root(region)/'traversal.json'
        report = self.regions.traversal(region)
        if report is None or report.get('revision')!=NavigationMap.fact_revision(self.planner.resources):
            report = dict(source_fingerprint=ground['source_fingerprint'],revision=NavigationMap.fact_revision(self.planner.resources),
                          modes=list(MODES),blocks={},completed=False)
        for key in keys:
            check()
            _, ready = self.planner.prepared_connections(f'mondstadt-block-{key}')
            if ready:
                report['blocks'][key] = dict(completed=True)
                continue
            while True:
                check()
                progress(stage='prepare-actions',block=key,
                         completed=sum(r['completed'] for r in report['blocks'].values()),total=len(keys))
                item = self.planner.prepare_actions(f'mondstadt-block-{key}',min(seconds,2.),
                    check=check,progress=progress)
                report['blocks'][key] = item
                report['completed'] = all(report['blocks'].get(k,{}).get('completed',False) for k in keys)
                write_json(path,report)
                progress(stage='prepare-actions',block=key,block_progress=item,
                         completed=sum(r['completed'] for r in report['blocks'].values()),total=len(keys))
                if item['completed']:
                    break
        # Use the same window owner and movement checks as online discovery.
        # This extends the bake across seams without enlarging stored meshes.
        report.setdefault('windows',{})
        for anchor in keys:
            if len(window_keys(anchor,keys))<2:continue
            while not report['windows'].get(anchor,{}).get('completed',False):
                check()
                progress(stage='prepare-cross-block-actions',window=anchor,
                    completed=sum(r.get('completed',False) for r in report['windows'].values()))
                item=self.planner.prepare_neighborhood(region,anchor,min(seconds,2.),check=check,progress=progress)
                report['windows'][anchor]=item
                report['completed']=False
                write_json(path,report)
        report['completed'] = True
        write_json(path,report)
        return report

    def _plan(self, region, goal, portal_id):
        """A single continuous-model search; storage selection stays in loading."""
        from .world_query import WorldLoading
        if self.planner is None:
            raise ValueError('World search needs the shared planner owner')
        started=perf_counter();deadline=started+SearchLimits().seconds
        ground=self.regions.ground(region);loading=WorldLoading(ground)
        target_key=loading.key(goal)
        if target_key not in loading.blocks or loading.blocks[target_key]['status']!='built_candidate':
            raise ValueError('Target model is not available: '+target_key)
        supported=self.navigator(region,target_key).route(goal,goal)
        if supported.status!='complete':raise ValueError('Target endpoint_not_on_surface')
        goal=tuple(supported.points[0])
        portals=[p for p in self.regions.index(region)['portals']
                 if p['block'] in loading.blocks and (portal_id is None or p['id']==portal_id)]
        portals.sort(key=lambda p:dist(p['xyz'],goal))
        if not portals:raise ValueError('No covered teleport origin')
        best=None;batches=[];missing=set();last_search={};last_route=None;last_origin=None
        for portal in portals:
            if best is not None and dist(portal['xyz'],goal)>=best[1].cost:continue
            try:foot=ground_support(self.navigator(region,portal['block']),portal['xyz'])
            except ValueError as error:
                if portal_id is not None:raise ValueError(str(portal_id)+' endpoint_not_on_surface: '+str(error)) from error
                continue
            last_origin=portal
            radius=self.navigator(region,portal['block']).metadata['profile']['radius']
            selection=loading.corridor(foot,goal,radius)
            loaded=set(selection.keys);missing.update(selection.missing)
            if not loaded:continue
            while perf_counter()<deadline:
                route=self.planner.discover_world(region,sorted(loaded),foot,goal,deadline-perf_counter())
                last_search=route.search
                last_route=route
                missing.update(route.search.get('missing_blocks',()))
                scene_id=self.planner.register_model(region,loaded)
                batches.append(dict(blocks=sorted(loaded),status=route.status,length=route.length,cost=route.cost,
                                    query_ms=route.query_ms))
                result=dict(region=region,fingerprint=ground['source_fingerprint'],origin=portal,
                    requested_goal=goal,blocks=sorted(loaded),execution_blockers=[])
                if route.length is not None and (best is None or route.cost<best[1].cost):
                    best=(result,route,[scene_id]*len(route.segments))
                if route.search.get('budget_exhausted'):break
                upper=best[1].cost if best is not None else float('inf')
                extra=route.search.get('coverage_requests') or loading.next_batch(loaded,foot,goal,upper)
                if not extra:break
                loaded.update(extra)
            if perf_counter()>=deadline:break
        if best is None:
            status='search_limit' if last_route is None or perf_counter()>=deadline else last_route.status
            route=NavigationRoute(status,(),last_route.ground_status if last_route else 'unknown',
                (perf_counter()-started)*1000,last_search)
            result=dict(region=region,fingerprint=ground['source_fingerprint'],origin=last_origin,
                requested_goal=goal,blocks=sorted({k for batch in batches for k in batch['blocks']}),execution_blockers=[])
            bindings=[]
        else:result,route,bindings=best
        route=replace(route,query_ms=(perf_counter()-started)*1000,
            search=dict(route.search,policy='continuous model combination search; line corridor first',
                modes=list(MODES),capability_scope='combined',loading_batches=batches,missing_blocks=sorted(missing),
                coverage_verified=False))
        result['route']=route_document(route)
        return result,route,bindings
