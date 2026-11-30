"""Route previews and execution share the same registered scene inputs."""
from dataclasses import dataclass, asdict, replace
from contextlib import contextmanager
from collections import OrderedDict
from copy import deepcopy
from threading import RLock
from time import perf_counter
from uuid import uuid4
import json
import hashlib
import numpy as np

from mygi.config import Settings
from mygi.records import RunRecord
from mygi.files import write_json
from mygi.movement.climbing.geometry import bind_normals
from mygi.world.scenes import SceneRef, SceneRepository
from mygi.world.landmarks import load_teleports
from .ground import GroundNavigator
from .combined import plan_combined
from .atlas import NavigationMap
from .limits import SearchLimits
from .route import Connection, NavigationRoute, route_document
from mygi.movement.types import MODES
from mygi.movement.resources import MotionProfile, ActionBudget, route_budgets
from mygi.movement.planning import PlanningResources
from mygi.movement.observability import perception_blockers, action_perception_blockers
from mygi.state.types import StateCapabilities


@dataclass(frozen=True)
class TeleportOrigin:
    portal_id: int
    name: str
    landing: tuple[float, float, float]
    source: str = 'data/teleports.json:tranPosition'


@dataclass(frozen=True)
class RoutePlan:
    id: str
    scene: SceneRef
    requested_start: tuple[float, float, float]
    requested_goal: tuple[float, float, float]
    route: NavigationRoute
    budgets: tuple[ActionBudget | None, ...] = ()
    execution_blockers: tuple[str, ...] = ()
    motion_profile: MotionProfile | None = None
    origin: TeleportOrigin | None = None
    field_trial: bool = False
    segment_scenes: tuple[SceneRef, ...] = ()

    def document(self):
        return dict(id=self.id, field_trial=self.field_trial, scene=asdict(self.scene), segment_scenes=[asdict(s) for s in self.segment_scenes], requested_start=self.requested_start,
                     requested_goal=self.requested_goal, route=route_document(self.route),
                     budgets=[asdict(b) if b else None for b in self.budgets],
                     execution_blockers=self.execution_blockers,
                     motion_profile=asdict(self.motion_profile) if self.motion_profile else None, origin=asdict(self.origin) if self.origin else None)


class Planner:
    def __init__(self, settings: Settings, scenes: SceneRepository, capabilities=StateCapabilities()):
        self.settings, self.scenes = settings, scenes
        self.capabilities = capabilities
        self.resources=PlanningResources.load(settings.project)
        self.plans = OrderedDict()
        self.lock = RLock()
        self.maps = OrderedDict()
        self.map_lock = RLock()

    def get(self, plan_id: str):
        with self.lock:
            if plan_id not in self.plans:
                raise ValueError('Plan expired or service restarted; preview the route again')
            return deepcopy(self.plans[plan_id])

    def register_regional(self, plan_id, route, segment_scene_ids, portal_id, goal):
        """Bind an already previewed itinerary to its exact per-action map inputs."""
        if len(segment_scene_ids)!=len(route.segments) or not route.segments:
            raise ValueError('Regional itinerary needs a map binding for every action')
        scenes=tuple(self.scenes.get(key) for key in segment_scene_ids)
        portal=next(p for p in load_teleports(self.settings.data/'teleports.json') if p.id==portal_id)
        start=(portal.arrival_x,portal.arrival_y,portal.arrival_z)
        origin=TeleportOrigin(portal.id,portal.name,start)
        plan=self._bind(scenes[0],start,goal,route,origin,True,scenes)
        plan=replace(plan,id=plan_id)
        with self.lock:
            self.plans[plan.id]=deepcopy(plan)
            while len(self.plans)>32:self.plans.popitem(last=False)
        return plan

    @contextmanager
    def navigation_map(self, scene_id):
        """One serialized map owner for offline preparation and route queries."""
        with GroundNavigator(self.scenes.directory(scene_id), settings=self.settings) as nav:
            with self.map_lock:
                limits = SearchLimits()
                key = NavigationMap.fingerprint(nav.metadata, limits,self.resources)
                if key not in self.maps:
                    self.maps[key] = NavigationMap(nav, limits, self.settings.state/'cache/navigation',resources=self.resources)
                self.maps.move_to_end(key)
                while len(self.maps) > 2:
                    _, previous = self.maps.popitem(last=False)
                    previous.flush()
                atlas = self.maps[key]
                try:
                    yield nav, atlas
                finally:
                    atlas.flush()

    def prepare_climbs(self, scene_id, seconds, *, check, progress):
        """Prepare every floor in a registered scene, independently of task goals."""
        self.scenes.get(scene_id)
        self.scenes.mesh(scene_id)
        with self.navigation_map(scene_id) as (nav, atlas):
            components = sorted(set(map(int, atlas.boundaries.labels)))
            seeds = [(component, backward) for component in components for backward in (False, True)]
            progress(stage='prepare-climbs', scene_id=scene_id,
                     fingerprint=atlas.path.stem, ground_components=len(components))
            report = atlas.prepare_climbs(nav, seeds, seconds, check=check, progress=progress)
            return dict(report, scene_id=scene_id, fingerprint=atlas.path.stem,
                        cache_file=str(atlas.path),
                        valid_connections=sum(v is not None for v in atlas.climbs.values()))

    def prepare_actions(self, scene_id, seconds, *, check, progress):
        """Map preparation and regional queries share the same motion facts."""
        with self.navigation_map(scene_id) as (nav, atlas):
            return atlas.prepare_actions(nav, seconds, check=check, progress=progress)

    def prepared_connections(self, scene_id):
        metadata = json.loads((self.scenes.directory(scene_id)/'build.json').read_text(encoding='utf-8'))
        return NavigationMap.prepared_connections(metadata, SearchLimits(), self.settings.state/'cache/navigation',self.resources)

    def discover_route(self, scene_id, start, goal, seconds):
        """Online discovery uses the same map facts and motion rules as baking."""
        with self.navigation_map(scene_id) as (nav, atlas):
            route = plan_combined(nav,start,goal,MODES,limits=SearchLimits(seconds=seconds),
                                  navigation_map=atlas)
            return replace(route,segments=tuple(bind_normals(atlas.scene,a) for a in route.segments))

    @contextmanager
    def neighborhood_map(self,region,anchor):
        from .neighborhood import NeighborhoodNavigator, window_description
        with self.map_lock:
            limits=SearchLimits()
            _,metadata=window_description(self.scenes.regions,region,anchor)
            key=NavigationMap.fingerprint(metadata,limits,self.resources)
            with NeighborhoodNavigator(self.scenes.regions,region,anchor,self.settings,
                    navigation_map=self.maps.get(key)) as nav:
                with self._own_neighborhood(nav,region,anchor,key,limits) as atlas:
                    yield nav,atlas

    @contextmanager
    def _own_neighborhood(self,nav,region,anchor,key,limits,index_directory='regional-windows'):
        if key not in self.maps:
            self.maps[key]=nav.atlas(limits,self.settings.state/'cache/navigation',self.resources)
        else:
            signature=nav.fact_signature(limits,self.settings.state/'cache/navigation',self.resources)
            if getattr(self.maps[key],'seed_signature',None)!=signature:
                self.maps[key].seed_connections=nav.seed_connections(limits,self.settings.state/'cache/navigation',self.resources)
        self.maps.move_to_end(key)
        while len(self.maps)>2:
            _,previous=self.maps.popitem(last=False);previous.flush()
        atlas=self.maps[key]
        atlas.seed_signature=nav.fact_signature(limits,self.settings.state/'cache/navigation',self.resources)
        # Open processes are request-owned; collision facts and unfinished
        # traces remain map-owned. Refresh the native handles, not physics.
        atlas.boundaries.nav=nav
        if atlas.climber is not None:atlas.climber.nav=nav
        try:yield atlas
        finally:
            atlas.flush()
            facts=[]
            connections=tuple(atlas.connections(MODES))
            motion=[c for c in connections if c.action.mode!='walk' or 'ground_support_step' in c.action.requirements]
            nav.boundaries.prime_components([p for c in motion
                for p in (c.action.points[0],c.action.points[-1])])
            for c in motion:
                first,last=c.action.points[0],c.action.points[-1]
                a,b=nav.owner(first),nav.owner(last)
                source=nav.boundaries.local_component(first)
                target=nav.boundaries.local_component(last)
                facts.append(dict(source=[a,source],target=[b,target],action=asdict(c.action)))
            from .facts import save_facts,source_identity
            save_facts(self.settings.state/'cache/motion-facts'/f'{region}-{key}.json',
                region,NavigationMap.fact_revision(self.resources),{k:source_identity(n.metadata) for k,n in nav.maps.items()},
                [asdict(c.action) for c in motion],nav.size)
            directory=self.settings.state/'cache'/index_directory
            directory.mkdir(parents=True,exist_ok=True)
            write_json(directory/f'{region}-{anchor}.json',
                dict(region=region,anchor=anchor,fingerprint=key,blocks=list(nav.keys),connections=facts))

    def register_model(self,region,keys):
        """Immutable source selection binds preview and execution to one model."""
        identity=hashlib.sha256(json.dumps([region,sorted(keys)]).encode()).hexdigest()
        scene_id=region+'-model-'+identity
        directory=self.settings.state/'cache/world-models';directory.mkdir(parents=True,exist_ok=True)
        write_json(directory/(scene_id+'.json'),dict(region=region,keys=sorted(keys)))
        return scene_id

    @contextmanager
    def world_map(self,region,keys,limits):
        from .neighborhood import NeighborhoodNavigator,window_description
        with self.map_lock:
            _,metadata=window_description(self.scenes.regions,region,None,keys)
            key=NavigationMap.fingerprint(metadata,limits,self.resources)
            with NeighborhoodNavigator(self.scenes.regions,region,None,self.settings,
                    keys=keys,navigation_map=self.maps.get(key)) as nav:
                with self._own_neighborhood(nav,region,key,key,limits,'world-connections') as atlas:
                    yield nav,atlas

    def discover_world(self,region,keys,start,goal,seconds):
        """One combination planner regardless of source partition count."""
        from .neighborhood import window_description
        started=perf_counter()
        _,metadata=window_description(self.scenes.regions,region,None,keys)
        limits=SearchLimits(seconds=seconds)
        with self.world_map(region,keys,limits) as (nav,atlas):
            setup_ms=(perf_counter()-started)*1000
            limits=replace(limits,seconds=max(0.,seconds-setup_ms/1000))
            route=plan_combined(nav,start,goal,MODES,limits=limits,
                navigation_map=atlas)
            route=replace(route,segments=tuple(bind_normals(atlas.scene,a) for a in route.segments))
            search_finished=perf_counter()
        return replace(route,query_ms=(perf_counter()-started)*1000,
            search=dict(route.search,model_setup_ms=setup_ms,
                model_finalization_ms=(perf_counter()-search_finished)*1000))

    def prepare_neighborhood(self,region,anchor,seconds,*,check,progress):
        with self.neighborhood_map(region,anchor) as (nav,atlas):
            return atlas.prepare_actions(nav,seconds,check=check,progress=progress)

    def plan(self, scene_id: str, start, goal, modes=MODES, *, portal_id=None, field_trial=False) -> RoutePlan:
        record = RunRecord(self.settings.runs, self.settings.project, 'plan', dict(
            scene_id=scene_id, start=list(start), goal=list(goal), modes=list(modes),
            portal_id=portal_id, field_trial=field_trial))
        try:
            plan = self._plan(scene_id, start, goal, modes, portal_id=portal_id, field_trial=field_trial)
            plan = replace(plan, id=record.id)
            record.output('plan', plan.document())
            record.event('planning_completed', plan_id=plan.id, route_status=plan.route.status,
                         execution_accepted=plan.route.execution_accepted)
        except Exception as error:
            record.finish('failed', str(error))
            raise
        record.finish('succeeded')
        with self.lock:
            self.plans[plan.id] = deepcopy(plan)
            while len(self.plans) > 32:
                self.plans.popitem(last=False)
        return plan

    def _plan(self, scene_id, start, goal, modes, *, portal_id, field_trial):
        if field_trial and any(mode not in ('walk', 'climb') for mode in modes):
            raise ValueError('Current field trial profile supports walking and climbing only')
        origin = None
        if portal_id is not None:
            portal = next((p for p in load_teleports(self.settings.data/'teleports.json') if p.id == portal_id), None)
            if portal is None or portal.arrival_y is None:
                raise ValueError('Task origin requires a known teleport with an explicit tranPosition')
            start = (portal.arrival_x, portal.arrival_y, portal.arrival_z)
            origin = TeleportOrigin(portal.id, portal.name, start)
        scene = self.scenes.get(scene_id)
        if scene.kind=='prepared_world_window' and any(
                not all(scene.bounds[0][i]<=value<=scene.bounds[1][i]
                        for i,value in enumerate(point)) for point in (start,goal)):
            raise ValueError('起点或终点超出当前区域分块；跨块组合查询未接入，请选择覆盖两点的模型输入')
        self.scenes.mesh(scene_id)
        with self.navigation_map(scene_id) as (nav, atlas):
            route = plan_combined(nav, start, goal, modes,
                limits=SearchLimits(), navigation_map=atlas,
                action_blockers=(lambda action: action_perception_blockers(action,self.capabilities))
                    if field_trial else None)
            route = replace(route, segments=tuple(bind_normals(atlas.scene, action)
                                                 for action in route.segments))
        return self._bind(scene,start,goal,route,origin,field_trial)

    def _bind(self,scene,start,goal,route,origin,field_trial,segment_scenes=()):
        profile = MotionProfile.load(self.settings.project, field_trial=field_trial)
        budgets, blockers = route_budgets(route, profile)
        blockers = (*scene.execution_blockers, *blockers, *perception_blockers(route, self.capabilities))
        if field_trial:
            blockers = (*blockers, 'Field trial: provisional motion assumptions, not calibrated capability')
        if origin is None:
            blockers = (*blockers, 'Geometry preview only: select an explicit teleport landing for a task route')
        route = replace(route, execution_accepted=not blockers,
                        actor=replace(route.actor, calibrated=profile is not None and profile.calibrated))
        plan = RoutePlan(uuid4().hex, scene, tuple(start), tuple(goal), route, budgets, blockers, profile, origin, field_trial,segment_scenes)
        return plan
