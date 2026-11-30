"""Bind one water fact snapshot, independent floating states and water actions."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from mygi.world.water import load_water_exports
from mygi.world.water_support import WaterSurface
from mygi.world.regions import RegionalScenes, document
from mygi.world.provenance import source_path
from mygi.world.holding import HoldingBody
from .capabilities import StateSource, CandidateSource, CapabilitySources
from .store import digest, array_digest, file_digest, rules, function_rules, reusable, complete
from .layers import snapshot_scene
from .actions import swimming


def facts_for(settings, source, *, water_paths=None, water_tiles=None):
    source = Path(source)
    meta = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    body = HoldingBody(**meta['body'])
    if water_tiles is not None:
        tiles=list(water_tiles);rejected=[]
    elif water_paths is None:
        regions = RegionalScenes(settings)
        paths = [source_path(p,settings) for p in document(regions.root('mondstadt')/'geometry.json')['water_exports']]
    else:
        paths = list(water_paths)
    if water_tiles is None:
        if not paths:raise ValueError('Missing primary water source; cannot infer a dry block')
        tiles, rejected = load_water_exports(paths,meta['bounds'])
    if rejected:
        raise ValueError('Unsupported primary water exports: '+str(rejected))
    bounds = np.asarray(meta['bounds'])
    cells = {}
    for tile in tiles:
        for row,col in zip(*np.nonzero(tile.masks)):
            x,z = np.asarray(tile.origin)+[col,row]
            h = tile.height_at(x,z)
            if (bounds[0,0]<=x+.5<bounds[1,0] and bounds[0,2]<=z+.5<bounds[1,2]
                    and bounds[0,1]<=h<=bounds[1,1]):
                key = (int(x),int(z))
                cells[key] = max(cells.get(key,-np.inf),h)
    coordinates = np.asarray(sorted(cells),np.int32).reshape(-1,2)
    heights = np.asarray([cells[tuple(c)] for c in coordinates])
    water = WaterSurface(coordinates,heights)
    inputs = dict(cells=array_digest(coordinates),levels=array_digest(heights),
                  sources=[tile.source for tile in tiles],
                  rules=rules(settings.project,'world/water.py'))
    root = settings.surface_graphs/meta['selection']
    directory = root/'water'/digest(inputs)
    if not reusable(directory,inputs):
        directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/'water.npz',cells=coordinates,levels=heights)
        complete(directory,inputs,['water.npz'])
    facts = {'water.npz':directory/'water.npz'}
    return facts


def bind(settings, source, progress=print, *, water_paths=None, facts=None, execution=None):
    from mygi.movement.swimming import SwimmingModel
    source=Path(source);meta=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    body=HoldingBody(**meta['body']);model=SwimmingModel.load(settings.project)
    if facts is None:facts=facts_for(settings,source,water_paths=water_paths)
    directory=facts['water.npz'].parent;water=WaterSurface.load(facts['water.npz'])
    water_identity=meta.get('fact_identities',{}).get('water.npz',directory.name)
    world = {name:file_digest(source/name) for name in ('world.npz','world-index.json')}
    state_inputs = dict(water=water_identity,world=world,body=asdict(body),
                        rules=rules(settings.project,'world/geometry.py','world/sweep.py'),
                        sampler=function_rules(settings.project,'preprocessing/actions/swimming.py','sample'))
    def float_states():
        return swimming.sample(water,get_scene(),body)
    states = StateSource('float',state_inputs,float_states)
    actions = []
    scene=None;flight=None
    def get_scene():
        nonlocal scene
        if scene is None:
            scene=snapshot_scene(source)
            if execution is not None:scene=execution.scene(scene)
        scene.fact_files=facts;scene.swim_start_ratio=model.start_height_ratio
        return scene
    def get_flight():
        nonlocal flight
        if flight is None:
            from .providers import flight_context
            flight=flight_context(settings,source,progress,execution=execution)
        return flight
    for action,pair in (('swim',('float','float')),
                        ('enter_water',('stand','float')),('leave_water',('float','stand')),
                        ('glide_water',('stand','float')),('drop_water',('stand','float')),
                        ('glide_attack_water',('stand','float')),('climb_water',('climb','float'))):
        dependencies = dict(water=water_identity,body=asdict(body),spacing=meta['spacing'],
            rules=rules(settings.project,'preprocessing/actions/swimming.py','preprocessing/actions/proposals.py'))
        dependencies['water_surface']=function_rules(settings.project,'world/water_support.py','WaterSurface')
        if action in ('enter_water','leave_water'):dependencies['start_ratio']=model.start_height_ratio
        if action in ('glide_water','drop_water','glide_attack_water'):
            # Existing public flight inputs own this dependency; the context is
            # only loaded when generation is necessary.
            from mygi.movement.planning import PlanningResources
            resources=PlanningResources.load(settings.project)
            from .providers import flight_basis
            _,_,basis,_,_,_,_=flight_basis(settings,source)
            dependencies.update(world=world,departure_basis=basis,flight=asdict(resources.glide),usable_stamina=resources.usable_stamina,
                rules=rules(settings.project,'preprocessing/actions/water_flight.py','preprocessing/actions/swimming.py','preprocessing/actions/proposals.py',
                            'preprocessing/actions/air.py','movement/flight.py'))
        if action=='climb_water':dependencies['rules']=rules(settings.project,'preprocessing/actions/water_flight.py','preprocessing/actions/swimming.py','preprocessing/actions/proposals.py')
        def generate(local,action=action):
            if action in ('glide_water','drop_water','glide_attack_water'):
                from .actions.water_flight import generate as water_flight
                return water_flight(local,action,water,body,get_flight(),meta['spacing'])
            if action=='climb_water':
                from .actions.water_flight import climb_entry
                return climb_entry(local,water,body,meta['spacing'])
            return swimming.generate(local,action,meta['spacing'],water,body,get_scene(),model.start_height_ratio)
        def stream(local,action=action):
            from .actions.water_flight import batches
            return batches(local,action,water,body,get_flight(),meta['spacing'])
        actions.append(CandidateSource(action,pair,dependencies,
            generate,statistics=dict(native_water_cells=len(water.cells)),facts=facts,
            stream=stream if action in ('glide_water','drop_water','glide_attack_water') else None))
    return CapabilitySources(tuple(actions),(states,))
