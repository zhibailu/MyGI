"""Explicit construction bindings; adding a generator does not change search."""
from dataclasses import asdict
import json
import time
from pathlib import Path
import numpy as np
from mygi.world.holding import HoldingBody
from mygi.movement.planning import PlanningResources
from mygi.preprocessing.storage import load
from .pricing import price,dependencies,PhaseModels
from .capabilities import CandidateSource, CapabilitySources
from .store import digest,array_digest,file_digest,rules,function_rules,complete,reusable,compute_inputs
from .layers import snapshot_scene
from .actions import air,glide_attack


def flight_basis(settings,source):
    """Cheap declared inputs; no departure probes or flight computation."""
    source=Path(source);meta=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if meta.get('format')=='certified-actions-v1':
        from .baseline import flight_arrays
        a=flight_arrays(source,meta)
    else:a=load(source/'graph.npz',fields=['points','modes','edges','kinds'])
    stand=np.flatnonzero(a['modes']==0)
    mapping=np.full(len(a['points']),-1,np.int64);mapping[stand]=np.arange(len(stand))
    states={key:a[key][stand] for key in ('points','modes')}
    walk=mapping[a['edges'][a['kinds']==0]]
    body=HoldingBody(**meta['body']);bounds=np.asarray(meta['bounds']);spacing=meta['spacing']
    resources=PlanningResources.load(settings.project)
    root=settings.surface_graphs/meta['selection']
    world={name:file_digest(source/name) for name in ('world.npz','world-index.json')}
    departure_inputs=dict(world=world,body=asdict(body),spacing=spacing,
        states={name:array_digest(v) for name,v in states.items()},walk=array_digest(walk),
        basis_rules=(function_rules(settings.project,'preprocessing/providers.py','flight_basis') |
                     function_rules(settings.project,'preprocessing/baseline.py','flight_arrays')),
        rules=rules(settings.project,'world/holding.py','world/geometry.py','world/support.py'),
        generator=function_rules(settings.project,'preprocessing/actions/air.py','departures'))
    return states,walk,departure_inputs,body,bounds,spacing,resources


def flight_context(settings,source,progress=print,*,execution=None):
    began=time.perf_counter();source=Path(source)
    states,walk,departure_inputs,body,bounds,spacing,resources=flight_basis(settings,source)
    meta=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    root=settings.surface_graphs/meta['selection']
    departure_inputs=compute_inputs(root/'departures',departure_inputs,execution)
    departure_key=digest(departure_inputs);departure_dir=root/'departures'/departure_key
    scene=None
    def get_scene():
        nonlocal scene
        if scene is None:
            scene=snapshot_scene(source)
            if execution is not None:scene=execution.scene(scene)
        return scene
    departure_new=not reusable(departure_dir,departure_inputs)
    if not departure_new:
        with np.load(departure_dir/'launches.npz',allow_pickle=False) as f:launches=dict(f)
    else:
        launches=air.departures(states,walk,get_scene(),bounds,spacing,body,progress)
        departure_dir.mkdir(parents=True,exist_ok=True);np.savez_compressed(departure_dir/'launches.npz',**launches)
        complete(departure_dir,departure_inputs,['launches.npz'])
    flight_inputs=dict(departures=departure_key,glide=asdict(resources.glide),usable_stamina=resources.usable_stamina,
                       rules=rules(settings.project,'movement/flight.py','world/geometry.py'),
                       generator=function_rules(settings.project,'preprocessing/actions/air.py','flight_limits'))
    flight_inputs=compute_inputs(root/'flights',flight_inputs,execution)
    flight_key=digest(flight_inputs);flight_dir=root/'flights'/flight_key
    flight_new=not reusable(flight_dir,flight_inputs)
    if not flight_new:
        with np.load(flight_dir/'limits.npz',allow_pickle=False) as f:limits=dict(f)
    else:
        limits=air.flight_limits(launches,get_scene(),resources)
        flight_dir.mkdir(parents=True,exist_ok=True);np.savez_compressed(flight_dir/'limits.npz',**limits)
        complete(flight_dir,flight_inputs,['limits.npz'])
    return dict(states=states,launches=launches,limits=limits,scene=get_scene,body=body,resources=resources,
                bounds=bounds,spacing=spacing,flight_key=flight_key,departure_key=departure_key,
                statistics=dict(departures_built=departure_new,flights_built=flight_new,launches=len(launches['owners']),
                                setup_seconds=time.perf_counter()-began))


def attack_provider(settings,source,progress=print,*,execution=None):
    _,_,basis,body,_,spacing,resources=flight_basis(settings,source)
    inputs=dict(flight=basis,glide=asdict(resources.glide),usable_stamina=resources.usable_stamina,body=asdict(body),spacing=spacing,
                rules=rules(settings.project,'preprocessing/actions/glide_attack.py','preprocessing/actions/proposals.py'))
    context=None
    def get_context():
        nonlocal context
        if context is None:context=flight_context(settings,source,progress,execution=execution)
        return context
    def generate(local):
        context=get_context()
        return glide_attack.generate(context['states'],context['launches'],context['limits'],context['scene'](),body,
                                     context['resources'],context['bounds'],spacing,progress)
    def stream(local):
        context=get_context()
        return glide_attack.batches(context['states'],context['launches'],context['limits'],context['scene'](),body,
                                    context['resources'],context['bounds'],spacing,progress)
    return CandidateSource('glide_attack',('stand','stand'),inputs,generate,stream=stream)


def attack_sources(settings,source,progress=print,*,facts=None,execution=None):
    return CapabilitySources((attack_provider(settings,source,progress,execution=execution),))


from .water_provider import bind as water_sources
from . import water_pricing

GENERATORS={'glide_attack':attack_sources,'water':water_sources}
PRICERS={'surface':(price,dependencies,('preprocessing/pricing.py','movement/timing.py','movement/planning.py'),PhaseModels.surface),
         'water':(water_pricing.price,water_pricing.dependencies,
                  ('preprocessing/water_pricing.py','preprocessing/pricing.py','movement/swimming.py',
                   'movement/timing.py','movement/planning.py'),PhaseModels.water)}
