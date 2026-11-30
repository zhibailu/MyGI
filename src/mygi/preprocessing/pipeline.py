"""Assemble preprocessing dependencies once; publish only a complete graph."""
from dataclasses import asdict
import time
import json
from pathlib import Path
import numpy as np

from mygi.movement.planning import PlanningResources
from mygi.movement.timing import MotionTiming
from mygi.world.holding import HoldingModel
from mygi.world.surface_world import load_surface_world
from .source import SurfaceGraph, require_certified
from .actions.surfaces import build as build_surfaces
from .actions.ground import connect
from .actions.air import extend
from .store import rules,function_rules,reusable,complete,verify_stage,write_json,file_digest,audited,digest,array_digest,compute_inputs
from mygi.preprocessing.storage import load,save
from .states import sample
from .capabilities import Target, preflight


class NoStableStates(ValueError):
    """The requested finite model has no supported stationary states.

    Keep the sample artifact as evidence. This does not establish physical
    unreachability and does not prevent publishing the display/holding data.
    """
    def __init__(self, selection, directory):
        self.selection=selection
        self.directory=Path(directory)
        super().__init__('No supported stationary states sampled: '+selection)


def build_inputs(settings, selection, spacing, world, model, resources, timing):
    """Fingerprint actual inputs and construction rules, independent of endpoints.

    Old manifests remain historical records. This identity applies only to newly
    built artifacts, and includes water/permissions as well as physical geometry.
    """
    _,mesh,tags,bounds,water,_=world
    rules=['preprocessing/pipeline.py','preprocessing/states.py','preprocessing/actions/surfaces.py','preprocessing/actions/surface_connections.py',
           'preprocessing/actions/ground.py','preprocessing/actions/air.py',
           'navigation/surface/graph.py','world/path_checks.py','preprocessing/storage.py',
           'movement/timing.py','movement/planning.py','movement/flight.py',
           'world/holding.py','world/surface_world.py',
           'world/collision_policy.py','world/surface_tags.py','world/geometry.py',
           'world/support.py','world/sweep.py','world/water.py']
    code={name:file_digest(settings.project/'src/mygi'/name) for name in rules}
    code.update(function_rules(settings.project,'world/holding_surfaces.py','patches','patch_batches'))
    evidence={name:file_digest(settings.project/name)
              for name in sorted(set(resources.evidence+resources.glide.evidence))}
    return dict(schema=1,selection=selection,spacing=spacing,
                vertices=array_digest(mesh.vertices),faces=array_digest(mesh.faces),
                tags=digest(tags.tolist()),bounds=np.asarray(bounds).tolist(),
                water=[dict(origin=tile.origin,masks=array_digest(tile.masks),levels=array_digest(tile.levels),
                            source=tile.source) for tile in water],
                body=asdict(model.body),climb_tags=sorted(model.permissions.climb_tags),
                holding_source=model.source_identity,resources=asdict(resources),
                timing=timing.speeds,evidence=evidence,code=code)


def publish(settings, directory):
    """The selection file is the commit point; failures keep the old selection."""
    selected=settings.preparation_source(directory).resolve()
    meta=json.loads((selected/'manifest.json').read_text(encoding='utf-8'))
    require_certified(meta)
    SurfaceGraph(selected)
    from .package import compile_package, activate_package
    package=compile_package(settings,settings.data/'runtime/mondstadt',source_directory=selected)
    activate_package(settings,package,source_directory=selected)


def _preflight(target):
    from .providers import GENERATORS, PRICERS
    preflight(target,GENERATORS,PRICERS)


def assemble_layers(settings, prepared, *, candidate_inputs=None):
    """Build the consumer index after independent layer maintenance has finished."""
    from .assemble import assemble
    output,assembly=assemble(settings,prepared.root,prepared.meta,prepared.world_key,
        prepared.partitions,prepared.records,prepared.payloads,prepared.target,prepared.timing,
        prepared.resources,candidate_inputs,prepared.example,prepared.report['elapsed_seconds'],facts=prepared.facts)
    return output,assembly


def _finish(settings, source, target, *, line, began, timings, baseline=None,
            candidate_inputs=None, water_tiles=None, facts=None, progress=print, execution=None, schedule=None):
    from .baseline import construct,read
    at=time.perf_counter()
    output=construct(settings,source,target=target,water_tiles=water_tiles,facts=facts,
                     progress=progress,execution=execution,schedule=schedule)
    processing=read(settings.preparation_state/'surface-planning/builds'/output.name/'report.json')
    timings['layer_maintenance_seconds']=time.perf_counter()-at-processing['timings']['baseline_seal_seconds']
    timings['baseline_seal_seconds']=processing['timings']['baseline_seal_seconds']
    assembly=dict(baseline_sealed=True)
    timings['total_seconds']=time.perf_counter()-began
    report=dict(processing,output=str(output),line=line,baseline=str(baseline) if baseline else None,
                target=target.document(),assembly=assembly,timings=timings)
    write_json(settings.preparation_state/'surface-planning/builds'/output.name/'report.json',report)
    meta=read(output/'manifest.json')
    write_json(settings.surface_graphs/meta['selection']/'baseline.json',
               dict(source=str(output),build_inputs=meta.get('build_inputs')))
    progress('SAVED '+str(output),flush=True)
    return output


@audited
def build(settings, selection, spacing=2., *, publish_result=False, progress=print, target=None, execution=None, schedule=None):
    """First construction from world inputs. Never discover/import historical graphs.

    Same-version immutable stages may resume after interruption. Capability updates
    must use maintain() with an explicit certified baseline, never fall back here.
    """
    began=time.perf_counter();target=target or Target();_preflight(target)
    if not np.isfinite(spacing) or spacing<=0:raise ValueError('Positive finite surface spacing required')
    at=time.perf_counter()
    world=load_surface_world(settings,selection)
    if schedule is not None:schedule('sampling')
    if execution is not None:world=(execution.scene(world[0]),*world[1:])
    model=HoldingModel.load(settings.project)
    resources=PlanningResources.load(settings.project)
    timing=MotionTiming.load(settings.data/'reference/motion-audit/cost-coefficients.json')
    provenance=build_inputs(settings,selection,spacing,world,model,resources,timing)
    root=settings.surface_graphs/selection
    pointer=root/'baseline.json'
    if pointer.is_file():
        saved=json.loads(pointer.read_text(encoding='utf-8'))
        if digest(saved.get('build_inputs'))==digest(provenance):
            from .baseline import maintain as update_baseline
            output=update_baseline(settings,Path(saved['source']),target=target,execution=execution,progress=progress,schedule=schedule)
            if publish_result:publish(settings,output)
            return output
    state_inputs={key:provenance[key] for key in ('selection','spacing','vertices','faces','tags','bounds','water','body','climb_tags','holding_source')}
    state_inputs['rules']=rules(settings.project,'preprocessing/states.py',
        'world/holding.py','world/surface_world.py','world/collision_policy.py',
        'world/surface_tags.py','world/geometry.py','world/support.py','world/sweep.py','world/water.py')
    state_inputs['rules'].update(function_rules(settings.project,'world/holding_surfaces.py','patches','patch_batches'))
    state_inputs=compute_inputs(root/'states',state_inputs,execution)
    surface_inputs=dict(states=digest(state_inputs),rules=rules(settings.project,'preprocessing/actions/surfaces.py','preprocessing/actions/surface_connections.py'),
        validation=function_rules(settings.project,'world/path_checks.py','swept_clear'))
    ground_inputs=dict(surface=digest(surface_inputs),rules=rules(settings.project,'preprocessing/actions/ground.py'),
        validation=function_rules(settings.project,'world/path_checks.py','swept_clear'))
    air_inputs=dict(ground=digest(ground_inputs),glide=asdict(resources.glide),usable_stamina=resources.usable_stamina,
                   rules=rules(settings.project,'preprocessing/actions/air.py','movement/flight.py'))
    candidate_inputs=dict(states=state_inputs,ground=ground_inputs,air=air_inputs)
    def construct(inputs, producer):
        inputs=compute_inputs(root,inputs,execution)
        directory=root/digest(inputs)
        path=directory/'manifest.json'
        unsealed=path.is_file() and 'inputs' not in json.loads(path.read_text(encoding='utf-8'))
        if unsealed or not reusable(directory,inputs):
            producer(directory.name)
            meta=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
            files=['graph.npz'] if inputs['stage']=='surfaces' else ['graph.npz','world.npz','world-index.json']
            complete(directory,inputs,files,**{key:value for key,value in meta.items()
                     if key not in ('identity','inputs','files')})
        return directory
    def surfaces(identity):
        sampled_directory=root/'states'/digest(state_inputs)
        if reusable(sampled_directory,state_inputs):sampled=load(sampled_directory/'graph.npz')
        else:
            sampled=sample(world,model,spacing,progress)
            sampled_directory.mkdir(parents=True,exist_ok=True);save(sampled_directory/'graph.npz',sampled)
            complete(sampled_directory,state_inputs,['graph.npz'])
        if not len(sampled['points']) and ('float' not in target.domains or not any(np.any(tile.masks) for tile in world[4])):
            raise NoStableStates(selection,sampled_directory)
        if schedule is not None:schedule('surface_candidates')
        return build_surfaces(settings,selection,world,model,timing,identity,provenance,spacing,progress,state_arrays=sampled)
    def connected_ground(identity):
        surface=construct(dict(stage='surfaces',**surface_inputs),surfaces)
        if schedule is not None:schedule('ground_candidates')
        return connect(surface,world,resources,timing,identity)
    # Sealed air candidates contain the required graph and world snapshot.
    # Reclaimed construction ancestors must not be rebuilt just to reuse them.
    def airborne(identity):
        ground=construct(dict(stage='ground',**ground_inputs),connected_ground)
        if schedule is not None:schedule('air_candidates')
        return extend(ground,world,resources,identity)
    source=construct(dict(stage='air',**air_inputs),airborne)
    # Candidate construction has sealed its world snapshot. Certification owns
    # a new scene from that snapshot; the construction world is no longer live.
    water_tiles=world[4];world=None
    if schedule is not None:schedule('connections')
    timings=dict(source_construction_seconds=time.perf_counter()-at)
    output=_finish(settings,source,target,line='build',began=began,timings=timings,
        candidate_inputs=candidate_inputs,water_tiles=water_tiles,progress=progress,execution=execution,schedule=schedule)
    if publish_result:publish(settings,output)
    return output


@audited
def maintain(settings, baseline, *, target=None, progress=print, execution=None, schedule=None):
    """Add/remove capabilities on a current baseline; never sample/rebuild the world.

    The world and stationary body/permissions are pinned. A changed world/body
    belongs to a new first construction, rather than an implicit full rebuild.
    """
    began=time.perf_counter();target=target or Target();_preflight(target)
    at=time.perf_counter();baseline=settings.preparation_source(Path(baseline)).resolve()
    meta=json.loads((baseline/'manifest.json').read_text(encoding='utf-8'))
    require_certified(meta)
    if meta.get('format')=='certified-actions-v1':
        from .baseline import maintain as update_baseline
        return update_baseline(settings,baseline,target=target,progress=progress,execution=execution,schedule=schedule)
    raise ValueError('Baseline format is not maintainable; explicitly migrate it or use the build line')
