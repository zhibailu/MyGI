"""Maintain domain-local actions; unrelated state and motion changes stay local."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import numpy as np
import trimesh
from mygi.world.geometry import TriangleScene
from mygi.world.holding import HoldingBody
from mygi.movement.planning import PlanningResources
from mygi.movement.timing import MotionTiming
from mygi.navigation.surface.contracts import ActionLayer, NAMES
from .capabilities import Target, STATE_MODES, preflight
from .partitions import partition_states, local_states, FIELDS
from .validation import check_phase_links, check_certificate, dependencies as validation_dependencies
from .storage import load, save
from .store import digest, array_digest, file_digest, rules, function_rules, write_json, complete, reusable, verify_stage, audited, compute_inputs
from .legacy import convert
from .certify import certify
from .index import compact
from .summaries import geometry_info, pricing_basis


def snapshot_scene(directory):
    directory = Path(directory)
    scene = TriangleScene.__new__(TriangleScene);scene.directory = directory
    scene.kind = 'current_physical_world'
    scene.index = json.loads((directory/'world-index.json').read_text(encoding='utf-8'))
    with np.load(directory/'world.npz',allow_pickle=False) as w:
        mesh=trimesh.Trimesh(w['vertices'],w['faces'],process=False)
    if len(scene.index['tiles'])!=1:raise ValueError('World snapshot must have one merged source tile')
    scene.loaded = {scene.index['tiles'][0]['file']:mesh,'source':mesh}
    return scene


@dataclass
class PreparedLayers:
    """Certified independent layers; no global index or runtime compilation."""
    root: Path
    meta: dict
    world_key: str
    partitions: dict
    records: list
    payloads: list
    target: Target
    timing: MotionTiming
    resources: PlanningResources
    example: dict | None
    facts: dict
    report: dict


@audited
def prepare_layers(settings, source, *, target=None, progress=print,
                   generators=(), state_sources=(), water_facts=None, execution=None):
    """Maintain domain-local geometry, proofs and costs without assembling a graph."""
    began=time.perf_counter();cpu=time.process_time();target=target or Target()
    from .providers import PRICERS
    supplied={(g.action,g.pair):g for g in generators}
    if len(supplied)!=len(generators):raise ValueError('Duplicate candidate producer')
    from .capabilities import BY_NAME
    preflight(target,{BY_NAME[g.action].generator for g in generators},PRICERS)
    active={p.name:p for p in target.actions}
    required={(p.name,pair) for p in target.actions if p.generator not in ('ground','air') for pair in p.pairs}
    if required-set(supplied):raise ValueError('Missing candidate state-pair producers')
    for g in generators:
        if g.action not in active or g.pair not in active[g.action].pairs:
            raise ValueError('Candidate producer does not belong to target: '+g.action)
    source=settings.preparation_source(source).resolve()
    meta=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    meta=dict(meta,source_candidates=str(source))
    # A candidate seal belongs to that candidate, never to the assembled index.
    meta.pop('inputs',None);meta.pop('files',None)
    example_path=source/'air-demo.json'
    example=json.loads(example_path.read_text(encoding='utf-8'))['input'] if example_path.is_file() else None
    root=settings.surface_graphs/meta['selection']
    arrays=load(source/'graph.npz',fields=FIELDS)
    recorded=None
    def recorded_arrays():
        nonlocal recorded
        if recorded is None:recorded=load(source/'graph.npz')
        return recorded
    source_hash=file_digest(source/'graph.npz')
    body=HoldingBody(**meta['body']);resources=PlanningResources.load(settings.project)
    timing=MotionTiming.load(settings.data/'reference/motion-audit/cost-coefficients.json')
    world_inputs={name:file_digest(source/name) for name in ('world.npz','world-index.json')}
    world_key=digest(world_inputs);world_dir=root/'worlds'/world_key
    world_new=not reusable(world_dir,world_inputs)
    if world_new:
        import shutil
        world_dir.mkdir(parents=True,exist_ok=True)
        for name in world_inputs:shutil.copyfile(source/name,world_dir/name)
        complete(world_dir,world_inputs,list(world_inputs))
    partitions=partition_states(root,arrays,world_key,meta,target.domains,state_sources,execution=execution)
    facts={}
    for generator in generators:
        for name,path in generator.facts.items():
            if name in facts and facts[name]!=path:raise ValueError('Conflicting capability fact: '+name)
            facts[name]=path
    if water_facts is not None:facts.update(water_facts)
    if 'water.npz' not in facts:
        from .water_provider import facts_for
        facts.update(facts_for(settings,source))
    from mygi.world.water_support import WaterSurface
    from mygi.movement.swimming import SwimmingModel
    water=WaterSurface.load(facts['water.npz']);swim_model=SwimmingModel.load(settings.project)
    pricing_models={p.pricing:PRICERS[p.pricing][3](settings.project) for p in target.actions}
    records=[];payloads=[];stats={};scene=None
    for primitive in target.actions:
        kind=NAMES.index(primitive.name)
        for pair in primitive.pairs:
            name=primitive.name;label=name+'/'+('-'.join(pair));at=time.perf_counter()
            domains,local,mapping=local_states(partitions,pair,len(arrays['points']))
            state_refs={d:partitions[d].directory.relative_to(root).as_posix() for d in domains}
            producer=supplied.get((name,pair))
            inputs=dict(schema=2,states=state_refs,primitive=name,pair=pair)
            g=None;generated=False
            if producer is None:
                import_inputs=dict(source=source_hash,states=state_refs,primitive=name,pair=pair,
                    air_path_schema=meta.get('air_path_schema'),
                    phase_rules=function_rules(settings.project,'preprocessing/legacy.py','convert'))
                imported=root/'imports'/digest(import_inputs)
                if reusable(imported,import_inputs):
                    ref=json.loads((imported/'reference.json').read_text(encoding='utf-8'))
                    directory=root/ref['geometry'];verify_stage(directory)
                else:
                    raw=recorded_arrays();ids_by_kind=raw['kinds'].copy()
                    ids_by_kind[(ids_by_kind==5)&np.asarray(raw.get('air_attack',np.zeros(len(ids_by_kind),bool)),bool)]=NAMES.index('glide_attack')
                    if np.any(raw['edges']<0) or np.any(raw['edges']>=len(raw['points'])):raise ValueError('Recorded candidate state is out of range')
                    endpoint_modes=raw['modes'][raw['edges']]
                    actual={tuple(p) for p in np.unique(endpoint_modes[ids_by_kind==kind],axis=0)}
                    expected={tuple(STATE_MODES[d] for d in p) for p in primitive.pairs}
                    if actual-expected:raise ValueError('Undeclared candidate state pair: '+name)
                    ids=np.flatnonzero((ids_by_kind==kind)&np.all(endpoint_modes==[STATE_MODES[d] for d in pair],axis=1))
                    inputs.update(geometry=dict(edges=array_digest(mapping[raw['edges'][ids]]),
                        paths=array_digest(raw['paths'][ids]),kinds=array_digest(raw['kinds'][ids]),
                        air=array_digest(np.asarray(raw.get('air_arc',np.full(len(ids_by_kind),-1)))[ids]>=0)),
                        air_path_schema=meta.get('air_path_schema'),phase_rules=import_inputs['phase_rules'])
                    directory=root/'actions'/name/('-'.join(pair))/digest(inputs)
                    generated=not reusable(directory,inputs)
                    if generated:
                        g=convert(raw,ids,meta);g['edges']=mapping[g['edges']]
                    imported.mkdir(parents=True,exist_ok=True)
                    # Seal the reference only after the referenced action is complete.
            else:
                inputs['generator']=producer.inputs
                inputs=compute_inputs(root/'actions'/name/('-'.join(pair)),inputs,execution)
                directory=root/'actions'/name/('-'.join(pair))/digest(inputs)
                generated=not reusable(directory,inputs)
                if generated:g=producer.generate(local)
            if generated:
                progress('generating '+label,flush=True)
                g['source_edges']=np.arange(len(g['edges']),dtype=np.int64)
                check_phase_links(g,local['points'])
                directory.mkdir(parents=True,exist_ok=True);save(directory/'graph.npz',g)
                complete(directory,inputs,['graph.npz'])
            if producer is None and not (imported/'manifest.json').is_file():
                write_json(imported/'reference.json',dict(geometry=directory.relative_to(root).as_posix()))
                complete(imported,import_inputs,['reference.json'])
            info=geometry_info(settings.project,root,directory,g)
            if not set(NAMES[int(m)] for m in info['modes'])<=set(target.allowed):
                raise ValueError('Action uses disabled movement: '+label)
            check_inputs=dict(geometry=directory.name,world=world_key,body=asdict(body),
                predicates=validation_dependencies(settings.project,np.array(info['constraints'],np.uint8)),
                certifier=function_rules(settings.project,'preprocessing/certify.py','certify'),
                snapshot=function_rules(settings.project,'preprocessing/layers.py','snapshot_scene'))
            if producer is not None and producer.facts:
                check_inputs['facts']={name:file_digest(path) for name,path in producer.facts.items()}
            from mygi.navigation.surface.contracts import SHORE
            if SHORE in info['constraints']:check_inputs['start_ratio']=swim_model.start_height_ratio
            check_inputs=compute_inputs(root/'checks'/name,check_inputs,execution)
            check_dir=root/'checks'/name/digest(check_inputs)
            validated=not reusable(check_dir,check_inputs)
            if validated:
                if scene is None:
                    scene=snapshot_scene(source)
                    if execution is not None:scene=execution.scene(scene)
                scene.fact_files=facts;scene.swim_start_ratio=swim_model.start_height_ratio
                if g is None:g=load(directory/'graph.npz')
                checks=certify(scene,g,body,settings.preparation_state/'surface-planning/builds'/check_dir.name,progress)
                check_certificate(g,checks)
                accepted=compact(g,checks['accepted']);check_dir.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(check_dir/'checks.npz',**checks);save(check_dir/'graph.npz',accepted)
                checked=complete(check_dir,check_inputs,['checks.npz','graph.npz'],
                    generated=int(checks['generated']),passed=int(checks['passed']),rejected=int(checks['rejected']),pending=0)
            else:
                checked=json.loads((check_dir/'manifest.json').read_text(encoding='utf-8'))
                accepted=None
            physical_dir=check_dir
            from . import media
            media_inputs=dict(check_inputs,physical=physical_dir.relative_to(root).as_posix(),
                facts={name:file_digest(path) for name,path in facts.items()},start_ratio=swim_model.start_height_ratio,
                medium=rules(settings.project,'preprocessing/media.py'),
                water_rules=function_rules(settings.project,'world/water_support.py','WaterSurface'))
            check_dir=root/'media'/name/digest(media_inputs)
            media_new=not reusable(check_dir,media_inputs)
            if media_new:
                if g is None:g=load(directory/'graph.npz')
                with np.load(physical_dir/'checks.npz',allow_pickle=False) as f:physical=dict(f)
                combined=media.certify(water,g,physical,body,swim_model.start_height_ratio)
                check_certificate(g,combined);accepted=compact(g,combined['accepted'])
                check_dir.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(check_dir/'checks.npz',**combined);save(check_dir/'graph.npz',accepted)
                checked=complete(check_dir,media_inputs,['checks.npz','graph.npz'],
                    **{key:int(combined[key]) for key in ('generated','passed','rejected','pending')})
            else:
                checked=verify_stage(check_dir);accepted=None
            accepted_info=geometry_info(settings.project,root,check_dir,accepted)
            pricer,dependency,price_sources,_=PRICERS[primitive.pricing]
            model=pricing_models[primitive.pricing]
            cost_inputs=dict(geometry=check_dir.name,model=primitive.pricing,
                            parameters=dependency(pricing_basis(accepted_info),timing,model),rules=rules(settings.project,*price_sources))
            cost_dir=root/'costs'/name/digest(cost_inputs);priced=not reusable(cost_dir,cost_inputs)
            if priced:
                if accepted is None:accepted=load(check_dir/'graph.npz')
                c=pricer(accepted,timing,model);cost_dir.mkdir(parents=True,exist_ok=True)
                ActionLayer(accepted,c).check(len(local['points']))
                np.savez_compressed(cost_dir/'costs.npz',**c);complete(cost_dir,cost_inputs,['costs.npz'])
            records.append(dict(name=name,kind=kind,pair=list(pair),states=state_refs,
                geometry=directory.relative_to(root).as_posix(),checks=check_dir.relative_to(root).as_posix(),
                costs=cost_dir.relative_to(root).as_posix(),
                **{key:checked[key] for key in ('generated','passed','rejected','pending')}))
            def payload(check_dir=check_dir,cost_dir=cost_dir):
                with np.load(cost_dir/'costs.npz',allow_pickle=False) as f:costs=dict(f)
                return load(check_dir/'graph.npz'),costs
            payloads.append(payload)
            stats[label]=dict(generated=generated,validated=validated,priced=priced,candidates=checked['generated'],
                spans=info['spans'],passed=checked['passed'],rejected=checked['rejected'],medium_updated=media_new,
                elapsed_seconds=time.perf_counter()-at,
                checked_spans=int(np.count_nonzero(checks['span_status']<=2)) if validated else 0)
    if not records:raise ValueError('Maintenance target has no action templates')
    report=dict(elapsed_seconds=time.perf_counter()-began,
        cpu_seconds=time.process_time()-cpu,world_built=world_new,
        states={name:dict(built=not p.reused,count=len(p.arrays['points']),identity=p.directory.name) for name,p in partitions.items()},
        layers=stats,providers={g.action:g.statistics for g in generators})
    return PreparedLayers(root,meta,world_key,partitions,records,payloads,target,timing,resources,example,facts,report)
