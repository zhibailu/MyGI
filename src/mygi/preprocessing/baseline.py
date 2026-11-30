"""Self-contained maintenance baseline: states, accepted actions and small facts.

Search indexes and phase costs are decoded in memory. No candidate or certificate
payload is a dependency after sealing; their small input records retain provenance.
"""
from collections import Counter
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.sparse import csr_matrix

from mygi.movement.planning import PlanningResources
from mygi.movement.swimming import SwimmingModel
from mygi.movement.timing import MotionTiming
from mygi.navigation.surface.contracts import ActionLayer, NAMES, describe_phases
from mygi.navigation.surface.graph import NavigationGraph, EdgeLookup
from mygi.world.holding import HoldingModel
from .capabilities import Target, STATE_MODES, BY_NAME
from .index import search_arrays
from .partitions import FIELDS
from .states import canonical
from .storage import load, save
from .store import audited, digest, file_digest, verify_stage, write_json, rules, function_rules
from .summaries import summarize, pricing_basis

FORMAT='certified-actions-v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def link(source,destination):
    """Unchanged immutable payloads share bytes; cross-volume exports copy."""
    try:os.link(source,destination)
    except OSError as error:
        if error.errno!=18 and getattr(error,'winerror',None) not in (17,1142):raise
        shutil.copyfile(source,destination)


def key(record):return record['name'],tuple(record['pair'])


def verify(directory):
    record=verify_stage(directory)
    if record.get('format')!=FORMAT or record['files']!=record['inputs']['payloads']:
        raise ValueError('Invalid self-contained baseline seal')
    if any(record.get(k)!=v for k,v in record['inputs']['metadata'].items()):
        raise ValueError('Baseline metadata differs from its sealed inputs')
    check_layers(record['layers'],Target(tuple(record['target']['allowed'])))
    return record


def check_layers(layers,target):
    present={key(r) for r in layers}
    required={(p.name,pair) for p in target.actions for pair in p.pairs}
    if len(present)!=len(layers) or not required<=present:
        raise ValueError('Missing or duplicate certified action state pair')
    for r in layers:
        if (r['pending']!=0 or r['generated']!=r['passed']+r['rejected'] or
            r['passed']!=r['info']['edges']):
            raise ValueError('Incomplete certified action layer')


def flight_arrays(directory,meta):
    a=load(Path(directory)/'states.npz',fields=('points','modes'))
    stand=np.flatnonzero(a['modes']==0)
    rows=[stand[load(Path(directory)/r['file'],fields=('edges',))['edges']]
          for r in meta['layers'] if r['name']=='walk']
    a['edges']=np.concatenate(rows) if rows else np.empty((0,2),np.int64)
    a['kinds']=np.zeros(len(a['edges']),np.uint8)
    return a


def providers(settings,directory,target,execution=None,progress=print):
    from .providers import GENERATORS
    meta=read(Path(directory)/'manifest.json')
    facts={name:Path(directory)/name for name in meta['fact_names']}
    bound=[GENERATORS[name](settings,directory,progress,facts=facts,execution=execution)
           for name in dict.fromkeys(p.generator for p in target.actions if p.generator not in ('ground','air'))]
    actions={};states={}
    for binding in bound:
        for producer in binding.actions:
            pair=(producer.action,producer.pair)
            if pair in actions:raise ValueError('Duplicate candidate state-pair producer: '+str(pair))
            actions[pair]=producer
        for sampler in binding.states:
            if sampler.domain in states:raise ValueError('Duplicate state-domain source: '+sampler.domain)
            states[sampler.domain]=sampler
    required={(p.name,pair) for p in target.actions if p.generator not in ('ground','air') for pair in p.pairs}
    if required-set(actions):raise ValueError('Missing candidate state-pair producers: '+str(sorted(required-set(actions))))
    if 'float' in target.domains and 'float' not in states:raise ValueError('Missing floating state source')
    return actions,states


def proof_contract(settings,info,meta,files,compute=None,*,streamed=False):
    from .validation import dependencies
    result=dict(world={n:files[n] for n in ('world.npz','world-index.json')},body=meta['body'],
        predicates=dependencies(settings.project,np.asarray(info.get('verification_constraints',info['constraints']),np.uint8)),
        certifier=function_rules(settings.project,'preprocessing/certify.py','certify'),
        snapshot=function_rules(settings.project,'preprocessing/layers.py','snapshot_scene'),
        facts={n:files[n] for n in meta['fact_names']},
        start_ratio=SwimmingModel.load(settings.project).start_height_ratio,
        medium=rules(settings.project,'preprocessing/media.py'),
        water_rules=function_rules(settings.project,'world/water_support.py','WaterSurface'))
    if streamed:result['batching']=function_rules(settings.project,'preprocessing/certify.py','certify_batches')
    if compute:result['compute']=compute
    return result


def base_rules(settings,name):
    sources=['preprocessing/actions/surfaces.py','preprocessing/actions/surface_connections.py','preprocessing/actions/ground.py','preprocessing/states.py']
    if BY_NAME[name].generator=='air':sources+=['preprocessing/actions/air.py','movement/flight.py']
    return rules(settings.project,*sources) | function_rules(settings.project,'preprocessing/legacy.py','convert')


class BaselineGraph(NavigationGraph):
    """Same navigation graph interface, without on-disk costs or global indexes."""
    @audited
    def __init__(self,directory):
        from .providers import PRICERS
        self.directory=Path(directory);self.world_directory=self.directory
        self.meta=verify(directory)
        for name,checksum in self.meta['pricing_rules'].items():
            if file_digest(Path(__file__).parent.parent/name)!=checksum:
                raise ValueError('Pricing implementation changed; run the update line')
        if self.meta.get('format')!=FORMAT or not self.meta.get('geometry_ready') or self.meta.get('pending')!=0:
            raise ValueError('Incomplete certified action baseline')
        target=Target(tuple(self.meta['target']['allowed']))
        arrays=load(self.directory/'states.npz');selected=np.isin(arrays['modes'],[STATE_MODES[n] for n in target.domains])
        for name,value in arrays.items():setattr(self,name,value[selected])
        self.fact_files={name:self.directory/name for name in self.meta['fact_names']}
        self.layers=[];rows=[];active={p.name for p in target.actions};present=set()
        timing=MotionTiming(self.meta['timing'])
        # Resource models are pinned in the baseline, not taken from mutable
        # parameters on a later compile. Explicit update owns parameter changes.
        models={name:_phase_model(self.meta,name) for name in {r['pricing'] for r in self.meta['layers']}}
        for r in self.meta['layers']:
            if r['name'] not in active:continue
            present.add(key(r));g=load(self.directory/r['file'])
            c=PRICERS[r['pricing']][0](g,timing,models[r['pricing']])
            mapping=np.concatenate([np.flatnonzero(self.modes==STATE_MODES[n]) for n in r['states']])
            ActionLayer(g,c).check(len(mapping));n=len(g['edges']);i=len(self.layers)
            for value in (*g.values(),*c.values()):value.flags.writeable=False
            rows.append(dict(edges=mapping[g['edges']],kinds=np.full(n,r['kind'],np.uint8),seconds=c['seconds'],
                stamina=c['stamina'],unknown=c['unknown'],layer_ids=np.full(n,i,np.uint16),layer_edges=np.arange(n,dtype=np.int32)))
            self.layers.append((g,c))
        required={(p.name,pair) for p in target.actions for pair in p.pairs}
        if required!=present:raise ValueError('Missing certified action state pair')
        for name in rows[0]:setattr(self,name,np.concatenate([r[name] for r in rows]))
        index=search_arrays(self.edges,self.seconds,len(self.points))
        self.matrix=csr_matrix((index['matrix_data'],index['matrix_indices'],index['matrix_indptr']),shape=(len(self.points),)*2)
        self.edge_lookup=EdgeLookup(self.matrix,index['winner_edges'])
        self.out_order=index['out_order'];self.out_offsets=index['out_offsets'];self.geometry_ready=True
        self.meta.update(states=len(self.points),edges=len(self.edges),actions=dict(Counter(NAMES[int(k)] for k in self.kinds)))
        for name in tuple(self.meta):
            if name.startswith('swim_'):self.meta.pop(name)
        if 'float' in target.domains:
            self.meta.update(swim_mps=timing.speeds['swim'],swim_stamina_per_second=self.meta['swimming']['stamina_per_second'])
        self._finish()

    def phases(self,edge):
        g,c=self.layers[int(self.layer_ids[edge])]
        yield from describe_phases(g,c,int(self.layer_edges[edge]))


def _phase_model(meta,pricing):
    from mygi.movement.planning import PlanningResources,ClimbDynamics
    from mygi.movement.flight import GlideDynamics
    from .pricing import PhaseModels
    # See PlanningResources' declared dataclasses: retain their full measured
    # inputs so recompilation is independent of later config edits.
    r=dict(meta['resources'])
    glide=dict(r.pop('glide'));glide['evidence']=tuple(glide['evidence'])
    climb=r.pop('climb');r['evidence']=tuple(r['evidence'])
    resources=PlanningResources(**r,glide=GlideDynamics(**glide),climb=ClimbDynamics(**climb))
    return PhaseModels(resources,SwimmingModel(**meta['swimming']) if pricing=='water' else None)


@audited
def seal(settings,meta,states,layers,world,facts,*,target,provenance=None,execution=None):
    """Commit a self-contained immutable baseline; link unchanged payloads."""
    from .providers import PRICERS
    root=settings.surface_graphs/meta['selection']/'baselines';root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.pending-',dir=root) as temporary:
        staging=Path(temporary)
        if isinstance(states,(str,Path)):link(states,staging/'states.npz')
        else:save(staging/'states.npz',states)
        for name in ('world.npz','world-index.json'):link(Path(world)/name,staging/name)
        for name,path in facts.items():
            if Path(name).name!=name:raise ValueError('Invalid fact name')
            link(path,staging/name)
        # Strip the old dependency graph and arbitrary phase bookkeeping.
        fields=('selection','bounds','body','spacing','limits','build_inputs','ground_bridge_pairs')
        doc={k:meta[k] for k in fields if k in meta}
        doc.update(schema=4,format=FORMAT,geometry_ready=True,pending=0,target=target.document(),
            fact_names=sorted(facts),fact_identities=meta.get('fact_identities',{n:Path(p).parent.name for n,p in facts.items()}))
        timing=MotionTiming.load(settings.data/'reference/motion-audit/cost-coefficients.json')
        resources=PlanningResources.load(settings.project);swimming=SwimmingModel.load(settings.project)
        doc.update(timing=timing.speeds,run_mps=timing.speeds['run'],usable_stamina=resources.usable_stamina,
                   resources=asdict(resources),swimming=asdict(swimming),layers=[],
                   pricing_rules=rules(settings.project,*sorted({n for r,_ in layers for n in PRICERS[BY_NAME[r['name']].pricing][2]})))
        for i,(record,geometry) in enumerate(layers):
            record=dict(record);filename=f'layer-{i:02d}.npz'
            if isinstance(geometry,(str,Path)):link(geometry,staging/filename)
            else:save(staging/filename,geometry)
            record.update(file=filename,pricing=BY_NAME[record['name']].pricing)
            doc['layers'].append(record)
        # Persist the actual inputs captured by generation, never infer them
        # from the finished graph (which may differ from the producer's input).
        doc['state_inputs']=dict(meta.get('state_inputs',{}))
        files={p.name:file_digest(p) for p in staging.iterdir() if p.name!='manifest.json'}
        for r in doc['layers']:
            if 'info' not in r:r['info']=summarize(load(staging/r['file']))
            if 'verification_constraints' in r:r['info']['verification_constraints']=r.pop('verification_constraints')
            if 'generation' not in r or 'proof' not in r:
                raise ValueError('Missing actual generation or proof inputs: '+r['name'])
            model=PRICERS[r['pricing']][3](settings.project)
            r['parameters']=PRICERS[r['pricing']][1](pricing_basis(r['info']),timing,model)
        check_layers(doc['layers'],target)
        if provenance is not None:
            if isinstance(provenance,(str,Path)):link(provenance,staging/'provenance.json.gz')
            else:(staging/'provenance.json.gz').write_bytes(gzip.compress(json.dumps(provenance,ensure_ascii=True,separators=(',',':')).encode('utf-8'),mtime=0))
            files['provenance.json.gz']=file_digest(staging/'provenance.json.gz')
        inputs=dict(metadata=doc,payloads=files)
        identity=digest(inputs);output=root/identity
        record=dict(doc,identity=identity,inputs=inputs,files=files)
        write_json(staging/'manifest.json',record)
        if output.exists():verify(output)
        else:staging.rename(output)
    return output


def construct(settings,source,*,target,water_tiles=None,facts=None,progress=print,execution=None,schedule=None):
    """Feed a sampled foundation into the same action engine as maintenance."""
    from .water_provider import facts_for
    source=Path(source);meta=read(source/'manifest.json')
    if facts is None:facts=facts_for(settings,source,water_tiles=water_tiles)
    arrays=load(source/'graph.npz',fields=FIELDS)
    arrays=canonical(arrays)
    meta=dict(meta,format=FORMAT,layers=[],fact_names=sorted(facts),state_inputs={},
              fact_identities={n:Path(p).parent.name for n,p in facts.items()})
    root=settings.surface_graphs/meta['selection']/'baselines';root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.update-',dir=root) as temporary:
        foundation=Path(temporary)
        for name in ('world.npz','world-index.json'):link(source/name,foundation/name)
        for name,path in facts.items():link(path,foundation/name)
        save(foundation/'states.npz',arrays)
        meta['files']={p.name:file_digest(p) for p in foundation.iterdir()}
        write_json(foundation/'manifest.json',meta)
        from .pipeline import NoStableStates
        try:
            output=_process(settings,foundation,meta,target,progress=progress,execution=execution,
                candidates=lambda:(load(source/'graph.npz'),read(source/'manifest.json')),
                line='build',provenance=dict(source=read(source/'manifest.json')),schedule=schedule)
        except NoStableStates as error:
            raise NoStableStates(meta['selection'],source) from error
    return output


class BaseCandidates:
    """Update-local proposals, expanding into air only for a missing air layer."""
    def __init__(self,settings,directory,arrays,scratch,execution,progress):
        self.settings,self.directory,self.arrays,self.scratch=settings,directory,arrays,scratch
        self.execution,self.progress=execution,progress
        self.ground=None;self.air=None;self.loaded_source=None;self.loaded=None

    def get(self,*,air):
        from dataclasses import replace
        from .actions.surfaces import build
        from .actions.ground import connect
        from .actions.air import extend
        from .layers import snapshot_scene
        if self.ground is None:
            settings=self.settings;meta=read(Path(self.directory)/'manifest.json')
            scene=snapshot_scene(self.directory);mesh=scene.loaded['source']
            if self.execution is not None:scene=self.execution.scene(scene)
            self.world=(scene,mesh,None,np.asarray(meta['bounds']),[],None)
            self.resources=PlanningResources.load(settings.project)
            local=replace(settings,preparation=Path(self.scratch)/'base-proposals')
            selected=self.arrays['modes']!=2;states={k:v[selected] for k,v in self.arrays.items()}
            timing=MotionTiming.load(settings.data/'reference/motion-audit/cost-coefficients.json')
            source=build(local,meta['selection'],self.world,HoldingModel.load(settings.project),timing,
                         'surface',meta.get('build_inputs',{}),meta['spacing'],self.progress,state_arrays=states)
            self.ground=connect(source,self.world,self.resources,timing,'ground')
        if air and self.air is None:self.air=extend(self.ground,self.world,self.resources,'air')
        source=self.air if air else self.ground
        if source!=self.loaded_source:
            self.loaded=load(source/'graph.npz'),read(source/'manifest.json');self.loaded_source=source
        return self.loaded


def generation_view(directory,view,meta,arrays,existing):
    """Expose the current update inputs through the ordinary provider contract."""
    view.mkdir(exist_ok=True)
    for name in ('world.npz','world-index.json',*meta['fact_names']):
        if not (view/name).exists():link(directory/name,view/name)
    save(view/'states.npz',arrays)
    records=[]
    for i,(record,geometry) in enumerate(existing.values()):
        name=f'layer-{i:02d}.npz';path=view/name
        if path.exists():path.unlink()
        if isinstance(geometry,(str,Path)):link(geometry,path)
        else:save(path,geometry)
        records.append(dict(record,file=name))
    write_json(view/'manifest.json',dict(meta,layers=records))


@audited
def maintain(settings,directory,*,target=None,execution=None,progress=print,schedule=None):
    """Update only missing/changed action layers; costs/indexes are ephemeral."""
    directory=Path(directory);meta=verify(directory);target=target or Target()
    if meta.get('format')!=FORMAT:raise ValueError('Use explicit baseline compaction or the build line before update')
    body=HoldingModel.load(settings.project).body
    if meta['body']!=asdict(body):raise ValueError('Stationary body changed; use the build line')
    resources=PlanningResources.load(settings.project)
    if digest(meta['resources']['glide'])!=digest(asdict(resources.glide)):
        raise ValueError('Base flight dynamics changed; use the build line')
    if abs(meta['usable_stamina']-resources.usable_stamina)>1e-7:
        raise ValueError('Base flight range changed; use the build line')
    old=meta.get('build_inputs',{})
    if old.get('climb_tags') is not None and old['climb_tags']!=sorted(HoldingModel.load(settings.project).permissions.climb_tags):
        raise ValueError('Stationary permissions changed; use the build line')
    return _process(settings,directory,meta,target,progress=progress,execution=execution,schedule=schedule)


def _process(settings,directory,meta,target,*,progress=print,execution=None,candidates=None,
             line='update',provenance=None,schedule=None):
    """One ordered action engine; dependencies always consume certified layers."""
    from .certify import certify_batches
    from .layers import snapshot_scene
    from mygi.world.water_support import WaterSurface
    began=time.perf_counter();body=HoldingModel.load(settings.project).body
    from mygi.world.geometry_backend import GeometryExecution
    compute=GeometryExecution().identity
    existing={key(r):(dict(r),directory/r['file']) for r in meta['layers']}
    generated,state_sources=providers(settings,directory,target,execution,progress)
    arrays=load(directory/'states.npz');state_changed=False;stats={};scene=None
    meta=dict(meta,state_inputs=dict(meta.get('state_inputs',{})))
    facts={n:directory/n for n in meta['fact_names']};water=WaterSurface.load(facts['water.npz'])
    swim=SwimmingModel.load(settings.project)
    if 'float' in target.domains and digest(meta.get('state_inputs',{}).get('float'))!=digest(state_sources['float'].inputs):
        s=state_sources['float'].generate()
        if (set(s)!=set(FIELDS) or any(len(v)!=len(s['points']) for v in s.values()) or
            not np.all(s['modes']==STATE_MODES['float'])):
            raise ValueError('Incomplete or invalid floating state domain')
        selected=arrays['modes']!=2
        arrays={k:np.concatenate([arrays[k][selected],s[k]]) for k in FIELDS};state_changed=True
        meta['state_inputs']['float']=state_sources['float'].inputs
        # Old local float indices no longer belong to this sampled domain.
        existing={k:v for k,v in existing.items() if 'float' not in v[0]['states']}
    if not any(np.isin(arrays['modes'],[STATE_MODES[n] for n in target.domains])):
        from .pipeline import NoStableStates
        raise NoStableStates(meta['selection'],directory)
    with TemporaryDirectory(prefix='.update-',dir=directory.parent) as temporary:
        scratch=Path(temporary);base=None;proposals=None;raw=None;view=scratch/'inputs'
        base_actions=[p.name for p in target.actions if p.generator in ('ground','air')]
        if state_changed:
            generation_view(directory,view,meta,arrays,existing)
            generated,_=providers(settings,view,target,execution,progress)
        for primitive in target.actions:
            scheduled=False
            for pair in primitive.pairs:
                pair_key=(primitive.name,pair);old_record=existing.get(pair_key)
                producer=generated.get(pair_key);info=old_record[0]['info'] if old_record else None
                current_proof=proof_contract(settings,info,meta,meta['files'],compute if old_record and old_record[0]['proof'].get('compute') else None,
                    streamed='batching' in old_record[0]['proof']) if info else None
                reuse=bool(old_record and digest(old_record[0]['proof'])==digest(current_proof) and
                           digest(old_record[0].get('generation'))==digest(producer.inputs if producer else base_rules(settings,primitive.name)) and
                           not (state_changed and 'float' in pair))
                label=primitive.name+'/'+('-'.join(pair));at=time.perf_counter()
                if reuse:
                    from .providers import PRICERS
                    timing=MotionTiming.load(settings.data/'reference/motion-audit/cost-coefficients.json')
                    pricing=old_record[0]['pricing']
                    parameters=PRICERS[pricing][1](pricing_basis(info),timing,PRICERS[pricing][3](settings.project))
                    stats[label]=dict(generated=False,validated=False,
                        priced=(digest(parameters)!=digest(old_record[0]['parameters']) or
                            any(meta['pricing_rules'].get(n)!=v for n,v in rules(settings.project,*PRICERS[pricing][2]).items())),
                        elapsed_seconds=time.perf_counter()-at)
                    continue
                # Reused layers need no compute admission. Missing/invalid
                # layers reserve only this action's live growth; scene leases
                # and the ordered action engine remain owned by this function.
                if schedule is not None and not scheduled:
                    schedule('connections:'+primitive.name);scheduled=True
                domains=sorted(set(pair),key=STATE_MODES.get)
                ids=np.concatenate([np.flatnonzero(arrays['modes']==STATE_MODES[n]) for n in domains])
                local={k:v[ids] for k,v in arrays.items()}
                progress('generating '+label,flush=True)
                if producer is None:
                    if candidates is not None:
                        if base is None:base=candidates()
                        raw,raw_meta=base
                    else:
                        if proposals is None:proposals=BaseCandidates(settings,directory,arrays,scratch,execution,progress)
                        raw,raw_meta=proposals.get(air=primitive.generator=='air')
                    endpoint_modes=raw['modes'][raw['edges']]
                    selected=np.flatnonzero((raw['kinds']==NAMES.index(primitive.name)) &
                        np.all(endpoint_modes==[STATE_MODES[n] for n in pair],axis=1))
                    from .legacy import convert
                    g=convert(raw,selected,raw_meta)
                    mapping=np.full(len(raw['points']),-1,np.int64);offset=0
                    for domain in domains:
                        ix=np.flatnonzero(raw['modes']==STATE_MODES[domain]);mapping[ix]=np.arange(len(ix))+offset;offset+=len(ix)
                    g['edges']=mapping[g['edges']]
                batches=producer.batches(local) if producer is not None else iter([g])
                if scene is None:
                    scene=snapshot_scene(directory)
                    if execution is not None:scene=execution.scene(scene)
                    scene.fact_files=facts;scene.swim_start_ratio=swim.start_height_ratio
                g,checks,constraints=certify_batches(scene,batches,local['points'],body,water,swim.start_height_ratio,
                    scratch/(primitive.name+'-'+('-'.join(pair))),target.allowed,progress)
                info=summarize(g)
                info['verification_constraints']=constraints
                r=dict(name=primitive.name,kind=NAMES.index(primitive.name),pair=list(pair),states=domains,info=info,
                    generation=producer.inputs if producer else base_rules(settings,primitive.name),proof=proof_contract(settings,info,meta,meta['files'],
                        execution.identity if execution is not None and execution.index is not None else None,streamed=True),
                    **{k:int(checks[k]) for k in ('generated','passed','rejected','pending')})
                # This layer is complete. Its transaction owns the payload until
                # seal links it into the committed baseline; later providers need
                # the immutable file, not all preceding layers' resident arrays.
                payload=scratch/(primitive.name+'-'+('-'.join(pair))+'.npz')
                save(payload,g);del g,batches
                existing[pair_key]=(r,payload);stats[label]=dict(generated=True,validated=True,priced=True,
                    candidates=int(checks['generated']),passed=int(checks['passed']),elapsed_seconds=time.perf_counter()-at)
                if primitive.name=='walk':
                    generation_view(directory,view,meta,arrays,existing)
                    generated,_=providers(settings,view,target,execution,progress)
            if base_actions and primitive.name==base_actions[-1]:
                # Candidate graphs have no consumers beyond the final base
                # action. Water/attack providers own their independent inputs.
                base=None;proposals=None;raw=None
        ordered=[existing[k] for p in BY_NAME.values() for pair in p.pairs if (k:=(p.name,pair)) in existing]
        if schedule is not None:schedule('connections:seal')
        sealing=time.perf_counter()
        output=seal(settings,meta,arrays if state_changed else directory/'states.npz',ordered,directory,facts,
                    target=target,provenance=provenance if provenance is not None else directory/'provenance.json.gz',execution=execution)
        seal_seconds=time.perf_counter()-sealing
    elapsed=time.perf_counter()-began
    report=dict(output=str(output),line=line,baseline=str(directory) if line=='update' else None,target=target.document(),world_built=line=='build',
        states={n:dict(built=(line=='build' or state_changed and n=='float'),count=int(np.count_nonzero(arrays['modes']==STATE_MODES[n]))) for n in STATE_MODES},
        layers=stats,timings=dict(layer_maintenance_seconds=elapsed-seal_seconds,
            baseline_seal_seconds=seal_seconds,total_seconds=elapsed),elapsed_seconds=elapsed)
    write_json(settings.preparation_state/'surface-planning/builds'/output.name/'report.json',report)
    return output
