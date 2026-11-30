"""Explicit one-time format conversion and bit-exact runtime comparison.

The caller commits the new preparation selection before reclaiming old stages.
This never activates or rewrites the current user package.
"""
import ast
from pathlib import Path
import time

import numpy as np

from .baseline import FORMAT,read,link,verify,seal,proof_contract
from .capabilities import Target,STATE_MODES
from .partitions import FIELDS
from .storage import load
from .summaries import summarize
from .compile import compile_graph
from .source import SurfaceGraph
from .store import file_digest,write_json,verify_stage,audited,digest


def water_proof_aliases(project):
    """Historical class fingerprints preceded an unused contacts() helper.

    Accept that additive change only: all original methods and predicate
    functions remain in the fingerprint; a caller of contacts forbids aliasing.
    This belongs to explicit format conversion, never normal proof validation.
    """
    tree=ast.parse((Path(project)/'src/mygi/world/water_support.py').read_text(encoding='utf-8'))
    nodes={n.name:n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    cls=nodes['WaterSurface'];body=cls.body
    groups=[('WaterSurface',),*(('WaterSurface',n) for n in
        ('swimming_supported','shore_supported','air_water_supported'))]
    current=[digest({n:ast.dump(nodes[n],include_attributes=False) for n in names}) for names in groups]
    cls.body=[n for n in body if not isinstance(n,ast.FunctionDef) or n.name!='contacts']
    if any(isinstance(n,ast.Attribute) and n.attr=='contacts' for n in ast.walk(tree)):return {}
    return {digest({n:ast.dump(nodes[n],include_attributes=False) for n in names}):sha
            for names,sha in zip(groups,current)}


def verify_original_proof(settings,original,current):
    aliases=water_proof_aliases(settings.project)
    def normalized(value):
        if isinstance(value,dict):
            return {k:(aliases.get(v,v) if k=='world/water_support.py' else normalized(v)) for k,v in value.items()}
        return value
    # World references change to content hashes; the audited reader has already
    # verified the original world stage, whose exact files are linked by seal().
    for name,value in current.items():
        if name!='world' and normalized(original.get(name))!=value:
            raise ValueError('Original certification rules changed: '+name)


@audited
def compact_legacy(settings,source,*,target=None,execution=None):
    """Explicit conversion; preserve behavior and audit original proof rules."""
    source=settings.preparation_source(Path(source));graph=SurfaceGraph(source);meta=graph.meta
    if meta.get('format')==FORMAT:return source
    if meta.get('schema')!=3:raise ValueError('Only current certified phase layers can be compacted')
    block=source.parent.parent;layers=[];original_target=Target(tuple(meta['target']['allowed']))
    facts=graph.fact_files
    files={n:file_digest(graph.world_directory/n) for n in ('world.npz','world-index.json')}
    files.update({n:file_digest(p) for n,p in facts.items()})
    view=dict(meta,fact_names=sorted(facts))
    for r in meta['layers']:
        proof=verify_stage(block/r['checks'])['inputs'];geometry=block/r['checks']/'graph.npz'
        record={k:r[k] for k in ('name','kind','pair','states','generated','passed','rejected','pending')}
        info=summarize(load(geometry));info['verification_constraints']=[int(n) for n in proof['predicates']['predicates']]
        current=proof_contract(settings,info,view,files,proof.get('compute'))
        verify_original_proof(settings,proof,current)
        actual=verify_stage(block/r['geometry'])['inputs']
        # Preserve historical inputs as recorded. Unknown construction rules
        # cannot be inferred from today's code or the finished accepted graph.
        generation=actual.get('generator',dict(legacy_inputs=actual,construction=meta.get('build_inputs')))
        record.update(states=list(r['states']),info=info,proof=current,generation=generation)
        layers.append((record,geometry))
    meta=dict(meta,state_inputs={name:verify_stage(block/reference)['inputs']['source']
        for name,reference in meta['state_partitions'].items()
        if 'source' in verify_stage(block/reference)['inputs']})
    states=block/meta['states_ref']/'graph.npz'
    missing={'stand','climb'}-set(original_target.domains)
    if missing:
        raw=load(settings.preparation_source(Path(meta['source_candidates']))/'graph.npz',fields=FIELDS)
        extra=np.isin(raw['modes'],[STATE_MODES[n] for n in missing])
        if extra.any():
            original=load(states)
            merged={k:np.concatenate([original[k],raw[k][extra]]) for k in FIELDS}
            order=np.argsort(merged['modes'],kind='stable');states={k:v[order] for k,v in merged.items()}
    provenance={p.relative_to(block).as_posix():read(p) for p in block.rglob('manifest.json')}
    return seal(settings,meta,states,layers,graph.world_directory,facts,
                target=target or original_target,provenance=provenance,execution=execution)


def equivalent(original,converted):
    original,converted=Path(original),Path(converted)
    from mygi.navigation.surface.array_codec import load as load_arrays
    a,b=load_arrays(original/'runtime.npz'),load_arrays(converted/'runtime.npz')
    if set(a)!=set(b):raise ValueError('Runtime array names differ after compaction')
    for name in a:
        if a[name].dtype!=b[name].dtype or a[name].shape!=b[name].shape or a[name].tobytes()!=b[name].tobytes():
            raise ValueError('Runtime behavior changed after compaction: '+name)
    count=len(a)
    before,after=read(original/'manifest.json'),read(converted/'manifest.json')
    for name in ('selection','body','run_mps','usable_stamina','swim_mps','swim_stamina_per_second',
                 'geometry_ready','pending','actions','states','edges','storage'):
        if before.get(name)!=after.get(name):raise ValueError('Runtime parameter changed after compaction: '+name)
    for name in ('world.npz','world-index.json',*after.get('fact_names',())):
        if file_digest(original/name)!=file_digest(converted/name):
            raise ValueError('Runtime world/fact changed after compaction: '+name)
    # Share only byte-identical payloads with the already installed package.
    for name,sha in after['files'].items():
        a,b=original/name,converted/name
        if a.is_file() and file_digest(a)==sha and not a.samefile(b):
            temporary=b.with_name(b.name+'.pending-link')
            try:link(a,temporary);temporary.replace(b)
            finally:
                if temporary.exists():temporary.unlink()
    return count


def convert(settings,source,original_runtime,record):
    began=time.perf_counter();source=Path(source);meta=read(source/'manifest.json');key=meta['selection']
    record=Path(record)/'blocks'/key;record.mkdir(parents=True,exist_ok=True)
    output=compact_legacy(settings,source)
    sealed=time.perf_counter();config=read(settings.project/'config/surface-build.json')
    runtime=compile_graph(SurfaceGraph(output),settings.data/'navigation/runtime-cache'/key,
        cell_metres=config['surface_cell_metres'],guidance_step=config['guidance_step_metres'],
        aliases=config.get('aliases',{}).get(key,()),progress=lambda *a,**k:None)
    compiled=time.perf_counter();arrays=equivalent(original_runtime,runtime);verify(output)
    report=dict(block=key,source=str(output),previous_source=str(source),runtime=str(runtime),
        original_runtime=str(original_runtime),matching_runtime_arrays=arrays,baseline_bytes=sum(p.stat().st_size for p in output.iterdir() if p.is_file()),
        timings=dict(seal_seconds=sealed-began,compile_seconds=compiled-sealed,verification_seconds=time.perf_counter()-compiled,total_seconds=time.perf_counter()-began),
        state='verified')
    write_json(record/'conversion.json',report)
    return report


def commit(settings,report):
    """Persist the preparation reference before any old dependency is removed."""
    source=Path(report['source']).resolve();meta=verify(source)
    config_path=settings.project/'config/surface-build.json';config=read(config_path)
    old=settings.preparation_source(Path(report['previous_source'])).resolve()
    replacement=(Path('data/navigation/surface-graphs')/source.relative_to(settings.surface_graphs.resolve())).as_posix()
    replaced=False
    for i,relative in enumerate(config['sources']):
        current=settings.preparation_source(settings.project/relative).resolve()
        if current==old or current==source:
            config['sources'][i]=replacement;replaced=True
    if not replaced:raise ValueError('Preparation selection changed during conversion')
    write_json(config_path,config)
    from .reclamation import reclaim
    removed=reclaim(settings,source)
    return dict(report,removed=removed,removed_logical_bytes=sum(r['bytes'] for r in removed),state='committed')
