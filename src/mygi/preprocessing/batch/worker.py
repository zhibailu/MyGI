"""One offline block: construction or maintenance, compilation and query audit.

The controller owns admission and resume; this module owns the worker result.
"""
from collections import Counter
from dataclasses import replace
import gc
import os
from pathlib import Path
import time
import traceback

from .resources import process_memory
from .admission import Schedule, ScheduledExecution
from .state import read as read_snapshot
from ..store import digest, file_digest, write_json
from mygi.world.regions import RegionalScenes, document


def read(path):
    return read_snapshot(path)


def worker(settings, key, record, device='cpu'):
    started=time.time()
    try:
        from .storage import block_lease,recover_temporary
        with block_lease(settings,key):
            recovered=recover_temporary(settings,key)
            if recovered:write_json(record/'blocks'/key/'recovered-temporary.json',recovered)
            try:
                schedule=Schedule(record,key)
                with ScheduledExecution(device,schedule) as execution:
                    return _worker(settings,key,record,execution)
            finally:
                # Normal exceptions clean up too; a killed process is recovered
                # under the same lease by its next owner.
                removed=recover_temporary(settings,key)
                if removed:write_json(record/'blocks'/key/'released-temporary.json',removed)
    except Exception:
        # Initialization, evidence collection and device shutdown are part of the
        # same worker lifecycle. Never leave a successful/running result behind
        # when one of those operations fails.
        error=traceback.format_exc();traceback.print_exc()
        path=record/'blocks'/key/'result.json'
        request_id=digest(read(record/'inventory.json'))
        result=read(path) if path.is_file() else {}
        if result.get('request_id')!=request_id:result={}
        result.update(block=key,request_id=request_id,state='failed',pid=os.getpid(),
                      started=result.get('started',started),finished=time.time(),
                      lifecycle_error=error)
        write_json(path,result)
        return 1


def _worker(settings, key, record, execution):
    from mygi.preprocessing import build, maintain, NoStableStates
    from ..capabilities import Target
    from mygi.preprocessing.compile import compile_graph
    from mygi.preprocessing.source import SurfaceGraph
    from mygi.preprocessing.layers import snapshot_scene
    from mygi.navigation.surface.runtime import RuntimeGraph
    from mygi.navigation.surface.query import route
    from mygi.world.holding import HoldingModel
    from mygi.world.holding_surfaces import build as build_holding, load_physics, publish
    from mygi.world.provenance import source_path
    import numpy as np

    path=record/'blocks'/key/'result.json'
    request=read(record/'inventory.json');line=request['line'];target=Target(tuple(request['actions']))
    result=dict(block=key, line=line, request_id=digest(request), state='running', pid=os.getpid(), started=time.time())
    began=time.perf_counter();costs={}
    def stage(name):
        result['stage']=name;write_json(path,result);print(key,name,flush=True)
        execution.phase(dict(first_construction='inputs',capability_maintenance='connections',
            holding_surfaces='holding',runtime_compile='compile',query_audit='audit')[name])
    def construction_phase(name):
        # Substages borrow the construction world. Its sealed snapshot becomes
        # the independent certification input at the connections boundary.
        if name=='connections':execution.phase(name)
        else:execution.checkpoint(name)
    try:
        stage('first_construction' if line=='build' else 'capability_maintenance')
        at=time.perf_counter()
        try:
            directory=(build(settings,key,publish_result=False,target=target,execution=execution,schedule=construction_phase) if line=='build' else
                       maintain(settings,Path(request['baselines'][key]),target=target,execution=execution,schedule=construction_phase))
        except NoStableStates as empty:
            directory=None
            result.update(sampling_cache=str(empty.directory),query_unavailable='no_stable_states_sampled',
                          states=0,edges=0,actions={})
        costs['preparation_seconds']=time.perf_counter()-at
        if directory is not None:
            preparation=read(settings.preparation_state/'surface-planning/builds'/directory.name/'report.json')
            write_json(path.with_name('preparation.json'),preparation)
            costs.update(preparation['timings'])
            meta=read(directory/'manifest.json')
            if meta.get('format') not in ('phase-layers-v1','certified-actions-v1') or not meta.get('geometry_ready') or meta.get('pending')!=0:
                raise ValueError('Incomplete action graph')
            result['source']=str(directory)
            from .storage import release_intermediates, block_bytes
            result['storage']=dict(peak_block_bytes=block_bytes(settings,key,record))
            if meta['format']!='certified-actions-v1':
                write_json(path.with_name('stage-reclamation.json'),release_intermediates(settings,directory))
        stage('holding_surfaces');at=time.perf_counter()
        regions=RegionalScenes(settings)
        holding=regions.holding_surfaces('mondstadt',key)
        if holding['missing']:
            if line=='update':raise ValueError('Missing display holding data; run the build line first')
            sources=read(settings.data/'reference/collider-surface-tags.json')['sources']
            paths=[source_path(row['path'],settings) for row in sources]
            for row,p in zip(sources,paths):
                if file_digest(p)!=row['sha256']:raise ValueError('Physics source fingerprint mismatch: '+str(p))
            physics=load_physics(paths);model=HoldingModel.load(settings.project)
            water=[source_path(p,settings) for p in document(regions.root('mondstadt')/'geometry.json').get('water_exports',[])]
            doc,objects,assets,_=regions.prepared_window('mondstadt',key)
            holding=build_holding(doc,objects,assets,physics,water,model=model,execution=execution,
                progress=lambda done,total:print(f'{key} holding {done}/{total}',flush=True))
            publish(replace(settings,state=settings.preparation_state),'mondstadt',key,holding,
                    regions.display_fingerprint('mondstadt'),model=model)
            del physics,doc,objects,assets
        if regions.holding_surfaces('mondstadt',key)['missing']:raise ValueError('Holding surfaces did not publish')
        result['holding_counts']=holding['counts'];del holding;gc.collect()
        costs['holding_seconds']=time.perf_counter()-at
        if directory is None:
            result.update(state='no_stable_states',finished=time.time(),costs=dict(costs,total_wall_seconds=time.perf_counter()-began))
            result['execution']=execution.evidence()
            write_json(path,result)
            return 0
        stage('runtime_compile');at=time.perf_counter()
        config=read(settings.project/'config/surface-build.json')
        source=SurfaceGraph(directory)
        costs['source_load_seconds']=time.perf_counter()-at;at=time.perf_counter()
        compact=compile_graph(source,settings.data/'navigation/runtime-cache'/key,
            cell_metres=config['surface_cell_metres'],guidance_step=config['guidance_step_metres'],
            aliases=config.get('aliases',{}).get(key,()))
        costs['runtime_compile_seconds']=time.perf_counter()-at
        del source;gc.collect()
        stage('query_audit');at=time.perf_counter()
        graph=RuntimeGraph(compact);scene=snapshot_scene(compact)
        result.update(runtime=str(compact),states=len(graph.points),edges=len(graph.edges),actions=graph.meta['actions'])
        queries=[]
        if len(graph.ground_ids)>1 and graph.ground_areas.sum()>0:
            rng=np.random.default_rng(int.from_bytes(key.encode(),'little')%(2**32))
            area=graph.ground_areas/graph.ground_areas.sum()
            pairs=[rng.choice(graph.ground_ids,2,replace=False,p=area) for _ in range(20)]
            ids=graph.ground_ids
            low=ids[np.argmin(graph.points[ids,1])];high=ids[np.argmax(graph.points[ids,1])]
            pairs.extend([(low,high),(high,low)])
            for i,(a,b) in enumerate(pairs):
                start=graph.points[a].tolist();goal=graph.points[b].tolist()
                answer=route(graph,scene,start,goal)
                if any(answer[k] for k in ('stored_edge_checks','artifact_writes','validation_retries')):
                    raise ValueError('Query performed offline-only work')
                queries.append(dict(label=f'random_{i}' if i<20 else ('low_to_high' if i==20 else 'high_to_low'),
                                    start=start,goal=goal,result=answer))
            result['random_statuses']=dict(Counter(q['result']['status'] for q in queries[:20]))
            result['query_ms_p50_p95_max']=np.percentile([q['result']['total_ms'] for q in queries],[50,95,100]).tolist()
        if len(graph.float_ids)>1:
            rng=np.random.default_rng(int.from_bytes(key.encode(),'little')%(2**32))
            water_queries=[]
            for i in range(2):
                a,b=rng.choice(graph.float_ids,2,replace=False)
                start=graph.points[a].tolist();goal=graph.points[b].tolist()
                answer=route(graph,scene,start,goal)
                if any(answer[k] for k in ('stored_edge_checks','artifact_writes','validation_retries')):
                    raise ValueError('Water query performed offline-only work')
                water_queries.append(dict(label=f'water_{i}',start=start,goal=goal,result=answer))
            queries.extend(water_queries)
            result['water_statuses']=dict(Counter(q['result']['status'] for q in water_queries))
        if not queries:result['query_unavailable']='fewer_than_two_terminal_states'
        write_json(path.with_name('queries.json'),queries)
        costs['query_audit_seconds']=time.perf_counter()-at
        result.update(state='complete',finished=time.time(),costs=dict(costs,total_wall_seconds=time.perf_counter()-began))
    except Exception:
        result.update(state='failed',error=traceback.format_exc(),finished=time.time(),costs=dict(costs,total_wall_seconds=time.perf_counter()-began))
        traceback.print_exc()
    result['execution']=execution.evidence()
    result['memory']=process_memory()
    write_json(path,result)
    return 0 if result['state']=='complete' else 1


def audit_result(result,target):
    """Resume only a complete, intact artifact for this exact requested target."""
    from ..source import SurfaceGraph
    from mygi.navigation.surface.runtime import RuntimeGraph
    source=SurfaceGraph(Path(result['source']))
    if source.meta.get('target')!=target.document():raise ValueError('Stale completion target')
    runtime=RuntimeGraph(Path(result['runtime']))
    if runtime.meta['source_identity']!=source.meta['identity']:raise ValueError('Stale runtime source')


