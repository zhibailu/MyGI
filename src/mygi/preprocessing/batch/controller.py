"""Two offline lines: first construction (build) and baseline maintenance (update).

Workers never fall back from update to build. Compilation and publication follow
preparation and have separate costs; the accepted demo is retained on failure.
"""
import argparse
from dataclasses import replace
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .resources import GIB, process_memory, free_memory, estimate_peak, admission_room, cuda_memory, device_peak, HardwareSampler
from mygi.config import load_settings
from mygi.preprocessing.store import digest, file_digest, write_json, function_rules
from mygi.world.regions import RegionalScenes
from .worker import worker, audit_result
from .storage import release_intermediates, release_scratch, DiskAdmission, deduplicate, block_lease, release_runtime_versions
from .admission import PhaseAdmission, Demand, calibration_order, growth
from .state import read as read_snapshot
from mygi.world.geometry_backend.dispatcher import DeviceService


def read(path):
    return read_snapshot(path)


def same_preparation(previous, current):
    """Submission and cache lifecycle are not numerical preparation rules.

    Older inventories included execution-only files. Compare their absence
    symmetrically and retain the original inventory/request ID on resume. Every
    numerical backend, source, target and worker rule still has to match.
    """
    def numerical(request):
        return dict(request, rules={k:v for k,v in request['rules'].items()
                    if k not in {'src/mygi/world/geometry_backend/execution.py',
                                 'src/mygi/world/geometry_backend/dispatcher.py',
                                 'src/mygi/preprocessing/batch_storage.py'}})
    return numerical(previous) == numerical(current)


class ExistingWorker:
    """Wait for an already running Windows worker after controller recovery."""
    def __init__(self,pid,started):
        import ctypes
        from ctypes import wintypes
        self.pid=pid;self.code=None;self.api=ctypes.WinDLL('kernel32',use_last_error=True)
        self.api.OpenProcess.restype=wintypes.HANDLE
        self.api.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        self.api.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
        self.api.CloseHandle.argtypes=[wintypes.HANDLE]
        self.handle=self.api.OpenProcess(0x1000,False,pid)
        if not self.handle:raise ProcessLookupError(pid)
        times=[wintypes.FILETIME() for _ in range(4)]
        if not self.api.GetProcessTimes(self.handle,*(ctypes.byref(t) for t in times)):
            self.api.CloseHandle(self.handle);raise ProcessLookupError(pid)
        created=((times[0].dwHighDateTime<<32)|times[0].dwLowDateTime)/10_000_000-11_644_473_600
        if created>started:
            self.api.CloseHandle(self.handle);raise ProcessLookupError('Worker PID was reused')

    def poll(self):
        import ctypes
        from ctypes import wintypes
        if self.code is not None:return self.code
        code=wintypes.DWORD()
        if not self.api.GetExitCodeProcess(self.handle,ctypes.byref(code)):raise OSError('Cannot read worker exit status')
        if code.value==259:return None
        self.code=code.value;self.api.CloseHandle(self.handle);return self.code


def inventory(settings, line, target, blocks=None, baseline_record=None):
    regions=RegionalScenes(settings);ground=regions.ground('mondstadt')
    config=read(settings.project/'config/surface-build.json')
    sources=({read(settings.preparation_source(settings.project/p)/'manifest.json')['selection']:
              str(settings.preparation_source(settings.project/p).resolve()) for p in config['sources']}
             if line=='update' and baseline_record is None else {})
    if baseline_record is not None:
        if line!='update':raise ValueError('A baseline record belongs only to the update line')
        prior=read(Path(baseline_record)/'inventory.json')
        sources={}
        for path in (Path(baseline_record)/'blocks').glob('*/result.json'):
            result=read(path)
            # Source certification precedes compilation/query audit. An interrupted
            # consumer audit does not discard a sealed maintenance baseline.
            if result.get('source') and result.get('request_id')==digest(prior):
                sources[result['block']]=result['source']
        if not sources:raise ValueError('Baseline record has no certified current sources')
    selected=list(blocks) if blocks else (list(sources) if line=='update' else None)
    known={b['key'] for b in ground['blocks']}
    if selected is not None and (len(set(selected))!=len(selected) or set(selected)-known):
        raise ValueError('Unknown or duplicate requested blocks')
    baselines={}
    if line=='update':
        for key in selected:
            if key not in sources:raise ValueError('No maintenance baseline for '+key+'; use build')
            meta=read(Path(sources[key])/'manifest.json')
            from ..source import require_certified
            require_certified(meta)
            if meta.get('format')!='certified-actions-v1' and (meta.get('schema')!=3 or not meta.get('state_partitions') or not meta.get('fact_refs')):
                raise ValueError('Old baseline for '+key+'; use build')
            baselines[key]=sources[key]
    return dict(schema=2,line=line,actions=list(target.allowed),baselines=baselines,
        selected=selected,source_fingerprint=ground['source_fingerprint'],
        display_fingerprint=regions.display_fingerprint('mondstadt'),
        spacing=2.,surface_cell_metres=config['surface_cell_metres'],guidance_step_metres=config['guidance_step_metres'],
        aliases=config.get('aliases',{}),
        rules={p.relative_to(settings.project).as_posix():file_digest(p)
               for root in ('src/mygi/world','src/mygi/navigation','src/mygi/preprocessing','src/mygi/movement','config','data/reference')
               for p in (settings.project/root).rglob('*') if p.is_file()
               and not p.is_relative_to(settings.project/'src/mygi/preprocessing/batch')
               and p.suffix in {'.py','.json','.toml'} and p.name not in {'surface-demo.json','surface-build.json','local.toml','batch.py','batch_resources.py','batch_worker.py','batch_storage.py'}},
        worker_rules=function_rules(settings.project,'preprocessing/batch/worker.py','worker','_worker','read','audit_result'),
        blocks=[dict(key=b['key'],status=b['status'],reason=b.get('reason'),
                     ground_polygons=b.get('layers',{}).get('ground',{}).get('polygons',0)) for b in ground['blocks']])


def run(settings, record, workers, reserve_gib, refresh_inputs=False, memory_reserve_gib=None, *,
        line='build', target=None, blocks=None, publish_result=False, baseline_record=None, launch_interval_seconds=2., worker_memory_gib=8., device='cpu',
        device_reserve_gib=1.,worker_device_memory_gib=1.,drain=False,worker_disk_gib=1.):
    from mygi.world.geometry_backend import GeometryExecution, parse_device
    device_index=parse_device(device)
    if device_index is not None and not drain:
        with GeometryExecution(device):pass
    workers=workers or (os.process_cpu_count() or 1)
    cooperative=not drain
    from ..capabilities import Target
    from ..pipeline import _preflight
    target=target or Target();_preflight(target)
    record.mkdir(parents=True,exist_ok=True)
    # An OS-held lock is released after crashes; no stale PID can claim a batch.
    import msvcrt
    with ExitStack() as lifecycle, (record/'run.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'1');lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        current=inventory(settings,line,target,blocks,baseline_record);manifest=record/'inventory.json'
        previous=read(manifest) if manifest.exists() else None
        if previous is not None and same_preparation(previous,current):
            current=previous  # Preserve immutable request identity and completions.
        changed=previous is not None and previous!=current
        if changed:
            if not refresh_inputs:raise ValueError('Batch inputs or rules changed; explicitly revalidate with --refresh-inputs')
            write_json(record/'input-history'/f'{digest(previous)}.json',previous)
        write_json(manifest,current)
        selected=set(current['selected']) if current['selected'] is not None else {b['key'] for b in current['blocks']}
        available=[b['key'] for b in current['blocks'] if b['key'] in selected and b['status']=='built_candidate']
        available.sort(key=lambda k:tuple(map(int,k.split('_'))))
        previous_status=read(record/'status.json') if (record/'status.json').exists() else {}
        state=dict(pid=os.getpid(),started=time.time(),state='running',line=line,request_id=digest(current),target=target.document(),workers=workers,device=device,memory_reserve_gib=memory_reserve_gib,
                   total=len(selected),available=len(available),blocked=[b for b in current['blocks'] if b['key'] in selected and b['status']!='built_candidate'])
        if state['blocked']:
            state.update(state='inputs_blocked',updated=time.time(),pending=0,active={},finished=time.time())
            write_json(record/'status.json',state)
            print('Missing requested inputs; no workers launched: '+str(len(state['blocked'])),flush=True)
            return 2
        # CPU spatial expansion and CUDA resident queries have different host
        # footprints. Never constrain one backend with the other's old peaks.
        profile_path=record/('memory-profile.json' if device_index is None else 'cuda-host-memory-profile.json')
        samples=read(profile_path) if profile_path.is_file() else {}
        resident_profile=record/('resident-memory-profile.json' if device_index is None else 'cuda-resident-memory-profile.json')
        resident_samples=read(resident_profile) if resident_profile.is_file() else {}
        device_profile=record/'device-memory-profile.json'
        device_samples=read(device_profile) if device_profile.is_file() else {}
        polygons={b['key']:b['ground_polygons'] for b in current['blocks']}
        mean_polygons=sum(polygons[k] for k in available)/max(1,len(available))
        triangles={b['key']:b.get('layers',{}).get('ground',{}).get('input_triangles',0)
                   for b in RegionalScenes(settings).ground('mondstadt')['blocks']}
        mean_triangles=sum(triangles[k] for k in available)/max(1,len(available))
        service=(lifecycle.enter_context(DeviceService(device_index,workers,device_reserve_gib*GIB,
                    available_memory=lambda:cuda_memory(device_index)['free_bytes']))
                 if device_index is not None and not drain else None)
        if not drain:
            write_json(record/'scheduler.json',dict(pid=os.getpid(),started=state['started'],
                device_endpoint=service.endpoint() if service else None,reserve_gib=reserve_gib))
        admission=PhaseAdmission(record,state['request_id'],polygons,triangles,
                                 worker_memory_gib*GIB,worker_device_memory_gib*GIB,shared_device=service is not None,
                                 actions=[p.name for p in target.actions])
        disk=DiskAdmission(settings,record,polygons,triangles,worker_disk_gib*GIB)
        hardware=lifecycle.enter_context(HardwareSampler(None if drain else device_index))
        next_hardware=0.
        # A new CUDA observation set initially covers only a small part of the
        # map. Fit its observed sizes; optimizing against the much larger unseen
        # map average can collapse the fit to a constant and trigger fallback
        # reservations for nearly every subsequent block.
        host_mean_polygons=mean_polygons if device_index is None else None
        host_mean_triangles=mean_triangles if device_index is None else None
        for key,sample in samples.items():sample['triangles']=triangles.get(key,0)
        for key,sample in resident_samples.items():sample['triangles']=triangles.get(key,0)
        def observe(key,result):
            if result.get('state') not in ('complete','no_stable_states'):return
            recorded_cuda=result.get('execution',{}).get('device','').startswith('cuda:')
            if result.get('memory') and recorded_cuda==(device_index is not None):
                samples[key]=dict(polygons=polygons[key],triangles=triangles[key],
                    peak_private_bytes=max(samples.get(key,{}).get('peak_private_bytes',0),result['memory']['peak_private_bytes']))
                if 'peak_resident_bytes' in result['memory']:
                    resident_samples[key]=dict(polygons=polygons[key],triangles=triangles[key],
                        peak_resident_bytes=max(resident_samples.get(key,{}).get('peak_resident_bytes',0),result['memory']['peak_resident_bytes']))
            peak=None if result.get('execution',{}).get('shared_device') else device_peak(result,worker_device_memory_gib*GIB)
            if peak is not None:
                device_samples[key]=dict(polygons=polygons[key],triangles=triangles[key],
                    peak_private_bytes=max(device_samples.get(key,{}).get('peak_private_bytes',0),peak))
        queue=[];finished={};active={};cleanup_errors={}
        def clear_scratch(key):
            try:
                release_scratch(record/'blocks'/key)
                return True
            except (OSError,ValueError) as error:
                with (record/'storage-reclamation.jsonl').open('a',encoding='utf-8') as journal:
                    journal.write(json.dumps(dict(block=key,scratch_error=str(error),time=time.time()))+'\n')
                return False
        def reclaim(key,result):
            nonlocal drain
            if result.get('state')!='complete' or not result.get('source'):return
            before=shutil.disk_usage(record).free
            try:
                with block_lease(settings,key):
                    removed=release_intermediates(settings,result['source'])
                    removed+=release_runtime_versions(settings,key,result['runtime'])
                    linked=([] if read(Path(result['source'])/'manifest.json').get('format')=='certified-actions-v1'
                            else deduplicate(settings,result['source']))
                receipt=dict(block=key,removed=removed,linked=linked,logical_bytes=sum(r['bytes'] for r in removed),
                             free_delta_bytes=shutil.disk_usage(record).free-before,time=time.time())
            except (OSError,ValueError,KeyError) as error:
                receipt=dict(block=key,error=str(error),time=time.time())
                cleanup_errors[key]=str(error);drain=True
            with (record/'storage-reclamation.jsonl').open('a',encoding='utf-8') as journal:
                journal.write(json.dumps(receipt)+'\n')
            if receipt.get('removed'):print(key,'released intermediate bytes',receipt['logical_bytes'],flush=True)
        for key in available:
            path=record/'blocks'/key/'result.json'
            prior=read(path) if path.exists() else {}
            if prior.get('request_id')==digest(current):observe(key,prior)
            if prior.get('state')=='running' and key in previous_status.get('active',{}):
                try:
                    active[key]=(ExistingWorker(previous_status['active'][key],prior['started']),None)
                    disk.begin(key)
                    print(key,'adopted existing worker',flush=True);continue
                except ProcessLookupError:pass
            if not refresh_inputs and prior.get('request_id')==digest(current) and prior.get('state')=='complete':
                try:
                    audit_result(prior,target)
                    finished[key]=prior
                    reclaim(key,prior)
                    continue
                except (ValueError,OSError,KeyError):pass
            # Empty/failed records are re-evaluated through the normal line,
            # never considered a current completion just because a file exists.
            queue.append(key)
        queue=calibration_order(queue,polygons,triangles)
        env=dict(os.environ,PYTHONPATH=str(settings.project/'src'),PYTHONUNBUFFERED='1',
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        def save():
            nonlocal next_hardware
            if time.monotonic()>=next_hardware:
                observation=hardware.sample()
                observation.update(time=time.time(),completed=len(finished),active=len(active),pending=len(queue))
                state['hardware']=observation
                elapsed=max(1.,time.time()-state['started'])
                state['throughput']=dict(completed_blocks_per_hour=len(finished)*3600/elapsed,
                    device_rows_per_second=(state.get('device_queue',{}).get('rows',0)/elapsed))
                with (record/'hardware.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(observation)+'\n')
                next_hardware=time.monotonic()+1.
            state.update(updated=time.time(),counts=dict(Counter(r['state'] for r in finished.values())),
                pending=len(queue),active={k:p.pid for k,(p,log) in active.items()},free_bytes=shutil.disk_usage(record).free)
            write_json(record/'status.json',state)
        next_launch=0.
        while (queue and not drain) or active:
            control=record/'control.json'
            if control.is_file():
                command=read(control)
                # A completed drain acknowledges older requests. An explicit
                # restart resumes work; a newer live request still takes effect.
                acknowledged=previous_status.get('finished',0) if previous_status.get('state')=='drained' else 0
                if command.get('drain') and (not acknowledged or command.get('requested',0)>acknowledged):
                    drain=True;state['state']='draining'
            for key,(process,log) in list(active.items()):
                code=process.poll()
                if code is None:continue
                if log is not None:log.close()
                del active[key]
                clear_scratch(key)
                path=record/'blocks'/key/'result.json';result=read(path) if path.exists() else dict(block=key)
                if code!=0 or result.get('state') not in ('complete','no_stable_states'):
                    result.update(state='failed',exit_code=code,finished=time.time());write_json(path,result)
                    drain=True;state.update(state='draining',stop_reason='worker_failed')
                if log is None and (refresh_inputs or result.get('request_id')!=digest(current)):
                    queue.append(key)
                else:finished[key]=result
                observe(key,result)
                disk.observe(key,result)
                reclaim(key,result)
                print(key,result['state'],flush=True)
            if drain and not cooperative:
                state['state']='draining';save()
                if active:time.sleep(2)
                continue
            low_space=any(row['free_bytes']<reserve_gib*GIB for row in disk.volumes().values())
            device_snapshot=service.snapshot() if service else {}
            device_usage=device_snapshot.get('producers',{})
            admission.scan(active,device_usage)
            budgets=[];resident_budgets=[]
            phase_device={}
            for key,(process,_) in active.items():
                path=record/'blocks'/key/'result.json'
                running=read(path) if path.is_file() else {}
                observed=(running.get('request_id')==state['request_id'] or
                          previous_status.get('active',{}).get(key)==process.pid)
                usage=process_memory(running['pid'],running.get('started')) if observed and running.get('state')=='running' and running.get('pid') else None
                peak=estimate_peak(polygons[key],samples,worker_memory_gib*GIB,host_mean_polygons,triangles=triangles[key],mean_triangles=host_mean_triangles,observation_key=key)
                resident_peak=estimate_peak(polygons[key],resident_samples,peak,host_mean_polygons,triangles=triangles[key],mean_triangles=host_mean_triangles,peak_field='peak_resident_bytes',observation_key=key)
                if usage:peak=max(peak,usage['peak_private_bytes'])
                if usage:resident_peak=max(resident_peak,usage['peak_resident_bytes'])
                peak,resident_peak,phase_device[key]=admission.reservation(key,peak,resident_peak)
                budgets.append((peak,usage['private_bytes'] if usage else 0))
                resident_budgets.append((resident_peak,usage['resident_bytes'] if usage else 0))
            host=free_memory()
            host_reserve=admission.memory_reserve() if memory_reserve_gib is None else memory_reserve_gib*GIB
            commit_room=admission_room(host['commit_bytes'],host_reserve,budgets)
            physical_room=admission_room(host['physical_bytes'],host_reserve,resident_budgets)
            room=min(commit_room,physical_room)
            estimates={key:estimate_peak(polygons[key],samples,worker_memory_gib*GIB,host_mean_polygons,triangles=triangles[key],mean_triangles=host_mean_triangles,observation_key=key) for key in queue}
            resident_estimates={key:estimate_peak(polygons[key],resident_samples,estimates[key],host_mean_polygons,triangles=triangles[key],mean_triangles=host_mean_triangles,peak_field='peak_resident_bytes',observation_key=key) for key in queue}
            if cooperative:
                # A producer starts at the inputs gate, not at its eventual
                # whole-block peak. Each subsequent phase reserves its own
                # growth before executing; the input grant also escrows one
                # downstream lane. Requiring the full lifecycle here defeats
                # that backpressure and leaves ready CPU/GPU work unproduced.
                initial={key:admission.demand(key,'inputs') for key in queue}
                estimates={key:min(need.commit,estimates[key]) for key,need in initial.items()}
                resident_estimates={key:min(need.resident,resident_estimates[key]) for key,need in initial.items()}
            # WDDM may back idle CUDA pools with host commit. Device free space
            # alone therefore cannot decide when caches obstruct ready work.
            # Trim only cached, non-running workspaces; never discard live rows.
            waiting_host=[growth(admission.demand(k,p['phase']),
                Demand(u['private_bytes'],u['resident_bytes']))
                for k,(p,u,granted) in admission.live.items() if not granted]
            waiting_host.extend(Demand(estimates[k],resident_estimates[k]) for k in queue)
            deficits=[max(need.commit-commit_room,need.resident-physical_room)
                      for need in waiting_host if need.commit>commit_room or need.resident>physical_room]
            cached=device_snapshot.get('pool_cached_bytes',0)
            # Repeatedly freeing a tiny pool cannot satisfy a much larger
            # forecast deficit; it only forces the next query to allocate it
            # again. Reclaim when it can admit ready work, or actual host
            # headroom (rather than its future forecast) needs protection.
            if (service and cached and
                ((deficits and cached>=min(deficits)) or min(host.values())<=host_reserve)):
                reclaimed=service.trim()
                if reclaimed:
                    state['host_pressure_device_cache_reclaimed_bytes']=state.get('host_pressure_device_cache_reclaimed_bytes',0)+reclaimed
                    host=free_memory()
                    commit_room=admission_room(host['commit_bytes'],host_reserve,budgets)
                    physical_room=admission_room(host['physical_bytes'],host_reserve,resident_budgets)
                    room=min(commit_room,physical_room)
                    device_snapshot=service.snapshot()
            device_estimates={}
            if device_index is not None:
                # Remote workers allocate no CUDA context during input loading.
                # The shared owner reports actual scene allocations; only phase
                # growth, not a process-wide historical pool, is reserved again.
                device_estimates=({key:0 for key in (*queue,*active)} if service else
                    {key:estimate_peak(polygons[key],device_samples,worker_device_memory_gib*GIB,mean_polygons,
                    triangles=triangles[key],mean_triangles=mean_triangles,observation_key=key) for key in (*queue,*active)})
                memory=cuda_memory(device_index)
                device_budgets=[]
                for key in active:
                    peak=phase_device[key] if phase_device.get(key) is not None else device_estimates[key]
                    allocated=admission.live.get(key,(None,{},False))[1].get('device_bytes',0)
                    device_budgets.append((peak,allocated))
                device_room=admission_room(memory['free_bytes'],device_reserve_gib*GIB,device_budgets)
                # Free idle stream caches before denying waiting producers.
                # Used arrays remain resident; active scene queries are skipped.
                waiting_device=max((admission.demand(k,p['phase']).device-u.get('device_bytes',0)
                                    for k,(p,u,g) in admission.live.items() if not g),default=0)
                if service and waiting_device>device_room and device_snapshot.get('pool_cached_bytes',0):
                    reclaimed=service.trim()
                    if reclaimed:
                        memory=cuda_memory(device_index)
                        device_snapshot=service.snapshot()
                        device_usage=device_snapshot.get('producers',{})
                        admission.scan(active,device_usage)
                        device_budgets=[(phase_device[k] or 0,admission.live.get(k,(None,{},False))[1].get('device_bytes',0)) for k in active]
                        device_room=admission_room(memory['free_bytes'],device_reserve_gib*GIB,device_budgets)
                state['device_admission']=dict(**memory,room_bytes=int(device_room),
                    predicted_active_bytes=sum(p for p,_ in device_budgets),
                    predicted_future_bytes=sum(max(0,p-a) for p,a in device_budgets),
                    samples=len(device_samples),reserve_gib=device_reserve_gib,
                    worker_context_gib=worker_device_memory_gib)
                write_json(device_profile,device_samples)
                state['device_queue']=device_snapshot
            else:device_room=float('inf')
            grants,remaining=admission.grant(Demand(int(commit_room),int(physical_room),device_room),storage_ready=not low_space)
            commit_room,physical_room,device_room=remaining.commit,remaining.resident,remaining.device
            state['phase_admission']=dict(waiting=sum(not row[2] for row in admission.live.values()),
                grants=admission.granted,just_granted=grants,phases=dict(Counter(row[0]['phase'] for row in admission.live.values())))
            disk_future=sum(disk.future(key) for key in active)
            disk_room,disk_volumes=disk.room(reserve_gib*GIB,active)
            state['storage_admission']=dict(room_bytes=int(disk_room),predicted_future_bytes=disk_future,samples=len(disk.samples),volumes=disk_volumes)
            eligible=next((key for key in queue if estimates[key]<=commit_room and resident_estimates[key]<=physical_room and disk.estimate(key)<=disk_room and
                (device_index is None or device_estimates[key]<=device_room)),None)
            # Oversize predictions run alone. They are empirical admission estimates,
            # never a reason to delete a requested block or its candidate set.
            if (eligible is None and queue and not active and min(host.values())>=host_reserve
                and disk.estimate(queue[0])<=disk_room and (device_index is None or device_room>=worker_device_memory_gib*GIB)):
                eligible=queue[0]
            state['memory_admission']=dict(room_bytes=int(room),commit_room_bytes=int(commit_room),physical_room_bytes=int(physical_room),
                reserve_bytes=int(host_reserve),reserve_policy='measured-input-context' if memory_reserve_gib is None else 'configured',
                predicted_active_bytes=sum(p for p,_ in budgets),predicted_resident_bytes=sum(p for p,_ in resident_budgets),
                samples=len(samples),resident_samples=len(resident_samples))
            write_json(profile_path,samples)
            write_json(resident_profile,resident_samples)
            # Stagger admission so newly started workers can allocate before
            # another block is admitted against the same free-memory reading.
            if not drain and eligible is not None and len(active)<workers and not low_space and time.monotonic()>=next_launch:
                key=eligible;queue.remove(key);directory=record/'blocks'/key;directory.mkdir(parents=True,exist_ok=True)
                if not clear_scratch(key):
                    queue.insert(0,key)
                    state.update(state='storage_cleanup_blocked',blocked_scratch=str(directory/'scratch'))
                    save();return 2
                scratch=directory/'scratch';scratch.mkdir(exist_ok=True)
                disk.begin(key)
                log=(directory/'build.log').open('a',encoding='utf-8')
                process=subprocess.Popen([sys.executable,'-X','utf8','-m','mygi.preprocessing.batch',
                    line,'--record',str(record),'--block',key,'--device',device,
                    *(['--preparation-root',str(settings.preparation)] if settings.preparation else [])],cwd=settings.project,
                    env=dict(env,TEMP=str(scratch),TMP=str(scratch)),stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                active[key]=(process,log);next_launch=time.monotonic()+launch_interval_seconds
                print(key,'started',process.pid,flush=True)
            save()
            if (low_space and active and len(admission.live)==len(active)
                and all(p['phase']=='inputs' and not granted for p,u,granted in admission.live.values())):
                # Nothing has entered preparation, so no downstream completion
                # can reclaim storage. Exit rather than wait forever for space.
                state.update(state='storage_blocked',reserve_gib=reserve_gib);save();return 2
            if (low_space or (queue and disk_room<min(disk.estimate(k) for k in queue))) and not active:
                state.update(state='storage_blocked',reserve_gib=reserve_gib);save();return 2
            time.sleep(.2)
        failures=[k for k,r in finished.items() if r['state'] not in ('complete','no_stable_states')]
        if drain:
            state.update(state='storage_cleanup_failed' if cleanup_errors else 'drained',
                         cleanup_errors=cleanup_errors,failures=failures,finished=time.time());save()
            return 2 if cleanup_errors else (1 if failures else 0)
        if failures:
            state.update(state='blocks_failed',failures=failures);save();return 1
        if not publish_result:
            state.update(state='prepared',finished=time.time());save();return 0
        state['state']='packaging';save();at=time.perf_counter()
        from mygi.preprocessing.package import compile_package, activate_package
        config_path=settings.project/'config/surface-build.json';config=read(config_path)
        sources={read(settings.preparation_source(settings.project/p)/'manifest.json')['selection']:
                 settings.preparation_source(settings.project/p).resolve() for p in config['sources']}
        for key,result in finished.items():
            if result['state']=='complete':sources[key]=Path(result['source'])
            else:sources.pop(key,None)
        output=compile_package(settings,settings.data/'runtime/mondstadt',source_directories=list(sources.values()),
                               world_selections=list(dict.fromkeys([*sources,*available])))
        # Verify display and graph integrity before touching either selection.
        import gzip
        package=read(output/'manifest.json')
        for key,relative in package['blocks'].items():
            payload=json.loads(gzip.decompress((output/relative).read_bytes()))
            if payload['holding']['missing']:raise ValueError('Missing packaged holding surfaces: '+key)
        state['package_seconds']=time.perf_counter()-at
        config['sources']=[(Path('data/navigation/surface-graphs')/p.relative_to(settings.surface_graphs.resolve())).as_posix()
                           for p in sources.values()]
        config['world_selections']=list(dict.fromkeys([*sources,*available]))
        # Package activation is the consumer commit point. The build list is a
        # preparation selection and is updated only after successful activation.
        activate_package(settings,output);write_json(config_path,config)
        for key,result in finished.items():
            if result['state']=='complete':reclaim(key,result)
        state.update(state='published',package=str(output),finished=time.time(),
                     package_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
        save();return 0


def main():
    from ..capabilities import Target, SUPPORTED
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('line',choices=('build','update'),help='First construction or capability maintenance')
    parser.add_argument('--record',type=Path,help='Durable run directory; reuse it to resume the same request')
    parser.add_argument('--preparation-root',type=Path,help='Explicit isolated preparation workspace, including read-only source resources')
    parser.add_argument('--blocks',nargs='+',help='Requested block keys; build defaults to all inputs, update to configured baselines')
    parser.add_argument('--baseline-record',type=Path,help='Use prepared sources from a prior run without activating them')
    parser.add_argument('--actions',nargs='+',default=list(SUPPORTED),help='Complete desired capability set, including removals')
    parser.add_argument('--publish',action='store_true',help='Package and activate after all requested blocks pass')
    parser.add_argument('--drain',action='store_true',help='Finish existing workers without admitting queued blocks or publishing')
    parser.add_argument('--workers',type=int,default=0,help='Maximum concurrent blocks; 0 uses available CPU count, subject to RAM/VRAM admission')
    parser.add_argument('--device',default='cpu',help='Geometry device: cpu or cuda:<index>')
    parser.add_argument('--device-reserve-gib',type=float,default=1.,help='Device memory kept outside new worker admissions')
    parser.add_argument('--worker-device-memory-gib',type=float,default=1.,help='Per-worker context allowance plus fallback device peak before pool observations')
    parser.add_argument('--reserve-gib',type=float,default=8.)
    parser.add_argument('--worker-memory-gib',type=float,default=8.,help='Initial peak estimate until measured worker samples exist; admission only')
    parser.add_argument('--worker-disk-gib',type=float,default=1.,help='Cold per-block disk growth reservation before measured samples')
    parser.add_argument('--launch-interval-seconds',type=float,default=2.,help='Minimum spacing between worker admissions; memory gate still applies')
    parser.add_argument('--refresh-inputs',action='store_true',help='Re-evaluate changed requests through the same line')
    parser.add_argument('--memory-reserve-gib',type=float,help='Explicit host safety margin; default learns one input context from completed phases')
    parser.add_argument('--block',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if (args.workers<0 or min(args.worker_memory_gib,args.worker_device_memory_gib,args.worker_disk_gib)<=0 or
        min(args.reserve_gib,args.device_reserve_gib,args.launch_interval_seconds)<0 or
        (args.memory_reserve_gib is not None and args.memory_reserve_gib<0)):
        parser.error('Nonnegative workers/reserves and positive worker memory estimates required')
    settings=load_settings()
    if args.preparation_root:settings=replace(settings,preparation=args.preparation_root.resolve())
    record=(args.record or settings.preparation_state/'preprocessing'/args.line/str(time.time_ns())).resolve()
    if args.block:return worker(settings,args.block,record,args.device)
    status_path=record/'status.json'
    previous=read(status_path) if status_path.is_file() else {}
    if args.drain and previous.get('pid') and process_memory(previous['pid'],previous.get('started')):
        write_json(record/'control.json',dict(drain=True,requested=time.time()))
        print('Drain requested; admitted blocks will finish:',record,flush=True)
        return 0
    try:
        return run(settings,record,args.workers,args.reserve_gib,args.refresh_inputs,args.memory_reserve_gib,
                   line=args.line,target=Target(tuple(args.actions)),blocks=args.blocks,publish_result=args.publish,baseline_record=args.baseline_record,launch_interval_seconds=args.launch_interval_seconds,worker_memory_gib=args.worker_memory_gib,device=args.device,
                   device_reserve_gib=args.device_reserve_gib,worker_device_memory_gib=args.worker_device_memory_gib,drain=args.drain,worker_disk_gib=args.worker_disk_gib)
    except Exception as error:
        # A failed lock acquisition must not overwrite the real owner's status.
        state=read(status_path) if status_path.is_file() else {}
        if state.get('pid')==os.getpid():
            state.update(state='controller_failed',error=repr(error),finished=time.time(),updated=time.time())
            write_json(status_path,state)
        raise


if __name__=='__main__':raise SystemExit(main())
