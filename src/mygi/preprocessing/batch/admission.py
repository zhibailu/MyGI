"""Cooperative phase grants, bounded preparation and measured future growth.

The controller is the only writer of grants; each worker owns its request.
Tokens include process birth and phase sequence, so stale grants cannot execute.
"""
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import time

from .resources import GIB, process_memory, estimate_peak
from .state import read
from ..store import write_json, digest
from ..capabilities import SUPPORTED

PREPARATION=('sampling','surface_candidates','ground_candidates','air_candidates','connections')
ACTION_PHASES=tuple('connections:'+name for name in SUPPORTED)
PHASES=('inputs',*PREPARATION,*ACTION_PHASES,'connections:seal','holding','compile','audit')
GPU_PHASES={*PREPARATION,*ACTION_PHASES,'holding'}


def calibration_order(keys,polygons,triangles):
    """Measure covering workloads before smaller ones, without a hardware profile.

    A completed scene bounds both input-size axes of its dominated scenes.
    Lexical block order repeatedly extrapolates beyond the observed envelope
    and can therefore serialize a cold run on the conservative fallback.
    This changes dispatch order only; every requested block remains queued.
    """
    remaining=set(keys)
    covered={k:{other for other in remaining
                if polygons[other]<=polygons[k] and triangles[other]<=triangles[k]}
             for k in remaining}
    result=[];unmeasured=set(remaining)
    while unmeasured:
        key=max(remaining,key=lambda k:(len(covered[k]&unmeasured),polygons[k],triangles[k],k))
        result.append(key);remaining.remove(key);unmeasured-=covered[key]
    # A second frontier scene must be measured before workloads already covered
    # by the first. Otherwise a dense-mesh outlier waits until the batch tail,
    # and its unknown-size fallback never learns while parallel work is ready.
    return result+sorted(remaining,key=lambda k:(-polygons[k],-triangles[k],k))


@dataclass(frozen=True)
class Demand:
    commit: int
    resident: int
    device: int = 0

    def fits(self,room):
        # A forecast deficit on one resource must not block a phase that needs
        # none of that resource, especially CPU audit/cleanup after GPU work.
        return all(need==0 or need<=available for need,available in
                   ((self.commit,room.commit),(self.resident,room.resident),(self.device,room.device)))


def growth(peak,usage):
    return Demand(max(0,peak.commit-usage.commit),max(0,peak.resident-usage.resident),
                  max(0,peak.device-usage.device))


class Schedule:
    """Worker-side phase boundary; no admission policy lives in the worker."""
    def __init__(self,record,key):
        self.record,self.key=record,key;self.sequence=0;self.wait_seconds=0.
        self.started=time.time();self.phase=None;self.timings={}
        self.metadata=read(record/'scheduler.json') if (record/'scheduler.json').is_file() else None
        self.request_id=digest(read(record/'inventory.json'))

    def enter(self,phase):
        if phase not in PHASES:raise ValueError('Unknown offline phase: '+phase)
        now=time.perf_counter()
        completed=None
        if self.phase:
            self.timings[self.phase]=self.timings.get(self.phase,0.)+now-self.entered
            completed=dict(phase=self.phase,memory=process_memory())
        gc.collect();self.sequence+=1
        token=dict(request_id=self.request_id,pid=os.getpid(),started=self.started,sequence=self.sequence,phase=phase)
        if self.metadata:
            path=self.record/'blocks'/self.key/'phase.json'
            write_json(path,dict(token,state='waiting',memory=process_memory(),completed=completed,updated=time.time()))
            grant=path.with_name('grant.json');at=time.perf_counter()
            while True:
                if grant.is_file() and read(grant).get('token')==token:break
                if process_memory(self.metadata['pid'],self.metadata['started']) is None:
                    raise RuntimeError('Offline controller exited while waiting for phase admission')
                time.sleep(.05)
            self.wait_seconds+=time.perf_counter()-at
            write_json(path,dict(token,state='running',memory=process_memory(),completed=completed,updated=time.time()))
        self.phase=phase;self.entered=time.perf_counter()


class PhaseAdmission:
    def __init__(self,record,request_id,polygons,triangles,fallback_bytes,device_bytes,*,shared_device=False,actions=()):
        self.record=record;self.request_id=request_id;self.polygons=polygons;self.triangles=triangles
        self.fallback=fallback_bytes;self.device_fallback=device_bytes
        self.shared_device=shared_device
        self.actions=tuple('connections:'+name for name in actions)
        p=record/'phase-memory-profile.json';self.samples=read(p) if p.is_file() else {}
        self.live={};self.peaks={};self.granted=0

    def memory_reserve(self):
        """Keep one measured input context outside future worker admissions.

        Cold runs use their explicit cold estimate until the first input phase
        completes. Then the smallest observed loaded producer supplies the
        safety margin, instead of reserving a fixed fraction of this machine.
        Phase growth and the downstream progress lane are reserved separately.
        """
        inputs=self.samples.get('inputs',{})
        return min((max(row['commit'],row['resident']) for row in inputs.values()),default=self.fallback)

    def progress_demand(self,key):
        """Input prefetch escrows one complete downstream connection lane.

        This is not the demand of the connection initialization checkpoint:
        its following actions request their own growth before computing.
        """
        phases=('connections',*self.actions,'connections:seal') if self.actions else ('connections',)
        peaks=[self.demand(key,name) for name in phases]
        return Demand(*(max(getattr(p,field) for p in peaks) for field in ('commit','resident','device')))

    def demand(self,key,phase):
        samples=self.samples.get(phase,{})
        def estimate(field,fallback):
            observations=({k:s for k,s in samples.items() if s.get('device_accounting')=='scene-pools-v1'}
                          if field=='device' else samples)
            return estimate_peak(self.polygons[key],observations,fallback,triangles=self.triangles[key],
                                 observation_key=key,peak_field=field,minimum_bytes=0)
        return Demand(estimate('commit',self.fallback),estimate('resident',self.fallback),
                      estimate('device',self.device_fallback) if phase in GPU_PHASES and not self.shared_device else 0)

    def calibrated(self,key,phase):
        """A phase sample must cover this workload on both input-size axes."""
        return any(self.polygons[key]<=s['polygons'] and self.triangles[key]<=s.get('triangles',0)
                   for s in self.samples.get(phase,{}).values())

    def observe(self,key,phase,usage):
        token=(key,phase['pid'],phase['started'],phase['sequence'],phase['phase'])
        prior=self.peaks.get(token,{})
        self.peaks[token]=dict(polygons=self.polygons[key],triangles=self.triangles[key],
            commit=max(prior.get('commit',0),usage['private_bytes']),
            resident=max(prior.get('resident',0),usage['resident_bytes']),
            device=max(prior.get('device',0),usage.get('device_bytes',0)),device_accounting='scene-pools-v1')

    def scan(self,active,device_usage=None):
        self.live={}
        for key in active:
            path=self.record/'blocks'/key/'phase.json'
            if not path.is_file():continue
            phase=read(path)
            if phase.get('request_id')!=self.request_id:continue
            result_path=path.with_name('result.json')
            result=read(result_path) if result_path.is_file() else {}
            if result.get('pid')!=phase['pid'] or result.get('request_id')!=self.request_id:continue
            usage=process_memory(phase['pid'],phase['started'])
            if usage is None:continue
            usage=dict(usage,device_bytes=(device_usage or {}).get(str(phase['pid']),{}).get('allocated_bytes',0))
            token={k:phase[k] for k in ('request_id','pid','started','sequence','phase')}
            grant=path.with_name('grant.json')
            granted=grant.is_file() and read(grant).get('token')==token
            self.live[key]=(phase,usage,granted)
            if granted:self.observe(key,phase,usage)
        current={(k,p['pid'],p['started'],p['sequence'],p['phase']) for k,(p,u,g) in self.live.items()}
        for token in list(self.peaks):
            if token in current:continue
            key,_,_,_,phase=token;sample=self.peaks.pop(token)
            # An early failure is not an observation of a completed phase.
            following=self.live.get(key)
            result_path=self.record/'blocks'/key/'result.json'
            result=read(result_path) if result_path.is_file() else {}
            if following is None and result.get('state') not in ('complete','no_stable_states'):continue
            completed=(following[0].get('completed') or {}) if following else {}
            memory=(completed.get('memory') if completed.get('phase')==phase else None) if following else result.get('memory')
            if memory:
                # OS peak counters cover the process lifetime, not this phase.
                # Feeding a connection peak into every later stage reserves it
                # repeatedly after the arrays have already been released.
                sample['commit']=max(sample['commit'],memory['private_bytes'])
                sample['resident']=max(sample['resident'],memory['resident_bytes'])
            group=self.samples.setdefault(phase,{});old=group.get(key,{})
            group[key]=dict(sample,**{f:max(sample[f],old.get(f,0) if f!='device' or
                old.get('device_accounting')=='scene-pools-v1' else 0) for f in ('commit','resident','device')})

    def reservation(self,key,peak,resident):
        """Waiting inputs reserve only residency already counted by the OS."""
        if key not in self.live:return peak,resident,None
        phase,usage,granted=self.live[key]
        if not granted:return usage['private_bytes'],usage['resident_bytes'],0
        demand=self.demand(key,phase['phase'])
        return max(demand.commit,usage['private_bytes']),max(demand.resident,usage['resident_bytes']),demand.device

    def grant(self,room,*,storage_ready):
        # Observations do not change during this decision. Several waiting
        # inputs inspect the same prepared tasks; fit each progress lane once,
        # rather than repeating every action forecast for every pair of tasks.
        progress_forecasts={}
        def progress_need(key):
            if key not in progress_forecasts:progress_forecasts[key]=self.progress_demand(key)
            return progress_forecasts[key]
        # Advanced stages free resident inputs. Their ordering also ensures that
        # a stream of new preparation cannot starve an already prepared task.
        waiting=sorted(((key,row) for key,row in self.live.items() if not row[2]),
                       key=lambda item:(-PHASES.index(item[1][0]['phase']),item[1][0]['started']))
        granted=[]
        for key,(phase,usage,_) in waiting:
            name=phase['phase'];peak=self.demand(key,name)
            need=growth(peak,Demand(usage['private_bytes'],usage['resident_bytes'],usage.get('device_bytes',0)))
            # Escrow enough future growth for one prepared task to progress.
            # This is a progress reservation, not extra memory allocation.
            if name=='inputs':
                prepared=[(k,p,u,g or k in granted) for k,(p,u,g) in self.live.items()
                          if (p['phase']=='inputs' and (g or k in granted)) or
                             p['phase'] in PREPARATION or p['phase'] in ACTION_PHASES]
                escape=[]
                for k,p,u,running in prepared:
                    held=Demand(u['private_bytes'],u['resident_bytes'])
                    if running:
                        initial=self.demand(k,p['phase'])
                        held=Demand(max(held.commit,initial.commit),max(held.resident,initial.resident))
                    escape.append(growth(progress_need(k),held))
                escape.append(growth(progress_need(key),peak))
                remaining=Demand(room.commit-need.commit,room.resident-need.resident,room.device)
                # One actual prepared task must fit, not the worst unstarted
                # task in the queue. A running connection's growth is already
                # reserved by the controller: it is the progress lane itself.
                # Do not escrow a second lane while it is making progress.
                if not any(Demand(d.commit,d.resident).fits(remaining) for d in escape):continue
            if not storage_ready and name=='inputs':continue
            if not need.fits(room):
                # Give an unmeasured downstream stage its first observation
                # before admitting more upstream residency. Otherwise every
                # finished connection can park at the same cold estimate while
                # new inputs consume the memory needed to calibrate it.
                if not self.calibrated(key,name) and (need.commit>room.commit or need.resident>room.resident):break
                continue
            token={k:phase[k] for k in ('request_id','pid','started','sequence','phase')}
            write_json(self.record/'blocks'/key/'grant.json',dict(token=token,granted=time.time()))
            # A short action can finish between polls. The grant writer owns
            # its entry observation; the next boundary supplies its exit one.
            self.observe(key,phase,usage)
            room=Demand(room.commit-need.commit,room.resident-need.resident,room.device-need.device)
            self.granted+=1;granted.append(key)
        if not granted and waiting and not any(row[2] for row in self.live.values()):
            # Empirical predictions may exceed a machine's entire usable RAM.
            # Try one task exclusively instead of permanently rejecting it.
            key,(phase,usage,_)=waiting[0]
            if (storage_ready or phase['phase']!='inputs') and min(room.commit,room.resident,room.device)>0:
                token={k:phase[k] for k in ('request_id','pid','started','sequence','phase')}
                write_json(self.record/'blocks'/key/'grant.json',dict(token=token,granted=time.time(),exclusive=True))
                self.observe(key,phase,usage)
                granted.append(key);self.granted+=1
                room=Demand(0,0,0)
        write_json(self.record/'phase-memory-profile.json',self.samples)
        return granted,room


class ScheduledExecution:
    """Phase-scoped scenes; CUDA may be served by the shared device owner."""
    def __init__(self,device,schedule):
        from mygi.world.geometry_backend import GeometryExecution
        self.template=GeometryExecution(device);self.schedule=schedule;self.device=device
        self.index,self.identity=self.template.index,self.template.identity
        self.client=None;self.local=None;self.scenes=[];self.records=[]

    def __enter__(self):return self

    def phase(self,name):
        self.release()
        self.schedule.enter(name)

    def checkpoint(self,name):
        """Substages share live source leases but have distinct host forecasts."""
        self.schedule.enter(name)

    def scene(self,source):
        if self.index is None:return source
        for original,adapted in self.scenes:
            if original is source:return adapted
        endpoint=(self.schedule.metadata or {}).get('device_endpoint')
        if endpoint:
            if self.client is None:
                from mygi.world.geometry_backend.dispatcher import DeviceClient
                self.client=DeviceClient(endpoint)
            adapted=self.client.scene(source)
        else:
            if self.local is None:self.local=self.template.__enter__()
            adapted=self.local.scene(source)
        self.scenes.append((source,adapted));return adapted

    def release(self):
        if self.client:
            self.records.extend(self.client.evidence());self.client.release()
        if self.local:
            self.records.extend(self.local.evidence()['scenes']);self.local.__exit__(None,None,None);self.local=None
        self.scenes.clear();gc.collect()

    def evidence(self):
        current=self.client.evidence() if self.client else (self.local.evidence()['scenes'] if self.local else [])
        return dict(device=self.device,implementation=self.identity,
            submission_implementation=self.template.submission_identity,scenes=[*self.records,*current],
            shared_device=self.client is not None,phase_wait_seconds=self.schedule.wait_seconds,
            phase_seconds=self.schedule.timings)

    def __exit__(self,*exc):
        try:self.release()
        finally:
            if self.client:self.client.close()
        return False
