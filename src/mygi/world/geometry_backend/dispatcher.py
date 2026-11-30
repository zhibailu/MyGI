"""Bounded, controller-owned CUDA request service using the existing predicates.

Only this service owns CUDA scenes. Producers retain CPU scene access and submit
finite NumPy batches. A bounded producer pipeline overlaps the next device
request with current CPU materialization. Independent scenes use separate streams; each scene's mutable
workspace remains serial. Compatible ready requests can share a submission,
without waiting to fill it. The actor owns registration and scene lifetimes.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from multiprocessing.connection import Client, Listener
from pathlib import Path
from queue import Queue, Full
import secrets
import socket
from threading import Event, Thread, Lock, Condition, BoundedSemaphore
import time
import traceback

import numpy as np

from ..geometry import TriangleScene, SurfaceContacts
from .segments import SegmentHits, materialize, first_contacts
from .execution import device_rows

OPERATIONS={'solid_mask':1,'capsules_clear_mask':2,'swept_capsules_clear_mask':2,
            'ground_support_mask':2,'segment_hits':2}
PREFERRED_ROWS=65536


def _no_delay(connection):
    # Small synchronous control/reply messages must not wait for TCP's delayed
    # acknowledgement policy. Connection retains ownership of the socket.
    transport=socket.socket(socket.AF_INET,socket.SOCK_STREAM,fileno=connection.fileno())
    try:transport.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    finally:transport.detach()


@dataclass
class _Request:
    owner: int
    message: tuple
    ready: Event = field(default_factory=Event)
    reply: object = None


def describe(source):
    return (str(source.directory),source.kind,source.index,
            {name:(np.asarray(mesh.vertices),np.asarray(mesh.faces)) for name,mesh in source.loaded.items()})


def restore(description):
    import trimesh
    directory,kind,index,loaded=description
    source=TriangleScene.__new__(TriangleScene)
    source.directory,source.kind,source.index=Path(directory),kind,index
    source.loaded={name:trimesh.Trimesh(v,f,process=False) for name,(v,f) in loaded.items()}
    return source


def scene_key(description):
    directory,kind,index,loaded=description
    h=hashlib.sha256(json.dumps([directory,kind,index],sort_keys=True).encode())
    for name,(vertices,faces) in sorted(loaded.items()):
        h.update(name.encode())
        for a in (vertices,faces):
            a=np.ascontiguousarray(a)
            h.update(str((a.dtype,a.shape)).encode());h.update(memoryview(a).cast('B'))
    return h.hexdigest()


class QueryBudget:
    """Reserve observed live workspace for a query, never an entire CPU phase.

    Unknown operations calibrate exclusively. Observations are upper envelopes
    of live allocation growth, not cached pool capacity. Unexpected growth still
    uses the existing exact OOM split path; forecasts never remove query rows.
    """
    def __init__(self, available, reserve, reclaim, stopped):
        self.available,self.reserve,self.reclaim,self.stopped=available,reserve,reclaim,stopped
        self.condition=Condition();self.active={};self.observed={};self.turns=deque()

    def acquire(self,key,operation,pool):
        with self.condition:
            ticket=object();self.turns.append(ticket)
            try:
                while not self.stopped.is_set():
                    if self.turns[0] is not ticket:
                        self.condition.wait(.05);continue
                    future=sum(max(0,need-max(0,p.used_bytes()-start))
                               for need,p,start in self.active.values())
                    room=self.available()-self.reserve-future
                    need=self.observed.get(operation)
                    if ((not self.active and room>0) or
                        (need is not None and need<=room)):
                        self.active[key]=(min(need,room) if need is not None else room,pool,pool.used_bytes())
                        self.turns.popleft();self.condition.notify_all()
                        return pool.used_bytes()
                    self.reclaim(pool)
                    self.condition.wait(.05)
                raise RuntimeError('Device service stopped during workspace admission')
            finally:
                if ticket in self.turns:self.turns.remove(ticket);self.condition.notify_all()

    def release(self,key,operation,peak):
        with self.condition:
            _,_,start=self.active.pop(key)
            self.observed[operation]=max(self.observed.get(operation,0),max(0,peak-start))
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return dict(waiting=len(self.turns),active=len(self.active),
                        reserved_future_bytes=sum(max(0,n-max(0,p.used_bytes()-s)) for n,p,s in self.active.values()),
                        observed_live_growth_bytes=dict(self.observed))


class DeviceService:
    def __init__(self,index,capacity,reserve_bytes,available_memory=None):
        self.index=index;self.reserve_bytes=reserve_bytes;self.capacity=max(1,capacity)
        self.available_memory=available_memory
        self.auth=secrets.token_bytes(32)
        self.listener=Listener(('127.0.0.1',0),authkey=self.auth)
        self.queue=Queue(maxsize=max(1,capacity));self.stopped=Event();self.started=Event()
        self.error=None;self.scenes={};self.owned={};self.connections=set()
        self.connection_lock=Lock();self.metrics_lock=Lock();self.scene_locks={};self.streams={}
        self.pools={};self.pool_peaks={};self.producer_pids={}
        self.metrics=dict(requests=0,batches=0,merged_requests=0,rows=0,
                          max_pending=0,max_scenes=0,query_seconds=0.,registration_seconds=0.,memory_refinements=0,cpu_exact_fallbacks=0,
                          active_queries=0,max_active_queries=0)
        self.current_rows=PREFERRED_ROWS

    def __enter__(self):
        self.thread=Thread(target=self._run,daemon=True,name='geometry-device')
        self.thread.start();self.started.wait()
        if self.error:
            self.listener.close();raise RuntimeError(self.error)
        self.acceptor=Thread(target=self._accept,daemon=True,name='geometry-clients')
        self.acceptor.start()
        return self

    def endpoint(self):
        return dict(address=list(self.listener.address),auth=self.auth.hex())

    def snapshot(self):
        if self.error:raise RuntimeError(self.error)
        workspace=self.workspace.snapshot()
        with self.cp.cuda.Device(self.index),self.metrics_lock:
            pools={k:(p.total_bytes(),p.used_bytes()) for k,p in list(self.pools.items())}
            producers={}
            for owner,keys in list(self.owned.items()):
                pid=self.producer_pids[owner];row=producers.setdefault(str(pid),dict(allocated_bytes=0,used_bytes=0))
                for key in keys:
                    allocated,used=pools.get(key,(0,0));owners=len(self.scenes[key][1])
                    row['allocated_bytes']+=allocated//max(1,owners)
                    row['used_bytes']+=used//max(1,owners)
            allocated=sum(v[0] for v in pools.values());used=sum(v[1] for v in pools.values())
            return dict(self.metrics,pool_bytes=allocated,pool_used_bytes=used,pool_cached_bytes=allocated-used,
                        producers=producers,scenes=len(self.scenes),pending=self.queue.qsize(),batch_rows=self.current_rows,
                        workspace=workspace)

    def _trim_idle(self,own=None):
        reclaimed=0
        if own is not None:
            before=own.total_bytes();own.free_all_blocks();reclaimed+=before-own.total_bytes()
        with self.metrics_lock:
            entries=[(self.scene_locks[k],self.streams[k],p) for k,p in self.pools.items() if p is not own]
        for lock,stream,pool in entries:
            if not lock.acquire(blocking=False):continue
            try:
                with self.cp.cuda.Device(self.index),stream:
                    before=pool.total_bytes();pool.free_all_blocks();reclaimed+=before-pool.total_bytes()
            finally:lock.release()
        return reclaimed

    def trim(self):
        """Return idle cached allocations under pressure; never evict live scenes."""
        request=_Request(0,('trim',));self.queue.put(request)
        while not request.ready.wait(.2):
            if self.stopped.is_set():raise RuntimeError('Device service stopped during cache reclamation')
        ok,value=request.reply
        if not ok:raise RuntimeError(value)
        return value

    def _accept(self):
        while not self.stopped.is_set():
            try:connection=self.listener.accept()
            except (OSError,EOFError):return
            _no_delay(connection)
            with self.connection_lock:self.connections.add(connection)
            Thread(target=self._client,args=(connection,),daemon=True).start()

    def _client(self,connection):
        owner=id(connection)
        try:
            while not self.stopped.is_set():
                message=connection.recv()
                request=_Request(owner,message)
                self.queue.put(request)
                while not request.ready.wait(.2):
                    if self.stopped.is_set():raise EOFError('Device service stopped')
                connection.send(request.reply)
        except (EOFError,OSError,ValueError):pass
        finally:
            with self.connection_lock:
                connection.close();self.connections.discard(connection)
            if not self.stopped.is_set():self.queue.put(_Request(owner,('release_all',)))

    def _release(self,owner):
        with self.metrics_lock:keys=self.owned.pop(owner,set())
        for key in keys:
            with self.metrics_lock:
                scene,owners=self.scenes[key];owners.discard(owner)
            if not owners:
                with self.scene_locks[key],self.cp.cuda.Device(self.index),self.streams[key]:
                    scene.close();self.pools[key].free_all_blocks()
                with self.metrics_lock:
                    del self.scenes[key];del self.scene_locks[key];del self.streams[key]
                    del self.pools[key];del self.pool_peaks[key]
        with self.metrics_lock:self.producer_pids.pop(owner,None)

    @staticmethod
    def _compatible(a,b):
        if a.message[0]!='query' or b.message[0]!='query':return False
        _,scene,op,args,kwargs=a.message
        _,other,operation,values,options=b.message
        n=OPERATIONS[op]
        return (scene==other and op==operation and args[n:]==values[n:] and kwargs==options)

    def _evaluate(self,scene,operation,values,scalars,kwargs,pool=None):
        try:return getattr(scene,operation)(*values,*scalars,**kwargs)
        except self.cp.cuda.memory.OutOfMemoryError:
            self.cp.cuda.get_current_stream().synchronize()
            (pool or self.cp.get_default_memory_pool()).free_all_blocks()
            self.metrics['memory_refinements']+=1
            count=len(values[0])
            if count<=1:
                self.metrics['cpu_exact_fallbacks']+=count
                if operation=='segment_hits':
                    rows=scene.cpu.segments(*values,*scalars,**kwargs)
                    return SegmentHits(count,resolved=dict(enumerate(rows)))
                return getattr(scene.cpu,operation)(*values,*scalars,**kwargs)
            middle=count//2
            parts=[self._evaluate(scene,operation,tuple(v[a:b] for v in values),scalars,kwargs,pool)
                   for a,b in ((0,middle),(middle,count))]
            if operation=='segment_hits':return SegmentHits.concatenate(parts)
            return np.concatenate(parts)

    def _execute(self,group,key,scene,scene_lock,stream):
        """Independent scenes overlap; one scene's mutable workspace stays serial."""
        try:
            pool=self.pools[key]
            with scene_lock,self.cp.cuda.Device(self.index),stream:
                operation=group[0].message[2]
                peak=[self.workspace.acquire(key,operation,pool)]
                def allocate(size):
                    result=pool.malloc(size);peak[0]=max(peak[0],pool.used_bytes());return result
                try:
                    with self.cp.cuda.using_allocator(allocate):
                        self._execute_query(group,key,scene,pool)
                finally:self.workspace.release(key,operation,peak[0])
        except Exception:
            error=traceback.format_exc()
            for item in group:item.reply=(False,error)
        finally:
            for item in group:item.ready.set()

    def _execute_query(self,group,key,scene,pool):
        with self.metrics_lock:
            self.metrics['active_queries']+=1
            self.metrics['max_active_queries']=max(self.metrics['max_active_queries'],self.metrics['active_queries'])
        try:
            _,_,operation,args,kwargs=group[0].message;n=OPERATIONS[operation]
            values=tuple(np.concatenate([item.message[3][i] for item in group]) for i in range(n))
            at=time.perf_counter();result=self._evaluate(scene,operation,values,args[n:],kwargs,pool)
            elapsed=time.perf_counter()-at
            free=self.cp.cuda.runtime.memGetInfo()[0]
            per_row=max(1,sum(v[0].nbytes if len(v) else 0 for v in values)*4+16)
            budget=max(1,min(self.row_limit,(max(0,free-self.reserve_bytes)+pool.free_bytes())//per_row))
            with self.metrics_lock:
                self.metrics['query_seconds']+=elapsed
                self.metrics['requests']+=len(group);self.metrics['batches']+=1
                self.metrics['merged_requests']+=len(group)-1;self.metrics['rows']+=len(values[0])
                self.pool_peaks[key]=max(self.pool_peaks[key],pool.total_bytes())
                self.current_rows=budget
            begin=0
            for item in group:
                end=begin+len(item.message[3][0])
                part=result.slice(begin,end) if operation=='segment_hits' else result[begin:end]
                item.reply=(True,(part,budget));begin=end
        finally:
            with self.metrics_lock:self.metrics['active_queries']-=1

    def _run(self):
        pending=deque()
        executor=None
        try:
            from .cuda import CudaScene, runtime
            self.cp,_=runtime(self.index)
            self.cp.cuda.Device(self.index).use()
            self.row_limit=self.current_rows=device_rows(self.cp,self.index)
            self.workspace=QueryBudget(self.available_memory or (lambda:self.cp.cuda.runtime.memGetInfo()[0]),
                                       self.reserve_bytes,self._trim_idle,self.stopped)
            executor=ThreadPoolExecutor(max_workers=self.capacity,thread_name_prefix='geometry-scene')
            self.started.set()
            while not self.stopped.is_set():
                request=pending.popleft() if pending else self.queue.get()
                if request is None:break
                group=[request];message=request.message
                try:
                    if message[0]=='query':
                        _,key,operation,args,kwargs=message
                        if operation not in OPERATIONS:raise ValueError('Unknown geometry operation')
                        n=OPERATIONS[operation];rows=len(args[0])
                        # Collect only already-ready compatible requests. Keep
                        # incompatible requests in order, with bounded lookahead.
                        for _ in range(self.queue.qsize()):
                            other=self.queue.get_nowait()
                            if other is None:pending.append(other);continue
                            if self._compatible(request,other) and rows+len(other.message[3][0])<=self.current_rows:
                                group.append(other);rows+=len(other.message[3][0])
                            else:pending.append(other)
                        for item in group:
                            if key not in self.owned.get(item.owner,set()):raise ValueError('Scene lease does not belong to this producer')
                        executor.submit(self._execute,group,key,self.scenes[key][0],self.scene_locks[key],self.streams[key])
                        group=[]  # Completion belongs to the scene execution.
                    elif message[0]=='register':
                        at=time.perf_counter();description=message[1];key=scene_key(description)
                        if key not in self.scenes:
                            scene=CudaScene(restore(description),self.index)
                            stream=self.cp.cuda.Stream(non_blocking=True);pool=self.cp.cuda.MemoryPool()
                            with self.metrics_lock:
                                self.scenes[key]=(scene,set());self.scene_locks[key]=Lock();self.streams[key]=stream
                                self.pools[key]=pool;self.pool_peaks[key]=0
                        with self.metrics_lock:
                            self.scenes[key][1].add(request.owner)
                            self.producer_pids[request.owner]=message[2]
                            self.owned.setdefault(request.owner,set()).add(key)
                        self.metrics['max_scenes']=max(self.metrics['max_scenes'],len(self.scenes))
                        self.metrics['registration_seconds']+=time.perf_counter()-at
                        request.reply=(True,key)
                    elif message[0]=='evidence':
                        records=[]
                        peak=sum(self.pool_peaks[k] for k in self.owned.get(request.owner,()))
                        for key in self.owned.get(request.owner,()):
                            with self.scene_locks[key],self.cp.cuda.Device(self.index),self.streams[key]:
                                records.append(dict(self.scenes[key][0].evidence(),
                                    peak_pool_bytes=self.pool_peaks[key],producer_peak_pool_bytes=peak,
                                    pool_accounting='scene-pools-v1',scene_key=key))
                        request.reply=(True,records)
                    elif message[0]=='release_all':
                        self._release(request.owner)
                        request.reply=(True,None)
                    elif message[0]=='trim':
                        request.reply=(True,self._trim_idle())
                    else:raise ValueError('Unknown geometry service message')
                except Exception:
                    error=traceback.format_exc()
                    for item in group:item.reply=(False,error)
                finally:
                    self.metrics['max_pending']=max(self.metrics['max_pending'],self.queue.qsize()+len(pending))
                    for item in group:item.ready.set()
        except Exception:
            self.error=traceback.format_exc();self.started.set()
        finally:
            if executor:executor.shutdown(wait=True)
            for key,(scene,_) in list(self.scenes.items()):
                with self.cp.cuda.Device(self.index),self.streams[key]:
                    scene.close();self.pools[key].free_all_blocks()
            self.scenes.clear();self.stopped.set()

    def __exit__(self,*exc):
        self.stopped.set();self.listener.close()
        with self.connection_lock:
            for connection in list(self.connections):connection.close()
        try:self.queue.put_nowait(None)
        except Full:pass  # The actor observes stopped after its current request.
        self.thread.join()
        if self.error and not exc[0]:raise RuntimeError(self.error)


class DeviceClient:
    def __init__(self,endpoint):
        self.connection=Client(tuple(endpoint['address']),authkey=bytes.fromhex(endpoint['auth']))
        _no_delay(self.connection)
        self.batch_rows=PREFERRED_ROWS
        self.result_metrics={}
        # One thread owns the ordered socket protocol. Two slots permit one
        # current result and one lookahead, without concurrent socket readers or
        # changing the scene's serial workspace contract.
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='geometry-submit')
        self.slots=BoundedSemaphore(2)

    def _exchange(self,message):
        try:self.connection.send(message);ok,value=self.connection.recv()
        except (EOFError,OSError) as exc:raise RuntimeError('Geometry device service disconnected') from exc
        if not ok:raise RuntimeError('Geometry device request failed:\n'+value)
        return value

    def submit(self,*message):
        """Retain immutable request buffers until the ordered reply completes."""
        self.slots.acquire()
        try:future=self.executor.submit(self._exchange,message)
        except BaseException:
            self.slots.release();raise
        future.add_done_callback(lambda _:self.slots.release())
        return future

    def call(self,*message):return self.submit(*message).result()

    def batches(self,key,operation,vectors,scalars,kwargs):
        """One lookahead, ordered delivery, and drain on consumer failure.

        The caller may materialize a result while the socket owner executes the
        next query. Adaptive batch sizes only partition work, including empty
        inputs; no rows are skipped. On early exit the lease remains live until
        its final in-flight request has finished.
        """
        count=len(vectors[0]);begin=0;pending=None
        def launch(begin,end):
            return self.submit('query',key,operation,tuple(a[begin:end] for a in vectors)+scalars,kwargs)
        end=min(count,self.batch_rows);pending=launch(begin,end)
        try:
            while pending is not None:
                result,budget=pending.result();self.batch_rows=budget;pending=None
                stop=end
                if stop<count:
                    end=min(count,stop+self.batch_rows);pending=launch(stop,end)
                yield begin,stop,result
                begin=stop
        finally:
            # Wait without replacing the original consumer exception. A failed
            # query is raised by result() on the normal consumption path.
            if pending is not None:pending.exception()

    def scene(self,source):
        return RemoteScene(source,self,self.call('register',describe(source),os.getpid()))

    def release(self):
        result=self.call('release_all');self.result_metrics.clear();return result
    def evidence(self):
        records=self.call('evidence')
        for record in records:
            local=self.result_metrics.get(record['scene_key'],{})
            record['materialization_seconds']=local.get('materialization_seconds',0.)
            for name in ('cpu_geometry_seconds','coincident_rays_refined'):
                record[name]=record.get(name,0)+local.get(name,0)
        return records
    def close(self):
        try:self.executor.shutdown(wait=True)
        finally:self.connection.close()


class RemoteScene(TriangleScene):
    def __init__(self,source,client,key):
        self.cpu=source
        self.directory,self.kind,self.index,self.loaded=source.directory,source.kind,source.index,source.loaded
        self.client,self.key=client,key
        self.result_metrics=client.result_metrics.setdefault(key,{})

    def query_batch_size(self,default):return self.client.batch_rows

    def _submit(self,operation,args,kwargs):
        n=OPERATIONS[operation]
        vectors=tuple(np.asarray(a,float).reshape(-1,3) for a in args[:n])
        if any(a.shape!=vectors[0].shape for a in vectors):raise ValueError('Expected matching XYZ arrays')
        results=[result for _,_,result in self.client.batches(self.key,operation,vectors,args[n:],kwargs)]
        return np.concatenate(results)

    def solid_mask(self,points):return self._submit('solid_mask',(points,),{})
    def capsules_clear_mask(self,starts,ends,radius,*,tolerance=.005):
        return self._submit('capsules_clear_mask',(starts,ends,radius),dict(tolerance=tolerance))
    def swept_capsules_clear_mask(self,starts,ends,radius,height,*,tolerance=1e-6):
        return self._submit('swept_capsules_clear_mask',(starts,ends,radius,height),dict(tolerance=tolerance))
    def ground_support_mask(self,starts,ends,extent,max_slope):
        return self._submit('ground_support_mask',(starts,ends,extent,max_slope),{})
    def _intersections(self,starts,ends,convert):
        starts,ends=(np.asarray(v,float).reshape(-1,3) for v in (starts,ends))
        if starts.shape!=ends.shape:raise ValueError('Expected matching XYZ arrays')
        from contextlib import closing
        with closing(self.client.batches(self.key,'segment_hits',(starts,ends),(),{})) as batches:
            for begin,end,hits in batches:
                at=time.perf_counter()
                result=convert(self.cpu,starts[begin:end],ends[begin:end],hits,self.result_metrics)
                self.result_metrics['materialization_seconds']=self.result_metrics.get('materialization_seconds',0.)+time.perf_counter()-at
                yield begin,end,result

    def segments(self,starts,ends):
        return [hit for _,_,rows in self._intersections(starts,ends,materialize) for hit in rows]

    def first_contacts(self,starts,ends):
        starts=np.asarray(starts,float).reshape(-1,3)
        count=len(starts);positions=np.full((count,3),np.nan);normals=np.full_like(positions,np.nan)
        for begin,end,contacts in self._intersections(starts,ends,first_contacts):
            positions[begin:end]=contacts.positions;normals[begin:end]=contacts.normals
        return SurfaceContacts(positions,normals)
