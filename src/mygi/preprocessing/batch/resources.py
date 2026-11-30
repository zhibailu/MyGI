"""Worker peak observations and prospective batch admission, independent of motion."""
import ctypes
from ctypes import wintypes
import os
from functools import lru_cache
from math import ceil

GIB = 1024**3


class Counters(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD),
              *[(name,ctypes.c_size_t) for name in ('peak_working','working','peak_pool','pool',
                  'peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]]


def process_memory(pid=None,started=None):
    """Read the actual interpreter PID recorded by a worker, not its venv launcher."""
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.restype=wintypes.HANDLE
    api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    api.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=api.OpenProcess(0x1000|0x10,False,pid or os.getpid())
    if not handle:return None
    try:
        if started is not None:
            times=[wintypes.FILETIME() for _ in range(4)]
            api.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
            if not api.GetProcessTimes(handle,*(ctypes.byref(t) for t in times)):return None
            created=((times[0].dwHighDateTime<<32)|times[0].dwLowDateTime)/10_000_000-11_644_473_600
            if created>started:return None  # Reject a reused PID in a stale worker record.
        counters=Counters();counters.cb=ctypes.sizeof(counters)
        query=ctypes.WinDLL('psapi').GetProcessMemoryInfo
        query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        if not query(handle,ctypes.byref(counters),counters.cb):return None
        return dict(resident_bytes=int(counters.working),peak_resident_bytes=int(counters.peak_working),private_bytes=int(counters.private),
                    peak_private_bytes=int(counters.peak_pagefile))
    finally:api.CloseHandle(handle)


def free_memory():
    """Physical and commitment headroom have different current/peak counters."""
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                  *[(name,ctypes.c_ulonglong) for name in ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]]
    status=Status();status.length=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):raise OSError('Cannot read memory budget')
    return dict(physical_bytes=int(status.available),commit_bytes=int(status.available_page))


class HardwareSampler:
    """Actual host/device counters, separate from work forecasts and admission."""
    def __init__(self,index=None):
        self.previous=None;self.nvml=None
        if index is not None:
            import cupy as cp
            self.nvml=ctypes.CDLL('nvml.dll' if os.name=='nt' else 'libnvidia-ml.so.1')
            self._check(self.nvml.nvmlInit_v2())
            self.handle=ctypes.c_void_p()
            self.nvml.nvmlDeviceGetHandleByPciBusId_v2.argtypes=[ctypes.c_char_p,ctypes.POINTER(ctypes.c_void_p)]
            self._check(self.nvml.nvmlDeviceGetHandleByPciBusId_v2(cp.cuda.Device(index).pci_bus_id.encode(),ctypes.byref(self.handle)))

    @staticmethod
    def _check(code):
        if code:raise RuntimeError('Cannot sample hardware: NVML status '+str(code))

    def close(self):
        if self.nvml:self._check(self.nvml.nvmlShutdown());self.nvml=None

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()

    def sample(self):
        idle,kernel,user=(wintypes.FILETIME() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
            raise OSError('Cannot read CPU utilization')
        ticks=lambda x:(x.dwHighDateTime<<32)|x.dwLowDateTime
        current=(ticks(idle),ticks(kernel)+ticks(user));cpu=None
        if self.previous is not None:
            i,t=self.previous;cpu=100*(1-(current[0]-i)/max(1,current[1]-t))
        self.previous=current
        class Memory(ctypes.Structure):
            _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[(n,ctypes.c_ulonglong) for n in
                ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
        memory=Memory();memory.length=ctypes.sizeof(memory)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):raise OSError('Cannot read host memory')
        result=dict(cpu_percent=cpu,memory_used_bytes=memory.total-memory.available,memory_total_bytes=memory.total)
        if self.nvml:
            class Utilization(ctypes.Structure):
                _fields_=[('gpu',ctypes.c_uint),('memory',ctypes.c_uint)]
            class DeviceMemory(ctypes.Structure):
                _fields_=[(n,ctypes.c_ulonglong) for n in ('total','free','used')]
            utilization=Utilization();gpu_memory=DeviceMemory()
            self.nvml.nvmlDeviceGetUtilizationRates.argtypes=[ctypes.c_void_p,ctypes.POINTER(Utilization)]
            self.nvml.nvmlDeviceGetMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(DeviceMemory)]
            self._check(self.nvml.nvmlDeviceGetUtilizationRates(self.handle,ctypes.byref(utilization)))
            self._check(self.nvml.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(gpu_memory)))
            result.update(gpu_percent=utilization.gpu,gpu_memory_busy_percent=utilization.memory,
                          vram_used_bytes=gpu_memory.used,vram_total_bytes=gpu_memory.total)
        return result


@lru_cache(maxsize=2048)  # Reuse per-size envelopes across controller polls.
def _envelope(samples,mean_polygons,mean_triangles,minimum_bytes):
    """Smallest prediction at a requested size covering every observed peak.

    Fit both terms together; fixing the baseline too low mistakes a small
    scene's fixed loading overhead for a huge per-polygon allocation slope.
    GiB and thousands of polygons keep the three-variable LP well scaled.
    """
    from scipy.optimize import linprog
    fit=linprog([1,mean_polygons/1000,mean_triangles/100000],
                A_ub=[[-1,-p/1000,-t/100000] for p,t,_ in samples],
                b_ub=[-peak/GIB for _,_,peak in samples],bounds=[(minimum_bytes/GIB,None),(0,None),(0,None)],method='highs')
    if not fit.success:raise RuntimeError('Cannot fit worker memory envelope: '+fit.message)
    return tuple(fit.x)


def estimate_peak(polygons,samples,fallback_bytes,mean_polygons=None,*,triangles=0,mean_triangles=None,peak_field='peak_private_bytes',observation_key=None,minimum_bytes=GIB):
    """Empirical upper envelope with a resident baseline plus scene-size growth.

    Polygon count predicts work imperfectly: the RAM reserve remains necessary,
    and live peaks keep increasing the envelope. This never changes candidates.
    Host/device observations default to a resident baseline. Disk growth passes
    minimum_bytes=0 because it has no process/context allocation to reserve.
    """
    if not samples:return int(fallback_bytes)
    known=samples.get(observation_key)
    if known is not None and known['polygons']==polygons and known.get('triangles',0)==triangles:
        return int(known[peak_field])
    observations=tuple(sorted((s['polygons'],s.get('triangles',0),s[peak_field]) for s in samples.values()))
    # A map-average objective can needlessly inflate the prediction of a
    # different-sized block. Within a measured scene's size, minimize the
    # prediction at this block instead. Every measured peak remains a hard
    # constraint. Keep the original mean objective for unseen larger sizes;
    # a locally optimal constant fit is not evidence of constant extrapolation.
    # The same observation must cover both dimensions. Independent maxima from
    # two scenes do not establish the cost of a new combined large workload.
    within_range=any(polygons<=p and triangles<=t for p,t,_ in observations)
    if mean_polygons is None:
        mean_polygons=polygons if within_range else sum(p for p,_,_ in observations)/len(observations)
    if mean_triangles is None:
        mean_triangles=triangles if within_range else sum(t for _,t,_ in observations)/len(observations)
    baseline,growth,geometry_growth=_envelope(observations,mean_polygons,mean_triangles,minimum_bytes)
    prediction=ceil((baseline+polygons/1000*growth+triangles/100000*geometry_growth)*GIB)
    if ((growth==0 and polygons>max(p for p,_,_ in observations)) or
        (geometry_growth==0 and triangles>max(t for _,t,_ in observations))):return max(prediction,int(fallback_bytes))
    return prediction


def admission_room(available,reserve,active):
    """Existing tasks reserve their estimated future growth before another launch."""
    return available-reserve-sum(max(0,peak-resident) for peak,resident in active)


def cuda_memory(index):
    """Intersect CUDA availability with global physical VRAM on the same card.

    WDDM's CUDA counter can exclude other processes; NVML includes their device
    usage. Match PCI identity rather than assuming both APIs enumerate alike.
    CPU execution never imports CuPy or initializes either device API.
    """
    import cupy as cp
    device=cp.cuda.Device(index);free,total=device.mem_info
    api=ctypes.CDLL('nvml.dll' if os.name=='nt' else 'libnvidia-ml.so.1')
    def check(code):
        if code:raise RuntimeError('Cannot read global CUDA memory: NVML status '+str(code))
    class Memory(ctypes.Structure):
        _fields_=[(name,ctypes.c_ulonglong) for name in ('total','free','used')]
    check(api.nvmlInit_v2())
    try:
        handle=ctypes.c_void_p()
        api.nvmlDeviceGetHandleByPciBusId_v2.argtypes=[ctypes.c_char_p,ctypes.POINTER(ctypes.c_void_p)]
        check(api.nvmlDeviceGetHandleByPciBusId_v2(device.pci_bus_id.encode(),ctypes.byref(handle)))
        info=Memory()
        api.nvmlDeviceGetMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(Memory)]
        check(api.nvmlDeviceGetMemoryInfo(handle,ctypes.byref(info)))
    finally:check(api.nvmlShutdown())
    return dict(free_bytes=min(int(free),info.free),total_bytes=min(int(total),info.total))


def device_peak(result, context_bytes):
    """CuPy's pool is process-wide: scene peaks overlap and must not be summed.

    Context/module/driver allocations are outside that pool. Reserve an explicit
    per-worker allowance in addition to the observed pool, including for workers
    still preparing CPU inputs. This is admission policy, not a motion limit.
    """
    execution=result.get('execution',{})
    if not execution.get('device','').startswith('cuda:'):return None
    return int(context_bytes)+max((s.get('peak_pool_bytes',0)
                                  for s in execution.get('scenes',())),default=0)
