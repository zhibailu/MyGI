"""CUDA submission policy and timing; no geometric decisions live here.

This module is deliberately outside the numerical cache identity. Batch budgets
bound temporary work only; every query and candidate must still be processed.
"""
from contextlib import contextmanager
import time
import numpy as np


def device_rows(cp,index):
    """One full resident thread wave, rounded to the kernel block size.

    Submission size follows the selected device, not a particular GPU model.
    Memory admission and exact OOM splitting may partition it further.
    """
    attributes=cp.cuda.Device(index).attributes
    threads=attributes['MultiProcessorCount']*attributes['MaxThreadsPerMultiProcessor']
    return ((threads+127)//128)*128


class CudaWork:
    pair_capacity = 4194304

    def __init__(self, cp, functions, index):
        self.cp, self.functions, self.device_index = cp, functions, index
        self.query_batch=self.pair_batch=self.support_batch=device_rows(cp,index)
        self._events = []
        self._uploads = []
        self.metrics = dict(calls={}, kernels={}, kernel_seconds=0., transfer_seconds=0.,
                            download_wait_seconds=0., cpu_geometry_seconds=0.,
                            query_seconds=0., pairs=0, peak_pool_bytes=0, spatial_build_seconds=0.)

    def query_batch_size(self, default):
        return self.query_batch

    @contextmanager
    def _query(self, name):
        at = time.perf_counter()
        with self.cp.cuda.Device(self.device_index):
            try:
                self.metrics['calls'][name] = self.metrics['calls'].get(name, 0)+1
                yield
            finally:
                self._collect()
                self.metrics['query_seconds'] += time.perf_counter()-at
                self.metrics['peak_pool_bytes'] = max(self.metrics['peak_pool_bytes'],
                    self.cp.get_default_memory_pool().total_bytes())

    def _collect(self):
        remaining = []
        for name, before, after in self._events:
            if not after.done:
                remaining.append((name, before, after))
                continue
            elapsed = self.cp.cuda.get_elapsed_time(before, after)/1000
            if name is None:
                self.metrics['transfer_seconds'] += elapsed
            else:
                self.metrics['kernel_seconds'] += elapsed
                record = self.metrics['kernels'].setdefault(name, dict(calls=0, seconds=0.))
                record['calls'] += 1
                record['seconds'] += elapsed
        self._events = remaining
        self._uploads = [(host, event) for host, event in self._uploads if not event.done]

    def _timed(self, name, function):
        before, after = self.cp.cuda.Event(), self.cp.cuda.Event()
        before.record()
        result = function()
        after.record()
        self._events.append((name, before, after))
        return result

    def _upload(self, value):
        # Keep host storage alive until its asynchronous copy event completes.
        host = np.ascontiguousarray(value)
        result = self._timed(None, lambda: self.cp.asarray(host))
        self._uploads.append((host, self._events[-1][2]))
        return result

    def _download(self, value):
        at = time.perf_counter()
        result = self._timed(None, lambda: self.cp.asnumpy(value))
        self.metrics['download_wait_seconds'] += time.perf_counter()-at
        self._collect()
        return result

    def _launch(self, name, n, args):
        if n:
            self._timed(name, lambda: self.functions[name](((n+127)//128,), (128,), args))
