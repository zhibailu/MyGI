"""Explicit execution backend for offline geometry; CPU needs no CUDA imports."""
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import time


def parse_device(device):
    if device == 'cpu':
        return None
    if not isinstance(device, str) or not re.fullmatch(r'cuda:(0|[1-9][0-9]*)', device):
        raise ValueError('Expected device cpu or cuda:<nonnegative index>')
    return int(device.split(':')[1])


@dataclass
class GeometryExecution(AbstractContextManager):
    """One block's explicit device, resident scenes and execution evidence."""
    device: str = 'cpu'
    _scenes: list = field(default_factory=list, init=False, repr=False)
    _backend: object = field(default=None, init=False, repr=False)
    _initialization: float = field(default=0., init=False)

    def __post_init__(self):
        self.index = parse_device(self.device)
        # Query math, spatial coverage and dispatch belong to proof identity.
        # execution.py owns only submission budgets, copies and event timing.
        self.identity = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in ('__init__.py', 'cuda.py', 'kernels.py', 'spatial.py', 'segments.py')}
        self.submission_identity = hashlib.sha256(Path(__file__).with_name('execution.py').read_bytes()).hexdigest()

    def __enter__(self):
        if self.index is not None:
            at = time.perf_counter()
            from .cuda import CudaScene
            self._backend = CudaScene
            CudaScene.preflight(self.index)
            self._initialization = time.perf_counter()-at
        return self

    def scene(self, source):
        if self.index is None:
            return source
        if self._backend is None:
            raise RuntimeError('CUDA execution must be entered before scene construction')
        for original, adapted in self._scenes:
            if original is source:
                return adapted
        adapted = self._backend(source, self.index)
        self._scenes.append((source, adapted))
        return adapted

    def evidence(self):
        return dict(device=self.device, initialization_seconds=self._initialization,
                    implementation=self.identity,
                    submission_implementation=self.submission_identity,
                    scenes=[scene.evidence() for _,scene in self._scenes])

    def __exit__(self, *exc):
        for _, scene in self._scenes:
            scene.close()
        self._scenes.clear()
        return False
