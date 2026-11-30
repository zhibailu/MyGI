"""One capture producer; latest-frame perception with explicit capture identity."""
from dataclasses import dataclass, asdict
from threading import Condition, Event, Thread
from time import perf_counter
from typing import Callable
from functools import cached_property

import cv2
import numpy as np

from mygi.state.types import ActorState, StateProvider
from mygi.records import RunRecord


@dataclass(frozen=True)
class FrameRef:
    sequence: int
    captured: float
    image: np.ndarray
    @cached_property
    def jpeg(self):
        ok, encoded = cv2.imencode('.jpg', self.image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok: raise RuntimeError('Frame encoding failed')
        return encoded.tobytes()


class ObservationStream:
    def __init__(self, capture: Callable, provider: StateProvider, record: RunRecord):
        self.capture, self.provider = capture, provider
        self.record = record
        self.condition = Condition()
        self.closed = Event()
        self.frame: FrameRef | None = None
        self.pose: ActorState | None = None
        self.pose_frame: FrameRef | None = None
        self.context = 0
        self.not_before = 0.
        self.error: BaseException | None = None
        self.capture_error: BaseException | None = None
        self.provider_closed = False
        self.workers = [Thread(target=lambda: self._worker(self._capture), name="capture", daemon=True),
                        Thread(target=lambda: self._worker(self._perception), name="perception", daemon=True)]

    def start(self):
        if self.closed.is_set():
            raise RuntimeError('Observation stream is closed')
        try:
            for worker in self.workers:
                worker.start()
        except BaseException:
            self.close()
            raise

    def _worker(self, function):
        try:
            function()
        except BaseException as error:
            with self.condition:
                if function == self._capture:
                    self.capture_error = error
                    self.record.event('capture_failed',error=str(error))
                else:
                    self.error = self.error or error
                self.condition.notify_all()

    def check(self):
        self.record.check()
        error = self.error or (self.capture_error if self.provider.requires_frame else None)
        if error:
            raise RuntimeError(f"Observation failed: {error}") from error

    def check_capture(self):
        self.check()
        if self.capture_error:
            raise RuntimeError(f"Capture failed: {self.capture_error}") from self.capture_error

    def _capture(self):
        sequence = 0
        while not self.closed.is_set():
            captured = self.capture()
            image = captured.bgr
            sequence += 1
            frame = FrameRef(sequence, captured.started_monotonic, image)
            self.record.frame(sequence, frame.captured, lambda f=frame:f.jpeg)
            with self.condition:
                self.frame = frame
                self.condition.notify_all()
            self.closed.wait(.1)

    def _perception(self):
        sequence = 0
        provider_context = 0
        while not self.closed.is_set():
            with self.condition:
                if self.provider.requires_frame:
                    self.condition.wait_for(lambda: self.closed.is_set() or self.error or self.capture_error or
                        self.frame is not None and self.frame.sequence > sequence and
                        self.frame.captured > self.not_before, timeout=2)
                else:
                    self.condition.wait(timeout=.1)
                self.check()
                if self.closed.is_set():
                    return
                frame, context = self.frame, self.context
            if self.provider.requires_frame and (frame is None or frame.sequence == sequence):
                raise TimeoutError('Capture stream stalled')
            if frame is not None:
                sequence = frame.sequence
            if context != provider_context:
                self.provider.reset()
                provider_context = context
            pose = self.provider.sample(frame)
            with self.condition:
                if context != self.context or pose.captured <= self.not_before:
                    continue
                payload=asdict(pose)
                payload['state_sequence']=payload.pop('sequence')
                self.record.event('observation',context=context,**payload,y_measured=pose.y_measured)
                self.pose = pose
                self.pose_frame = frame if frame is not None and pose.frame == frame.sequence else None
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            self.check()
            return self.pose, self.pose_frame

    def relocated(self):
        """Invalidate old-region estimates, including in-flight perception."""
        with self.condition:
            self.context += 1
            self.not_before = perf_counter()
            self.pose = self.pose_frame = None
            self.record.event('observation_context', context=self.context, not_before=self.not_before)
            self.condition.notify_all()

    def wait_pose(self, after: float = 0, timeout: float = 8) -> ActorState:
        with self.condition:
            ready = self.condition.wait_for(lambda: self.error or (self.capture_error and self.provider.requires_frame) or self.closed.is_set() or
                                            self.pose is not None and self.pose.captured > after, timeout)
            self.check()
            if not ready or self.closed.is_set():
                raise TimeoutError("Fresh position/heading observation unavailable")
            return self.pose

    def close(self):
        self.closed.set()
        with self.condition:
            self.condition.notify_all()
        for worker in self.workers:
            if worker.ident:
                worker.join(timeout=5)
                if worker.is_alive():
                    raise RuntimeError(f"{worker.name} did not acknowledge shutdown")
        if not self.provider_closed:
            self.provider.close()
            self.provider_closed = True
