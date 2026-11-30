"""Sustained forward input while the caller captures and computes observations."""
from threading import Condition, Thread
from time import perf_counter
from mygi.errors import Cancelled


class KeyMotion:
    """One worker owns movement keys and their bounded decision lease.

    Inference never touches this keyboard while the context is active. A stalled
    caller, cancellation, focus loss or guard failure releases W independently
    of capture/inference. stop() acknowledges key-up before a stationary turn.
    """

    def __init__(self, keyboard, guard, max_blind_seconds=.7, *, mouse=None,
                 target_id=None, max_frame_age=.4):
        self.keyboard, self.guard = keyboard, guard
        self.max_blind_seconds = max_blind_seconds
        self.mouse,self.target_id,self.max_frame_age = mouse,target_id,max_frame_age
        self.not_before = 0.
        self.blocked = False
        self.condition = Condition()
        self.deadline = 0.
        self.down = self.closed = False
        self.requested = frozenset()
        self.held = frozenset()
        self.active_since = None
        self.finished = False
        self.error = None
        self.segments = []
        self.stop_reason = 'idle'
        self.worker = Thread(target=self._run, name='movement-input', daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def _check(self):
        if self.error is not None:
            if isinstance(self.error, Cancelled):
                raise self.error
            raise RuntimeError('Forward input stopped: '+str(self.error)) from self.error
        if self.closed:
            raise RuntimeError('Forward input is closed')

    def accepts(self, observation):
        return (not self.finished and not self.blocked and
                (observation is None and self.target_id is None or
                 observation is not None and observation.target_id == self.target_id and
                 observation.capture_started >= self.not_before and
                 perf_counter()-observation.capture_started <= self.max_frame_age))

    def renew(self, keys, seconds, *, observation=None):
        keys = frozenset(keys)
        if (not keys or not keys <= {'W', 'A', 'S', 'D', 'SHIFT'} or
                'SHIFT' in keys and 'W' not in keys or
                {'W', 'S'} <= keys or {'A', 'D'} <= keys):
            raise ValueError('Expected nonopposing movement keys')
        with self.condition:
            self._check()
            if not self.accepts(observation):
                return False  # An arrival invalidates decisions still in flight.
            self.deadline = perf_counter()+max(0., min(seconds, self.max_blind_seconds))
            self.requested = keys
            self.stop_reason = 'lease_expired'
            self.condition.notify_all()
            return True

    def keys_at(self, captured):
        """Inputs actually sent at capture time, not the current requested keys."""
        with self.condition:
            if self.active_since is not None and self.active_since <= captured <= perf_counter():
                return tuple(sorted(self.held))
            for segment in reversed(self.segments):
                if segment['start'] <= captured < segment['end']:
                    return tuple(segment['keys'])
            # Before input, after release, or inside a key-transition interval.
            return ()

    def turn(self, dx, observation, settle=.2):
        """Serialize camera input with the arrival latch and reject stale decisions."""
        with self.condition:
            self._check()
            if not self.accepts(observation):
                return False
            self.guard()
            self.mouse.move_relative(dx)
            self.not_before = perf_counter()+settle
            return True

    def block(self):
        with self.condition:
            self.blocked = True
        self.stop('arrival_prompt')

    def unblock(self):
        with self.condition:
            if not self.finished:
                self.blocked = False

    def finish(self):
        """Latch arrival and acknowledge W release; this point cannot move again."""
        with self.condition:
            self.finished = True
            self.deadline = 0.
            self.stop_reason = 'arrival'
            self.condition.notify_all()
        self.stop('arrival')

    def stop(self, reason='controller'):
        with self.condition:
            self.deadline = 0.
            self.stop_reason = reason
            self.condition.notify_all()
            if not self.condition.wait_for(lambda: not self.down or self.error is not None, timeout=1):
                raise RuntimeError('Forward key-up was not acknowledged')
            self._check()

    def _run(self):
        started = None
        try:
            while True:
                self.guard()
                with self.condition:
                    now = perf_counter()
                    wanted = self.requested if not self.closed and now < self.deadline else frozenset()
                    if wanted != self.held:
                        previous = self.held
                        transition = perf_counter()
                        for key in previous-wanted:
                            self.keyboard.release(key)
                        for key in wanted-previous:
                            self.keyboard.press(key)
                        if started is not None:
                            self.segments.append({'start': started, 'end': transition,
                                                  'keys': sorted(previous), 'reason': self.stop_reason})
                        self.held, self.down = wanted, bool(wanted)
                        started = perf_counter() if wanted else None
                        self.active_since = started
                        self.condition.notify_all()
                    if self.closed:
                        break
                    remaining = max(.001, self.deadline-now) if wanted else .02
                    self.condition.wait(timeout=min(.02, remaining))
        except BaseException as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            with self.condition:
                if started is not None:
                    self.segments.append({'start': started, 'end': perf_counter(),
                                          'keys': sorted(self.held)})
                self.active_since = None
            # Try every release even when one backend call fails.
            for key in ('W', 'A', 'S', 'D'):
                try:
                    self.keyboard.release(key)
                except BaseException as error:
                    with self.condition:
                        self.error = self.error or error
            with self.condition:
                self.held = frozenset()
                self.down = False
                self.condition.notify_all()

    def __exit__(self, exc_type, exc, tb):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.worker.join(timeout=1)
        if self.worker.is_alive():
            raise RuntimeError('Forward input worker failed to stop')
        if exc_type is None and self.error is not None:
            if isinstance(self.error, Cancelled):
                raise self.error
            raise RuntimeError('Forward input stopped: '+str(self.error)) from self.error


class ForwardMotion(KeyMotion):
    """Ground movement retains its W-only contract and existing callers."""

    def advance(self, seconds, *, observation=None):
        return self.renew(('W',), seconds, observation=observation)
