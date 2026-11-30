"""A single owner starts, cancels and records game sessions."""
from dataclasses import asdict
from threading import RLock, Event, Thread
from time import perf_counter

from mygi.config import Settings
from mygi.state.types import StateCapabilities
from mygi.tasks.navigate import NavigateTask, NavigateRequest
from mygi.tasks.calibrate import CalibrationTask, CalibrationRequest
from mygi.tasks.travel import TravelTask, TravelRequest
from mygi.tasks.supervise import SupervisedTask, SupervisedRequest, Supervision
from mygi.world.scenes import SceneRepository
from mygi.records import RunRecord
from .session import GameSession
from .ownership import InputOwnership
from mygi.errors import Cancelled


class RunManager:
    def __init__(self, settings: Settings, scenes: SceneRepository, session_factory=GameSession, *, capabilities=StateCapabilities()):
        self.settings, self.scenes, self.session_factory = settings, scenes, session_factory
        self.lock = RLock()
        self.stop_event = Event()
        self.thread: Thread | None = None
        self.record: RunRecord | None = None
        self.session = None
        self.owner = self.command = None
        self.last_seen = 0.
        self.status, self.error = "idle", None
        self.task = NavigateTask(settings, scenes, capabilities)
        self.calibration = CalibrationTask(settings)
        self.travel = TravelTask(settings)
        self.supervised_task = SupervisedTask(settings)
        self.supervision = None
        self.stop_reason = "cancelled"

    def snapshot(self):
        with self.lock:
            pose = self.session.observations.pose if self.session else None
            return dict(status=self.status, error=self.error, run_id=self.record.id if self.record else None,
                        kind=self.record.manifest['kind'] if self.record else None,
                        supervision=self.supervision.snapshot() if self.supervision else None,
                        pose=dict(asdict(pose),y_measured=pose.y_measured) if pose else None,
                        observation_age=perf_counter()-pose.captured if pose else None)

    def start(self, owner: str, command: str, request: NavigateRequest | CalibrationRequest | SupervisedRequest | None = None, max_seconds=300.):
        with self.lock:
            if self.command == command and self.owner == owner and self.record:
                return self.snapshot()
            if self.thread and self.thread.is_alive():
                raise ValueError("Another run owns this game; stop it before starting another")
            if isinstance(request, NavigateRequest):
                scene = self.task.validate(request)
                self.travel.validate(TravelRequest(request.plan.origin.portal_id))
                config = dict(request=asdict(request), scene=asdict(scene))
                kind = 'navigate'
            elif isinstance(request, CalibrationRequest):
                self.calibration.validate(request)
                config, kind = dict(request=asdict(request)), 'calibrate'
            elif isinstance(request, SupervisedRequest):
                self.supervised_task.validate(request)
                config, kind = dict(request=asdict(request)), 'supervise'
            elif isinstance(request, TravelRequest):
                portal = self.travel.validate(request)
                config, kind = dict(portal=asdict(portal)), 'travel'
            else:
                config, kind = dict(max_seconds=max_seconds), 'observe'
            config["runtime"] = {key: str(value) for key, value in asdict(self.settings).items()}
            self.record = RunRecord(self.settings.runs, self.settings.project,
                                    kind, config, parent_id=request.plan.id if isinstance(request, NavigateRequest) else None)
            self.owner, self.command, self.last_seen = owner, command, perf_counter()
            self.stop_event = Event()
            self.supervision = Supervision() if kind == 'supervise' else None
            self.status, self.error, self.stop_reason = "preparing", None, "cancelled"
            self.thread = Thread(target=self._run, args=(request, max_seconds), name="game-run", daemon=True)
            self.thread.start()
            return self.snapshot()

    def supervision_frame(self, run_id):
        with self.lock:
            if (not self.supervision or not self.session or self.status != 'running' or
                    self.record.id != run_id):
                raise ValueError('No matching active supervised run')
            frame = self.session.observations.frame
            if frame is None:
                raise ValueError('Waiting for a supervision frame')
            self.supervision.deliver(frame)
            return frame

    def decide(self, owner, run_id, decision):
        with self.lock:
            if (owner != self.owner or not self.record or self.record.id != run_id or
                    self.status != 'running' or not self.supervision):
                raise ValueError('This page does not own the active supervised run')
            self.supervision.submit(decision)
            return self.snapshot()

    def heartbeat(self, owner: str):
        with self.lock:
            if self.owner == owner:
                self.last_seen = perf_counter()

    def check(self):
        if self.stop_event.is_set():
            raise Cancelled(self.stop_reason)
        if perf_counter()-self.last_seen > self.settings.heartbeat_timeout:
            raise Cancelled("Control page disconnected")

    def stop(self, reason="User stopped", owner: str | None = None):
        with self.lock:
            if owner is not None and self.owner is not None and owner != self.owner:
                raise ValueError("This page does not own the current run")
            if self.thread and self.thread.is_alive():
                self.stop_reason = reason
                self.status = "stopping"
                self.stop_event.set()
        return self.snapshot()

    def _run(self, request, max_seconds):
        status, error = "succeeded", None
        session = None
        input_owner = None
        watchdog_stop = Event()
        def watchdog():
            while not watchdog_stop.wait(.05):
                try:
                    self.check()
                except Cancelled as error:
                    # Control's independent lease/guard also releases held input.
                    self.stop(str(error))
                    return
        watchdog = Thread(target=watchdog, name="run-watchdog", daemon=True)
        watchdog.start()
        try:
            self.check()
            if request is not None:
                input_owner = InputOwnership(self.settings.state/'control.owner')
            session = self.session_factory(self.settings, self.record, self.check, control=request is not None)
            with self.lock:
                self.session = session
            session.start()
            if request:
                session.acquire_control()
            with self.lock:
                self.status = "running"
            self.record.event("running")
            if isinstance(request, NavigateRequest):
                self.record.event('task_stage', stage='teleport', portal_id=request.plan.origin.portal_id)
                self.travel.execute(TravelRequest(request.plan.origin.portal_id), session, self.record)
                self.record.event('task_stage', stage='navigate', plan_id=request.plan.id)
                self.task.execute(request, session, self.record)
            elif isinstance(request, CalibrationRequest):
                self.calibration.execute(request, session, self.record)
            elif isinstance(request, SupervisedRequest):
                self.supervised_task.execute(request, session, self.record, self.supervision)
            elif isinstance(request, TravelRequest):
                self.travel.execute(request, session, self.record)
            else:
                started = perf_counter()
                while perf_counter()-started < max_seconds:
                    self.check()
                    session.guard()
                    self.stop_event.wait(.05)
        except Cancelled as exc:
            status, error = "cancelled", str(exc)
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            watchdog_stop.set()
            watchdog.join(timeout=1)
            if self.supervision:
                self.supervision.update('finished')
            if session:
                try:
                    session.close()
                except Exception as exc:
                    status, error = "failed", (error + "; " if error else "") + f"Cleanup: {exc}"
            if input_owner:
                input_owner.close()
            try:
                self.record.finish(status, error)
            except Exception as exc:
                status, error = "failed", (error + "; " if error else "") + f"Recording: {exc}"
            with self.lock:
                self.status, self.error, self.session = status, error, None

    def close(self):
        self.stop("Application shutdown")
        thread = self.thread
        if thread:
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("Run failed to acknowledge application shutdown")
