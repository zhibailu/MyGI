"""One append-only timeline and frame source for a run and its replay."""
from __future__ import annotations
from dataclasses import asdict
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import re
import subprocess
from queue import Queue, Full, Empty
from threading import RLock, Thread, Event
from time import perf_counter
from uuid import uuid4

from mygi.files import write_json


class RunRecord:
    def __init__(self, root: Path, project: Path, kind: str, configuration: dict, *, parent_id=None, queue_size=256):
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10]
        self.path = root / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / 'inputs').mkdir()
        (self.path / 'outputs').mkdir()
        self.started = perf_counter()
        self.lock = RLock()
        self.sequence = 0
        self.closed = False
        self.error = None
        self.stopping = Event()
        self.queue = Queue(maxsize=queue_size)
        self.events = (self.path / "events.jsonl").open("x", encoding="utf-8", buffering=1)
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=project, capture_output=True, text=True)
        inputs = [p for directory in ("src", "config", "scenarios", "frontend/src", "tools")
                  for p in (project / directory).rglob("*")
                  if p.is_file() and not any(part in {'__pycache__','bin','obj'} for part in p.parts)]
        inputs.extend(project / name for name in ("pyproject.toml", "uv.lock", "frontend/package-lock.json"))
        hashes = {}
        blobs = root / '_inputs'
        blobs.mkdir(exist_ok=True)
        for p in sorted(set(inputs)):
            if not p.is_file(): continue
            content = p.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            hashes[p.relative_to(project).as_posix()] = digest
            destination = blobs / digest
            if not destination.exists():
                temporary = blobs / (digest+'.'+uuid4().hex+'.tmp')
                temporary.write_bytes(content)
                temporary.replace(destination)
        write_json(self.path/'inputs/source.json', hashes)
        write_json(self.path/'inputs/configuration.json', configuration)
        self.manifest = dict(schema=2, id=self.id, kind=kind, status="preparing", parent_id=parent_id,
                             started_at=datetime.now(timezone.utc).isoformat(),
                             code_revision=revision.stdout.strip(), working_tree_dirty=bool(dirty.stdout),
                             input_sha256=hashes,
                             configuration=configuration, replay_sends_input=False, outputs={},
                             evidence_complete=True, acceptance='unreviewed',
                             clock=dict(origin_monotonic=self.started, event_unit='seconds'))
        write_json(self.path / "manifest.json", self.manifest)
        self.worker = Thread(target=self._write, name='record-'+self.id, daemon=True)
        self.worker.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError('Recording unavailable: '+str(self.error)) from self.error

    def _enqueue(self, value):
        self.check()
        try:
            self.queue.put_nowait(value)
        except Full as error:
            self.error = RuntimeError('Record queue full; evidence cannot be retained')
            raise self.error from error

    def _write(self):
        while True:
            try:
                entry = self.queue.get(timeout=.1)
            except Empty:
                if self.stopping.is_set(): return
                continue
            try:
                event, filename, content = entry
                if filename is not None:
                    path = self.path/filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content() if callable(content) else content)
                self.events.write(json.dumps(event, ensure_ascii=False, allow_nan=False)+'\n')
            except Exception as error:
                self.error = self.error or error
            finally:
                self.queue.task_done()

    def output(self, name, value):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('Invalid output name')
        with self.lock:
            self.check()
            if self.closed: raise RuntimeError('Run record is closed')
            filename = 'outputs/'+name+'.json'
            write_json(self.path/filename, value)
            self.manifest['outputs'][name] = filename

    def event(self, kind: str, **payload):
        with self.lock:
            if self.closed:
                raise RuntimeError("Run record is closed")
            self.sequence += 1
            event = dict(sequence=self.sequence, t=perf_counter()-self.started, kind=kind, **payload)
            # Validate before enqueue so malformed domain events fail at their producer.
            json.dumps(event, allow_nan=False)
            self._enqueue((event, None, None))

    def frame(self, sequence: int, captured: float, jpeg: bytes):
        with self.lock:
            if self.closed:
                return
            filename = f"frames/{sequence:08d}.jpg"
            self.sequence += 1
            self._enqueue((dict(sequence=self.sequence, t=perf_counter()-self.started,
                                kind='frame', frame=sequence, captured=captured, media=filename), filename, jpeg))

    def finish(self, status: str, error: str | None = None):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.stopping.set()
        self.worker.join(timeout=15)
        if self.worker.is_alive():
            self.manifest.update(status='failed', evidence_complete=False, error='Record writer stalled')
            write_json(self.path/'manifest.json', self.manifest)
            raise RuntimeError('Record writer did not acknowledge shutdown')
        with self.lock:
            if self.error:
                status, error = 'failed', (error+'; ' if error else '')+'Recording: '+str(self.error)
                self.manifest['evidence_complete'] = False
            self.sequence += 1
            try:
                self.events.write(json.dumps(dict(sequence=self.sequence, t=perf_counter()-self.started,
                    kind='finished', status=status, error=error), ensure_ascii=False)+'\n')
            except Exception as write_error:
                self.error = self.error or write_error
                status, error = 'failed', str(self.error)
                self.manifest['evidence_complete'] = False
            self.manifest.update(status=status, error=error, elapsed=perf_counter()-self.started)
            write_json(self.path / "manifest.json", self.manifest)
            self.events.close()
            self.check()


class RunStore:
    def __init__(self, root: Path, *, legacy_roots=()):
        self.root = root
        self.roots = tuple(dict.fromkeys((root, *legacy_roots)))

    def directory(self, run_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Invalid run identifier")
        for root in self.roots:
            path = root/run_id
            if (path/'manifest.json').is_file(): return path
        raise FileNotFoundError(run_id)

    def list(self, *, kinds=None) -> list[dict]:
        records = {}
        for root in reversed(self.roots):
            for p in root.glob('*/manifest.json'):
                row = json.loads(p.read_text(encoding='utf-8'))
                if kinds is None or row['kind'] in kinds: records[row['id']] = row
        return sorted(records.values(), key=lambda row:row['id'], reverse=True)

    def timeline(self, run_id: str) -> list[dict]:
        path = self.directory(run_id) / "events.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        events = []
        for index, line in enumerate(lines):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines)-1:
                    raise
                # A process interruption may leave only the last line incomplete.
        return events
