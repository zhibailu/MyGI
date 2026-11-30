"""Bounded, serialized JSON exchanges with the native navigation tool."""
from collections import deque
import json
from queue import Queue, Empty, Full
import subprocess
from threading import Thread, RLock


class JsonProcess:
    def __init__(self, command: list[str], timeout: float = 10):
        self.timeout = timeout
        self.lock = RLock()
        self.lines: Queue[str | None] = Queue(maxsize=8)
        self.errors = deque(maxlen=32)
        self.closed = False
        self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        self.stdout_worker = Thread(target=self._stdout, name="navigation-json", daemon=True)
        self.stderr_worker = Thread(target=self._stderr, name="navigation-stderr", daemon=True)
        self.stdout_worker.start()
        self.stderr_worker.start()

    def _stdout(self):
        try:
            for line in self.child.stdout:
                if not self._enqueue(line):
                    return
        finally:
            self._enqueue(None)

    def _enqueue(self, line):
        while not self.closed:
            try:
                self.lines.put(line, timeout=.1)
                return True
            except Full:
                continue
        return False

    def _stderr(self):
        for line in self.child.stderr:
            self.errors.append(line.rstrip())

    def read(self) -> dict:
        try:
            line = self.lines.get(timeout=self.timeout)
        except Empty:
            self.close()
            raise TimeoutError("Navigation tool did not respond; process terminated") from None
        if line is None:
            raise RuntimeError("Navigation tool stopped: " + "\n".join(self.errors))
        response = json.loads(line)
        if "error" in response:
            raise ValueError(response["error"])
        return response

    def request(self, value: dict) -> dict:
        with self.lock:
            if self.closed:
                raise RuntimeError("Navigation tool is closed")
            self.child.stdin.write(json.dumps(value, allow_nan=False) + "\n")
            self.child.stdin.flush()
            return self.read()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.child.terminate()
            try:
                self.child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=2)
            self.stdout_worker.join(timeout=1)
            self.stderr_worker.join(timeout=1)
            for stream in (self.child.stdin, self.child.stdout, self.child.stderr):
                stream.close()
