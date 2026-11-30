"""Bounded F interaction: an input attempt and a confirmed pickup are distinct."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import msvcrt
from pathlib import Path
from time import perf_counter

from mygi.files import write_json
from mygi.perception.prompt import receipt_quantity


class PickupBudget:
    """A named test's press allowance survives restarts, including crashes.

    Reservation is durable BEFORE input. Unknown outcomes consume allowance.
    Sessions never auto-reset on a guessed resource refresh schedule.
    """

    def __init__(self, path: Path, session: str, limit: int, point_ids):
        if not session or limit < 1 or not point_ids:
            raise ValueError("Real pickup requires a named, bounded target scope")
        self.path, self.session = path, session
        self.limit, self.scope = limit, sorted(point_ids)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            data = self._load()
            previous = data.setdefault(
                session, dict(limit=limit, point_ids=self.scope, attempts=[])
            )
            if previous["limit"] != limit or previous["point_ids"] != self.scope:
                raise ValueError(
                    "Existing pickup session has a different limit or target scope"
                )
            write_json(path, data)

    @contextmanager
    def _locked(self):
        with self.path.with_suffix(".lock").open("a+b") as lock:
            lock.seek(0)
            if not lock.read(1):
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

    def _load(self):
        return (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.exists()
            else {}
        )

    @property
    def remaining(self):
        with self._locked():
            session = self._load()[self.session]
            return max(0, session["limit"] - len(session["attempts"]))

    def reserve(self, context):
        with self._locked():
            data = self._load()
            session = data[self.session]
            if len(session["attempts"]) >= session["limit"]:
                return None
            attempt = len(session["attempts"]) + 1
            session["attempts"].append(
                dict(
                    attempt=attempt,
                    status="reserved_before_input",
                    time=datetime.now(timezone.utc).isoformat(),
                    context=context,
                )
            )
            write_json(self.path, data)
            return attempt

    def finish(self, attempt, result):
        with self._locked():
            data = self._load()
            record = data[self.session]["attempts"][attempt - 1]
            record.update(result)
            write_json(self.path, data)


@dataclass(frozen=True)
class PickupResult:
    status: str
    attempted: bool = False
    quantity: int | None = None
    evidence: str | None = None
    attempt: int | None = None


class PickupExecutor:
    """Caller owns movement and target association; this owns one F transaction."""

    def __init__(
        self,
        capture,
        prompt,
        keyboard,
        guard,
        wait,
        *,
        budget=None,
        ocr=None,
        save=lambda name, image: None,
    ):
        self.capture, self.prompt, self.keyboard = capture, prompt, keyboard
        self.guard, self.wait, self.budget, self.ocr, self.save = (
            guard,
            wait,
            budget,
            ocr,
            save,
        )

    def execute(self, context):
        self.guard()
        if self.keyboard.held:
            raise RuntimeError(
                "F interaction requires positioning input to be released"
            )
        before = self.capture()
        if self.prompt.find(before) is None:
            return PickupResult("prompt_lost")
        if self.budget is None:
            self.save("contact", before)
            return PickupResult("simulated_reached", evidence="target F; no real input")
        if self.budget.remaining == 0:
            return PickupResult("budget_exhausted")
        if self.ocr is None:
            raise ValueError("Real pickup requires fresh receipt recognition")
        # Existing receipts may remain while the next flower is collected.
        # Only an increase (or a new receipt after clearing) is fresh evidence;
        # the independent interaction-list reduction also confirms removal.
        receipt_baseline = sum(
            receipt_quantity([line]) or 0 for line in self.ocr.receipt(before)
        )
        count_before = len(self.prompt.labels(before))
        self.save("before", before)
        self.guard()
        attempt = self.budget.reserve(context)
        if attempt is None:
            return PickupResult("budget_exhausted")
        try:
            self.guard()
            self.keyboard.hold("F", 80)
            until, changed_since = perf_counter() + 2.5, None
            after = before
            result = PickupResult("unconfirmed", attempted=True, attempt=attempt)
            while perf_counter() < until:
                self.guard()
                self.wait(0.1)
                after = self.capture()
                quantity = sum(
                    receipt_quantity([line]) or 0 for line in self.ocr.receipt(after)
                )
                if quantity > receipt_baseline:
                    result = PickupResult(
                        "pickup_confirmed",
                        True,
                        quantity - receipt_baseline,
                        "fresh item receipt",
                        attempt,
                    )
                    break
                receipt_baseline = min(receipt_baseline, quantity)
                # Same-name prompts may persist after collecting one neighbour.
                # A sustained reduction is evidence; a single missed UI frame is not.
                reduced = len(self.prompt.labels(after)) < count_before
                changed_since = (changed_since or perf_counter()) if reduced else None
                if changed_since is not None and perf_counter() - changed_since >= 0.35:
                    result = PickupResult(
                        "pickup_confirmed",
                        True,
                        None,
                        "stable target interaction-list reduction",
                        attempt,
                    )
                    break
            self.save("after", after)
            self.budget.finish(attempt, asdict(result))
            return result
        except BaseException:
            self.budget.finish(attempt, dict(status="interrupted_or_input_failed"))
            raise
