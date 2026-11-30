"""One round's business targets, interactions and committed completions."""

from dataclasses import asdict
from pathlib import Path

from mygi.files import write_json


class PointLedger:
    def __init__(self, path: Path, points):
        if not points or len({p["id"] for p in points}) != len(points):
            raise ValueError("Resource point set is empty or IDs duplicated")
        self.path = path
        self._points = {p["id"]: dict(p) for p in points}
        self._states = {p["id"]: "pending" for p in points}
        self._outcomes = {}
        self._records = {}
        self.interactions = []

    def interaction(self, result, *, target_id, position, evidence):
        record = dict(
            event_id=len(self.interactions) + 1,
            target_id=target_id,
            standing_xz=[position.x, position.z],
            evidence_file=evidence,
            **asdict(result),
        )
        updated = [*self.interactions, record]
        self._persist(self._states, self._outcomes, self._records, interactions=updated)
        self.interactions = updated
        return record

    @property
    def points(self):
        return tuple(self._points)

    def is_running(self, point_id):
        return self._states.get(point_id) == "running"

    @property
    def pending(self):
        return [
            p.copy()
            for key, p in self._points.items()
            if self._states[key] == "pending"
        ]

    @property
    def outcomes(self):
        return list(self._outcomes.values())

    @property
    def records(self):
        return list(self._records.values())

    def begin(self, point_id):
        if self._states[point_id] != "pending":
            raise ValueError("Point is not pending")
        states = {**self._states, point_id: "running"}
        self._persist(states, self._outcomes, self._records)
        self._states = states

    def defer(self, point_id):
        if not self.is_running(point_id):
            raise ValueError(
                "Only a running target can yield to an encountered neighbour"
            )
        states = {**self._states, point_id: "pending"}
        self._persist(states, self._outcomes, self._records)
        self._states = states

    def finish(
        self,
        point_id,
        outcome,
        *,
        track=None,
        position=None,
        prompt=None,
        evidence=None,
    ):
        if self._states[point_id] != "running":
            raise ValueError("Point is not running or was already committed")
        record = None
        completed = outcome["status"] in ("simulated_reached", "pickup_confirmed")
        if completed:
            if (
                (track is not None and track.done)
                or not prompt
                or position is None
                or evidence is None
            ):
                raise ValueError(
                    "Completion requires target F, position and independent evidence"
                )
            record = dict(
                plant_id=track.id if track else None,
                point_id=point_id,
                standing_xz=[position.x, position.z],
                criterion="target F contact"
                if outcome["status"] == "simulated_reached"
                else "confirmed pickup feedback",
                flower_prompt=prompt,
                evidence=evidence,
                real_pickup=outcome["status"] == "pickup_confirmed",
            )
            if track is not None:
                record.update(
                    estimated_plant_xz=track.world.tolist()
                    if track.world is not None
                    else None,
                    box=asdict(track.box),
                    visual_hits=track.hits,
                )
            if outcome["status"] == "pickup_confirmed" and not any(
                item["target_id"] == point_id and item["status"] == "pickup_confirmed"
                for item in self.interactions
            ):
                raise ValueError(
                    "Real completion requires a committed confirmed interaction"
                )
        states = {**self._states, point_id: "completed" if completed else "failed"}
        outcomes = {**self._outcomes, point_id: {**outcome, "visit": record}}
        records = (
            self._records if record is None else {**self._records, point_id: record}
        )
        # Disk commit precedes in-memory consumption and visual-track masking.
        self._persist(states, outcomes, records)
        self._states, self._outcomes, self._records = states, outcomes, records
        return record

    def _persist(self, states, outcomes, records, *, interactions=None):
        write_json(
            self.path,
            dict(
                scope="this round; exact input target IDs",
                simulated_count=sum(not r["real_pickup"] for r in records.values()),
                confirmed_points=sum(r["real_pickup"] for r in records.values()),
                interactions=self.interactions
                if interactions is None
                else interactions,
                states=states,
                outcomes=list(outcomes.values()),
                records=list(records.values()),
            ),
        )
