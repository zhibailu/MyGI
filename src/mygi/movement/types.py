"""Pure action contracts; no planner, game session or storage imports."""
from dataclasses import dataclass, field
from typing import Literal

Vec3 = tuple[float, float, float]
Mode = Literal['walk', 'climb', 'drop', 'glide']
MODES = ('walk', 'climb', 'drop', 'glide')


@dataclass(frozen=True)
class Actor:
    id: str = 'traveler-slot-1'
    name: str = '主角（旅行者）'
    party_slot: int = 1
    calibrated: bool = False


@dataclass(frozen=True)
class ActionPhase:
    kind: str
    points: tuple[Vec3, ...]
    keys: tuple[str, ...] = ('W',)
    normals: tuple[Vec3, ...] = ()
    # One command per trajectory edge; empty means the phase's constant keys.
    inputs: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class ActionSegment:
    mode: Mode
    points: tuple[Vec3, ...]
    corners: tuple[Vec3, ...]
    length: float
    conditions: tuple[str, ...] = ()
    requirements: dict[str, float] = field(default_factory=dict)
    geometry_basis: str = 'same_scene_collision_and_native_terrain'
    phases: tuple[ActionPhase, ...] = ()

    @classmethod
    def from_document(cls, document):
        row = dict(document)
        for key in ('points', 'corners'):
            row[key] = tuple(map(tuple, row[key]))
        row['conditions'] = tuple(row.get('conditions', ()))
        # v6 cached contacts explicitly generated W-only ascents.
        row['phases'] = tuple(ActionPhase(p['kind'], tuple(map(tuple, p['points'])),
            tuple(p.get('keys', ('W',))), tuple(map(tuple, p.get('normals', ()))),
            tuple(map(tuple, p.get('inputs', ()))))
            for p in row.get('phases', ()))
        return cls(**row)
