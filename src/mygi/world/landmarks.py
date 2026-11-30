"""Travel choices from world coordinates, without recorded movement routes."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Teleport:
    id: int
    name: str
    country: str
    kind: str
    x: float
    z: float
    arrival_x: float
    arrival_z: float
    arrival_y: float | None = None
    areas: tuple[str, ...] = ()


def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def load_teleports(path: Path) -> list[Teleport]:
    data = json.loads(path.read_text(encoding='utf-8'))
    return [Teleport(p['id'], p['name'], p['country'], p['type'], p['position'][0], p['position'][2],
                     p.get('tranPosition', p['position'])[0], p.get('tranPosition', p['position'])[2],
                     p['tranPosition'][1] if 'tranPosition' in p else None, tuple(p.get('areas', ())))
            for scene in data['data'] if scene['mapName'] == 'Teyvat' for p in scene['points']
            if p['type'] in {'Goddess', 'TeleportWaypoint', 'OneTimeDomain',
                             'BlessDomain', 'MasteryDomain', 'ForgeryDomain', 'TrounceDomain'}]


def choose_next(current: tuple[float, float], points: list[dict], teleports: list[Teleport],
                unavailable: set[int], speed: float = 2.5, teleport_seconds: float = 18):
    """Compare walking with teleport startup + walking from its actual arrival."""
    choices = []
    for point in points:
        target = point['x'], point['z']
        walk_cost = distance(current, target)/speed
        eligible = [p for p in teleports if p.id not in unavailable and p.country == point['area_name']]
        portal = min(eligible, key=lambda p: distance((p.arrival_x, p.arrival_z), target)) if eligible else None
        portal_cost = (teleport_seconds+distance((portal.arrival_x, portal.arrival_z), target)/speed) if portal else math.inf
        # A small margin avoids teleporting for a negligible theoretical saving.
        selected = portal if portal_cost+5 < walk_cost else None
        choices.append((portal_cost if selected else walk_cost, point['id'], point, selected))
    _, _, point, portal = min(choices, key=lambda value: (value[0], value[1]))
    return point, portal
