"""Forward steady-glide model with explicit, sourced motion parameters.

This model starts after deployment. Ground departure, deployment and turning
need their own evidenced transitions; no default speed or angle is fabricated.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .types import ActionPhase, ActionSegment


def validate_phases(segment, mode):
    """Ground attachment surrounds one uninterrupted, forward air action."""
    phases = segment.phases
    kinds = [p.kind for p in phases]
    if kinds and kinds[0] == 'depart':
        kinds.pop(0)
    if kinds and kinds[-1] == 'land':
        kinds.pop()
    valid = (['glide'], ['glide', 'attack_descent']) if mode == 'glide' else (['attack_descent'],)
    if kinds not in valid:
        raise ValueError('Unsupported flight phase order')
    if any(not p.points for p in phases):
        raise ValueError('Empty flight phase')
    if phases[0].points[0] != segment.points[0] or phases[-1].points[-1] != segment.points[-1]:
        raise ValueError('Flight phases disagree with endpoints')
    if any(a.points[-1] != b.points[0] for a, b in zip(phases, phases[1:])):
        raise ValueError('Disconnected flight phases')


def vertical_descent(scene, position, floor_y):
    """Attack descent to the first collision; coverage supplies the lower bound."""
    start = np.asarray(position, float)
    end = start.copy()
    end[1] = floor_y
    if end[1] >= start[1]:
        return None
    hits = scene.segments([start], [end])[0]
    if not hits:
        return None
    hit = hits[0]
    # An underside or vertical face is a collision, never a floor to pass through.
    if hit.normal[1] <= 0:
        return None
    points = (tuple(start), tuple(hit.position))
    return ActionSegment('drop', points, points, start[1]-hit.position[1],
        ('Attack descent geometry; landing damage is outside route planning',),
        phases=(ActionPhase('attack_descent', points, ('MOUSE_LEFT',)),))


@dataclass(frozen=True)
class GlideDynamics:
    horizontal_speed: float
    descent_speed: float
    stamina_per_second: float
    evidence: tuple[str,...]

    def __post_init__(self):
        if not self.evidence or not all(self.evidence):raise ValueError('Glide parameters need evidence')
        if not all(isfinite(v) and v>0 for v in (self.horizontal_speed,self.descent_speed,self.stamina_per_second)):
            raise ValueError('Positive finite glide parameters required')

    def velocity(self, direction):
        """Steady forward velocity, also used by batched map preparation."""
        heading = np.asarray(direction, float)
        heading = heading / np.linalg.norm(heading, axis=-1, keepdims=True)
        return np.stack((heading[..., 0]*self.horizontal_speed,
                         np.full(heading.shape[:-1], -self.descent_speed),
                         heading[..., 1]*self.horizontal_speed), axis=-1)

    def trajectory(self,scene,position,direction,stamina):
        """First surface intersection or resource exhaustion, never a chosen goal."""
        p=np.asarray(position,float);heading=np.asarray(direction,float)
        if p.shape!=(3,) or heading.shape!=(2,) or not np.isfinite([*p,*heading,stamina]).all() or stamina<=0:
            raise ValueError('Finite flight state required')
        norm=np.linalg.norm(heading)
        if norm==0:raise ValueError('Gliding needs a heading')
        heading=heading/norm
        velocity=self.velocity(heading)
        end=p+velocity*(stamina/self.stamina_per_second)
        hits=scene.segments([p],[end])[0]
        if not hits:return None
        # Segment hits are ordered by distance; the first contact ends flight,
        # even when it is a wall and cannot become an accepted ground landing.
        hit=hits[0];landing=np.asarray(hit.position)
        duration=float(np.linalg.norm(landing-p)/np.linalg.norm(velocity))
        points=(tuple(p),tuple(landing))
        return ActionSegment('glide',points,points,float(np.linalg.norm(landing-p)),
            ('steady deployed flight; departure and deployment require independent validation',),
            dict(duration=duration,stamina_required=duration*self.stamina_per_second,
                 horizontal_speed=self.horizontal_speed,descent_speed=self.descent_speed),
            phases=(ActionPhase('glide', points),))

    def attack_descent(self, scene, position, target_xz, stamina, floor_y):
        """Forward glide to XZ, then descend onto the *first* surface below.

        README's planning primitive cancels glide with an attack. The bend's Y
        follows this model's velocity; it is never chosen to fit the target Y.
        floor_y is the loaded collision model's lower bound, not an ability
        limit. This returns collision geometry; the caller must still validate
        support, water/exclusions and the full body sweep before accepting it.
        No attack damage, animation time or safe fall height is asserted here.
        """
        p = np.asarray(position, float)
        target = np.asarray(target_xz, float)
        if (p.shape != (3,) or target.shape != (2,) or
                not np.isfinite([*p, *target, stamina, floor_y]).all() or stamina <= 0):
            raise ValueError('Finite flight state and collision coverage required')
        delta = target-p[[0, 2]]
        distance = float(np.linalg.norm(delta))
        if distance == 0:
            return None
        duration = distance/self.horizontal_speed
        if duration*self.stamina_per_second > stamina:
            return None
        bend = np.array([target[0], p[1]-duration*self.descent_speed, target[1]])
        if bend[1] <= floor_y:
            return None
        # Natural contact ends this flight before the attack branch can occur.
        if scene.segments([p], [bend])[0]:
            return None
        descent = vertical_descent(scene, bend, floor_y)
        if descent is None:
            return None
        landing = np.asarray(descent.points[-1])
        points = tuple(map(tuple, (p, bend, landing)))
        return ActionSegment('glide', points, points,
            float(np.linalg.norm(bend-p)+np.linalg.norm(landing-bend)),
            ('deployed flight; ground departure requires independent validation',),
            dict(duration=duration, stamina_required=duration*self.stamina_per_second,
                 horizontal_speed=self.horizontal_speed, descent_speed=self.descent_speed),
            phases=(ActionPhase('glide', points[:2]),
                    ActionPhase('attack_descent', points[1:], ('MOUSE_LEFT',))))
