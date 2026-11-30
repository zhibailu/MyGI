"""Local geometric pose checks, independent of route connectivity and resources.

This is a deliberately approximate female-traveler template, not a replica of
the game's compound colliders. Input surface permissions belong to source data.
"""
from dataclasses import dataclass
import math
import hashlib
import json
from pathlib import Path
import tomllib
from .surface_tags import SurfacePermissions

import numpy as np


@dataclass(frozen=True)
class HoldingBody:
    height: float
    radius: float
    stand_slope: float
    climb_overhang: float
    swim_height_ratio: float
    stop_swim_height_ratio: float

    def __post_init__(self):
        if not (math.isfinite(self.height) and math.isfinite(self.radius) and
                self.radius > 0 and self.height > 2*self.radius):
            raise ValueError('Expected a positive nondegenerate capsule')
        if not (0 <= self.stand_slope < self.climb_overhang <= 180 and
                0 < self.stop_swim_height_ratio <= self.swim_height_ratio < 1):
            raise ValueError('Invalid holding angles or water ratios')


@dataclass(frozen=True)
class HoldingModel:
    body: HoldingBody
    permissions: SurfacePermissions
    source_identity: str

    @classmethod
    def load(cls, project: Path):
        policy = tomllib.loads((project/'config/holding-surfaces.toml').read_text(encoding='utf-8'))
        raw = (project/policy['source']).read_bytes()
        facts = json.loads(raw.decode('utf-8'))
        if facts['schema'] != 1:raise ValueError('Unsupported holding source schema')
        body = HoldingBody(**(facts['body'] | policy.get('body', {})))
        permissions = SurfacePermissions(frozenset(facts['climb_permission']['tags']))
        return cls(body, permissions, hashlib.sha256(raw).hexdigest())


def surface_pose(point, normal, body, *, climbable=None):
    """Return (mode, root) or an explicit reason; never infer permission by name.

    Contact is at the supplied point on the finite source triangle. On tilted
    walls the normal selects the bottom or top hemisphere of the upright
    capsule. On exactly vertical walls the point contacts the axis midpoint.
    Full mesh clearance follows; no source faces are exempted.
    No footprint erosion or distance-from-edge rule is applied.
    """
    p = np.asarray(point, dtype=float)
    n = np.asarray(normal, dtype=float)
    n = n/np.linalg.norm(n)
    angle = math.degrees(math.acos(float(np.clip(n[1], -1, 1))))
    if angle <= body.stand_slope:
        return 'stand', pose_roots(p,n,body,True)
    if angle > body.climb_overhang:
        return 'orientation', None
    if climbable is not True:
        return ('not_climbable' if climbable is False else 'unknown_attribute'), None
    return 'climb', pose_roots(p,n,body,False)


def pose_roots(points, normals, body, standing):
    """Shared capsule placement on classified, unit-normal surface contacts."""
    normals=np.asarray(normals,float)
    height=np.where(standing,body.radius,np.where(normals[...,1]>0,body.radius,
                    np.where(normals[...,1]<0,body.height-body.radius,body.height/2)))
    roots=np.asarray(points,float)+normals*body.radius
    roots[...,1]-=height
    return roots


def body_clear(scene, root, body):
    up = np.array([0., 1., 0.])
    return scene.capsules_clear([root+up*body.radius],
        [root+up*(body.height-body.radius)], body.radius, tolerance=1e-6)


def triangle_samples(triangle, spacing):
    """Barycentric samples; spacing is display resolution, not body clearance."""
    a, b, c = triangle
    steps = max(1, math.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-a),
                                 np.linalg.norm(c-b))/spacing))
    for i in range(steps+1):
        for j in range(steps+1-i):
            yield a+(b-a)*(i/steps)+(c-a)*(j/steps)
