"""Shared swept-body and exclusion queries on source geometry."""
import math
import numpy as np


def swept_body_clear(scene, points, radius, height, *, step=.16):
    """Conservative linear sweep with adaptive sampling near obstacles.

    Every intermediate upright capsule lies inside one inflated sample. Failure
    of an inflated sample is inconclusive: refine before rejecting a narrow but
    clear passage. Actual sampled overlap rejects immediately. The final 1cm
    spacing retains at most 5mm uncertainty, conservatively treated as blocked.
    A small
    foot clearance avoids treating contact with its support floor as penetration;
    this offset is exposed as a geometry tolerance, not a game motion parameter.
    Source collision checks also reject bodies enclosed by a closed collider;
    navmesh support alone cannot establish an exterior standing position.
    """
    points = np.asarray(points, float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or
            not np.isfinite(points).all() or not 0 < step <= .2 or
            not 0 < radius < height/2):
        raise ValueError('Invalid body sweep')
    while True:
        samples = []
        for a, b in zip(points, points[1:]):
            n = max(1, math.ceil(float(np.linalg.norm(b-a))/step))
            samples.append(a+(b-a)*np.linspace(0, 1, n+1)[:,None])
        bottom = np.concatenate(samples); top = bottom.copy()
        bottom[:, 1] += radius+.12
        top[:, 1] += height-radius+.12
        if scene.capsules_clear(bottom, top, radius+step/2):
            return True
        if step <= .01 or not scene.capsules_clear(bottom, top, radius):
            return False
        step = max(.01, step/4)


def excluded_path(points, exclusions, radius, height):
    """Reject any swept-body AABB overlapping a known unavailable volume."""
    if not exclusions:return False
    points=np.asarray(points)
    low=np.minimum(points[:-1],points[1:])-[radius,0,radius]
    high=np.maximum(points[:-1],points[1:])+[radius,height+.12,radius]
    for row in exclusions:
        lo,hi=np.asarray(row['bounds'])
        if np.any(np.all(high>=lo,axis=1)&np.all(low<=hi,axis=1)):
            return True
    return False
