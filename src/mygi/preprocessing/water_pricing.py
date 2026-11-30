"""Decode the water geometry layout into the shared phase-cost contract.

Geometry caches have their own column layout. This boundary only maps columns;
all speed, time and resource rules live in pricing.py.
"""
import numpy as np
from . import pricing


def canonical(geometry):
    source = geometry['metrics']
    if np.any(source[:,2]):
        raise ValueError('Retired water motion in geometry; select supported action layers')
    metrics = np.zeros((len(source),6),dtype=float)
    metrics[:,0] = source[:,0]
    metrics[:,pricing.SWIM] = source[:,1]
    if source.shape[1]>3:metrics[:,4] = source[:,3]
    return dict(geometry,metrics=metrics)


def dependencies(geometry, timing, models):
    return pricing.dependencies(canonical(geometry),timing,models)


def price(geometry, timing, models):
    return pricing.price(canonical(geometry),timing,models)
