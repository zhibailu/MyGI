"""Compass convention shared by perception and movement: +X=0, -Z=90."""
from math import atan2, degrees


def bearing(a, b) -> float:
    return degrees(atan2(-(b[1]-a[1]),b[0]-a[0])) % 360


def angle_delta(a: float,b: float) -> float:
    return (a-b+180) % 360-180
