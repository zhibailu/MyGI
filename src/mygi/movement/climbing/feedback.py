"""Compare observed wall response with the same WASD contact-plane model.

Minimap XZ and visual flow are evidence; neither measures altitude. Vertical
wall travel can remain entirely invisible in XZ and must stay unresolved.
"""
from dataclasses import dataclass
import numpy as np

from .model import wall_direction


@dataclass(frozen=True)
class WallResponse:
    frame: int
    keys: tuple[str, ...]
    actual_xz: tuple[float, float]
    observed_delta_xz: tuple[float, float]
    predicted_direction: tuple[float, float, float]
    modeled_normal: tuple[float, float, float]
    surface_sample: int
    corridor_residual: float
    response: str
    position_tolerance: float
    y_measured: bool = False


class WallFeedback:
    def __init__(self, phase):
        if not phase.normals or len(phase.normals) != len(phase.points):
            raise ValueError('Wall feedback requires collision-face normals for every sample')
        self.phase = phase
        self.points = np.asarray(phase.points)[:, [0, 2]]
        self.anchor = None
        self.keys = ()
        self.last_frame = -1
        self.directions = {}

    def observe(self, xz, frame, *, keys, moving, position_tolerance):
        if frame <= self.last_frame:
            return None
        self.last_frame = frame
        xz = np.asarray(xz, float)
        if self.anchor is None or self.keys != keys:
            self.anchor, self.keys = xz.copy(), keys
        delta = xz-self.anchor
        if len(self.points) == 1:
            distances = np.linalg.norm(xz-self.points, axis=1)
        else:
            edges = self.points[1:]-self.points[:-1]
            t = np.clip(np.sum((xz-self.points[:-1])*edges, axis=1)/
                        np.maximum(np.sum(edges*edges, axis=1), 1e-12), 0., 1.)
            distances = np.linalg.norm(xz-(self.points[:-1]+t[:, None]*edges), axis=1)
        index = int(np.argmin(distances))
        if keys not in self.directions:
            self.directions[keys] = np.array([wall_direction(keys, n) for n in self.phase.normals])
        directions = self.directions[keys]
        direction = directions[index]
        horizontal = directions[:, [0, 2]]
        horizontal_lengths = np.linalg.norm(horizontal, axis=1)
        residual = float(distances[index])
        response = 'visual_unavailable' if moving is None else 'moving' if moving else 'stationary'
        if not keys:
            response = 'no_wall_input'
        elif residual > position_tolerance:
            response = 'outside_modeled_corridor'
        elif np.linalg.norm(delta) > 2*position_tolerance:
            # Two observed endpoints each carry the caller's position tolerance.
            # Curving walls may change W's XZ direction: reject only if NONE of
            # the modeled contact directions can explain the observed movement.
            if moving is False:
                response = 'localization_visual_conflict'
            elif moving is True and np.all(horizontal @ delta < -2*position_tolerance*horizontal_lengths):
                response = 'opposite_to_wall_input'
            self.anchor = xz.copy()
        elif np.linalg.norm(direction[[0, 2]]) < 1e-6 and moving:
            response = 'moving_height_unmeasured'
        return WallResponse(frame, keys, tuple(xz), tuple(delta), tuple(direction),
                            self.phase.normals[index], index, residual, response, position_tolerance)
