"""Query transformed render geometry; never substitutes a surface for avatar Y."""
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh



@dataclass(frozen=True)
class Surface:
    y: float
    normal_y: float
    triangle: int


class SurfaceMap:
    def __init__(self, path: Path):
        self.scene = trimesh.load_scene(path, process=False, skip_materials=True)
        # Scene flattening applies every instance's complete parent transform.
        self.mesh = self.scene.to_mesh()
        self.origin_y = float(self.mesh.bounds[1, 1]+10)

    def columns(self, xz: np.ndarray) -> list[list[Surface]]:
        xz = np.asarray(xz, dtype=float).reshape(-1, 2)
        origins = np.column_stack((xz[:, 0], np.full(len(xz), self.origin_y), xz[:, 1]))
        hits, rays, triangles = self.mesh.ray.intersects_location(
            origins, np.tile([0., -1., 0.], (len(origins), 1)), multiple_hits=True)
        columns = [[] for _ in origins]
        for hit, ray, triangle in zip(hits, rays, triangles):
            columns[ray].append(Surface(float(hit[1]), float(self.mesh.face_normals[triangle, 1]), int(triangle)))
        for column in columns:
            column.sort(key=lambda surface: surface.y)
        return columns


def separated_heights(column, tolerance=.25):
    """Thin coplanar/near-duplicate render skins, retaining multiple levels."""
    heights = []
    for surface in column:
        if abs(surface.normal_y) >= np.cos(np.deg2rad(45)):
            if not heights or surface.y-heights[-1] > tolerance:
                heights.append(surface.y)
    return heights
