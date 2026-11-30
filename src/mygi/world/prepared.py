"""Spatial queries over complete original objects; independent of movement abilities."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from .geometry import GeometryRegion, TriangleScene
from .heightfield import HeightAtlas
from .collision_policy import physical_collider


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def intersecting_faces(vertices, faces, bounds):
    """Retain whole intersecting triangles, including those crossing a block edge."""
    triangles = vertices[faces]
    keep = np.all((triangles.max(axis=1) >= bounds[0]) &
                  (triangles.min(axis=1) <= bounds[1]), axis=1)
    selected = faces[keep]
    indices, inverse = np.unique(selected, return_inverse=True)
    return vertices[indices], inverse.reshape(-1, 3)


class PreparedWorld:
    def __init__(self, resources, packages):
        self.objects = []
        self.sources = []
        for package in packages:
            directory = Path(package['directory'])
            document = json.loads((directory/'scene.json').read_text(encoding='utf-8'))
            if document['geometry_sha256'] != package['geometry_sha256']:
                raise ValueError('Source geometry package identity changed')
            table = directory/document['object_table']['file']
            if digest(table) != document['object_table']['sha256']:
                raise ValueError('Source object table changed')
            self.sources.append(str(directory/'scene.json'))
            for obj in json.loads(table.read_text(encoding='utf-8'))['objects']:
                if obj['layer'] == 'collision' and physical_collider(obj):
                    mesh = document['meshes'][obj['mesh']]
                    self.objects.append((directory/mesh['file'], mesh['sha256'], obj))
        self.bounds = np.asarray([obj['bounds'] for _,_,obj in self.objects]).reshape(-1,2,3)
        self.heights = HeightAtlas.load(resources/'world-heightfields')
        self.terrain = TriangleScene(resources/'geometry/terrain-collision')

    @staticmethod
    @lru_cache(maxsize=128)
    def mesh(path, expected):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('Original mesh changed: '+str(path))
        magic, nv, nf = struct.unpack_from('<iii', raw)
        if magic != 0x314E4947 or min(nv,nf) <= 0 or len(raw) != 12+12*(nv+nf):
            raise ValueError('Invalid source geometry layout')
        vertices = np.frombuffer(raw, '<f4', nv*3, 12).reshape(-1,3)
        faces = np.frombuffer(raw, '<u4', nf*3, 12+nv*12).reshape(-1,3)
        if not np.isfinite(vertices).all() or faces.max() >= nv:
            raise ValueError('Invalid source geometry values')
        return vertices, faces

    def region(self, bounds):
        bounds = np.asarray(bounds, dtype=float)
        terrain = self.heights.region(bounds)
        collision = self.terrain.region(bounds)
        vertices = [terrain.vertices,collision.vertices]
        faces = [terrain.faces,collision.faces+len(terrain.vertices)]
        offset = len(terrain.vertices)+len(collision.vertices)
        selected = np.flatnonzero(np.all((self.bounds[:,1] >= bounds[0]) &
                                        (self.bounds[:,0] <= bounds[1]), axis=1))
        for index in selected:
            path, expected, obj = self.objects[index]
            points, triangles = self.mesh(path,expected)
            matrix = np.asarray(obj['matrix'], dtype=float)
            if matrix.shape != (4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1]):
                raise ValueError('Invalid source object transform')
            determinant = np.linalg.det(matrix[:3,:3])
            if abs(determinant) < 1e-10:
                raise ValueError('Singular source object transform')
            points = points@matrix[:3,:3].T+matrix[:3,3]
            if determinant < 0:
                triangles = triangles[:,::-1]
            points, triangles = intersecting_faces(points,triangles,bounds)
            vertices.append(points)
            faces.append(triangles+offset)
            offset += len(points)
        points=np.concatenate(vertices)
        if len(points):
            bounds=bounds.copy()
            bounds[0,1]=float(points[:,1].min())-.1
            bounds[1,1]=float(points[:,1].max())+3.
        return GeometryRegion(points,np.concatenate(faces),bounds,
            'original_scene_collision_and_native_terrain',tuple(self.sources)+tuple(terrain.sources)+tuple(collision.sources),
            'explicit_candidate_snapshot')
