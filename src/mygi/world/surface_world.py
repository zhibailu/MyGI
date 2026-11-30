"""Current physical world snapshot for surface-based motion preprocessing."""
from pathlib import Path
import json
import numpy as np
import trimesh

from .collision_policy import physical_collider
from .geometry import TriangleScene
from .prepared import PreparedWorld
from .regions import RegionalScenes, document
from .surface_tags import ColliderTagTable
from .water import load_water_exports
from .provenance import source_path


def load_surface_world(settings, selection):
    regions = RegionalScenes(settings)
    doc, objects, assets, ref = regions.display_window('mondstadt', selection)
    facts = json.loads((settings.data/'reference/collider-surface-tags.json').read_text(encoding='utf-8'))
    tables = {tuple(row['component']): ColliderTagTable(**{k:v for k,v in row.items() if k!='component'})
              for row in facts['colliders']}
    terrain = {r['source']: tables[tuple(r['component'])] for r in facts['terrain_sources']}
    vertices, faces, tags, pieces = [], [], [], []
    offset = 0
    bounds = np.asarray(doc['bounds'])
    for obj in objects:
        if not physical_collider(obj) or 'WaterPlane' in obj['name']:
            continue
        v, f = PreparedWorld.mesh(*assets[obj['mesh']])
        matrix = np.asarray(obj['matrix'])
        v = v@matrix[:3,:3].T+matrix[:3,3]
        if np.linalg.det(matrix[:3,:3]) < 0:
            f = f[:,::-1]
        triangles = v[f]
        ids = np.flatnonzero(np.all((triangles.max(axis=1)>=bounds[0]) &
                                    (triangles.min(axis=1)<=bounds[1]),axis=1))
        if not len(ids):
            continue
        component = obj.get('source',{}).get('component',['',''])
        table = tables.get((component[0].lower(), str(component[1])), ColliderTagTable(None))
        # Native terrain mesh combines tiles; select each original tile's table.
        if obj.get('source',{}).get('kind') == 'native-heightfield':
            from .heightfield import HeightAtlas
            for part in HeightAtlas.load(settings.preparation_resources/'world-heightfields').region_parts(bounds):
                vertices.append(part.vertices); faces.append(part.faces+offset); offset+=len(part.vertices)
                table = terrain.get(part.sources[0], ColliderTagTable(None))
                tags.extend(table.at(i).value for i in range(len(part.faces)))
                pieces.append(dict(name=part.sources[0],triangles=len(part.faces)))
            continue
        used, inverse = np.unique(f[ids],return_inverse=True)
        vertices.append(v[used]); faces.append(inverse.reshape(-1,3)+offset); offset+=len(used)
        tags.extend(table.at(int(i)).value for i in ids)
        pieces.append(dict(name=obj['id'],triangles=len(ids)))
    mesh = trimesh.Trimesh(np.concatenate(vertices),np.concatenate(faces),process=False)
    scene = TriangleScene.__new__(TriangleScene)
    scene.directory = Path('.'); scene.kind = 'current_physical_world'
    scene.index = dict(activation='explicit_candidate_snapshot', tiles=[dict(
        file='source',bounds=mesh.bounds.tolist(),pieces=pieces)])
    scene.loaded = {'source': mesh}
    water_paths = [source_path(p,settings) for p in document(regions.root('mondstadt')/'geometry.json').get('water_exports',[])]
    if not water_paths:raise ValueError('Missing primary water source; cannot infer a dry block')
    water, rejected = load_water_exports(water_paths,bounds)
    if rejected:raise ValueError('Unsupported primary water exports: '+str(rejected))
    return scene, mesh, np.asarray(tags,dtype=object), bounds, water, ref
