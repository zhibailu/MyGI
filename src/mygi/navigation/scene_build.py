"""Derive candidate navigation from the same verified package shown in the console."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from mygi.config import load_settings
from mygi.world.geometry import GeometryRegion, SurfaceExclusion
from mygi.world.scenes import SceneRepository
from mygi.world.water import load_water_exports
from .ground import AgentShape, build_region


def assemble(repository, scene_id):
    document = repository.document(scene_id)
    objects = {}
    for key in document['chunks']:
        chunk = json.loads(repository.chunk(scene_id, key).read_text(encoding='utf-8'))
        for obj in chunk['objects']:
            if obj['layer'] in ('collision', 'terrain'):
                if obj['id'] in objects and objects[obj['id']] != obj:
                    raise ValueError('Conflicting scene object across chunks')
                objects[obj['id']] = obj
    vertices, faces, records, meshes, offset = [], [], [], {}, 0
    for identity, obj in sorted(objects.items()):
        key = obj['mesh']
        if key not in meshes:
            raw = repository.render_mesh(scene_id, key).read_bytes()
            magic, nv, nf = struct.unpack_from('<iii', raw)
            if magic != 0x314E4947 or nv <= 0 or nf <= 0 or len(raw) != 12+12*(nv+nf):
                raise ValueError('Invalid source mesh layout')
            points = np.frombuffer(raw, '<f4', nv*3, 12).reshape(-1, 3)
            triangles = np.frombuffer(raw, '<u4', nf*3, 12+12*nv).reshape(-1, 3)
            if not np.isfinite(points).all() or triangles.max() >= nv:
                raise ValueError('Invalid source mesh values')
            meshes[key] = points, triangles
        points, triangles = meshes[key]
        matrix = np.asarray(obj['matrix'], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError('Invalid instance matrix')
        determinant = np.linalg.det(matrix[:3, :3])
        if abs(determinant) < 1e-10:
            raise ValueError('Singular instance matrix')
        vertices.append(points@matrix[:3, :3].T+matrix[:3, 3])
        faces.append((triangles[:, ::-1] if determinant < 0 else triangles).astype(np.int64)+offset)
        offset += len(points)
        records.append(dict(id=identity, layer=obj['layer'], mesh=key,
            mesh_sha256=document['meshes'][key]['sha256'], matrix=obj['matrix'],
            activation=obj['activation'], placement_uncertainty=obj['placement_uncertainty']))
    if not vertices:
        raise ValueError('Scene package has no physical geometry')
    region = GeometryRegion(np.concatenate(vertices), np.concatenate(faces), np.asarray(document['bounds']),
        'original_scene_collision_and_native_terrain', tuple(document['sources']), 'explicit_candidate_snapshot')
    return region, records


def build(repository, scene_id, output, *, shape=AgentShape(cellSize=.2, cellHeight=.05), water_exports=()):
    document = repository.document(scene_id)
    region, records = assemble(repository, scene_id)
    water, rejected = load_water_exports(water_exports, region.bounds)
    if not water:
        raise ValueError('Candidate demo requires an explicit native water survey')
    exclusions = [exclusion for tile in water for exclusion in tile.exclusions(region.bounds)]
    # Unknown water is an explicit unavailable volume, never silently treated as dry.
    exclusions.extend(SurfaceExclusion(tuple(tuple(p) for p in row['bounds']),
        'unresolved_water_volume', row['source']) for row in rejected)
    report = build_region(region, output, shape, exclusions=exclusions, allow_snapshot=True,
        water_tiles=water, settings=repository.settings)
    report['scene_geometry_sha256'] = document['geometry_sha256']
    report['unresolved_water'] = rejected
    report['polygons_sha256'] = hashlib.sha256((output/'polygons.json').read_bytes()).hexdigest()
    (output/'build.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    manifest = dict(scene_id=scene_id, scene_geometry_sha256=document['geometry_sha256'], objects=records,
        execution_accepted=False, assumptions=['all candidate instances included',
            'collider enable/trigger flags unresolved', 'native terrain holes unverified'],
        water_exports=[str(p.resolve()) for p in water_exports])
    (output/'input-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return report


def bind(repository, scene_id, output):
    relative = output.resolve().relative_to((repository.settings.resources/'navigation').resolve())
    report = json.loads((output/'build.json').read_text(encoding='utf-8'))
    document = dict(repository.document(scene_id))
    if report['scene_geometry_sha256'] != document['geometry_sha256']:
        raise ValueError('Navigation source scene changed before binding')
    document['navigation'] = dict(directory=relative.as_posix(),
        metadata_sha256=hashlib.sha256((output/'build.json').read_bytes()).hexdigest(),
        geometry_sha256=report['geometry_sha256'], scene_geometry_sha256=document['geometry_sha256'])
    document['execution_blockers'] = [reason for reason in document['execution_blockers'] if reason != '尚未生成导航产物']
    if report.get('unresolved_water'):
        document['execution_blockers'].append('未解码水表区域已排除，水域完整性尚未验收')
    path = repository.package_directory(scene_id)/'scene.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene_id')
    parser.add_argument('output', type=Path)
    parser.add_argument('--water', type=Path, nargs='+', required=True)
    parser.add_argument('--cell-size', type=float, default=.2)
    parser.add_argument('--bind', action='store_true', help='Register this derived candidate, keeping execution blockers')
    args = parser.parse_args()
    repository = SceneRepository(load_settings())
    report = build(repository, args.scene_id, args.output,
        shape=AgentShape(cellSize=args.cell_size, cellHeight=.05), water_exports=args.water)
    if args.bind:
        bind(repository, args.scene_id, args.output)
    print(json.dumps(dict(scene_id=args.scene_id, output=str(args.output),
        polygons=report['polygons'], input_triangles=report['inputTriangles'],
        build_seconds=report['buildSeconds'], execution_accepted=False)))


if __name__ == '__main__':
    main()
