"""Build an isolated, inspectable holding-pose sample from existing static assets."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import trimesh

from mygi.config import load_settings
from mygi.world.geometry import TriangleScene
from mygi.world.holding import HoldingModel, surface_pose, body_clear, triangle_samples
from mygi.world.prepared import PreparedWorld
from mygi.world.scenes import SceneRepository
from mygi.world.surface_tags import ColliderTagTable
from mygi.world.water import load_water_exports


def build(args):
    begin = time.monotonic()
    settings = load_settings()
    repository = SceneRepository(settings) if not getattr(args, 'package', None) else None
    if repository:
        doc = repository.document(args.scene)
        mesh_path = lambda key: repository.render_mesh(args.scene, key)
        objects_input = [obj for key in doc['chunks'] for obj in
            json.loads(repository.chunk(args.scene, key).read_text(encoding='utf-8'))['objects']]
        manifest = repository.directory(args.scene)/'input-manifest.json'
    else:
        doc = json.loads((args.package/'scene.json').read_text(encoding='utf-8'))
        mesh_path = lambda key: args.package/doc['meshes'][key]['file']
        table = args.package/doc['object_table']['file']
        if hashlib.sha256(table.read_bytes()).hexdigest() != doc['object_table']['sha256']:
            raise ValueError('Preview object table identity changed')
        objects_input = json.loads(table.read_text(encoding='utf-8'))['objects']
        manifest = args.package/'input-manifest.json'
        args.scene = doc['id']
    focus = np.array(args.center or [doc['focus'][0], doc['focus'][2]])
    low = np.array([focus[0]-args.size/2, doc['bounds'][0][1], focus[1]-args.size/2])
    high = np.array([focus[0]+args.size/2, doc['bounds'][1][1], focus[1]+args.size/2])
    query = np.array([low, high])
    # The crop includes a full body's surrounding geometry for clearance checks.
    padded = query+np.array([[-2., -2., -2.], [2., 2., 2.]])
    args.output.mkdir(parents=True, exist_ok=True)
    physics = {}
    evidence_hashes = {}
    for path in args.physics:
        raw = path.read_bytes()
        evidence_hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        for prefab in json.loads(raw.decode('utf-8'))['prefabs']:
            for item in prefab['physics']:
                key = (item['component'][0].lower(), str(item['component'][1]))
                if key in physics and physics[key] != item:
                    raise ValueError('Conflicting physical component evidence')
                physics[key] = item
    objects = {}
    for obj in objects_input:
        bounds = np.array(obj['bounds'])
        if obj['layer'] in ('collision', 'terrain') and np.all(bounds[1] >= padded[0]) and np.all(bounds[0] <= padded[1]):
            objects[obj['id']] = obj
    vertices, faces, face_tags, face_sources, records, meshes = [], [], [], [], [], {}
    offset = 0
    skipped = Counter()
    for obj in objects.values():
        component = obj.get('source', {}).get('component', ['', ''])
        fact = physics.get((component[0].lower(), str(component[1])))
        collider = fact['collider'] if fact else (obj.get('collider') or {})
        if collider.get('is_trigger') is True or (repository and collider.get('enabled') is False):
            skipped['disabled_or_trigger'] += 1
            continue
        # Water collision proxies are excluded from solid support; actual water
        # comes exclusively from decoded MonoWaterTile data below.
        if 'WaterPlane' in obj['name']:
            skipped['water_proxy'] += 1
            continue
        if repository and obj.get('placement_uncertainty'):
            skipped['uncertain_placement'] += 1
            continue
        key = obj['mesh']
        meta = doc['meshes'][key]
        source = mesh_path(key)
        points, triangles = PreparedWorld.mesh(source, meta['sha256'])
        matrix = np.array(obj['matrix'])
        world = points@matrix[:3, :3].T+matrix[:3, 3]
        if np.linalg.det(matrix[:3, :3]) < 0:
            triangles = triangles[:, ::-1]
        # Keep original triangle IDs through cropping, vertex compaction and
        # mirrored winding. Range ends address triangles, never vertex indices.
        bounds_triangles = world[triangles]
        source_faces = np.flatnonzero(np.all((bounds_triangles.max(axis=1) >= padded[0]) &
                                           (bounds_triangles.min(axis=1) <= padded[1]), axis=1))
        used, inverse = np.unique(triangles[source_faces], return_inverse=True)
        cropped, selected = world[used], inverse.reshape(-1, 3)
        if not len(selected):
            continue
        vertices.append(cropped)
        faces.append(selected.astype(int)+offset)
        offset += len(cropped)
        tag = fact['hierarchy'][0]['state']['tag'] if fact else None
        ranges = collider.get('range_infos', [])
        table = ColliderTagTable(tag, collider.get('use_range_infos', False),
            tuple(row['range_end'] for row in ranges), tuple(row['tag'] for row in ranges))
        face_tags.extend(table.at(int(index)) for index in source_faces)
        face_sources.extend((obj['id'], int(index)) for index in source_faces)
        if key not in meshes:
            shutil.copy2(source, args.output/(key+'.meshbin'))
            meshes[key] = {'file': key+'.meshbin', 'sha256': meta['sha256']}
        records.append(dict(id=obj['id'], name=obj['name'], mesh=key, matrix=obj['matrix'],
            layer=obj['layer'], tag=tag, use_range_infos=table.use_ranges,
            range_infos=ranges, activation=obj['activation'], added=obj.get('added', False),
            collider=obj.get('collider'), placement_uncertainty=obj.get('placement_uncertainty', [])))
    # Visual meshes remain separate and never enter body-clearance checks.
    for obj in objects_input if getattr(args, 'include_render', False) else ():
        is_water_proxy = obj['layer']=='collision' and 'WaterPlane' in obj['name']
        if obj['layer'] != 'render' and not is_water_proxy:
            continue
        key = obj['mesh']; meta = doc['meshes'][key]; source = mesh_path(key)
        PreparedWorld.mesh(source, meta['sha256'])
        if key not in meshes:
            shutil.copy2(source, args.output/(key+'.meshbin'))
            meshes[key] = {'file': key+'.meshbin', 'sha256': meta['sha256']}
        records.append(dict(id=obj['id'], name=obj['name'], mesh=key, matrix=obj['matrix'],
            layer='water_proxy' if is_water_proxy else 'render', added=False, activation=obj['activation']))
    mesh = trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False)
    scene = TriangleScene.__new__(TriangleScene)
    scene.directory = args.output
    scene.kind = 'holding_sample'
    scene.index = dict(activation='explicit_candidate_snapshot', tiles=[dict(
        file='local', bounds=mesh.bounds.tolist(), pieces=[dict(name='local', triangles=len(mesh.faces))])])
    scene.loaded = {'local': mesh}
    model = HoldingModel.load(settings.project)
    body = model.body
    water_paths = [Path(p) for p in json.loads(manifest.read_text(encoding='utf-8'))['water_exports']] if manifest.exists() else []
    water, rejected = load_water_exports(water_paths, padded) if water_paths else ([], [])
    samples, seen = [], set()
    counts = Counter()
    for index, triangle in enumerate(mesh.triangles):
        if index % 500 == 0:
            print(f'faces {index}/{len(mesh.faces)}, samples {len(samples)}, seconds {time.monotonic()-begin:.1f}', flush=True)
        normal = mesh.face_normals[index]
        surface_tag = face_tags[index]
        object_id, source_triangle = face_sources[index]
        if np.linalg.norm(normal) < .5:
            continue
        for point in triangle_samples(triangle, args.spacing):
            if not np.all(point >= query[0]) or not np.all(point <= query[1]):
                continue
            # Coincident contacts with different source permissions must not
            # suppress each other, including both sides of a range boundary.
            token = (object_id, surface_tag.value, *np.round(point, 4), *np.round(normal, 3))
            if token in seen:
                continue
            seen.add(token)
            mode, root = surface_pose(point, normal, body, climbable=model.permissions.climbable(surface_tag))
            if root is not None:
                levels = [h for tile in water if (h := tile.height_at(root[0], root[2])) is not None]
                # Ordinary stopSwimHeightRatio=.70 from static constructor evidence.
                # Submerged support is not promoted to a dry standing/attached pose.
                if levels and max(levels)-root[1] > body.height*body.stop_swim_height_ratio:
                    mode, root = 'unknown_water_state', None
            if root is not None and not body_clear(scene, root, body):
                mode = 'blocked'
            counts[mode] += 1
            samples.append(dict(point=point.tolist(), mode=mode,
                root=root.tolist() if root is not None else None, normal=normal.tolist(),
                tag=surface_tag.value, tag_source=surface_tag.source,
                range_index=surface_tag.range_index, object_id=object_id,
                source_triangle=source_triangle))
    water_seen = set()
    for tile in water:
        for x in np.arange(low[0]+.5, high[0], 1.):
            for z in np.arange(low[2]+.5, high[2], 1.):
                height = tile.height_at(x, z)
                if height is None or (x, height, z) in water_seen:
                    continue
                water_seen.add((x, height, z))
                root = np.array([x, height-body.height*body.swim_height_ratio, z])
                mode = 'float' if body_clear(scene, root, body) else 'blocked_water'
                counts[mode] += 1
                samples.append(dict(point=[x, height, z], root=root.tolist(), normal=[0, 1, 0], mode=mode))
    result = dict(scene=args.scene, body=asdict(body), bounds=query.tolist(),
        focus=[focus[0], float(np.median(mesh.vertices[:, 1])), focus[1]],
        spacing=args.spacing, meshes=meshes, objects=records, samples=samples,
        counts=dict(counts), skipped=dict(skipped), seconds=round(time.monotonic()-begin, 3),
        tag_sources=dict(Counter(tag.source for tag in face_tags)),
        source_geometry_sha256=doc['geometry_sha256'], evidence_hashes=evidence_hashes,
        accepted_for_execution=False,
        limitations=['局部几何候选，不是从起点可达性', '场景激活尚未核实，采用静态候选快照',
            '已使用补齐后的碰撞包；地形洞与全场景完整性仍未验收' if not repository else '基础包仍有遗漏，旧地形洞未在本轮修正', '胶囊为女主近似，不复刻游戏控制器',
            '点采样不能证明点之间整片表面均可用', '标签按三角分段优先、物体回退；特殊许可未知留空',
            '分段使用原网格三角编号；与原生碰撞命中编号的重映射尚未核实',
            '水深通过胶囊碰撞排除；水面边界与状态切换未验收'],
        unresolved_water=len(rejected))
    (args.output/'data.json').write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    shutil.copy2(Path(__file__).with_name('holding-preview.html'), args.output/'index.html')
    three = settings.project/'frontend/node_modules/three'
    for name in ('three.module.js', 'three.core.js'):
        shutil.copy2(three/'build'/name, args.output/name)
    shutil.copy2(three/'examples/jsm/controls/OrbitControls.js', args.output/'OrbitControls.js')
    print(json.dumps({k: result[k] for k in ('scene', 'counts', 'skipped', 'seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', default='springvale-original')
    parser.add_argument('--package', type=Path)
    parser.add_argument('--include-render', action='store_true')
    parser.add_argument('--center', nargs=2, type=float)
    parser.add_argument('--size', type=float, default=32.)
    parser.add_argument('--spacing', type=float, default=.75)
    parser.add_argument('--physics', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.size <= 0 or args.spacing <= 0:
        parser.error('size and spacing must be positive')
    build(args)
