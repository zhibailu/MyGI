"""Build inspectable scene packages from original resources, never HLOD caches."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from mygi.world.heightfield import HeightAtlas
from mygi.world.transforms import placement_matrix
from .restore_scene import Assets, write_json


def safe_ids(value):
    if isinstance(value, dict):
        return {k: safe_ids(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_ids(v) for v in value]
    return str(value) if isinstance(value, int) and abs(value) > 2**53-1 else value


def overlaps(a, b):
    return bool(np.all((np.asarray(a)[1] >= np.asarray(b)[0]) & (np.asarray(a)[0] <= np.asarray(b)[1])))


def transformed_bounds(vertices, matrix):
    points = vertices@matrix[:3, :3].T+matrix[:3, 3]
    return np.array([points.min(axis=0), points.max(axis=0)])


def part_geometry(assets, part):
    """Adapt official shapes to triangles without borrowing render geometry."""
    if part['mesh'] is not None:
        ref = tuple(part['mesh'])
        vertices, faces = assets.mesh(ref)
        source = dict(**assets.sources[ref[0]], cab=ref[0], path_id=ref[1],
            name=assets.objects[ref]['name'], original_meshbin_sha256=hashlib.sha256(
                (assets.folders[ref[0]]/f'{ref[1]}.meshbin').read_bytes()).hexdigest())
        identity = f'{ref[0]}:{ref[1]}'
    else:
        collider = part['collider']
        if collider['kind'] != 'BoxCollider':
            raise ValueError('Unsupported analytic collision geometry')
        size = np.asarray(collider['size'])
        if np.any(size <= 0):
            raise ValueError('Degenerate box collider')
        vertices = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                             [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=float)*size/2
        shape = placement_matrix(collider['center'], collider['local_angle'], [1,1,1])
        vertices = vertices@shape[:3,:3].T+shape[:3,3]
        faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                          [3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]])
        ref = tuple(part['component'])
        raw = (assets.folders[ref[0]]/f'{ref[1]}.raw').read_bytes()
        source = dict(**assets.sources[ref[0]], cab=ref[0], path_id=ref[1],
            kind='BoxCollider', raw_sha256=hashlib.sha256(raw).hexdigest(), collider=collider)
        identity = f'BoxCollider:{ref[0]}:{ref[1]}'
    return vertices, faces, hashlib.sha256(identity.encode()).hexdigest()[:24], source


class PackageBuilder:
    def __init__(self, output):
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        (output/'meshes').mkdir()
        (output/'chunks').mkdir()
        self.meshes, self.objects, self.issues = {}, [], []

    def mesh(self, key, vertices, faces, source):
        if key in self.meshes:
            return key
        raw = struct.pack('<iii', 0x314E4947, len(vertices), len(faces))
        raw += np.asarray(vertices, '<f4').tobytes()+np.asarray(faces, '<u4').tobytes()
        digest = hashlib.sha256(raw).hexdigest()
        file = f'meshes/{key}.meshbin'
        (self.output/file).write_bytes(raw)
        self.meshes[key] = dict(file=file, sha256=digest, vertices=len(vertices), triangles=len(faces),
            bounds=[vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()], source=safe_ids(source))
        return key

    def finish(self, scene_id, window, focus, survey, sources, coverage=None, title='风起地 · 原始模型还原',
               chunk_objects=True):
        self.objects.sort(key=lambda obj: obj['id'])
        chunks = {}
        for obj in self.objects if chunk_objects else ():
            low, high = np.asarray(obj['bounds'])[:, [0, 2]]
            # Only chunks intersecting the requested window are published.
            low = np.maximum(low, np.asarray(window)[0, [0, 2]])
            high = np.minimum(high, np.asarray(window)[1, [0, 2]])
            for x in range(int(np.floor(low[0]/64)), int(np.floor(high[0]/64))+1):
                for z in range(int(np.floor(low[1]/64)), int(np.floor(high[1]/64))+1):
                    chunks.setdefault(f'{x}_{z}', []).append(obj)
        entries = {}
        for key, objects in chunks.items():
            file = f'chunks/{key}.json'
            write_json(self.output/file, safe_ids(dict(objects=objects)))
            digest = hashlib.sha256((self.output/file).read_bytes()).hexdigest()
            x, z = map(int, key.split('_'))
            entries[key] = dict(file=file, sha256=digest, bounds=[[x*64, window[0][1], z*64],
                [(x+1)*64, window[1][1], (z+1)*64]], objects=len(objects))
        summary = dict(objects=len(self.objects), meshes=len(self.meshes), chunks=len(entries),
            rendered_instances=len({o['instance_id'] for o in self.objects if o['layer'] == 'render'}),
            triangles=sum(self.meshes[o['mesh']]['triangles'] for o in self.objects),
            layers=dict(Counter(o['layer'] for o in self.objects)),
            survey=dict(Counter(row['status'] for row in survey)), issues=len(self.issues))
        write_json(self.output/'objects.json', safe_ids(dict(objects=self.objects)))
        object_table = dict(file='objects.json',sha256=hashlib.sha256((self.output/'objects.json').read_bytes()).hexdigest())
        identity = hashlib.sha256(json.dumps(dict(meshes=self.meshes, chunks=entries,
            object_table=object_table), sort_keys=True).encode()).hexdigest()
        document = dict(schema=1, id=scene_id, title=title, kind='original_client_scene',
            frame='Unity world XYZ; Y up; original mesh topology', bounds=window, focus=focus,
            geometry_sha256=identity, meshes=self.meshes, chunks=entries, summary=summary,
            coverage=coverage or {},
            sources=sources, scene_complete=False, navigation=None,
            execution_blockers=['场景完整性尚未验收', '实例激活条件未解码', '省略变换字段语义未核实',
                '原生地形洞口与实际渲染地表尚未核对', '相邻扇区伸入对象尚未核查', '尚未生成导航产物'],
            issues=safe_ids(self.issues))
        document['object_table'] = object_table
        write_json(self.output/'survey.json', safe_ids(survey))
        write_json(self.output/'scene.json', document)
        print(json.dumps(summary), flush=True)
        return document


def build(exports, client, output, *, scene_id, center, span, title='风起地 · 原始模型还原',
          retain_all=False, include_terrain=True, check=None, assets=None):
    check = check or (lambda: None)
    plan = json.loads((exports.output/'resource-plan.json').read_text(encoding='utf-8'))
    template_data = json.loads((exports.output/'templates.json').read_text(encoding='utf-8'))
    templates = template_data['templates']
    assets = assets or Assets(exports)
    builder = PackageBuilder(output)
    window = [[center[0]-span/2, -10000., center[2]-span/2], [center[0]+span/2, 10000., center[2]+span/2]]
    loaded = {}
    survey = []
    for instance in plan['instances']['instances']:
        check()
        identity = f"{instance['group_index']}-{instance['record_index']}"
        row = dict(id=identity, instance=instance, status='unresolved', reasons=[])
        survey.append(row)
        if instance['position'] is None:
            row['reasons'].append('position_missing_extent_unknown')
            continue
        recipe = plan['recipes'].get(str(instance['resource_key32']))
        resources = {}
        if recipe:
            for resource in (*recipe['references'], *recipe['tail_references']):
                if resource:
                    resources[str(resource)] = {'render', 'collision'}
            lods = recipe['lods']
            if lods:
                selected = min(lod[0] for lod in lods)
                for lod in lods:
                    if lod[0] == selected:
                        resources[str(lod[1])] = {'render', 'collision'}
        if instance['resource_key64']:
            resources[str(instance['resource_key64'])] = {'render', 'collision'}
        if not resources:
            row['reasons'].append('resource_recipe_missing_extent_unknown')
            continue
        uncertainty = []
        rotation, scale = instance['rotation_euler'], instance['scale']
        if rotation is None:
            rotation = [0., 0., 0.]
            uncertainty.append('omitted_rotation_identity_preview_only')
        if scale is None:
            scale = [1., 1., 1.]
            uncertainty.append('omitted_scale_unit_preview_only')
        row['placement_uncertainty'] = uncertainty
        try:
            placement = placement_matrix(instance['position'], rotation, scale)
        except ValueError as error:
            row['reasons'].append('invalid_instance_transform:'+str(error))
            continue
        selected_objects, bounds_list, seen = [], [], set()
        for resource, layers in resources.items():
            template = templates.get(resource)
            if template is None:
                row['reasons'].append(f'resource_unresolved:{resource}')
                continue
            row['reasons'].extend(f"{resource}:{item['reason']}" for item in template['missing'])
            for part in template['parts']:
                if part['layer'] not in layers:
                    continue
                geometry_ref = tuple(part['mesh'] or part['component'])
                try:
                    if geometry_ref not in loaded:
                        loaded[geometry_ref] = part_geometry(assets, part)
                    vertices, faces, key, source = loaded[geometry_ref]
                    name = source.get('name', part['name'])
                    if 'HLOD' in name.upper() or 'HLOD' in part['name'].upper():
                        row['reasons'].append('proxy_resource_excluded:'+resource)
                        continue
                except (ValueError, KeyError, FileNotFoundError) as error:
                    row['reasons'].append(f'mesh_unresolved:{geometry_ref}:{error}')
                    continue
                matrix = placement@np.asarray(part['local_matrix'])
                bounds = transformed_bounds(vertices, matrix)
                bounds_list.append(bounds)
                if not retain_all and not overlaps(bounds, window):
                    continue
                collider = part.get('collider')
                # Import all models for the baseline, retaining serialized flags.
                # Trigger geometry is evidence, never a physical blocking wall.
                # TODO: future agent selects conditional world-state variants.
                layer = 'trigger' if collider and collider['is_trigger'] else part['layer']
                duplicate = (layer, geometry_ref, matrix.tobytes())
                if duplicate in seen:
                    continue
                seen.add(duplicate)
                builder.mesh(key, vertices, faces, source)
                selected_objects.append(dict(id=f'{identity}:{resource}:{part["component"][0]}:{part["component"][1]}',
                    instance_id=identity, name=part['name'], layer=layer, mesh=key, collider=collider,
                    matrix=matrix.tolist(), bounds=bounds.tolist(), placement_uncertainty=uncertainty,
                    activation='unknown', instance=safe_ids(instance), source=dict(resource=resource,
                        prefab=safe_ids(template['target']), component=safe_ids(part['component']),
                        reference_offset=part['reference_offset'], prefab_local_matrix=part['local_matrix'])))
        if bounds_list:
            bounds = np.array([np.min([b[0] for b in bounds_list], axis=0), np.max([b[1] for b in bounds_list], axis=0)])
            row['bounds'] = bounds.tolist()
        row['reasons'] = sorted(set(row['reasons']))
        if selected_objects:
            row['status'] = 'preview_with_unknowns'
            builder.objects.extend(selected_objects)
        elif bounds_list and not row['reasons']:
            row['status'] = 'outside_window'
        elif not bounds_list:
            row['reasons'].append('geometry_extent_unknown')
    for row in survey:
        if row['status'] not in ('unresolved', 'preview_with_unknowns'):
            continue
        reasons = row['reasons']+row.get('placement_uncertainty', [])
        if not reasons:
            continue
        instance = row['instance']
        pos = instance['position']
        in_window = pos is not None and window[0][0] <= pos[0] <= window[1][0] and window[0][2] <= pos[2] <= window[1][2]
        builder.issues.append(dict(instance_id=row['id'], instance_key=instance['instance_key'],
            position=pos, in_window=in_window, extent_known='bounds' in row, reasons=reasons))
    # Native terrain samples are an explicit layer; no inferred filler surface.
    region = HeightAtlas.from_exports([client/'client-terrain-data-01']).region(window) if include_terrain else None
    if region is not None and len(region.faces):
        key = builder.mesh('native-terrain', region.vertices, region.faces,
            dict(kind='native_terrain_data', sources=region.sources, holes_verified=False,
                sample_grid_preserved=True, triangulation='heightfield_upward_grid'))
        terrain_bounds = [region.vertices.min(axis=0).tolist(), region.vertices.max(axis=0).tolist()]
        builder.objects.append(dict(id='native-terrain', instance_id='native-terrain', name='原生地形高度网格（洞口未核实）',
            layer='terrain', mesh=key, matrix=np.eye(4).tolist(), bounds=terrain_bounds,
            activation='base_world_terrain', placement_uncertainty=[], source=builder.meshes[key]['source']))
    if builder.objects:
        actual = np.asarray([o['bounds'] for o in builder.objects])
        if retain_all:
            window = [actual[:,0].min(axis=0).tolist(), actual[:,1].max(axis=0).tolist()]
        else:
            window[0][1], window[1][1] = float(actual[:,:,1].min()), float(actual[:,:,1].max())
    return builder.finish(scene_id, window, center, survey,
        [str(exports.output.resolve()), plan.get('instances_source', str((client/'windrise-instances-01/instances.json').resolve()))]+
        (['native_terrain_data:'+str((client/'client-terrain-data-01').resolve())] if include_terrain else []),
        coverage=dict(surveyed_sectors=[plan['instances']['sector']], adjacent_sectors_verified=False,
            input_records=len(survey), activation_decoded=False, omitted_transform_semantics_verified=False),
        title=title,chunk_objects=not retain_all)


if __name__ == '__main__':
    import argparse
    from mygi.config import load_settings
    from .client_exports import ClientExports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--id', default='windrise-original')
    parser.add_argument('--center', type=float, nargs=3, default=[1890.919921875, 221.75582885742188, -1093.25])
    parser.add_argument('--span', type=float, default=128.)
    parser.add_argument('--title', default='风起地 · 原始模型还原')
    args = parser.parse_args()
    if not np.isfinite([*args.center, args.span]).all() or args.span <= 0:
        parser.error('Center and span must be finite; span must be positive')
    settings = load_settings()
    build(ClientExports(args.exports, settings, resume=True), settings.preparation_resources/'client-data', args.output,
        scene_id=args.id, center=args.center, span=args.span, title=args.title)
