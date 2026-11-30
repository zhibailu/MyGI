"""Restore original sector resources, preserving uncertain placement and activation.

Every sector record is considered before transformed geometry is intersected with
the requested window. No HLOD inputs or navigation builds are used here.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct

import numpy as np

from mygi.config import load_settings
from mygi.world.resources import load_recipes, resolve_bundle_references
from .client_exports import ClientExports
from .physics_components import decode_collider


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


class Assets:
    """CAB + PathID addressing and actual prefab hierarchy, independent of names."""
    def __init__(self, exports):
        self.cabs, self.objects, self.folders, self.sources = {}, {}, {}, {}
        self.transforms, self.go_transforms = {}, {}
        # A CAB may be exported again with raw physics fields. Select the latest
        # complete export first, then parse each CAB only once.
        for record in exports.records:
            directory = exports.output/record['directory']
            index = json.loads((directory/'index.json').read_text(encoding='utf-8'))
            for cab in index['files']:
                key = cab['fileName'].lower()
                self.cabs[key] = cab
                self.folders[key] = directory/cab['fileName']
                self.sources[key] = dict(source=record['source'], sha256=record['sha256'])
        for key, cab in self.cabs.items():
            for obj in cab['objects']:
                ref = (key, obj['id'])
                self.objects[ref] = obj
                if obj['type'] == 'Transform':
                    data = self.json(ref, 'transform')
                    self.transforms[ref] = data
                    self.go_transforms[self.pointer(key, data['gameObject'])] = ref
        self.children = {}
        for ref, data in self.transforms.items():
            parent = self.pointer(ref[0], data['parent'])
            self.children.setdefault(parent, []).append(ref)

    def json(self, ref, suffix):
        return json.loads((self.folders[ref[0]]/f'{ref[1]}.{suffix}.json').read_text(encoding='utf-8'))

    def pointer(self, cab, value):
        fid, pid = value['m_FileID'], value['m_PathID']
        if not 0 <= fid <= len(self.cabs[cab]['externals']):
            raise ValueError('Invalid PPtr file index')
        key = self.cabs[cab]['externals'][fid-1].rsplit('/', 1)[-1].lower() if fid else cab
        return key, pid

    def matrix(self, ref, active=frozenset()):
        if ref in active:
            raise ValueError('Transform cycle')
        data = self.transforms[ref]
        from scipy.spatial.transform import Rotation
        q = [data['m_LocalRotation'][axis] for axis in 'XYZW']
        scale = [data['m_LocalScale'][axis] for axis in 'XYZ']
        pos = [data['m_LocalPosition'][axis] for axis in 'XYZ']
        if not np.isfinite([*q, *scale, *pos]).all() or np.linalg.norm(q) < 1e-8:
            raise ValueError('Invalid prefab transform')
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(q).as_matrix()@np.diag(scale)
        matrix[:3, 3] = pos
        parent = self.pointer(ref[0], data['parent'])
        return self.matrix(parent, active|{ref})@matrix if parent[1] else matrix

    def descendants(self, root):
        root_transform = self.go_transforms[root]
        found, queue = set(), [root_transform]
        while queue:
            ref = queue.pop()
            if ref in found:
                raise ValueError('Prefab hierarchy cycle')
            found.add(ref)
            queue.extend(self.children.get(ref, []))
        return {self.pointer(ref[0], self.transforms[ref]['gameObject']) for ref in found}

    def mesh(self, ref):
        raw = (self.folders[ref[0]]/f'{ref[1]}.meshbin').read_bytes()
        nv, floats, indices = struct.unpack_from('<iii', raw)
        if nv <= 0 or floats not in (nv*3, nv*4) or indices <= 0 or indices%3 or len(raw) != 12+4*(floats+indices):
            raise ValueError('Malformed original mesh')
        vertices = np.frombuffer(raw, '<f4', floats, 12).reshape(nv, -1)[:, :3].copy()
        faces = np.frombuffer(raw, '<u4', indices, 12+4*floats).reshape(-1, 3).copy()
        if not np.isfinite(vertices).all() or faces.max() >= nv:
            raise ValueError('Invalid original mesh values')
        return vertices, faces

    def components(self, target, mesh_addresses):
        root = (target['cab'].lower(), target['path'])
        if self.objects[root]['type'] != 'GameObject':
            raise ValueError('Resource root is not a GameObject')
        gos = self.descendants(root)
        pieces, unresolved = [], []
        for go in sorted(gos):
            go_data = self.json(go, 'gameobject')
            for pointer in go_data['components']:
                ref = self.pointer(go[0], pointer)
                obj = self.objects.get(ref)
                if obj is None:
                    unresolved.append(dict(component=list(ref), reason='component_not_exported'))
                    continue
                kind = obj['type']
                mesh, offset = None, None
                if kind == 'MeshFilter':
                    data = self.json(ref, 'filter')
                    if self.pointer(ref[0], data['gameObject']) != go:
                        raise ValueError('MeshFilter owner mismatch')
                    mesh = self.pointer(ref[0], data['mesh'])
                    layer = 'render'
                elif kind in ('MeshCollider', 'BoxCollider'):
                    raw = (self.folders[ref[0]]/f'{ref[1]}.raw').read_bytes()
                    collider = decode_collider(raw, kind, unity_version=self.cabs[ref[0]]['unityVersion'])
                    owner = self.pointer(ref[0], collider['game_object'])
                    if owner != go:
                        raise ValueError('Collider owner mismatch')
                    if kind == 'BoxCollider':
                        pieces.append(dict(layer='collision', mesh=None, component=list(ref),
                            reference_offset=None, name=self.objects[go]['name'], collider=collider,
                            local_matrix=self.matrix(self.go_transforms[go]).tolist()))
                        continue
                    mesh, offset = self.pointer(ref[0], collider['mesh']), 56
                    if mesh not in mesh_addresses:
                        unresolved.append(dict(component=list(ref), reason='mesh_collider_reference_missing', mesh=list(mesh)))
                        continue
                    layer = 'collision'
                elif kind in ('SphereCollider', 'CapsuleCollider', 'TerrainCollider', 'SkinnedMeshRenderer'):
                    unresolved.append(dict(component=list(ref), reason='unsupported_'+kind))
                if mesh is not None:
                    pieces.append(dict(layer=layer, mesh=list(mesh), component=list(ref),
                        reference_offset=offset, name=self.objects[go]['name'],
                        local_matrix=self.matrix(self.go_transforms[go]).tolist()))
                    if kind == 'MeshCollider':
                        pieces[-1]['collider'] = collider
        return pieces, unresolved


def prepare(exports, client, instances_path=None):
    instances_path = instances_path or client/'windrise-instances-01/instances.json'
    scene = json.loads(instances_path.read_text(encoding='utf-8'))
    recipes, evidence = load_recipes(client/'client-legacy-references-01', {i['resource_key32'] for i in scene['instances']})
    hashes = {h for recipe in recipes.values() for h in (*recipe.references, *recipe.tail_references) if h}
    hashes.update(lod[1] for recipe in recipes.values() for lod in recipe.lods if lod[0] == min(x[0] for x in recipe.lods))
    hashes.update(i['resource_key64'] for i in scene['instances'] if i['resource_key64'])
    references = resolve_bundle_references(client/'client-bundle-index-01/bundles.jsonl', hashes)
    targets = references.targets
    plan = dict(schema=1, instances_source=str(instances_path.resolve()), instances=scene, recipes={str(k): asdict(v) for k, v in recipes.items()},
        recipe_sources=evidence, targets={str(k): v for k, v in sorted(targets.items())},
        unresolved_resources=[str(h) for h in sorted(hashes-targets.keys())],
        ambiguous_resources={str(k):v for k,v in references.ambiguous.items()})
    write_json(exports.output/'resource-plan.json', plan)
    print(f'Resolved {len(targets)}/{len(hashes)} sector resources', flush=True)
    return plan


def dependencies(exports, client, plan):
    addresses, mesh_addresses, ambiguous = {}, set(), set()
    for line in (client/'client-catalog-full/catalog.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        for entry in row['entries']:
            key = entry['cab'].lower()
            value = dict(source=row['source'], sha256=row['sha256'], cab=entry['cab'])
            if key in addresses and addresses[key] != value:
                ambiguous.add(key)
            addresses[key] = value
            if entry['type'] == 43:
                mesh_addresses.add((key, entry['id']))
    assets = Assets(exports)
    templates, rejected = {}, {}
    for resource, target in plan['targets'].items():
        try:
            parts, missing = assets.components(target, mesh_addresses)
            templates[resource] = dict(parts=parts, missing=missing, target=target)
        except (ValueError, KeyError, FileNotFoundError) as error:
            rejected[resource] = str(error)
    wanted = {p['mesh'][0] for t in templates.values() for p in t['parts'] if p['mesh'] is not None}
    exports.extract(addresses[cab] for cab in sorted(wanted) if cab in addresses and cab not in ambiguous)
    write_json(exports.output/'templates.json', dict(templates=templates, rejected=rejected,
        unresolved_cabs=sorted(wanted-exports.cabs), ambiguous_cabs=sorted(wanted&ambiguous)))
    return templates, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--instances', type=Path)
    args = parser.parse_args()
    settings = load_settings()
    exports = ClientExports(args.exports, settings, resume=args.resume)
    client = settings.preparation_resources/'client-data'
    saved = exports.output/'resource-plan.json'
    plan = json.loads(saved.read_text(encoding='utf-8')) if saved.exists() else prepare(exports, client, args.instances)
    if args.instances and json.loads(args.instances.read_text(encoding='utf-8')) != plan['instances']:
        raise ValueError('Resume instances differ from the saved resource plan')
    exports.extract(plan['targets'].values())
    dependencies(exports, client, plan)


if __name__ == '__main__':
    main()
