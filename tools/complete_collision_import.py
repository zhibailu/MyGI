"""Rebuild collision packages from existing offline exports; commit the manifest last.

Supplemental plans/exports are static extraction artifacts, never account state.
Original packages stay available. This does not build conditional-state variants.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from mygi.config import load_settings
from mygi.world.provenance import source_path
from mygi.files import write_json, publish_directory
from mygi.world.importers.client_exports import ClientExports
from mygi.world.importers.restore_scene import Assets
from mygi.world.importers.scene_package import build
from mygi.world.prepared import digest


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def reason_kind(reason):
    if reason.startswith(('resource_unresolved:', 'mesh_unresolved:', 'proxy_resource_excluded:')):
        return reason.split(':', 1)[0]
    return reason.split(':', 1)[-1].split(':', 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plans', type=Path, required=True)
    parser.add_argument('--supplement', type=Path, action='append', default=[])
    args = parser.parse_args()
    settings = load_settings()
    facts = settings.preparation_resources/'world-facts/mondstadt-01'
    original = read(facts/'geometry.json')
    restored = {r['name']: r for r in read(facts/'restoration.json')['sectors']}
    work = settings.preparation_resources/'client-data/collision-import-01'
    work.mkdir(exist_ok=True)
    # Copy supplemental extraction once into the project; published geometry has
    # no dependency on an agent's external scratch directory.
    supplements = []
    for source in args.supplement:
        for record in read(source/'exports.json'):
            folder = source/record['directory']
            destination = work/'supplements'/folder.name
            if not destination.exists():
                shutil.copytree(folder, destination)
            supplements.append(dict(record, directory=str(destination.resolve())))
    print('Indexing mesh addresses once', flush=True)
    mesh_addresses = set()
    with (settings.preparation_resources/'client-data/client-catalog-full/catalog.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            for entry in json.loads(line)['entries']:
                if entry['type'] == 43:
                    mesh_addresses.add((entry['cab'].lower(), entry['id']))
    # Build one shared address registry: sector packages reuse most prefabs.
    records = []
    for name in restored:
        for root in [source_path(restored[name]['exports'],settings), args.plans/name]:
            for record in read(root/'exports.json'):
                folder = root/record['directory']
                if not folder.is_relative_to(settings.preparation_resources):
                    destination = work/'supplements'/folder.name
                    if not destination.exists():
                        shutil.copytree(folder, destination)
                    folder = destination
                records.append(dict(record, directory=str(folder.resolve())))
    unique = {r['directory']: r for r in records+supplements}
    shared = work/'shared'
    shared.mkdir(exist_ok=True)
    write_json(shared/'exports.json', list(unique.values()))
    print('Loading shared prefab registry', flush=True)
    assets = Assets(ClientExports(shared, settings, resume=True))
    packages, changes = [], []
    for old in original['packages']:
        name = old['name']
        print('Importing '+name, flush=True)
        directory = work/name
        directory.mkdir(exist_ok=True)
        plan = read(args.plans/name/'resource-plan.json')
        old_doc = read(source_path(old['directory'],settings)/'scene.json')
        old_objects = read(source_path(old['directory'],settings)/old_doc['object_table']['file'])['objects']
        write_json(directory/'exports.json', list(unique.values()))
        write_json(directory/'resource-plan.json', plan)
        exports = ClientExports(directory, settings, resume=True)
        templates, rejected = {}, {}
        for resource, target in plan['targets'].items():
            try:
                parts, missing = assets.components(target, mesh_addresses)
                templates[resource] = dict(parts=parts, missing=missing, target=target)
            except (KeyError, ValueError, FileNotFoundError) as error:
                rejected[resource] = str(error)
        write_json(directory/'templates.json', dict(templates=templates, rejected=rejected))
        identity = hashlib.sha256(json.dumps(dict(plan=digest(directory/'resource-plan.json'),
            templates=digest(directory/'templates.json'), builder=digest(settings.project/
                'src/mygi/world/importers/scene_package.py')), sort_keys=True).encode()).hexdigest()
        output = facts/'packages'/f'{name}-{identity[:16]}'
        if not (output/'scene.json').exists():
            staging = output.with_name(output.name+'.building')
            cell = tuple(map(int, name.split('_')[1:]))
            build(exports, settings.preparation_resources/'client-data', staging, scene_id=old_doc['id'],
                center=[(cell[0]+.5)*1024,0,(cell[1]+.5)*1024], span=1024,
                title=old_doc['title'], retain_all=True, include_terrain=False, assets=assets)
            publish_directory(staging, output)
        doc = read(output/'scene.json')
        objects = read(output/doc['object_table']['file'])['objects']
        # A collision repair must not discard any existing visual object.
        def signature(obj):
            return obj['instance_id'], obj['mesh'], json.dumps(obj['matrix'])
        old_render = {signature(o) for o in old_objects if o['layer']=='render'}
        new_render = {signature(o) for o in objects if o['layer']=='render'}
        if not old_render <= new_render:
            raise ValueError(f'{name}: removed {len(old_render-new_render)} render objects')
        old_collision = {signature(o) for o in old_objects if o['layer']=='collision'}
        new_collision = {signature(o) for o in objects if o['layer'] in ('collision','trigger')}
        if not old_collision <= new_collision:
            raise ValueError(f'{name}: removed existing collision geometry')
        for mesh in doc['meshes'].values():
            if digest(output/mesh['file']) != mesh['sha256']:
                raise ValueError('Published mesh integrity failure')
        if digest(output/doc['object_table']['file']) != doc['object_table']['sha256']:
            raise ValueError('Published object integrity failure')
        changes.append(dict(sector=name, before=old_doc['summary']['layers'],
            after=doc['summary']['layers'], boxes=sum(o.get('collider',{}).get('kind')=='BoxCollider'
                for o in objects if o.get('collider')), rejected_resources=len(rejected),
            remaining_reasons=dict(Counter(reason_kind(reason) for row in doc['issues']
                for reason in row['reasons']))))
        packages.append(dict(name=name, directory=str(output), identity=identity,
            geometry_sha256=doc['geometry_sha256'], summary=doc['summary']))
        print(json.dumps({k:v for k,v in changes[-1].items() if k!='remaining_reasons'}), flush=True)
    report = dict(schema=1, changes=changes, limitations=[
        'World activation and omitted transforms retain their existing uncertainty.',
        'Terrain remains supplied independently by HeightAtlas and native terrain collision.',
        'No conditional-state preprocessing or navigation rebuild performed.'])
    write_json(work/'report.json', report)
    write_json(work/'previous-geometry.json', original)
    write_json(facts/'geometry.json', dict(original, packages=packages))
    print('Published all packages: '+str(work/'report.json'), flush=True)


if __name__ == '__main__':
    main()
