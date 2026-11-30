"""Apply the existing scene importer to all indexed ordinary BigWorld sectors.

Special scene formats are inventoried and skipped. No movement/nav builds run.
"""
from collections import Counter, defaultdict
from copy import copy
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import time
from uuid import uuid4

from mygi.config import load_settings
from mygi.world.provenance import source_path
from mygi.files import write_json, publish_directory
from mygi.world.instances import decode
from mygi.world.heightfield import HeightAtlas, parse_tile
from mygi.world.importers.client_exports import ClientExports
from mygi.world.importers.restore_scene import Assets
from mygi.world.importers.scene_package import build
from mygi.world.prepared import digest, PreparedWorld
from mygi.world.resources import load_recipes, resolve_bundle_references


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def exported_paths(exports):
    result = {}
    for record in exports.records:
        folder = exports.output/record['directory']
        for cab in read(folder/'index.json')['files']:
            result[cab['fileName'].lower()] = folder/cab['fileName']
    return result


def verify_publication(settings):
    """Check preservation and a real collision query on one newly built sector."""
    import numpy as np
    facts = settings.preparation_resources/'world-facts/bigworld-static-01'
    packages = read(facts/'geometry.json')['packages']
    original = read(settings.preparation_resources/'world-facts/mondstadt-01/geometry.json')['packages']
    published = {p['name']:p for p in packages}
    for package in original:
        if published.get(package['name']) != package:
            raise ValueError('Reused package changed: '+package['name'])
    original_names = {p['name'] for p in original}
    for package in packages:
        if package['name'] in original_names:
            continue
        folder = source_path(package['directory'],settings)
        scene = read(folder/'scene.json')
        objects = read(folder/scene['object_table']['file'])['objects']
        for obj in objects:
            if obj['layer'] != 'collision' or not obj.get('collider'):
                continue
            if obj['collider'].get('kind') != 'BoxCollider':
                continue
            bounds = np.asarray(obj['bounds'], dtype=float)
            if np.linalg.norm(bounds[1]-bounds[0]) > 30:
                continue
            mesh = scene['meshes'][obj['mesh']]
            vertices, _ = PreparedWorld.mesh(folder/mesh['file'],mesh['sha256'])
            matrix = np.asarray(obj['matrix'],dtype=float)
            expected = vertices@matrix[:3,:3].T+matrix[:3,3]
            region = PreparedWorld(settings.preparation_resources,[dict(package,directory=str(folder))]).region(
                bounds+np.asarray([[-.001]*3,[.001]*3]))
            actual = {tuple(v) for v in np.round(region.vertices,7)}
            if not {tuple(v) for v in np.round(expected,7)} <= actual:
                raise ValueError('Published collision is absent from production query')
            result = dict(reused_packages_preserved=len(original),sector=package['name'],
                object_id=obj['id'],kind='BoxCollider',bounds=bounds.tolist(),
                source_vertices=len(expected),query_vertices=len(region.vertices),
                query_faces=len(region.faces),all_source_vertices_present=True)
            report = read(facts/'import-report.json')
            write_json(facts/'import-report.json',dict(report,verification=result))
            return result
    raise ValueError('No new small BoxCollider available for production query verification')


def complete_terrain(settings, facts, work):
    """Extend the shared base terrain with the same existing native decoder."""
    sectors = read(facts/'manifest.json')['sectors']
    original = HeightAtlas.load(settings.preparation_resources/'world-heightfields')
    wanted = {f'BigWorldTerrain_{cell[0]}_{cell[1]}.bin'
        for s in sectors if (cell:=tuple(map(int,s['name'].split('_')[1:]))) not in original.tiles}
    matches = []
    for line in (settings.preparation_resources/'client-data/client-catalog-full/catalog.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        for entry in row['entries']:
            if entry['type']==156 and entry.get('name') in wanted:
                matches.append(dict(entry,source=row['source'],sha256=row['sha256']))
    target_counts = Counter(t['name'] for t in matches)
    unique = [t for t in matches if target_counts[t['name']]==1]
    root = work/'terrain-inputs'
    exports = ClientExports(root,settings,resume=(root/'exports.json').exists())
    exports.extract(unique)
    paths = exported_paths(exports)
    additions, skipped = [], []
    for target in unique:
        path = paths[target['cab'].lower()]/f"{target['id']}.raw"
        try:
            additions.append(parse_tile(path))
        except ValueError as error:
            skipped.append(dict(name=target['name'],reason=str(error)))
    combined = HeightAtlas(list(original.tiles.values())+additions)
    identity = hashlib.sha256(json.dumps(dict(base=digest(settings.preparation_resources/'world-heightfields/index.json'),
        arrays=digest(settings.preparation_resources/'world-heightfields/heightfields.npz'),
        additions=sorted(t.sha256 for t in additions)),sort_keys=True).encode()).hexdigest()
    output = facts/f'heightfields-{identity[:16]}' if additions else settings.preparation_resources/'world-heightfields'
    if additions and not output.exists():
        staging = output.with_name(output.name+'.building-'+uuid4().hex[:8])
        combined.save(staging,dict(base_source=str(settings.preparation_resources/'world-heightfields'),
            added_sources=[str(t.source) for t in additions],decoder='existing HeightAtlas.parse_tile',
            holes_repaired=False))
        publish_directory(staging,output)
    checked = HeightAtlas.load(output)
    for tile, old in original.tiles.items():
        if checked.tiles[tile].sha256!=old.sha256 or not (checked.tiles[tile].heights==old.heights).all():
            raise ValueError('Original terrain changed')
    missing = [s['name'] for s in sectors if tuple(map(int,s['name'].split('_')[1:])) not in checked.tiles]
    result = dict(directory=str(output),tiles=len(checked.tiles),added_tiles=len(additions),
        index_sha256=digest(output/'index.json'),arrays_sha256=digest(output/'heightfields.npz'),
        missing_sector_tiles=missing,ambiguous_names=[name for name,count in target_counts.items() if count>1],
        skipped=skipped,original_terrain_unchanged=True,holes_repaired=False)
    write_json(work/'terrain-coverage.json',result)
    if (facts/'geometry.json').exists():
        write_json(facts/'geometry.json',dict(read(facts/'geometry.json'),heightfields=result))
    if (facts/'import-report.json').exists():
        write_json(facts/'import-report.json',dict(read(facts/'import-report.json'),heightfields=result))
    return result


def run():
    started = time.monotonic()
    settings = load_settings()
    client = settings.preparation_resources/'client-data'
    facts = settings.preparation_resources/'world-facts/bigworld-static-01'
    work = client/'bigworld-static-01'
    facts.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    def progress(stage, **values):
        row = dict(stage=stage, seconds=round(time.monotonic()-started, 1), **values)
        write_json(work/'progress.json', row)
        print(json.dumps(row), flush=True)

    previous = {p['name']:p for p in read(settings.preparation_resources/'world-facts/mondstadt-01/geometry.json')['packages']}
    metadata = client/'springvale-sector-metadata-01/metadata'
    origin = read(settings.preparation_resources/'world-facts/mondstadt-01/manifest.json')['sectors'][0]['index']
    sectors, payloads, special = [], [], []
    for line in (metadata/'assets.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        for entry in row['entries']:
            target = dict(cab=row['cab'], path=entry['path'] if entry['kind']=='asset' else entry['id'],
                source=origin['source'], sha256=origin['sha256'])
            if entry['kind']=='asset':
                payloads.append(dict(target, size=entry['bytes']))
            name = entry.get('name','')
            if name.endswith('_Index'):
                if re.fullmatch(r'BigWorld_-?\d+_-?\d+_Index',name):
                    sectors.append(dict(target, name=name.removesuffix('_Index')))
                else:
                    special.append(dict(name=name, reason='different_scene_namespace_not_processed'))
    write_json(facts/'inventory.json', dict(schema=1, ordinary=sectors, skipped=special,
        source_metadata_sha256=digest(metadata/'assets.jsonl')))
    progress('decode-sectors', total=len(sectors), skipped_special=len(special))
    inputs = work/'sector-inputs'
    exported = ClientExports(inputs, settings, resume=(inputs/'exports.json').exists())
    exported.extract(sectors)
    paths = exported_paths(exported)
    by_size = defaultdict(list)
    for payload in payloads:
        by_size[payload['size']].append(payload)
    wanted = []
    for sector in sectors:
        raw = (paths[sector['cab'].lower()]/f"{sector['path']}.raw").read_bytes()
        wanted.extend(by_size[struct.unpack_from('<i',raw,len(raw)-12)[0]])
    exported.extract(wanted)
    paths = exported_paths(exported)
    decoded, skipped = [], list(special)
    keys, direct = set(), set()
    for sector in sectors:
        destination = facts/'sectors'/sector['name']/'instances.json'
        if destination.exists():
            scene = read(destination)
        else:
            index = paths[sector['cab'].lower()]/f"{sector['path']}.raw"
            raw = index.read_bytes()
            candidates = []
            for payload in by_size[struct.unpack_from('<i',raw,len(raw)-12)[0]]:
                path = paths[payload['cab'].lower()]/f"{payload['path']}.bindata"
                try:
                    candidates.append(decode(index,path))
                except ValueError:
                    pass
            if len(candidates)!=1:
                skipped.append(dict(name=sector['name'],reason='existing_decoder_did_not_find_one_valid_payload',
                    valid_payloads=len(candidates)))
                continue
            scene = candidates[0]
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_json(destination,scene)
        decoded.append(dict(name=sector['name'],file=str(destination),sha256=digest(destination),
            instances=len(scene['instances'])))
        keys.update(i['resource_key32'] for i in scene['instances'] if i['resource_key32'])
        direct.update(i['resource_key64'] for i in scene['instances'] if i['resource_key64'])
    write_json(facts/'manifest.json',dict(schema=1,sectors=decoded,skipped=skipped,
        coverage='all_decodable_indexed_BigWorld_sectors', navigation_coverage_complete=False))
    progress('resolve-resources', decoded=len(decoded), recipe_keys=len(keys))
    recipes, recipe_evidence = load_recipes(client/'client-legacy-references-01',keys)
    hashes = set(direct)
    for recipe in recipes.values():
        hashes.update(x for x in (*recipe.references,*recipe.tail_references) if x)
        if recipe.lods:
            level = min(x[0] for x in recipe.lods)
            hashes.update(x[1] for x in recipe.lods if x[0]==level)
    references = resolve_bundle_references(client/'client-bundle-index-01/bundles.jsonl',hashes)
    targets = references.targets
    target_addresses = {(t['cab'].lower(),t['path']) for t in targets.values()}
    types, mesh_addresses, cab_sources = {}, set(), {}
    for line in (client/'client-catalog-full/catalog.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        source = dict(source=row['source'],sha256=row['sha256'])
        for entry in row['entries']:
            cab = entry['cab'].lower()
            ref = cab,entry['id']
            if ref in target_addresses:
                types[ref] = entry['type']
            if entry['type']==43:
                mesh_addresses.add(ref)
                value = dict(source,cab=entry['cab'])
                old = cab_sources.get(cab)
                if old and old!=value:
                    raise ValueError('Ambiguous mesh CAB source: '+cab)
                cab_sources[cab] = value
    model_targets = {h:t for h,t in targets.items() if types.get((t['cab'].lower(),t['path']))==1}
    non_models = Counter(str(types.get((t['cab'].lower(),t['path']),'unknown'))
        for h,t in targets.items() if h not in model_targets)
    shared = work/'shared'
    if not (shared/'exports.json').exists():
        shared.mkdir(exist_ok=True)
        records = read(client/'collision-import-01/shared/exports.json')
        write_json(shared/'exports.json',records)
    exports = ClientExports(shared,settings,resume=True)
    progress('extract-prefabs', model_resources=len(model_targets),non_model_types=dict(non_models))
    exports.extract(model_targets.values())
    assets = Assets(exports)
    if '--resume-publication' in sys.argv:
        cached = read(work/'resources.json')
        templates, rejected = cached['templates'], cached['rejected']
        if rejected or {h:t['target'] for h,t in templates.items()} != {str(h):t for h,t in model_targets.items()}:
            raise ValueError('Saved templates do not match current resolved resources')
        unknown = cached['unknown_mesh_cabs']
        progress('resume-publication',templates=len(templates))
    else:
        templates, rejected = {}, {}
        for resource,target in model_targets.items():
            try:
                parts, missing = assets.components(target,mesh_addresses)
                templates[str(resource)] = dict(parts=parts,missing=missing,target=target)
            except (ValueError, KeyError, FileNotFoundError) as error:
                rejected[str(resource)] = str(error)
        needed = {p['mesh'][0] for t in templates.values() for p in t['parts'] if p['mesh'] is not None}-exports.cabs
        unknown = sorted(needed-cab_sources.keys())
        progress('extract-meshes', missing_cabs=len(needed),unknown_cabs=len(unknown),rejected_resources=len(rejected))
        exports.extract(cab_sources[cab] for cab in sorted(needed) if cab in cab_sources)
        if needed:
            del assets
            gc.collect()
            assets = Assets(exports)
        write_json(work/'resources.json',dict(templates=templates,rejected=rejected,
            non_model_types=dict(non_models),unresolved_hashes=sorted(hashes-targets.keys()),
            ambiguous=references.ambiguous,unknown_mesh_cabs=unknown))
    packages, results = [], []
    absolute_records = [dict(record,directory=str((exports.output/record['directory']).resolve()))
        for record in exports.records]
    builder_hash = digest(settings.project/'src/mygi/world/importers/scene_package.py')
    for n,sector in enumerate(decoded):
        name = sector['name']
        if name in previous:
            package = previous[name]
            doc = read(source_path(package['directory'],settings)/'scene.json')
            result = dict(name=name,reused=True,summary=doc['summary'])
        else:
            scene = read(Path(sector['file']))
            sector_keys = {i['resource_key32'] for i in scene['instances']}
            local_recipes = {str(k):asdict(v) for k,v in recipes.items()
                if k in sector_keys}
            local_hashes = {i['resource_key64'] for i in scene['instances'] if i['resource_key64']}
            for recipe in local_recipes.values():
                local_hashes.update(h for h in (*recipe['references'],*recipe['tail_references']) if h)
                if recipe['lods']:
                    level = min(x[0] for x in recipe['lods'])
                    local_hashes.update(x[1] for x in recipe['lods'] if x[0]==level)
            directory = work/'sectors'/name
            directory.mkdir(parents=True,exist_ok=True)
            plan = dict(schema=1,instances_source=sector['file'],instances=scene,recipes=local_recipes,
                recipe_sources={str(k):v for k,v in recipe_evidence.items() if str(k) in local_recipes},
                targets={str(h):t for h,t in targets.items() if h in local_hashes})
            local_templates = {h:t for h,t in templates.items() if int(h) in local_hashes}
            # Known non-geometric roots stay accounted for without pretending
            # they are missing prefabs or making them physical obstacles.
            for h in local_hashes & (targets.keys()-model_targets.keys()):
                local_templates[str(h)] = dict(parts=[],missing=[],target=targets[h],
                    resource_type=types.get((targets[h]['cab'].lower(),targets[h]['path'])))
            write_json(directory/'resource-plan.json',plan)
            write_json(directory/'templates.json',dict(templates=local_templates,
                rejected={h:r for h,r in rejected.items() if int(h) in local_hashes}))
            write_json(directory/'exports.json',absolute_records)
            identity = hashlib.sha256(json.dumps(dict(instances=sector['sha256'],builder=builder_hash,
                templates=digest(directory/'templates.json')),sort_keys=True).encode()).hexdigest()
            output = facts/'packages'/f'{name}-{identity[:16]}'
            if not (output/'scene.json').exists():
                staging = output.with_name(output.name+'.building-'+uuid4().hex[:8])
                cell = tuple(map(int,name.split('_')[1:]))
                # Rebind the already loaded registry to this sector's plan.
                # Absolute export paths preserve identical source addressing.
                sector_exports = copy(exports)
                sector_exports.output, sector_exports.records = directory, absolute_records
                build(sector_exports,client,staging,
                    scene_id=name.lower().replace('-','n'),center=[(cell[0]+.5)*1024,0,(cell[1]+.5)*1024],
                    span=1024,title=name,retain_all=True,include_terrain=False,assets=assets)
                publish_directory(staging,output)
            doc = read(output/'scene.json')
            package = dict(name=name,directory=str(output),identity=identity,
                geometry_sha256=doc['geometry_sha256'],summary=doc['summary'])
            result = dict(name=name,reused=False,summary=doc['summary'])
        folder = source_path(package['directory'],settings)
        if digest(folder/doc['object_table']['file'])!=doc['object_table']['sha256']:
            raise ValueError('Object table changed: '+name)
        for mesh in doc['meshes'].values():
            if digest(folder/mesh['file'])!=mesh['sha256']:
                raise ValueError('Mesh changed: '+name)
        packages.append(package)
        results.append(result)
        write_json(facts/'geometry.json',dict(schema=1,packages=packages,completed=len(packages),
            total=len(decoded),navigation_coverage_complete=False,terrain_source='world-heightfields + geometry/terrain-collision',
            scope='all indexed ordinary BigWorld sectors; special namespaces skipped'))
        progress('publish-packages',completed=n+1,total=len(decoded),sector=name,reused=result['reused'])
    totals = Counter()
    for result in results:
        totals.update(result['summary']['layers'])
    report = dict(schema=1,sectors=len(packages),new_sectors=sum(not r['reused'] for r in results),
        reused_sectors=sum(r['reused'] for r in results),layers=dict(totals),results=results,skipped=skipped,
        non_model_resource_types=dict(non_models),rejected_resources=rejected,unknown_mesh_cabs=unknown,
        limitations=['Static model import only; no navigation or holding-surface build.',
            'World activation and omitted transform semantics retain their source uncertainty.',
            'Native terrain remains independently loaded; terrain holes are not repaired here.',
            'Unsupported components remain explicit scene issues; no guessed substitute geometry.'],
        seconds=round(time.monotonic()-started,1))
    write_json(facts/'import-report.json',report)
    complete_terrain(settings,facts,work)
    verify_publication(settings)
    progress('complete',sectors=len(packages),new_sectors=report['new_sectors'],layers=dict(totals))


if __name__=='__main__':
    run()
