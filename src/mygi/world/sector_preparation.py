"""Prepare source-addressed sector facts without navigation or game dependencies."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import struct
import tomllib

from mygi.files import write_json, publish_directory
from .instances import decode
from .landmarks import load_teleports
from .importers.client_exports import ClientExports


def _rows(path, encoding='utf-8'):
    with path.open(encoding=encoding) as stream:
        for line in stream:
            yield json.loads(line)


def inventory(settings):
    config = tomllib.loads((settings.project/'config/preprocessing.toml').read_text(encoding='utf-8'))
    sources = {k: settings.preparation_resources/v for k,v in config['sources'].items()}
    region = config['mondstadt']
    portals = [p for p in load_teleports(settings.data/'teleports.json')
               if p.country == region['country']]
    anchors = [p for p in portals if region['excluded_region'] not in p.areas]
    excluded = [p for p in portals if region['excluded_region'] in p.areas]
    if not anchors:
        raise ValueError('No authoritative region anchors')
    # A source inventory envelope is not an administrative border or a navigation mask.
    cells = {(int(p.arrival_x//1024), int(p.arrival_z//1024)) for p in anchors}
    metadata = sources['sector_metadata']
    source_identity = json.loads((metadata/'source.json').read_text(encoding='utf-8'))['sha256'].lower()
    archives, water_targets = [], []
    for row in _rows(sources['catalog'], 'utf-8-sig'):
        if row['sha256'].lower() == source_identity:
            archives.append(dict(source=row['source'], sha256=source_identity))
        for entry in row.get('entries', ()):
            match = re.fullmatch(r'BigWorld_(-?\d+)_(-?\d+)_WaterTile_\d+', entry.get('name',''))
            if match:
                x,z = map(int,match.groups())
                if any(abs(x-a)<=1 and abs(z-b)<=1 for a,b in cells):
                    water_targets.append(dict(cab=entry['cab'],source=row['source'],sha256=row['sha256']))
    if len(archives) != 1:
        raise ValueError('Sector metadata needs one unambiguous source archive')
    sectors, payloads = [], []
    for row in _rows(metadata/'assets.jsonl'):
        for entry in row['entries']:
            match = re.fullmatch(r'BigWorld_(-?\d+)_(-?\d+)_Index', entry.get('name', ''))
            if match:
                cell = tuple(map(int, match.groups()))
                if any(abs(cell[0]-x)<=1 and abs(cell[1]-z)<=1 for x,z in cells):
                    sectors.append(dict(name=entry['name'].removesuffix('_Index'), cell=cell,
                                        cab=row['cab'], path=entry['id'], **archives[0]))
            if entry['kind'] == 'asset':
                payloads.append(dict(cab=row['cab'], path=entry['path'], size=entry['bytes'], **archives[0]))
    present = {tuple(s['cell']) for s in sectors}
    heights = json.loads((settings.preparation_resources/'world-heightfields/index.json').read_text(encoding='utf-8'))
    height_cells = {tuple(t['tile']) for t in heights['tiles']}
    return dict(schema=1, region='mondstadt', scope=config['mondstadt'],
                coverage_kind='source_inventory_envelope_not_verified_region_border',
                anchors=[dict(id=p.id, areas=p.areas, xyz=[p.arrival_x,p.arrival_y,p.arrival_z]) for p in anchors],
                excluded_anchors=[dict(id=p.id, areas=p.areas) for p in excluded],
                anchor_cells=sorted(cells), missing_anchor_sectors=sorted(cells-present),
                missing_anchor_terrain=sorted(cells-height_cells), sectors=sectors, payloads=payloads,
                water_targets=water_targets,
                source_available=Path(archives[0]['source']).is_file(),
                metadata_sha256=hashlib.sha256((metadata/'assets.jsonl').read_bytes()).hexdigest(),
                existing_exports=[str(p) for p in sorted((settings.preparation_resources/'client-data').glob('*/resource-plan.json'))],
                navigation_coverage_complete=False)


def decode_sectors(settings, report, progress, check):
    """Match by indexed length then validate every group/record; never guess archive order."""
    config = tomllib.loads((settings.project/'config/preprocessing.toml').read_text(encoding='utf-8'))
    sources = {k:settings.preparation_resources/v for k,v in config['sources'].items()}
    output = sources['sector_exports']
    exports = ClientExports(output, settings, resume=(output/'exports.json').is_file(), check=check)
    check()
    exports.extract(report['sectors'])
    def paths():
        result = {}
        for record in exports.records:
            directory = output/record['directory']
            data = json.loads((directory/'index.json').read_text(encoding='utf-8'))
            for cab in data['files']:
                result[cab['fileName'].lower()] = directory/cab['fileName']
        return result
    directories = paths()
    by_size = defaultdict(list)
    for payload in report['payloads']:
        by_size[payload['size']].append(payload)
    wanted = []
    for sector in report['sectors']:
        raw = (directories[sector['cab'].lower()]/f"{sector['path']}.raw").read_bytes()
        wanted.extend(by_size[struct.unpack_from('<i',raw,len(raw)-12)[0]])
    check()
    exports.extract(wanted)
    directories = paths()
    root = sources['facts']
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for sector in report['sectors']:
        check()
        index = directories[sector['cab'].lower()]/f"{sector['path']}.raw"
        raw = index.read_bytes()
        length = struct.unpack_from('<i',raw,len(raw)-12)[0]
        valid = []
        for payload in by_size[length]:
            path = directories[payload['cab'].lower()]/f"{payload['path']}.bindata"
            try:
                data = decode(index,path)
            except ValueError:
                continue
            valid.append((data,payload))
        if len(valid) != 1:
            raise ValueError(f"{sector['name']}: {len(valid)} structurally valid payloads")
        data,payload = valid[0]
        destination = root/'sectors'/sector['name']/'instances.json'
        destination.parent.mkdir(parents=True,exist_ok=True)
        write_json(destination,data)
        results.append(dict(name=sector['name'],cell=sector['cell'],instances=len(data['instances']),
                            file=str(destination.relative_to(root)),
                            sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                            index=sector,payload=payload,geometry_resolved=False,activation_resolved=False))
        progress(stage='decode-sectors',completed=len(results),total=len(report['sectors']),sector=sector['name'])
    manifest = dict(schema=1,region='mondstadt',scope=report['scope'],sectors=results,
                    navigation_coverage_complete=False,
                    limitations=['Sector transforms are facts, not complete collision geometry.',
                                 'Neighbor sectors are retained whole; region labels are not mesh clipping planes.'])
    write_json(root/'manifest.json',manifest)
    return manifest


def restore_sectors(settings, manifest, progress, check):
    """Restore source prefabs and original meshes, reusing identity-matched exports."""
    from .importers.restore_scene import prepare, dependencies
    from .prepared import digest

    config = tomllib.loads((settings.project/'config/preprocessing.toml').read_text(encoding='utf-8'))
    root = settings.preparation_resources/config['sources']['facts']
    client = settings.preparation_resources/'client-data'
    inputs = {str(p):digest(p) for p in (
        settings.project/'src/mygi/world/importers/restore_scene.py',
        settings.project/'src/mygi/world/importers/physics_components.py',
        settings.project/'src/mygi/world/importers/client_exports.py',
        settings.project/'src/mygi/world/resources.py',settings.client_probe,
        client/'client-bundle-index-01/bundles.jsonl',client/'client-catalog-full/catalog.jsonl')}
    reusable = {}
    for path in sorted(client.glob('*/resource-plan.json')):
        plan = json.loads(path.read_text(encoding='utf-8'))
        scene = plan.get('instances', {})
        if scene.get('index_sha256') and scene.get('payload_sha256'):
            reusable[(scene['index_sha256'], scene['payload_sha256'])] = path.parent
    results = []
    for sector in manifest['sectors']:
        check()
        path = root/sector['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != sector['sha256']:
            raise ValueError('Sector facts changed: '+sector['name'])
        scene = json.loads(path.read_text(encoding='utf-8'))
        identity = (scene['index_sha256'], scene['payload_sha256'])
        output = reusable.get(identity, client/'mondstadt-original-01'/sector['name'])
        progress(stage='restore-sectors', completed=len(results), total=len(manifest['sectors']),
                 sector=sector['name'], exports=str(output))
        cache_key = dict(schema=1,instances=sector['sha256'],inputs=inputs)
        memo = output/'restore-cache.json'
        cached = None
        if memo.is_file():
            candidate = json.loads(memo.read_text(encoding='utf-8'))
            if candidate['identity'] == cache_key:
                for name,expected in candidate['files'].items():
                    check()
                    if not (output/name).is_file() or digest(output/name) != expected:
                        raise ValueError('Restored source export changed: '+str(output/name))
                cached = candidate['result']
        if cached is not None:
            results.append(cached)
            report = dict(schema=1,scope=manifest['scope'],sectors=results,completed=len(results),
                          total=len(manifest['sectors']),navigation_coverage_complete=False)
            write_json(root/'restoration.json',report)
            progress(stage='restore-sectors',completed=len(results),total=len(manifest['sectors']),sector=sector['name'])
            continue
        exports = ClientExports(output, settings, resume=(output/'exports.json').is_file(), check=check)
        # A changed importer invalidates resource selection as well as templates.
        plan = prepare(exports, client, path)
        if plan['instances'] != scene:
            raise ValueError('Resume sector differs from resource plan: '+sector['name'])
        check()
        exports.extract(plan['targets'].values())
        check()
        dependencies(exports, client, plan)
        templates = json.loads((output/'templates.json').read_text(encoding='utf-8'))
        row = dict(name=sector['name'], instances_sha256=sector['sha256'], exports=str(output),
                   resources=len(plan['targets']), unresolved_resources=plan['unresolved_resources'],
                   rejected=templates['rejected'], unresolved_cabs=templates['unresolved_cabs'],
                   ambiguous_cabs=templates['ambiguous_cabs'],
                   templates_sha256=hashlib.sha256((output/'templates.json').read_bytes()).hexdigest())
        files = [output/name for name in ('resource-plan.json','templates.json','exports.json')]
        files.extend(p for record in exports.records for p in (output/record['directory']).rglob('*') if p.is_file())
        hashes = {}
        for file in files:
            check()
            hashes[str(file.relative_to(output))] = digest(file)
        write_json(memo,dict(identity=cache_key,files=hashes,result=row))
        results.append(row)
        report = dict(schema=1, scope=manifest['scope'], sectors=results,
                      completed=len(results), total=len(manifest['sectors']),
                      navigation_coverage_complete=False)
        write_json(root/'restoration.json', report)
        progress(stage='restore-sectors', completed=len(results), total=len(manifest['sectors']),
                 sector=sector['name'])
    return report


def build_packages(settings, restoration, inventory_report, progress, check):
    """Publish complete source objects, and a native water survey, atomically per package."""
    from uuid import uuid4
    from .prepared import digest
    from .importers.scene_package import build

    config = tomllib.loads((settings.project/'config/preprocessing.toml').read_text(encoding='utf-8'))
    root = settings.preparation_resources/config['sources']['facts']
    packages = []
    builder_hash = digest(settings.project/'src/mygi/world/importers/scene_package.py')
    for sector in restoration['sectors']:
        check()
        exports = Path(sector['exports'])
        identity = hashlib.sha256(json.dumps(dict(builder=builder_hash,
            instances=sector['instances_sha256'],templates=sector['templates_sha256']),sort_keys=True).encode()).hexdigest()
        output = root/'packages'/f"{sector['name']}-{identity[:16]}"
        progress(stage='build-geometry',completed=len(packages),total=len(restoration['sectors']),sector=sector['name'])
        if not (output/'scene.json').is_file():
            temporary = output.with_name(output.name+'.building-'+uuid4().hex[:8])
            cell = tuple(map(int,sector['name'].split('_')[1:]))
            build(ClientExports(exports,settings,resume=True,check=check),settings.preparation_resources/'client-data',temporary,
                  scene_id=sector['name'].lower().replace('-','n'),center=[(cell[0]+.5)*1024,0,(cell[1]+.5)*1024],
                  span=1024,title=sector['name'],retain_all=True,include_terrain=False,check=check)
            publish_directory(temporary,output)
        document = json.loads((output/'scene.json').read_text(encoding='utf-8'))
        # Read every source mesh on resume too: file presence is not integrity.
        for mesh in document['meshes'].values():
            check()
            if digest(output/mesh['file']) != mesh['sha256']:
                raise ValueError('Prepared mesh changed: '+str(output/mesh['file']))
        if digest(output/document['object_table']['file']) != document['object_table']['sha256']:
            raise ValueError('Prepared object table changed')
        packages.append(dict(name=sector['name'],directory=str(output),identity=identity,
                             geometry_sha256=document['geometry_sha256'],summary=document['summary']))
        write_json(root/'geometry.json',dict(schema=1,packages=packages,completed=len(packages),
                   total=len(restoration['sectors']),navigation_coverage_complete=False))
    check()
    progress(stage='extract-water',completed=0,total=len(inventory_report['water_targets']))
    water_root = settings.preparation_resources/config['sources']['water_exports']
    water = ClientExports(water_root,settings,resume=(water_root/'exports.json').is_file(),check=check)
    water.extract(inventory_report['water_targets'])
    directories = [str(water_root/row['directory']) for row in water.records]
    report = dict(schema=1,packages=packages,water_exports=directories,
                  source_inventory=inventory_report,completed=len(packages),total=len(restoration['sectors']),
                  navigation_coverage_complete=False)
    write_json(root/'geometry.json',report)
    return report
