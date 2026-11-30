"""Runtime resource allowlist and optional lossless portable ZIP.

Local absolute sources locate this workstation's files. Relative targets plus
generated_files describe a relocated payload.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tomllib
import zipfile

from mygi.config import load_settings
from mygi.world.provenance import source_path


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def python_sources(project, roots):
    """Static local import closure, including package initializers and lazy imports."""
    from importlib.util import resolve_name
    pending=list(roots);seen=set();sources={}
    base=project/'src'
    def file(name):
        path=base.joinpath(*name.split('.'))
        return path/'__init__.py' if path.is_dir() else path.with_suffix('.py')
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);path=file(name)
        if not path.is_file():continue
        sources[name]=path
        parts=name.split('.')
        pending.extend('.'.join(parts[:i]) for i in range(1,len(parts)))
        package=name if path.name=='__init__.py' else name.rpartition('.')[0]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node,ast.Import):
                pending.extend(row.name for row in node.names if row.name.startswith('mygi'))
            elif isinstance(node,ast.ImportFrom):
                module=resolve_name('.'*node.level+(node.module or ''),package) if node.level else node.module
                if module and (module=='mygi' or module.startswith('mygi.')):
                    pending.append(module)
                    pending.extend(module+'.'+row.name for row in node.names)
    return sorted(sources.values())


def surface_payload(settings,config,add,tree):
    from mygi.world.files import contained
    selected=json.loads((settings.project/'config/surface-demo.json').read_text(encoding='utf-8'))
    if 'package' not in selected:raise ValueError('Compile a runtime package before export')
    directory=(settings.project/selected['package']).resolve()
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format')!='navigation-package-v1':raise ValueError('Unsupported runtime package')
    target='data/runtime/mondstadt/'+manifest['identity']
    for name in config['surface']['files']:
        if name.startswith('data/'):source=settings.data/name[5:]
        elif name.startswith('resources/'):source=settings.resources/name[10:]
        else:source=settings.project/name
        add(source,name,'surface-runtime','surface allowlist')
    for name in config['surface']['trees']:tree(settings.project/name,name,'surface-runtime','surface allowlist')
    for path in python_sources(settings.project,config['surface']['code_roots']):
        add(path,path.relative_to(settings.project).as_posix(),'surface-code','offline import closure')
    add(directory/'manifest.json',target+'/manifest.json','runtime-package','sealed installed package')
    for relative,checksum in manifest['files'].items():
        source=contained(directory,directory/relative)
        role=('surface-graph' if '/graphs/' in relative else 'world-mesh' if relative.startswith('shared/') else 'world-display')
        add(source,target+'/'+relative,role,'compiled consumer data',expected=checksum)
    default=next(p for p in manifest['graphs'] if Path(p).name==manifest['default'])
    meta=json.loads((directory/default/'manifest.json').read_text(encoding='utf-8'))
    generated={'config/surface-demo.json':json.dumps(dict(schema=2,package=target),indent=2)+'\n'}
    return generated,meta,[]


def build_index(settings, *, profile='game'):
    if profile not in ('preview', 'game', 'surface'):
        raise ValueError('Unknown resource profile')
    project = settings.project
    config = tomllib.loads((project/'config/resource-index.toml').read_text(encoding='utf-8'))
    entries, missing, optional_absent, mismatches = {}, [], [], []

    def add(path, target, role, reason, *, expected=None, optional=False):
        target = PurePosixPath(target)
        if target.is_absolute() or '..' in target.parts or ':' in str(target):
            raise ValueError('Invalid payload target')
        path = Path(path)
        if not path.is_file():
            (optional_absent if optional else missing).append(dict(target=str(target), reason=reason))
            return
        actual = sha256(path)
        if expected is not None and actual != expected:
            mismatches.append(dict(target=str(target), expected=expected, actual=actual))
        value = dict(source=str(path.resolve()), target=str(target), role=role,
                     bytes=path.stat().st_size, sha256=actual, required_by=[reason])
        old = entries.get(str(target))
        if old:
            if old['sha256'] != actual:
                raise ValueError('Conflicting payload target: '+str(target))
            if reason not in old['required_by']:
                old['required_by'].append(reason)
        else:
            entries[str(target)] = value

    def tree(path, target, role, reason):
        if not path.is_dir():
            missing.append(dict(target=target, reason=reason))
            return
        for file in sorted(path.rglob('*')):
            if file.is_file() and not any(p in {'__pycache__', '.git', 'node_modules', 'bin', 'obj'}
                                          for p in file.relative_to(path).parts):
                add(file, str(PurePosixPath(target)/file.relative_to(path).as_posix()), role, reason)

    def configured(name):
        if name.startswith('resources/'):
            return settings.resources/name.removeprefix('resources/')
        if name.startswith('data/'):
            return settings.data/name.removeprefix('data/')
        return project/name

    if profile=='surface':
        generated,meta,invalid=surface_payload(settings,config,add,tree)
        mismatches.extend(invalid)
        sizes=Counter()
        for entry in entries.values():sizes[entry['role']]+=entry['bytes']
        return dict(schema=1,profile=profile,complete=not missing and not mismatches,
                    scope='Active surface graph and selected world display; no game execution or world rebuild sources.',
                    files=sorted(entries.values(),key=lambda e:e['target']),generated_files=generated,
                    bytes=sum(sizes.values()),bytes_by_role=dict(sizes),missing=missing,mismatches=mismatches,
                    optional_absent=optional_absent,selection=meta['selection'],storage_roles=config['storage'],
                    excluded=['legacy Planner','NavProbe','.NET','game perception','developer local.toml',
                              'execution state','research','raw world rebuilding exports'])

    for name in config['runtime']['files']:
        add(configured(name), name, 'runtime', 'runtime allowlist')
    for name in config['runtime']['trees']:
        tree(project/name, name, 'runtime', 'runtime allowlist')
    for name in config['runtime']['optional']:
        add(project/name, name, 'runtime', 'optional calibrated motion profile', optional=True)
    # Only the installed .NET 10 runtime, not the SDK, is needed by NavProbe.
    dotnet = settings.dotnet.parent
    frameworks = sorted((dotnet/'shared/Microsoft.NETCore.App').glob('10.*'))
    hosts = sorted((dotnet/'host/fxr').glob('10.*'))
    if not frameworks or not hosts:
        missing.append(dict(target='resources/tools/dotnet-sdk10', reason='.NET 10 runtime and host'))
    for directory in [*frameworks, *hosts]:
        tree(directory, 'resources/tools/dotnet-sdk10/'+directory.relative_to(dotnet).as_posix(),
             'runtime', 'NavProbe .NET 10 host')

    from mygi.world.scenes import SceneRepository
    repository, relocations, scenes = SceneRepository(settings), {}, []
    registry = tomllib.loads((project/'config/scenes.toml').read_text(encoding='utf-8'))['scenes']
    for scene_id in sorted(registry):
        ref = repository.get(scene_id)  # Verify the registered navigation binding.
        document = repository.document(scene_id)
        directory = repository.package_directory(scene_id)
        target = 'resources/scenes/'+registry[scene_id]['package']
        add(directory/'scene.json', target+'/scene.json', 'scene', scene_id)
        for category in ('meshes', 'chunks'):
            for key, asset in document[category].items():
                path = (repository.render_mesh(scene_id, key) if category == 'meshes'
                        else repository.chunk(scene_id, key))
                add(path, target+'/'+asset['file'], 'scene', scene_id, expected=asset['sha256'])
        table = document.get('object_table')
        if table:
            path = repository._contained(directory, table['file'])
            add(path, target+'/'+table['file'], 'scene', scene_id, expected=table['sha256'])
        scenes.append(dict(id=scene_id, navigation_ready=ref.navigation_ready,
                           execution_blockers=list(ref.execution_blockers)))
        if not ref.navigation_ready:
            continue
        directory = repository.directory(scene_id)
        build = json.loads((directory/'build.json').read_text(encoding='utf-8'))
        nav_target = 'resources/navigation/'+document['navigation']['directory']
        for name, expected in [('build.json', document['navigation']['metadata_sha256']),
                               ('input.meshbin', build['geometry_sha256']),
                               ('navmesh.bin', build['navmesh_sha256']),
                               ('polygons.json', build['polygons_sha256'])]:
            add(directory/name, nav_target+'/'+name, 'navigation', scene_id, expected=expected)
        for tile in build.get('water_tiles', []):
            original, digest = tile['source'].rsplit(' sha256:', 1)
            # Preserve source identity; make its resolver portable via a small registry.
            relative = 'runtime-water/'+digest+'.raw'
            add(source_path(original, settings), 'resources/'+relative, 'water', scene_id, expected=digest)
            relocations[original] = relative

    # Layer-two holding preparation selects one independently stored source.
    holding = project/'config/holding-surfaces.toml'
    if holding.is_file():
        reference = tomllib.loads(holding.read_text(encoding='utf-8'))['source']
        add(project/reference, reference, 'reference-data', 'config/holding-surfaces.toml')

    # Motion profiles validate evidence paths even when used offline.
    for name in ('config/traveler-motion-trial.toml', 'config/traveler-motion.toml'):
        path = project/name
        if path.is_file():
            for evidence in tomllib.loads(path.read_text(encoding='utf-8')).get('evidence', []):
                if Path(evidence).is_absolute() or '..' in Path(evidence).parts:
                    raise ValueError('Motion evidence is outside the project')
                add(project/evidence, evidence, 'motion-evidence', name)

    if profile == 'game':
        game = config['game']
        for name in game['files']:
            add(configured(name), name, 'perception', 'game observation')
        for name in game['optional']:
            add(configured(name), name, 'perception', 'optional glide recognition', optional=True)
        for name in game['map_features']:
            add(settings.map_features/name, 'resources/map-features/'+name, 'perception', 'localization and teleport')
        for name in game['ocr']:
            target = 'resources/ocr/'+name
            if settings.ocr_assets is None:
                missing.append(dict(target=target, reason='configure paths.ocr_assets'))
            else:
                add(settings.ocr_assets/name, target, 'perception', 'teleport OCR')

    generated = {'docs/resource-locations.json': json.dumps(relocations, ensure_ascii=False, indent=2)+'\n',
                 'config/local.toml': '[paths]\nmap_features = "resources/map-features"\nocr_assets = "resources/ocr"\n'}
    sizes = Counter()
    for entry in entries.values():
        sizes[entry['role']] += entry['bytes']
    return dict(schema=1, profile=profile, complete=not missing and not mismatches,
                scope='Current registered scenes; not whole-world preprocessing or game acceptance.',
                files=sorted(entries.values(), key=lambda e:e['target']), generated_files=generated,
                bytes=sum(sizes.values()), bytes_by_role=dict(sizes), missing=missing,
                mismatches=mismatches, optional_absent=optional_absent, scenes=scenes,
                storage_roles=config['storage'],
                excluded=['developer local.toml', '.venv', 'node_modules', 'historical records',
                          'user state', 'unregistered scenes', 'whole-region preparation', 'research tools'])


def write_archive(index, output):
    """Stream verified resources and portable overrides; publish only on success.

    The ZIP is a download/storage format. Extraction restores original resource
    bytes, including sealed manifests, so runtime identities and precision stay
    unchanged. No original resource is modified or removed.
    """
    if not index['complete']:raise ValueError('Cannot archive an incomplete resource index')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.name+'.pending')
    generated=index['generated_files'];members=[];seen=set()
    def target(name):
        name=str(name);path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name or name=='payload-manifest.json':
            raise ValueError('Invalid archive target')
        if name in seen:raise ValueError('Duplicate archive target')
        seen.add(name);return name
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for row in index['files']:
            if row['target'] in generated:continue
            name=target(row['target']);digest=hashlib.sha256();size=0
            with Path(row['source']).open('rb') as source, archive.open(name,'w',force_zip64=True) as dest:
                while chunk:=source.read(1024*1024):
                    digest.update(chunk);size+=len(chunk);dest.write(chunk)
            if digest.hexdigest()!=row['sha256'] or size!=row['bytes']:
                raise ValueError('Resource changed while packaging: '+name)
            members.append(dict(target=name,bytes=size,sha256=digest.hexdigest(),role=row['role']))
        for name,content in sorted(generated.items()):
            name=target(name);data=content.encode('utf-8');archive.writestr(name,data)
            members.append(dict(target=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),role='portable-config'))
        manifest=dict(schema=1,profile=index['profile'],scope=index['scope'],
                      unpacked_bytes=sum(row['bytes'] for row in members),files=members)
        archive.writestr('payload-manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8'))
    temporary.replace(output)
    return dict(path=str(output.resolve()),archive_bytes=output.stat().st_size,
                unpacked_bytes=manifest['unpacked_bytes'],files=len(members))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path)
    parser.add_argument('--profile', choices=('preview', 'game', 'surface'), default='game')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive',type=Path,help='Write a verified, lossless portable ZIP after a complete index')
    args = parser.parse_args()
    result = build_index(load_settings(args.project), profile=args.profile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in {'files', 'generated_files', 'storage_roles'}},
                     ensure_ascii=False, indent=2))
    if not result['complete']:
        raise SystemExit(1)
    if args.archive:print(json.dumps(write_archive(result,args.archive),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
