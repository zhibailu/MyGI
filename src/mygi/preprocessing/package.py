"""Build a relocatable consumer package without changing preparation sources."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from mygi.world.regions import RegionalScenes
from mygi.world.build_runtime import compile_world
from .source import SurfaceGraph, require_certified
from mygi.world.files import contained, verified
from .store import digest, file_digest, write_json
from .compile import compile_graph


def compile_package(settings, destination, *, source_directory=None, source_directories=None,
                    world_selections=None, progress=print):
    if source_directory is not None and source_directories is not None:
        raise ValueError('Use either a single source override or an explicit source collection')
    config=json.loads((settings.project/'config/surface-build.json').read_text(encoding='utf-8'))
    sources=[settings.preparation_source(settings.project/p).resolve()
             for p in (config['sources'] if source_directories is None else source_directories)]
    default=config['default']
    if source_directory is not None:
        source_directory=settings.preparation_source(source_directory).resolve()
        default=json.loads((source_directory/'manifest.json').read_text(encoding='utf-8'))['selection']
        sources=[p for p in sources if json.loads((p/'manifest.json').read_text(encoding='utf-8'))['selection']!=default]+[source_directory]
    entries=[(p,json.loads((p/'manifest.json').read_text(encoding='utf-8'))) for p in sources]
    # Check every retained source, not only the block replaced in this invocation.
    for _, meta in entries:
        require_certified(meta)
    if len({m['selection'] for _,m in entries})!=len(entries):raise ValueError('Duplicate source block')
    selections=[m['selection'] for _,m in entries]
    world_selections=(list(dict.fromkeys([*config.get('world_selections',()),*selections]))
                      if world_selections is None else list(world_selections))
    if len(set(world_selections))!=len(world_selections) or not set(selections)<=set(world_selections):
        raise ValueError('World selections must contain each graph block exactly once')
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.pending-', dir=destination) as temporary:
        staging = Path(temporary)
        world = compile_world(RegionalScenes(settings), world_selections, staging,
                              display_step=config['guidance_step_metres'],progress=progress)
        graphs=[];default_selection=default;default=None
        for directory,meta in entries:
            selection=meta['selection'];progress('compiling graph '+selection,flush=True)
            parent=staging/'blocks'/selection/'graphs';parent.mkdir(parents=True)
            cached=compile_graph(SurfaceGraph(directory),settings.data/'navigation/runtime-cache'/selection,
                cell_metres=config['surface_cell_metres'],guidance_step=config['guidance_step_metres'],
                aliases=config.get('aliases',{}).get(selection,()),progress=progress)
            compiled=parent/cached.name
            # Cache and package live under the same data root. NTFS hard links
            # share immutable bytes locally; ZIP exports remain ordinary files.
            shutil.copytree(cached,compiled,copy_function=os.link)
            graphs.append(compiled.relative_to(staging).as_posix())
            if selection==default_selection:default=compiled.name
        if default is None:raise ValueError('Default graph was not compiled')
        files = {p.relative_to(staging).as_posix():file_digest(p) for p in staging.rglob('*') if p.is_file()}
        identity = digest(files)
        manifest = dict(schema=1, format='navigation-package-v1', identity=identity,
                        default=default, graphs=graphs, files=files, **world)
        write_json(staging/'manifest.json', manifest)
        output = destination/identity
        if output.exists():
            if json.loads((output/'manifest.json').read_text(encoding='utf-8')) != manifest:
                raise ValueError('Conflicting immutable runtime package')
        else:
            staging.rename(output)
        verify_package(output)
        return output


def verify_package(package):
    """Audit the whole immutable package before any activation side effect."""
    package=Path(package).resolve()
    meta=json.loads((package/'manifest.json').read_text(encoding='utf-8'))
    if meta.get('format')!='navigation-package-v1' or not meta.get('files'):
        raise ValueError('Only sealed navigation packages can be activated')
    if meta.get('identity')!=package.name or digest(meta['files'])!=meta['identity']:
        raise ValueError('Runtime package identity mismatch')
    for name, checksum in meta['files'].items():
        verified(contained(package,package/name),checksum)
    graphs=meta.get('graphs',[])
    if not graphs or len(set(graphs))!=len(graphs):
        raise ValueError('Missing or duplicate runtime graphs')
    identities=[]
    for relative in graphs:
        directory=contained(package,package/relative)
        manifest=directory/'manifest.json'
        if manifest.relative_to(package).as_posix() not in meta['files']:
            raise ValueError('Runtime graph is not sealed by the package')
        graph=json.loads(manifest.read_text(encoding='utf-8'))
        if (graph.get('format')!='surface-runtime-v2' or graph.get('geometry_ready') is not True
                or graph.get('pending')!=0):
            raise ValueError('Runtime package contains an unfinished graph: '+str(graph.get('selection','?')))
        if graph.get('identity')!=directory.name:
            raise ValueError('Runtime graph identity mismatch')
        for name, checksum in graph['files'].items():
            path=contained(directory,directory/name)
            if meta['files'].get(path.relative_to(package).as_posix())!=checksum:
                raise ValueError('Runtime graph contents differ from the package seal')
        identities.append(graph['identity'])
    if meta.get('default') not in identities:
        raise ValueError('Default runtime graph is missing')
    return meta


def activate_package(settings, package, *, source_directory=None):
    package=Path(package).resolve()
    relative_package=package.relative_to(settings.project.resolve()).as_posix()
    verify_package(package)
    if source_directory is not None:
        config_path=settings.project/'config/surface-build.json'
        config=json.loads(config_path.read_text(encoding='utf-8'))
        source_directory=settings.preparation_source(source_directory).resolve()
        selection=json.loads((source_directory/'manifest.json').read_text(encoding='utf-8'))['selection']
        sources=[p for p in config['sources'] if json.loads((settings.preparation_source(settings.project/p)/'manifest.json').read_text(encoding='utf-8'))['selection']!=selection]
        if source_directory.is_relative_to(settings.surface_graphs.resolve()):
            source=Path('data/navigation/surface-graphs')/source_directory.relative_to(settings.surface_graphs.resolve())
        else:
            source=source_directory.relative_to(settings.project) if source_directory.is_relative_to(settings.project) else source_directory
        config.update(default=selection,sources=[*sources,source.as_posix()]);write_json(config_path,config)
    write_json(settings.project/'config/surface-demo.json',dict(schema=2,package=relative_package))
