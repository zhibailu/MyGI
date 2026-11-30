"""Build and query copied client geometry in world XYZ, without game control."""

from mygi.config import load_settings

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from mygi.world.geometry import ClientGeometryAssets, TriangleScene
from mygi.world.heightfield import HeightAtlas
from mygi.world.registry import WorldAreaRegistry

HEIGHTS = load_settings().preparation_resources/'world-heightfields'
COLLISION = load_settings().preparation_resources/'geometry/terrain-collision'
RENDER = load_settings().preparation_resources/'geometry/render-proxy'
VARIANTS = load_settings().preparation_resources/'geometry/conditional-render-proxy'


def load_variants(path: Path) -> TriangleScene:
    scene = TriangleScene(path)
    if scene.kind!='render_proxy' or scene.index.get('activation')!='unresolved_scene_variant':
        raise ValueError('Expected separately imported, unresolved render scene variants')
    return scene


def build(exports: Path, output: Path,kind='collision',extra_exports=(),registry_path=None,variants_only=False):
    if variants_only and kind!='render_proxy':
        raise ValueError('Variants are render proxies, not physical collision')
    output.mkdir(parents=True,exist_ok=False)
    sources = []
    registry = WorldAreaRegistry.load(registry_path) if registry_path else None
    directories = []
    extra_sources = []
    for directory in (exports,*extra_exports):
        if (directory/'sources.json').exists():
            batch = json.loads((directory/'sources.json').read_text(encoding='utf-8'))
            directories.extend(directory/e['directory'] for e in batch)
            sources.extend(dict(e,export_directory=str(directory.resolve())) for e in batch)
            continue
        index = json.loads((directory/'index.json').read_text(encoding='utf-8-sig'))
        with Path(index['input']).open('rb') as source:
            digest = hashlib.file_digest(source,'sha256').hexdigest()
        extra_sources.append(dict(directory=str(directory.resolve()),source=index['input'],sha256=digest))
        directories.append(directory)
    assets = ClientGeometryAssets(directories,
                                  frozenset(registry.records) if registry else frozenset(),variants_only)
    prefabs = assets.prefabs[kind]
    tiles = sorted(prefabs)
    result = dict(kind=kind,tiles=[],rejected=[],sources=sources,extra_sources=extra_sources,
        activation='unresolved_scene_variant' if variants_only else 'constant_group',
        world_registry=(dict(source=str(registry.source.resolve()),sha256=registry.sha256,
                             area_count=len(registry.records)) if registry else None),
        coordinate_frame=('Unity Teyvat world XYZ; Y up; tile origin from TerrainMesh prefab name'
            if kind=='collision' else 'Unity Teyvat world XYZ; original HLOD vertices and prefab transforms'),
        limitations=[('TerrainMesh collision only; generic props, architecture and quest state not decoded'
            if kind=='collision' else 'Simplified client HLOD render proxy, NOT physical collision'),
            'All vertical intersections retained; no runtime layer or avatar altitude selected',
            ('Collider PPtr recovered by unique valid reference, not a complete custom collider decoder'
             if kind=='collision' else 'MeshFilter references parsed; HLOD excludes some small objects and states')])
    triangles,accepted = 0,0
    for tile in tiles:
        pieces = []
        # A failure is recorded per prefab; never invent an identity transform.
        for key,name in prefabs[tile]:
            try:
                pieces.append(assets.piece(key,name,tile,kind))
            except (ValueError,KeyError,OSError) as error:
                result['rejected'].append(dict(cab=key,name=name,reason=str(error)))
        if not pieces:
            continue
        merged = trimesh.util.concatenate([trimesh.Trimesh(p.vertices,p.faces,process=False) for p in pieces])
        file = f'{tile[0]}_{tile[1]}.npz'
        np.savez_compressed(output/file,vertices=merged.vertices,faces=merged.faces)
        provenance = []
        for piece in pieces:
            provenance.append(dict(name=piece.name,mesh_cab=piece.mesh_cab,mesh_id=piece.mesh_id,
                component_cab=piece.component_cab,component_id=piece.component_id,
                reference_offset=piece.reference_offset,triangles=len(piece.faces),scene_group=piece.scene_group))
        result['tiles'].append(dict(tile=tile,file=file,bounds=merged.bounds.tolist(),pieces=provenance))
        triangles += len(merged.faces)
        accepted += len(pieces)
        print(f'{tile}: {len(pieces)} pieces, {len(merged.faces)} triangles',flush=True)
    result.update(accepted_pieces=accepted,triangles=triangles)
    (output/'index.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(tiles=len(result['tiles']),pieces=accepted,triangles=triangles,
                         rejected=len(result['rejected']))))


def validate(scene_path: Path,height_path: Path,output: Path,render_path: Path | None=None,
             variant_path: Path | None=None):
    output.mkdir(parents=True,exist_ok=False)
    scene = TriangleScene(scene_path)
    heights = HeightAtlas.load(height_path)
    data = json.loads((load_settings().data/'teleports.json').read_text(encoding='utf-8-sig'))
    anchors = [p for s in data['data'] if s['sceneId']==3 for p in s['points']]
    xz = [[p['tranPosition'][0],p['tranPosition'][2]] for p in anchors]
    start = perf_counter()
    columns = scene.columns(xz)
    render = TriangleScene(render_path) if render_path else None
    render_columns = render.columns(xz) if render else [[] for _ in anchors]
    variants = load_variants(variant_path) if variant_path else None
    variant_columns = variants.columns(xz) if variants else [[] for _ in anchors]
    cold_seconds = perf_counter()-start
    rows = []
    for point,column,render_column,variant_column in zip(anchors,columns,render_columns,variant_columns):
        x,y,z = point['tranPosition']
        try:
            ground = heights.ground_y(x,z)
        except KeyError:
            ground = None
        candidates = column+([] if ground is None else [ground])
        rows.append(dict(id=point['id'],xyz=[x,y,z],base_y=ground,collision_y=column,
            render_proxy_y=render_column,
            conditional_render_y=variant_column,
            nearest_candidate_delta=min((h-y for h in candidates),key=abs) if candidates else None,
            nearest_with_render_delta=min((h-y for h in candidates+render_column),key=abs)
                if candidates+render_column else None,
            nearest_with_variants_delta=min((h-y for h in candidates+render_column+variant_column),key=abs)
                if candidates+render_column+variant_column else None))
    start = perf_counter()
    scene.columns(xz)
    warmed_ms = (perf_counter()-start)*1000/len(anchors)
    deltas = np.abs([r['nearest_candidate_delta'] for r in rows if r['nearest_candidate_delta'] is not None])
    render_deltas = np.abs([r['nearest_with_render_delta'] for r in rows if r['nearest_with_render_delta'] is not None])
    variant_deltas = np.abs([r['nearest_with_variants_delta'] for r in rows if r['nearest_with_variants_delta'] is not None])
    report = dict(anchors=rows,total=len(rows),with_collision=sum(bool(r['collision_y']) for r in rows),
        with_any_surface=len(deltas),nearest_candidate_within_1=int(np.sum(deltas<=1)),
        nearest_candidate_within_2=int(np.sum(deltas<=2)),
        with_render_proxy=sum(bool(r['render_proxy_y']) for r in rows),
        including_render_with_any_surface=len(render_deltas),
        including_render_within_1=int(np.sum(render_deltas<=1)),
        including_render_within_2=int(np.sum(render_deltas<=2)),
        with_conditional_render=sum(bool(r['conditional_render_y']) for r in rows),
        including_variants_within_1=int(np.sum(variant_deltas<=1)),
        including_variants_within_2=int(np.sum(variant_deltas<=2)),
        conditional_activation_resolved=False,
        nearest_candidate_abs_quantiles=np.percentile(deltas,[0,25,50,75,90,100]).tolist(),
        cold_query_seconds=cold_seconds,warmed_collision_ms_per_point=warmed_ms,
        interpretation='Nearest candidate uses known anchor Y as an oracle: checks map alignment/coverage ONLY, not layer-selection accuracy',
        avatar_y_accuracy=None,movement_prediction_accuracy=None)
    (output/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='anchors'},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('demo',help='Offline reference-point queries; default when run from VS Code')
    create = sub.add_parser('build')
    create.add_argument('exports',type=Path)
    create.add_argument('output',type=Path)
    create.add_argument('--kind',choices=['collision','render_proxy'],default='collision')
    create.add_argument('--extra-export',type=Path,action='append',default=[])
    create.add_argument('--world-registry',type=Path)
    create.add_argument('--variants',action='store_true',help='Separate non-Constant scene groups; activation unresolved')
    check = sub.add_parser('validate')
    check.add_argument('scene',type=Path)
    check.add_argument('heights',type=Path)
    check.add_argument('output',type=Path)
    check.add_argument('--render',type=Path)
    check.add_argument('--variants',type=Path)
    query = sub.add_parser('query')
    query.add_argument('scene',type=Path)
    query.add_argument('heights',type=Path)
    query.add_argument('x',type=float)
    query.add_argument('z',type=float)
    query.add_argument('--render',type=Path)
    query.add_argument('--variants',type=Path)
    segment = sub.add_parser('segment',help='Finite XYZ surface crossings; not a character collision sweep')
    segment.add_argument('xyz',type=float,nargs=6,metavar='XYZ')
    segment.add_argument('--scene',type=Path,default=COLLISION)
    segment.add_argument('--render',type=Path)
    args = parser.parse_args()
    if args.command is None or args.command=='demo':
        heights = HeightAtlas.load(HEIGHTS)
        collision,render,variants = TriangleScene(COLLISION),TriangleScene(RENDER),load_variants(VARIANTS)
        data = json.loads((load_settings().data/'teleports.json').read_text(encoding='utf-8-sig'))
        points = [p for s in data['data'] if s['sceneId']==3 for p in s['points'] if p['id'] in (4,40,122,468,821,1421,1476,1884)]
        xz = [[p['tranPosition'][0],p['tranPosition'][2]] for p in points]
        columns,render_columns = collision.columns(xz),render.columns(xz)
        variant_columns = variants.columns(xz)
        print('OFFLINE static reference queries; no game capture or input; Y units follow Unity world.')
        for point,column,render_column,variant_column in zip(points,columns,render_columns,variant_columns):
            x,y,z = point['tranPosition']
            try:
                ground = heights.ground_y(x,z)
            except KeyError:
                ground = None
            print(json.dumps(dict(id=point['id'],xz=[x,z],reference_y=y,base_y=ground,
                collision_y=column,render_proxy_y=render_column,conditional_render_y=variant_column,
                conditional_activation_resolved=False,avatar_y=None)))
    elif args.command=='build':
        build(args.exports,args.output,args.kind,args.extra_export,args.world_registry,args.variants)
    elif args.command=='validate':
        validate(args.scene,args.heights,args.output,args.render,args.variants)
    elif args.command=='segment':
        start = perf_counter()
        collision = TriangleScene(args.scene)
        if collision.index['kind']!='collision':
            raise ValueError('--scene must contain physical collision, not a render proxy')
        hits = collision.segments([args.xyz[:3]],[args.xyz[3:]])[0]
        render = TriangleScene(args.render) if args.render else None
        if render and render.index['kind']!='render_proxy':
            raise ValueError('--render must contain render proxies')
        render_hits = render.segments([args.xyz[:3]],[args.xyz[3:]])[0] if render else []
        print(json.dumps(dict(start=args.xyz[:3],end=args.xyz[3:],
            collision_hits=[asdict(hit) for hit in hits],
            render_proxy_hits=[asdict(hit) for hit in render_hits],
            elapsed_ms=(perf_counter()-start)*1000,scene_complete=False,
            traversable=None,avatar_y=None),indent=2))
    else:
        scene = TriangleScene(args.scene)
        if scene.kind!='collision':
            raise ValueError('scene must contain physical collision')
        heights = HeightAtlas.load(args.heights)
        column = scene.columns([[args.x,args.z]])[0]
        render_column = TriangleScene(args.render).columns([[args.x,args.z]])[0] if args.render else []
        variant_hits = load_variants(args.variants).surface_columns([[args.x,args.z]])[0] if args.variants else []
        variant_column = sorted(set(hit.position[1] for hit in variant_hits))
        try:
            ground = heights.ground_y(args.x,args.z)
        except KeyError:
            ground = None
        print(json.dumps(dict(x=args.x,z=args.z,base_y=ground,collision_y=column,render_proxy_y=render_column,
                              conditional_render_y=variant_column,conditional_activation_resolved=False,
                              conditional_surfaces=[asdict(hit) for hit in variant_hits],
                              avatar_y=None,scene_complete=False),indent=2))


if __name__=='__main__':
    main()
