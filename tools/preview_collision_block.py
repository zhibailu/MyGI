"""Snapshot a complete block from published collision packages for visual acceptance."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mygi.config import load_settings
from mygi.files import write_json
from mygi.world.heightfield import HeightAtlas
from mygi.world.geometry import TriangleScene
from mygi.world.importers.scene_package import PackageBuilder, overlaps
from mygi.world.prepared import PreparedWorld, digest
from preview_holding import build


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--facts', type=Path, required=True)
    parser.add_argument('--cell', type=int, nargs=2, required=True)
    parser.add_argument('--size', type=float, default=128.)
    parser.add_argument('--center', type=float, nargs=2)
    parser.add_argument('--source-only', action='store_true')
    parser.add_argument('--spacing', type=float, default=1.)
    parser.add_argument('--physics', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    settings=load_settings(); args.output.mkdir(parents=True, exist_ok=True)
    package=args.output/'source-package'
    if not (package/'scene.json').exists():
        builder=PackageBuilder(package)
        bounds=np.array([[args.cell[0]*args.size,-10000,args.cell[1]*args.size],
                         [(args.cell[0]+1)*args.size,10000,(args.cell[1]+1)*args.size]])
        if args.center:
            bounds[:,0]=[args.center[0]-args.size/2,args.center[0]+args.size/2]
            bounds[:,2]=[args.center[1]-args.size/2,args.center[1]+args.size/2]
        manifest=read(args.facts/'geometry.json')
        previous=settings.preparation_resources/'client-data/collision-import-01/previous-geometry.json'
        old={p['name']: p for p in read(previous)['packages']}
        sources=[]
        for entry in manifest['packages']:
            directory=Path(entry['directory']); doc=read(directory/'scene.json')
            if not overlaps(doc['bounds'],bounds): continue
            if digest(directory/doc['object_table']['file'])!=doc['object_table']['sha256']:
                raise ValueError('Changed published object table')
            old_entry=old.get(entry['name'])
            old_doc=read(Path(old_entry['directory'])/'scene.json') if old_entry else None
            old_ids={o['id'] for o in read(Path(old_entry['directory'])/old_doc['object_table']['file'])['objects']} if old_doc else set()
            for obj in read(directory/doc['object_table']['file'])['objects']:
                if not overlaps(obj['bounds'],bounds):continue
                key=obj['mesh']; meta=doc['meshes'][key]
                points,faces=PreparedWorld.mesh(directory/meta['file'], meta['sha256'])
                builder.mesh(key,points,faces,meta['source'])
                builder.objects.append(dict(obj, id=entry['name']+':'+obj['id'],
                    added=obj['layer']=='collision' and obj['id'] not in old_ids))
            sources.append(dict(directory=str(directory),geometry_sha256=doc['geometry_sha256']))
        # Same independent terrain sources consumed by PreparedWorld.region().
        for name,region in [('heightfield',HeightAtlas.load(settings.preparation_resources/'world-heightfields').region(bounds)),
                            ('terrain-collision',TriangleScene(settings.preparation_resources/'geometry/terrain-collision').region(bounds))]:
            if not len(region.faces):continue
            key=builder.mesh(name,region.vertices,region.faces,dict(kind=name,sources=region.sources))
            builder.objects.append(dict(id=name,instance_id=name,name=name,layer='terrain',mesh=key,
                matrix=np.eye(4).tolist(),bounds=[region.vertices.min(axis=0).tolist(),region.vertices.max(axis=0).tolist()],
                activation='base_world_terrain',placement_uncertainty=[],source={}))
        actual=np.asarray([o['bounds'] for o in builder.objects])
        bounds[0,1]=actual[:,0,1].min()-2;bounds[1,1]=actual[:,1,1].max()+2
        focus=[float(bounds[:,0].mean()),float(np.median(actual[:,:,1])),float(bounds[:,2].mean())]
        builder.finish('collision-block-'+str(args.cell[0])+'_'+str(args.cell[1]),bounds.tolist(),focus,
                       [],sources,title='碰撞补齐 · 完整区块',chunk_objects=False)
        write_json(package/'input-manifest.json',dict(water_exports=manifest.get('water_exports',[])))
    if args.source_only: return
    build(SimpleNamespace(package=package,scene='block',center=None,size=args.size,
        spacing=args.spacing,physics=args.physics,output=args.output,include_render=True))


if __name__=='__main__': main()
