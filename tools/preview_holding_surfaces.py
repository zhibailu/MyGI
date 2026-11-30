"""Export the application stationary-surface builder to a standalone viewer."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import struct
import time

import numpy as np

from mygi.config import load_settings
from mygi.world.prepared import digest
from mygi.world.holding_surfaces import build, load_physics


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--physics',type=Path,nargs='+',required=True)
    parser.add_argument('--spacing',type=float,default=2.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();begin=time.monotonic();args.output.mkdir(exist_ok=True,parents=True)
    settings=load_settings();doc=read(args.package/'scene.json')
    table=args.package/doc['object_table']['file']
    if digest(table)!=doc['object_table']['sha256']:raise ValueError('Object table changed')
    objects=read(table)['objects'];assets={};meshes={}
    for key,meta in doc['meshes'].items():
        source=args.package/meta['file'];assets[key]=(source,meta['sha256'])
        shutil.copy2(source,args.output/(key+'.meshbin'))
        meshes[key]=dict(file=key+'.meshbin',sha256=meta['sha256'])
    water=[Path(p) for p in read(args.package/'input-manifest.json').get('water_exports',[])]
    result=build(doc,objects,assets,load_physics(args.physics),water,args.spacing,
        progress=lambda done,total:print(f'faces {done}/{total}',flush=True))
    indices={obj['id']:i for i,obj in enumerate(objects)};overlays={}
    for mode,triangles in result.pop('surfaces').items():
        if not triangles:continue
        points=np.asarray(triangles,'<f4').reshape(-1,3);faces=np.arange(len(points),dtype='<u4').reshape(-1,3)
        raw=struct.pack('<iii',0x314e4947,len(points),len(faces))+points.tobytes()+faces.tobytes()
        (args.output/(mode+'.meshbin')).write_bytes(raw)
        overlays[mode]=dict(file=mode+'.meshbin',triangles=len(faces),sources=[
            [indices.get(obj,-1),triangle,tag] for obj,triangle,tag in result['provenance'][mode]])
    result.pop('provenance')
    scenario=read(settings.project/'scenarios/00-confirmed-star.json')
    result.update(bounds=doc['bounds'],focus=[1711.4453125,285.,-923.529296875],star=scenario['goal'],
        start=scenario['start'],objects=objects,meshes=meshes,overlays=overlays,
        source_geometry_sha256=doc['geometry_sha256'],seconds=round(time.monotonic()-begin,2))
    (args.output/'surfaces.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    shutil.copy2(Path(__file__).with_name('holding-surfaces.html'),args.output/'index.html')
    three=settings.project/'frontend/node_modules/three'
    for name in ('three.module.js','three.core.js'):shutil.copy2(three/'build'/name,args.output/name)
    shutil.copy2(three/'examples/jsm/controls/OrbitControls.js',args.output/'OrbitControls.js')
    print(json.dumps(dict(counts=result['counts'],seconds=result['seconds'])),flush=True)


if __name__=='__main__':main()
