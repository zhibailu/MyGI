"""Resolve sector recipes to copied, verified client collision prefabs and meshes."""

from mygi.config import load_settings

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

from mygi.world.resources import load_recipes, resolve_bundle_targets



def extract(catalog, instances_path, bundle_index, legacy, output, bounds, groups):
    output.mkdir(parents=True, exist_ok=False)
    scene = json.loads(instances_path.read_text(encoding='utf-8'))
    low, high = bounds[:3], bounds[3:]
    instances = [i for i in scene['instances'] if i['position'] is not None and
        all(a <= v <= b for a,v,b in zip(low,i['position'],high)) and
        (not groups or i['group_index'] in groups)]
    recipes, evidence = load_recipes(legacy, {i['resource_key32'] for i in instances})
    hashes = {h for r in recipes.values() for h in (*r.references,*r.tail_references) if h}
    hashes.update(i['resource_key64'] for i in instances if i['resource_key64'] and
                  i['reference_flags'] is not None and i['reference_flags']&2)
    targets = resolve_bundle_targets(bundle_index, hashes)
    manifest = dict(instances_source=str(instances_path.resolve()),
        bounds=[low,high],groups=groups,recipes={k:asdict(r) for k,r in recipes.items()},
        recipe_sources=evidence,targets=targets,instances=instances,
        activation='explicit_candidate_snapshot',exports=[],unresolved_meshes=[])
    scratch = output/'scratch.blk'

    def export(rows, phase):
        grouped = {}
        for row in rows:
            source = row['source']
            if source not in grouped:
                grouped[source] = dict(sha256=row['sha256'],cabs=set())
            grouped[source]['cabs'].add(row['cab'])
        for n,(source,selection) in enumerate(grouped.items()):
            if (output/'STOP').exists():
                raise InterruptedError('Resource extraction stopped')
            shutil.copyfile(source,scratch)
            with scratch.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest.upper()!=selection['sha256'].upper():
                raise ValueError('Client source changed: '+source)
            destination=output/f'{phase}-{Path(source).stem}'
            subprocess.run([str(load_settings().dotnet),
                str(load_settings().client_probe),
                '--cabs',','.join(sorted(selection['cabs'])),str(scratch.resolve()),
                str(destination.resolve())],check=True,capture_output=True,text=True,encoding='utf-8')
            manifest['exports'].append(dict(directory=destination.name,source=source,sha256=digest))
            print(f'{phase} {n+1}/{len(grouped)} {Path(source).name}',flush=True)

    try:
        export(targets.values(),'prefabs')
        # The MeshCollider raw payload retains its real external PPtr. Catalog
        # matches require BOTH CAB and PathID; integer coincidence is insufficient.
        meshes = {}
        for line in catalog.open(encoding='utf-8'):
            row=json.loads(line)
            for entry in row['entries']:
                if entry['type']==43:
                    meshes[entry['cab'].lower(),entry['id']] = dict(source=row['source'],
                        sha256=row['sha256'],cab=entry['cab'],name=entry['name'])
        requested = []
        for item in manifest['exports']:
            directory=output/item['directory']
            index=json.loads((directory/'index.json').read_text(encoding='utf-8'))
            for cab in index['files']:
                for obj in cab['objects']:
                    if obj['type']!='MeshCollider':continue
                    raw=(directory/cab['fileName']/f"{obj['id']}.raw").read_bytes()
                    matches=[]
                    for offset in range(12,len(raw)-11,4):
                        fid,pid=struct.unpack_from('<iq',raw,offset)
                        if not 0<=fid<=len(cab['externals']):continue
                        target=(cab['externals'][fid-1].rsplit('/',1)[-1] if fid else cab['fileName']).lower()
                        if (target,pid) in meshes:matches.append(meshes[target,pid])
                    if len(matches)!=1:
                        manifest['unresolved_meshes'].append(dict(cab=cab['fileName'],id=obj['id'],matches=len(matches)))
                    else:requested.extend(matches)
        export(requested,'meshes')
    finally:
        scratch.unlink(missing_ok=True)
        (output/'resources.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(dict(instances=len(instances),recipes=len(recipes),
        collision_targets=len(targets),exports=len(manifest['exports']),
        unresolved_meshes=len(manifest['unresolved_meshes']))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--instances',type=Path,default=load_settings().resources/'client-data/windrise-instances-01/instances.json')
    p.add_argument('--catalog',type=Path,default=load_settings().resources/'client-data/client-catalog-full/catalog.jsonl')
    p.add_argument('--bundles',type=Path,default=load_settings().resources/'client-data/client-bundle-index-01/bundles.jsonl')
    p.add_argument('--legacy',type=Path,default=load_settings().resources/'client-data/client-legacy-references-01')
    p.add_argument('--bounds',nargs=6,type=float,required=True)
    p.add_argument('--group',type=int,action='append',default=[])
    a=p.parse_args()
    extract(a.catalog,a.instances,a.bundles,a.legacy,a.output,a.bounds,a.group)
