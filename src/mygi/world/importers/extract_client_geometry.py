"""Extract base-world terrain or collision from an existing client catalog.

Install is read-only. Each parser invocation receives a temporary local copy.
"""

from mygi.config import load_settings

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--kind',choices=['heightfield','collision','render_proxy','area_render_proxy','render_variant','layer_render_proxy'],default='heightfield')
    args = parser.parse_args()
    kinds,pattern = {
        'heightfield':((156,),r'BigWorldTerrain_-?\d+_-?\d+\.bin'),
        'collision':((1,43),r'BigWorld_-?\d+_-?\d+_TerrainMesh_.*_Col'),
        'render_proxy':((1,43),r'(?:Stages_)?BigWorld_-?\d+_-?\d+_Constant_HLOD_Lod0'),
        'area_render_proxy':((1,43),r'(?:Stages_)?(?:Area|Tunnel)_.*_Constant_HLOD_Lod0'),
        'render_variant':((1,43),r'(?:Stages_)?(?:BigWorld_-?\d+_-?\d+|Area_.+|Tunnel_.+)(?:_.+)?_HLOD_Lod0'),
        'layer_render_proxy':((43,),r'Stages_Layer_BigWorld_-?\d+_-?\d+_.+_Constant_HLOD_Lod0'),
    }[args.kind]
    with args.catalog.open(encoding='utf-8-sig') as reader:
        rows = [row for row in map(json.loads,reader) if any(e['type'] in kinds and re.fullmatch(pattern,e['name'])
                                     and (args.kind!='render_variant' or not e['name'].endswith('_Constant_HLOD_Lod0'))
                                     for e in row['entries'])]
    args.output.mkdir(parents=True,exist_ok=False)
    scratch = args.output/'scratch.blk'
    manifest = []
    try:
        for i,row in enumerate(rows):
            source = Path(row['source'])
            shutil.copyfile(source,scratch)
            with scratch.open('rb') as file:
                digest = hashlib.file_digest(file,'sha256').hexdigest()
            if digest.upper()!=row['sha256']:
                raise ValueError(f'Client changed since catalog: {source}')
            output = args.output/source.stem
            selector={'heightfield':'--terrain','collision':'--terrain-collision','render_proxy':'--world-render',
                 'area_render_proxy':'--area-render','render_variant':'--render-variants','layer_render_proxy':None}[args.kind]
            subprocess.run([str(load_settings().dotnet),
                str(load_settings().client_probe),
                *([selector] if selector else []),
                str(scratch.resolve()),str(output.resolve())],check=True)
            manifest.append(dict(source=str(source),sha256=digest,directory=source.stem))
            (args.output/'sources.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            print(f'{i+1}/{len(rows)} {source.name}',flush=True)
    finally:
        scratch.unlink(missing_ok=True)


if __name__=='__main__':
    main()
