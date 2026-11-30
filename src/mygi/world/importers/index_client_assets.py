"""Index serialized scene/config names omitted by the geometry catalog."""

from mygi.config import load_settings

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess



def index(catalog, output, contains, *, scene_only=False, stop_on_match=False):
    output.mkdir(parents=True, exist_ok=False)
    scratch = output/'scratch.blk'
    candidates = []
    with catalog.open(encoding='utf-8') as reader:
        for line in reader:
            row = json.loads(line)
            if row['counts'].get('114') or (not scene_only and row['counts'].get('1210')):
                candidates.append(row)
    # Scene-bearing blocks first; an early match is inspectable while indexing
    # continues. No dependency on an assumed sector packing or cell scale.
    candidates.sort(key=lambda r: (not any(contains.lower() in e['name'].lower()
        for e in r['entries']), r['bytes']))
    (output/'request.json').write_text(json.dumps(dict(catalog=str(catalog),contains=contains,
        scene_only=scene_only,stop_on_match=stop_on_match)),encoding='utf-8')
    try:
        with (output/'sources.jsonl').open('w',encoding='utf-8',buffering=1) as manifest, \
             (output/'matches.jsonl').open('w',encoding='utf-8',buffering=1) as matches:
            for i, row in enumerate(candidates):
                if (output/'STOP').exists():
                    break
                source = Path(row['source'])
                shutil.copyfile(source,scratch)
                with scratch.open('rb') as file:
                    digest = hashlib.file_digest(file,'sha256').hexdigest()
                if digest.upper()!=row['sha256']:
                    raise ValueError(f'Client changed since catalog: {source}')
                target = output/source.stem
                subprocess.run([str(load_settings().dotnet),
                    str(load_settings().client_probe),
                    '--asset-index',str(scratch.resolve()),str(target.resolve())],
                    capture_output=True,text=True,encoding='utf-8',check=True)
                manifest.write(json.dumps(dict(source=str(source),sha256=digest,
                    directory=source.stem))+'\n')
                with (target/'assets.jsonl').open(encoding='utf-8') as reader:
                    found = False
                    for line in reader:
                        record = json.loads(line)
                        selected = [e for e in record['entries'] if contains.lower() in e['name'].lower()]
                        if selected:
                            found = True
                            matches.write(json.dumps(dict(source=str(source),sha256=digest,
                                cab=record['cab'],externals=record['externals'],entries=selected))+'\n')
                print(f'{i+1}/{len(candidates)} {source.name}',flush=True)
                if found and stop_on_match:
                    break
    finally:
        scratch.unlink(missing_ok=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('catalog',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--contains',default='BigWorld_1_-2')
    parser.add_argument('--scene-only',action='store_true')
    parser.add_argument('--stop-on-match',action='store_true')
    args = parser.parse_args()
    index(args.catalog,args.output,args.contains,scene_only=args.scene_only,stop_on_match=args.stop_on_match)
