"""Export legacy scene reference tables selected by a completed metadata index."""

from mygi.config import load_settings

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess



def extract(metadata,output):
    output.mkdir(parents=True,exist_ok=False)
    scratch=output/'scratch.blk'
    selected=[]
    for line in (metadata/'sources.jsonl').read_text(encoding='utf-8').splitlines():
        source=json.loads(line)
        with (metadata/source['directory']/'assets.jsonl').open(encoding='utf-8') as reader:
            if any(e['kind']=='script' and e['name'] in ('SECTR_FinMap','SectorMonoAssetData')
                   for line in reader for e in json.loads(line)['entries']):
                selected.append(source)
    try:
        with (output/'sources.jsonl').open('w',encoding='utf-8',buffering=1) as writer:
            for i,source in enumerate(selected):
                if (output/'STOP').exists():break
                shutil.copyfile(source['source'],scratch)
                with scratch.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
                if digest!=source['sha256']:
                    raise ValueError('Source block changed since metadata index')
                target=output/source['directory']
                subprocess.run([str(load_settings().dotnet),
                    str(load_settings().client_probe),'--legacy-refs',
                    str(scratch.resolve()),str(target.resolve())],capture_output=True,
                    text=True,encoding='utf-8',check=True)
                writer.write(json.dumps(source)+'\n')
                print(f'{i+1}/{len(selected)} {source["directory"]}',flush=True)
    finally:
        scratch.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('metadata',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    extract(args.metadata,args.output)
