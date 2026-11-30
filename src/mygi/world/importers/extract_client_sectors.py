"""Locate anonymous packed sectors by source cell metadata on copied archives."""

from mygi.config import load_settings

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess



def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('catalog',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cells',nargs=4,type=int,required=True,metavar=('XMIN','XMAX','ZMIN','ZMAX'))
    parser.add_argument('--anonymous-only',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    scratch=args.output/'scratch.blk'
    sources=[]
    try:
        for line in args.catalog.open(encoding='utf-8-sig'):
            row=json.loads(line)
            if not row['counts'].get('3888879'):
                continue
            if args.anonymous_only and any(e['type']==3888879 and e['name'] for e in row['entries']):
                continue
            if (args.output/'STOP').exists():
                break
            source=Path(row['source'])
            shutil.copyfile(source,scratch)
            with scratch.open('rb') as file:
                digest=hashlib.file_digest(file,'sha256').hexdigest()
            if digest.upper()!=row['sha256']:
                raise ValueError('Client archive changed: '+str(source))
            out=args.output/source.stem
            subprocess.run([str(load_settings().dotnet),
                str(load_settings().client_probe),'--sectors',
                str(scratch.resolve()),str(out.resolve()),*map(str,args.cells)],check=True,
                stdout=subprocess.DEVNULL)
            index=json.loads((out/'sectors.json').read_text(encoding='utf-8'))
            sources.append(dict(source=str(source),sha256=digest,directory=source.stem,
                inspected=index['total'],selected=len(index['sectors']),rejected=len(index['rejected'])))
            (args.output/'sources.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
            print(source.name,sources[-1]['inspected'],sources[-1]['selected'],sources[-1]['rejected'],flush=True)
    finally:
        scratch.unlink(missing_ok=True)


if __name__=='__main__':
    main()
