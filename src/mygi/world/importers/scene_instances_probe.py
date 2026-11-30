"""Decode indexed client scene placements without sending game input."""

import argparse
import json
from pathlib import Path

from mygi.world.instances import decode

if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('index',type=Path)
    parser.add_argument('payload',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=decode(args.index,args.payload)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'instances.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print(json.dumps(dict(sector=result['sector'],groups=len(result['groups']),
        instances=len(result['instances']),metadata_bytes=result['metadata_table']['bytes'])))
