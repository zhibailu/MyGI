"""Build stationary surfaces for existing regional display blocks."""
import argparse
from dataclasses import replace
from pathlib import Path
import json

from mygi.world.holding import HoldingModel
from mygi.world.provenance import source_path
from mygi.config import load_settings
from mygi.world.regions import RegionalScenes, document
from mygi.world.holding_surfaces import build,load_physics,publish


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocks',nargs='+',required=True)
    parser.add_argument('--physics',type=Path,nargs='+',required=True)
    parser.add_argument('--device',default='cpu',help='Geometry device: cpu or cuda:<index>')
    args=parser.parse_args();settings=load_settings();scenes=RegionalScenes(settings)
    physics=load_physics([source_path(p,settings) for p in args.physics]);model=HoldingModel.load(settings.project)
    water=[source_path(p,settings) for p in document(scenes.root('mondstadt')/'geometry.json').get('water_exports',[])]
    for key in args.blocks:
        doc,objects,assets,_=scenes.prepared_window('mondstadt',key)
        source=scenes.display_fingerprint('mondstadt')
        from mygi.world.geometry_backend import GeometryExecution
        with GeometryExecution(args.device) as execution:
            result=build(doc,objects,assets,physics,water,model=model,execution=execution,
                progress=lambda done,total:print(f'{key} faces {done}/{total}',flush=True))
        publish(replace(settings,state=settings.preparation_state),'mondstadt',key,result,source,model=model)
        print(key,json.dumps(result['counts']),flush=True)


if __name__=='__main__':main()
