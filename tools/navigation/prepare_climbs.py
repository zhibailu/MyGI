"""Prepare reusable climb connections without querying endpoints or the game."""
import argparse
import json
from pathlib import Path

from mygi.config import load_settings
from mygi.records import RunRecord
from mygi.navigation.atlas import NavigationMap
from mygi.navigation.ground import GroundNavigator
from mygi.navigation.limits import SearchLimits
from mygi.movement.planning import PlanningResources


def main():
    settings=load_settings()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('navigation',type=Path)
    parser.add_argument('--cache',type=Path,default=settings.state/'cache/navigation')
    parser.add_argument('--forward',type=int,action='append',default=[])
    parser.add_argument('--backward',type=int,action='append',default=[])
    parser.add_argument('--seconds',type=float,default=60.)
    args=parser.parse_args()
    seeds=[(c,False) for c in args.forward]+[(c,True) for c in args.backward]
    if not seeds:parser.error('At least one forward/backward ground component is required')
    record=RunRecord(settings.runs,settings.project,'map-build',dict(
        navigation=str(args.navigation.resolve()),cache=str(args.cache.resolve()),
        seeds=seeds,seconds=args.seconds))
    try:
        with GroundNavigator(args.navigation) as nav:
            resources=PlanningResources.load(settings.project)
            atlas=NavigationMap(nav,SearchLimits(),args.cache,resources=resources)
            record.output('source',dict(metadata=nav.metadata,atlas_fingerprint=atlas.fingerprint(nav.metadata,SearchLimits(),resources)))
            try:
                report=atlas.prepare_climbs(nav,seeds,args.seconds)
            finally:
                atlas.flush()
        record.output('report',report)
        record.finish('succeeded')
    except Exception as error:
        record.finish('failed',str(error))
        raise
    report['record_id']=record.id
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
