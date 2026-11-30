"""Import positive v3 window facts after exact original-input identity validation.

This explicit cache migration preserves original files; it imports geometry only,
never saved routes, endpoints, failed traces, fake glide lines or task answers.
"""
from copy import deepcopy
import hashlib
import json
from mygi.config import load_settings
from mygi.world.regions import RegionalScenes
from mygi.navigation.atlas import NavigationMap
from mygi.navigation.limits import SearchLimits
from mygi.navigation.facts import save_facts,source_identity


def migrate():
    settings=load_settings();regions=RegionalScenes(settings)
    for path in sorted((settings.state/'cache/regional-windows').glob('*.json')):
        row=json.loads(path.read_text(encoding='utf-8'));region=row['region']
        builds={key:regions.layer_directory(region,key)[1] for key in row['blocks']}
        seams=[s for s in regions.ground(region)['seams'] if all(k in builds for k in s['blocks'])]
        metadata=deepcopy(next(iter(builds.values())))
        for field in ('geometry_sha256','navmesh_sha256','exclusions_sha256'):
            metadata[field]=hashlib.sha256(json.dumps(['neighborhood-separated-floors-3',
                [(k,b[field]) for k,b in builds.items()],seams if field=='navmesh_sha256' else []]).encode()).hexdigest()
        import numpy as np
        metadata['bounds']=[np.min([b['bounds'][0] for b in builds.values()],axis=0).tolist(),
                            np.max([b['bounds'][1] for b in builds.values()],axis=0).tolist()]
        if row['fingerprint']!=NavigationMap.fingerprint(metadata,SearchLimits()):
            print(path.name,'skipped: source identity does not match v3');continue
        actions=[c['action'] for c in row['connections'] if c['action']['mode'] in ('climb','drop')]
        destination=settings.state/'cache/motion-facts'/path.name
        save_facts(destination,region,NavigationMap.revision,{k:source_identity(b) for k,b in builds.items()},actions,regions.ground(region)['scope']['block_size'])
        print(path.name,len(actions),'geometry facts imported')


if __name__=='__main__':migrate()
