"""Positive motion geometry indexed by original sources, independent of query windows."""
import json
import hashlib
from pathlib import Path
from mygi.files import write_json
from mygi.movement.types import ActionSegment
from .world_query import WorldLoading


def source_identity(metadata):
    return {key:metadata[key] for key in ('geometry_sha256','navmesh_sha256','exclusions_sha256','profile')}


def save_facts(path,region,revision,sources,actions,size):
    path.parent.mkdir(parents=True,exist_ok=True)
    loading=WorldLoading(dict(scope=dict(block_size=size),blocks=[
        dict(key=key,status='built_candidate',layers=dict(ground=dict(polygons=1))) for key in sources]))
    unique={json.dumps(a,sort_keys=True):a for a in actions}
    fingerprint=hashlib.sha256(json.dumps([revision,size,sources,sorted(unique)],sort_keys=True).encode('utf-8')).hexdigest()
    if path.exists() and json.loads(path.read_text(encoding='utf-8')).get('fingerprint')==fingerprint:return
    facts=[]
    for _,action in sorted(unique.items()):
        radius=action.get('requirements',{}).get('body_radius',next(iter(sources.values()))['profile']['radius'])
        needed=set()
        for a,b in zip(action['points'],action['points'][1:]):
            selected=loading.corridor(a,b,radius)
            needed.update(selected.keys);needed.update(selected.missing)
        facts.append(dict(action=action,source_keys=sorted(needed)))
    document=dict(schema=2,region=region,revision=revision,sources=sources,facts=facts,fingerprint=fingerprint)
    content=json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if not path.exists() or path.read_text(encoding='utf-8')!=content:write_json(path,document)


def load_facts(directory,region,revision,maps,size):
    identities={key:source_identity(nav.metadata) for key,nav in maps.items()}
    for path in sorted(directory.glob(region+'-*.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        if row['revision']!=revision or row.get('schema')!=2:continue
        for fact in row['facts']:
            needed=fact['source_keys']
            if needed and all(key in identities and row['sources'].get(key)==identities[key] for key in needed):
                action=ActionSegment.from_document(fact['action'])
                if action.mode!='glide' or 'duration' in action.requirements:yield action
