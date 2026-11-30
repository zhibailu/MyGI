"""CLI client of the single console runtime; never acquires game input."""
import json
from pathlib import Path
from threading import Event
from urllib.request import Request, urlopen
from uuid import uuid4


def run_route(settings, scenario: Path | None = None, *, field_trial=False, plan_id=None):
    if (scenario is None)==(plan_id is None):
        raise ValueError('Select either a scenario or an existing preview plan')
    base = f'http://{settings.host}:{settings.port}'
    def call(path, payload=None, token=None):
        headers = {'Content-Type':'application/json'}
        if token: headers['x-mygi-token'] = token
        request = Request(base+path, data=None if payload is None else json.dumps(payload).encode('utf-8'),
                          headers=headers)
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    token = call('/api/session')['token']
    if scenario is not None:
        document = json.loads(scenario.read_text(encoding='utf-8'))
        plan = call('/api/routes', dict(scene_id=document['scene_id'], start=document['start'],
            goal=document['goal'], portal_id=document['portal_id'], field_trial=field_trial,
            modes=['walk','climb'] if field_trial else document.get('modes',['walk','climb','drop','glide'])), token)
        plan_id=plan['id']
    owner = 'cli-'+uuid4().hex
    command = uuid4().hex
    active = False
    try:
        snapshot = call('/api/navigate', dict(owner=owner, command=command, plan_id=plan_id,
                                            max_seconds=None, verify_scene=field_trial), token)
        print(json.dumps(dict(started=snapshot),ensure_ascii=False),flush=True)
        active = snapshot['status'] in ('preparing','running','stopping')
        while active:
            Event().wait(.4)
            snapshot = call('/api/heartbeat', dict(owner=owner), token)
            active = snapshot['status'] in ('preparing','running','stopping')
        if snapshot['status'] != 'succeeded':
            raise RuntimeError(snapshot['error'])
        return dict(plan_id=plan_id, run=snapshot)
    finally:
        if active: call('/api/stop', dict(owner=owner), token)
