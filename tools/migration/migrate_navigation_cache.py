"""Merge completed cache facts of identical identity; never replace conflicts."""
from copy import deepcopy
import hashlib
import json

from mygi.config import load_settings
from mygi.files import write_json
from mygi.records import RunRecord


def normalize(data):
    data = deepcopy(data)
    if data['revision'] == 'upright-contact-phases-6':
        actions = [v[1] for v in data.get('climbs',{}).values() if v is not None]
        actions += [v for v in data.get('air',{}).values() if v is not None]
        for action in actions:
            for phase in action.get('phases',[]):
                phase.setdefault('keys',['W'])  # This cache model only generated W ascents.
    return data


def merge_facts(source, destination):
    a, b = normalize(source), normalize(destination)
    if (a['revision'],a['fingerprint']) != (b['revision'],b['fingerprint']):
        raise ValueError('Cannot merge different map identities')
    for section in ('climbs','air','climb_aliases'):
        target = b.setdefault(section,{})
        for key, value in a.get(section,{}).items():
            if key in target and target[key] != value:
                raise ValueError('Conflicting completed map fact: '+section+':'+key)
            target[key] = value
    return b


def migrate(settings):
    source, destination = settings.state/'navigation', settings.state/'cache/navigation'
    record=RunRecord(settings.runs,settings.project,'cache-migration',dict(source=str(source),destination=str(destination)))
    reports=[]
    try:
        destination.mkdir(parents=True,exist_ok=True)
        for old in source.glob('*.json'):
            new=destination/old.name
            raw=old.read_bytes(); data=json.loads(raw)
            merged=merge_facts(data,json.loads(new.read_text(encoding='utf-8'))) if new.exists() else normalize(data)
            write_json(new,merged)
            reports.append(dict(file=old.name,source_sha256=hashlib.sha256(raw).hexdigest(),
                                destination_sha256=hashlib.sha256(new.read_bytes()).hexdigest(),
                                climbs=len(merged.get('climbs',{}))))
        record.output('migration',dict(files=reports,originals_preserved=True))
        record.finish('succeeded')
        return dict(record_id=record.id,files=len(reports))
    except Exception as error:
        record.output('partial-migration',dict(files=reports,error=str(error)))
        record.finish('failed',str(error))
        raise


if __name__ == '__main__':
    print(json.dumps(migrate(load_settings())))
