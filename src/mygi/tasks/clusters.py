"""One round's plant census and per-plant commits, grouped by observation area."""
from dataclasses import asdict

from mygi.files import write_json


class ClusterVisits:
    def __init__(self, path):
        self.path = path
        self.areas = {}
        self.plants = {}

    def census(self, area_id, tracks, *, complete, reason=None):
        if area_id in self.areas:
            raise ValueError('An area census cannot be replaced during a round')
        ids = []
        for track in tracks:
            key = f'{area_id}:{track.id}'
            ids.append(key)
            self.plants[key] = dict(plant_id=key, area_id=area_id, track_id=track.id,
                state='pending', census_box=asdict(track.box), visit=None)
        self.areas[area_id] = dict(census_complete=complete, reason=reason, plant_ids=ids,
            scope='flowers detected during stationary downward-view panorama; not a server spawn list')
        self.save()

    def finish(self, area_id, track_id, result, evidence):
        key = f'{area_id}:{track_id}'
        plant = self.plants[key]
        if plant['state'] != 'pending':
            raise ValueError('A physical image landmark can only be committed once')
        reached = result.outcome['status']=='visual_arrived'
        if reached and (result.track is None or result.track.id!=track_id or result.track.done or
                        not result.prompt or result.stopped_frame is None or not evidence):
            raise ValueError('Plant commit requires its own stopped visual/F evidence')
        plant = {**plant, 'state':'completed' if reached else 'failed',
                 'outcome':dict(result.outcome)}
        if reached:
            plant['visit'] = dict(evidence=evidence, standing_xz=[result.position.x,result.position.z],
                box=asdict(result.track.box), prompt=result.prompt, real_pickup=False)
        self.plants[key] = plant
        self.save()
        return reached

    def area_result(self, area_id):
        area = self.areas[area_id]
        plants = [self.plants[key] for key in area['plant_ids']]
        completed = sum(p['state']=='completed' for p in plants)
        return dict(area_id=area_id, discovered=len(plants), handled=completed,
            all_handled=bool(plants and area['census_complete'] and completed==len(plants)),
            census_complete=area['census_complete'], plants=plants)

    @property
    def records(self):
        return [p for p in self.plants.values() if p['state']=='completed']

    def save(self):
        write_json(self.path, dict(unit='individual visual plant landmark', real_F=0,
            handled=len(self.records), discovered=len(self.plants),
            areas=self.areas, plants=self.plants))
