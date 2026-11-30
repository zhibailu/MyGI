"""Re-evaluate recorded wall inputs/observations; never send game input."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json

from mygi.config import load_settings
from mygi.records import RunStore, RunRecord
from mygi.movement.types import ActionSegment
from mygi.movement.climbing.geometry import bind_normals
from mygi.movement.climbing.feedback import WallFeedback
from mygi.world.geometry import TriangleScene
from mygi.world.scenes import SceneRepository


def replay(settings, run_id):
    store = RunStore(settings.runs, legacy_roots=(settings.runs.parent/'runs',))
    rows = store.timeline(run_id)
    plan = next(row for row in rows if row['kind'] == 'execution_plan')
    scenes = SceneRepository(settings)
    scene = scenes.get(plan['scene']['id'])
    for field in ('geometry_sha256', 'navmesh_sha256'):
        if getattr(scene, field) != plan['scene'][field]:
            raise ValueError('Replay scene no longer matches recorded '+field)
    geometry = TriangleScene.from_navigation(scenes.directory(scene.id))
    inputs = [row for row in rows if row['kind'] == 'input_segment' and
              row['keys'] and set(row['keys']) <= {'W','A','S','D'}]
    progress = {row['frame']:row for row in rows if row['kind'] == 'action_progress'}
    record = RunRecord(settings.runs, settings.project, 'wall-replay', dict(
        source_run=run_id, events_sha256=hashlib.sha256(
            (store.directory(run_id)/'events.jsonl').read_bytes()).hexdigest(),
        scene=asdict(scene), position_tolerance=1.5,
        tolerance_source='existing uncalibrated execution corridor tolerance'), parent_id=run_id)
    responses, feedback = [], None
    try:
        for row in rows:
            if row['kind'] == 'action_started':
                action = ActionSegment.from_document(plan['route']['segments'][row['index']])
                feedback = WallFeedback(bind_normals(geometry, action).phases[1]) if action.mode == 'climb' else None
            if row['kind'] != 'observation' or not feedback or row['motion'] != 'climbing':
                continue
            if row['x'] is None or row['z'] is None or row['position_reason']:
                continue
            interval = next((i for i in inputs if i['start'] <= row['captured'] <= i['end']), None)
            if interval is None:
                continue
            visual = progress.get(row['frame'])
            response = feedback.observe([row['x'],row['z']], row['frame'], keys=tuple(interval['keys']),
                moving=visual['flow']['moving'] if visual else None, position_tolerance=1.5)
            if response:
                responses.append(asdict(response))
        report = dict(source_run=run_id, samples=len(responses),
            states=dict(Counter(r['response'] for r in responses)),
            y_measured=False, actual_arrival_evaluated=False,
            responses=responses)
        record.output('wall-response', report)
        record.finish('succeeded')
        return dict(record_id=record.id, **{k:v for k,v in report.items() if k != 'responses'})
    except Exception as error:
        record.finish('failed',str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    args = parser.parse_args()
    print(json.dumps(replay(load_settings(),args.run_id),ensure_ascii=False,indent=2))
