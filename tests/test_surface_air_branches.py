"""Map preparation keeps cancellation landings before natural glide contact."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
import trimesh

from mygi.config import load_settings
from mygi.movement.planning import PlanningResources
from mygi.world.holding import HoldingModel
from mygi.preprocessing.actions.air import departures,flight_limits
from mygi.preprocessing.actions.glide_attack import generate
from mygi.preprocessing.certify import certify
from mygi.preprocessing.index import compact
from mygi.preprocessing.pricing import price,PhaseModels
from mygi.navigation.surface.contracts import describe_phases
from mygi.movement.timing import MotionTiming
from mygi.preprocessing.source import SurfaceGraph
from mygi.preprocessing.storage import save
from test_combined_navigation import scene_for


class AttackBranchChecks(TestCase):
    def test_prepares_intermediate_attack_without_query_endpoints(self):
        floor=trimesh.creation.box([30,.2,20]);floor.apply_translation([5,-.1,0])
        ledge=trimesh.creation.box([2,8,4]);ledge.apply_translation([-1,4,0])
        mesh=trimesh.util.concatenate([floor,ledge]);scene=scene_for(mesh)
        body=HoldingModel.load(load_settings().project).body
        from dataclasses import asdict
        points=np.array([[-.5,8.,0],[3.,0,0],[5.,0,0],[7.,0,0]])
        with TemporaryDirectory() as temp:
            directory=Path(temp)/'ground';directory.mkdir()
            save(directory/'graph.npz',dict(points=points,modes=np.zeros(4,dtype=np.uint8),
                edges=np.array([[1,2],[2,1],[2,3],[3,2]]),kinds=np.zeros(4,dtype=np.uint8),
                paths=points[[[1,1,2,2],[2,2,1,1],[2,2,3,3],[3,3,2,2]]],
                seconds=np.ones(4),stamina=np.zeros(4),unknown=np.zeros(4,dtype=np.uint8)))
            bounds=np.array([[-10,-1,-10],[20,12,10]])
            (directory/'manifest.json').write_text(json.dumps(dict(identity='ground',body=asdict(body),spacing=2.,
                run_mps=5.25,build_seconds=0.,bounds=bounds.tolist(),limits=[])),encoding='utf-8')
            resources=PlanningResources.load(load_settings().project)
            with redirect_stdout(StringIO()):
                states=dict(points=points,modes=np.zeros(4,dtype=np.uint8))
                launches=departures(states,np.array([[1,2],[2,1],[2,3],[3,2]]),scene,bounds,2.,body)
                limits=flight_limits(launches,scene,resources)
                geometry=generate(states,launches,limits,scene,body,resources,bounds,2.)
                checks=certify(scene,geometry,body,Path(temp)/'checks')
            g=compact(geometry,checks['accepted'])
            timing=MotionTiming.load(load_settings().data/'reference/motion-audit/cost-coefficients.json')
            costs=price(g,timing,PhaseModels(resources))
            ids=np.flatnonzero((g['edges'][:,0]==0)&(g['edges'][:,1]==2))
            self.assertGreater(len(ids),0)
            i=min(ids,key=lambda i:costs['seconds'][i])
            phases=list(describe_phases(g,costs,i));modes=[p[0] for p in phases]
            self.assertIn(5,modes);self.assertIn(4,modes)
            flight=sum(np.linalg.norm((p[1][1]-p[1][0])[[0,2]]) for p in phases if p[0]==5)
            self.assertAlmostEqual(costs['stamina'][i],flight/6*3)
