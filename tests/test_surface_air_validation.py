"""Candidate spans are certified offline; runtime has no validation state machine."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import trimesh
from mygi.preprocessing.legacy import convert
from mygi.preprocessing.certify import certify
from mygi.preprocessing.index import compact
from mygi.preprocessing.pricing import price,PhaseModels
from mygi.preprocessing.source import SurfaceGraph
from mygi.config import load_settings
from mygi.movement.planning import PlanningResources
from mygi.movement.timing import MotionTiming
from mygi.world.holding import HoldingBody
from test_combined_navigation import scene_for


class AirValidationChecks(TestCase):
    def geometry(self):
        p=np.array([[[0,0,0],[0,0,0],[0,2,0],[2,0,0],[2,0,0],[2,0,0],[2,0,0]],
                    [[0,0,0],[0,0,0],[0,2,0],[2,0,0],[2,0,0],[2.1,0,0],[2.1,0,0]]],float)
        return convert(dict(paths=p,edges=np.array([[0,1],[0,2]]),kinds=np.array([5,5]),air_arc=np.array([7,7])),
                       np.arange(2),{'air_path_schema':2})

    def test_obstruction_rejects_shared_flight_before_publication(self):
        floor=trimesh.creation.box([10,.2,10]);floor.apply_translation([0,-.1,0])
        wall=trimesh.creation.box([.1,5,5]);wall.apply_translation([1,2.5,0])
        body=HoldingBody(1.56,.2,52.5,125,.7,.7)
        with TemporaryDirectory() as temp:
            result=certify(scene_for(trimesh.util.concatenate([floor,wall])),self.geometry(),body,temp,progress=lambda *a,**k:None)
            self.assertEqual(result['accepted'].tolist(),[False,False])
            self.assertEqual(int(result['pending']),0)
            self.assertFalse((Path(temp)/'air-validation.npz').exists())

    def test_clear_flight_and_checkpoint_reuse(self):
        floor=trimesh.creation.box([10,.2,10]);floor.apply_translation([0,-.1,0])
        body=HoldingBody(1.56,.2,52.5,125,.7,.7);scene=scene_for(floor);g=self.geometry()
        with TemporaryDirectory() as temp:
            result=certify(scene,g,body,temp,progress=lambda *a,**k:None)
            self.assertEqual(result['accepted'].tolist(),[True,True])
            with patch.object(scene,'swept_capsules_clear_mask',side_effect=AssertionError('checkpoint rechecked')):
                again=certify(scene,g,body,temp,progress=lambda *a,**k:None)
            np.testing.assert_array_equal(result['accepted'],again['accepted'])

    def test_composite_description_uses_phase_roles(self):
        p=np.array([[[0,0,0],[0,0,0],[0,6,0],[4,4,0],[4,0,0],[4,0,0],[4,0,0]]],float)
        raw=dict(paths=p,edges=np.array([[0,1]]),kinds=np.array([5]),air_arc=np.array([1]))
        geometry=convert(raw,np.array([0]),{'air_path_schema':2})
        settings=load_settings()
        costs=price(geometry,MotionTiming.load(settings.data/'reference/motion-audit/cost-coefficients.json'),PhaseModels.surface(settings.project))
        graph=SurfaceGraph.__new__(SurfaceGraph);graph.layers=[(geometry,costs)];graph.layer_ids=np.array([0]);graph.layer_edges=np.array([0])
        graph.meta={'run_mps':5.25};graph.seconds=costs['seconds'];graph.unknown=costs['unknown'];graph.edge_lookup={(0,1):0}
        result=graph.describe([0,1])
        self.assertEqual([a['mode'] for a in result['actions']],['walk','glide','drop'])
        self.assertAlmostEqual(sum(a['seconds'] for a in result['actions']),result['known_seconds'])
        self.assertEqual(result['unknown_motion_metres'],4.)
        self.assertFalse(result['timing_complete'])
