"""Offline completion, cold read-only queries and isolated layer maintenance."""
from dataclasses import replace,asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import trimesh
from mygi.config import load_settings
from mygi.world.holding import HoldingModel
from mygi.movement.timing import MotionTiming
from mygi.preprocessing.storage import save
from mygi.preprocessing.source import SurfaceGraph
from mygi.navigation.surface.query import route
from mygi.preprocessing.layers import prepare_layers
from mygi.preprocessing.pipeline import assemble_layers
from mygi.preprocessing.store import file_digest
from mygi.preprocessing.legacy import convert
from mygi.preprocessing.certify import certify
from mygi.preprocessing import publish
from mygi.preprocessing.capabilities import Target, CandidateSource
from test_combined_navigation import scene_for


class SurfaceLayerChecks(TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        original=load_settings()
        self.settings=replace(original,data=self.root/'data',state=self.root/'state',preparation=None)
        timing=self.settings.data/'reference/motion-audit/cost-coefficients.json'
        timing.parent.mkdir(parents=True);timing.write_bytes((original.data/'reference/motion-audit/cost-coefficients.json').read_bytes())
        self.body=HoldingModel.load(original.project).body

    def source(self):
        directory=self.settings.data/'navigation/surface-graphs/fixture/candidates';directory.mkdir(parents=True)
        floor=trimesh.creation.box([20,.2,20]);floor.apply_translation([0,-.1,0]);scene=scene_for(floor)
        points=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
        triangles=points[:,None,:]+np.array([[-.2,0,-.2],[.2,0,-.2],[0,0,.2]])
        arrays=dict(points=points,contacts=points.copy(),normals=np.tile([0.,1,0],(3,1)),triangles=triangles,
            modes=np.zeros(3,np.uint8),edges=np.array([[0,1],[1,2],[1,0],[2,1]]),
            paths=points[np.array([[0,0,1,1],[1,1,2,2],[1,1,0,0],[2,2,1,1]])],
            kinds=np.zeros(4,np.uint8),seconds=np.ones(4),stamina=np.zeros(4),unknown=np.zeros(4,np.uint8))
        save(directory/'graph.npz',arrays)
        np.savez_compressed(directory/'world.npz',vertices=floor.vertices,faces=floor.faces)
        snapshot=json.loads(json.dumps(scene.index));snapshot['tiles'][0]['file']='source'
        (directory/'world-index.json').write_text(json.dumps(snapshot),encoding='utf-8')
        (directory/'manifest.json').write_text(json.dumps(dict(identity='candidates',selection='fixture',
            spacing=2.,body=asdict(self.body),bounds=floor.bounds.tolist(),run_mps=5.25,air_seconds=0.,build_seconds=0.,limits=[])),encoding='utf-8')
        return directory,scene

    def build(self,source,**kwargs):
        if 'target' not in kwargs:
            kwargs['target']=Target(('walk','climb','attach','mantle','drop','glide','glide_attack')) if kwargs.get('generators') else Target(('walk',))
        if 'water_facts' not in kwargs:
            facts={k:v for g in kwargs.get('generators',()) for k,v in g.facts.items()}
            if not facts:
                from mygi.preprocessing.water_provider import facts_for
                facts=facts_for(self.settings,source,water_tiles=[])
            kwargs['water_facts']=facts
        prepared=prepare_layers(self.settings,source,progress=lambda *a,**k:None,**kwargs)
        return assemble_layers(self.settings,prepared)[0]

    def test_offline_completion_and_never_seen_endpoints_do_not_write_artifacts(self):
        source,scene=self.source();output=self.build(source);g=SurfaceGraph(output)
        self.assertEqual(g.meta['pending'],0)
        self.assertTrue(all(r['generated']==r['passed']+r['rejected'] for r in g.meta['layers']))
        references=[g.meta['states_ref'],g.meta['world_ref']]
        for layer in g.meta['layers']:references.extend(layer[k] for k in ('geometry','checks','costs'))
        self.assertTrue(all('\\' not in reference for reference in references))
        before={str(p):file_digest(p) for p in self.settings.data.rglob('*') if p.is_file()}
        with patch.object(scene,'ground_support_mask',wraps=scene.ground_support_mask) as support:
            result=route(g,scene,[.15,0,0],[1.85,0,0])
        self.assertEqual(result['status'],'complete');self.assertEqual(support.call_count,2)
        self.assertEqual(result['stored_edge_checks'],0);self.assertEqual(result['validation_retries'],0)
        self.assertFalse(hasattr(g,'validate_air'))
        self.assertFalse(g.seconds.flags.writeable)
        self.assertEqual(before,{str(p):file_digest(p) for p in self.settings.data.rglob('*') if p.is_file()})

    def test_new_layer_and_pure_speed_change_reuse_existing_geometry_certificates(self):
        source,scene=self.source();first=self.build(source);old=SurfaceGraph(first).meta['layers'][0]
        # An additional action uses the same supported geometry with explicit phases.
        from mygi.preprocessing.storage import load
        raw=load(source/'graph.npz');proposal=convert(raw,np.array([0]),{'air_path_schema':2})
        with patch('mygi.preprocessing.layers.convert',wraps=convert) as conversions, \
             patch('mygi.preprocessing.layers.certify',wraps=certify) as verify:
            second=self.build(source,generators=(CandidateSource('glide_attack',('stand','stand'),{'fixture':'one'},lambda local:proposal),))
            self.assertTrue(all(len(call.args[1])==0 for call in conversions.call_args_list))
            self.assertEqual(sum(len(call.args[1]['edges'])>0 for call in verify.call_args_list),1)
        new=SurfaceGraph(second).meta['layers'];self.assertEqual(old,new[0])
        timing=MotionTiming.load(self.settings.data/'reference/motion-audit/cost-coefficients.json')
        faster=MotionTiming(dict(timing.speeds,run=timing.speeds['run']*2))
        with patch('mygi.preprocessing.layers.MotionTiming.load',return_value=faster), \
             patch('mygi.preprocessing.layers.convert',side_effect=AssertionError('geometry reran')), \
             patch('mygi.preprocessing.layers.certify',side_effect=AssertionError('world verification reran')):
            third=self.build(source,generators=(CandidateSource('glide_attack',('stand','stand'),{'fixture':'one'},lambda local:(_ for _ in ()).throw(AssertionError('new generator reran'))),))
        a,b=SurfaceGraph(second),SurfaceGraph(third)
        self.assertEqual(a.meta['states_ref'],b.meta['states_ref'])
        self.assertEqual([r['checks'] for r in a.meta['layers']],[r['checks'] for r in b.meta['layers']])
        np.testing.assert_allclose(a.seconds/2,b.seconds)

    def test_blocked_descent_does_not_remove_a_different_bend(self):
        floor=trimesh.creation.box([20,.2,20]);floor.apply_translation([0,-.1,0])
        roof=trimesh.creation.box([2,.2,2]);roof.apply_translation([4,2,0])
        # Separate launch geometry is clear; only the first descent meets the roof.
        p=np.array([[[0,6,0],[0,6,0],[0,6,0],[4,4,0],[4,0,0],[4,0,0],[4,0,0]],
                    [[0,6,0],[0,6,0],[0,6,0],[6,3,0],[6,0,0],[6,0,0],[6,0,0]]],float)
        raw=dict(edges=np.array([[0,1],[0,2]]),paths=p,kinds=np.array([5,5]),air_arc=np.array([0,1]))
        geometry=convert(raw,np.arange(2),{'air_path_schema':2})
        checks=certify(scene_for(trimesh.util.concatenate([floor,roof])),geometry,self.body,self.root/'checks',progress=lambda *a,**k:None)
        self.assertEqual(checks['accepted'].tolist(),[False,True]);self.assertEqual(int(checks['pending']),0)

    def test_unfinished_graph_cannot_publish_or_trigger_runtime_catchup(self):
        source,_=self.source()
        with self.assertRaisesRegex(ValueError,'fully certified'):publish(self.settings,source)
        raw=SurfaceGraph(source);raw.geometry_ready=False
        with self.assertRaisesRegex(ValueError,'unfinished offline'):route(raw,None,[0,0,0],[1,0,0])

    def test_discontinuous_phase_contract_is_rejected(self):
        from mygi.preprocessing.validation import check_phase_links
        from mygi.preprocessing.storage import load
        source,_=self.source();raw=load(source/'graph.npz')
        geometry=convert(raw,np.array([0]),{})
        geometry['paths']=geometry['paths']+.1
        with self.assertRaisesRegex(ValueError,'endpoint differs'):
            check_phase_links(geometry,raw['points'])
