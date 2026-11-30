"""Water continuity, maintenance reuse, independent endpoints and stamina."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import trimesh
from test_combined_navigation import scene_for
import test_surface_layers as fixtures
from test_surface_resource_search import graph as resource_graph
from mygi.world.water_support import WaterSurface,shore_supported
from mygi.preprocessing.actions import swimming
from mygi.preprocessing.capabilities import Target,StateSource,CandidateSource
from mygi.preprocessing.store import digest,complete
from mygi.preprocessing import layers
from mygi.preprocessing.source import SurfaceGraph
from mygi.preprocessing.compile import compile_graph
from mygi.navigation.surface.runtime import RuntimeGraph
from mygi.navigation.surface.query import route,resource_path
from mygi.preprocessing.validation import verify_spans
from mygi.world.holding import surface_pose
from mygi.navigation.surface.contracts import AIR,GROUND,WATER


class SwimmingChecks(TestCase):
    setUp=fixtures.SurfaceLayerChecks.setUp
    source=fixtures.SurfaceLayerChecks.source
    build=fixtures.SurfaceLayerChecks.build

    def test_medium_traversal_matches_cell_intervals_including_thin_crossings(self):
        rng=np.random.default_rng(614)
        water=WaterSurface(np.array([[0,0],[1,0],[2,2]]),np.array([2.,3.,4.]))
        paths=rng.uniform(-2,5,(200,2,3))
        paths=np.concatenate([paths,np.array([[[1.,0,0],[0.,0,0]],[[.5,4,.5],[.5,0,.5]],
            [[-.001,0,.9999],[.001,0,1.0001]]])])
        expected=[]
        for a,b in paths:
            expected.append(all(h is None or h-min(a[1]+lo*(b[1]-a[1]),a[1]+hi*(b[1]-a[1]))<=.5+1e-8
                for lo,hi,h in water.intervals(a,b)))
        np.testing.assert_array_equal(water.permits(paths,.5),expected)

    def test_deep_water_inside_a_clear_supported_connection_is_rejected(self):
        from mygi.preprocessing.media import certify
        from mygi.preprocessing.actions.proposals import pack
        water=WaterSurface(np.array([[1,0]]),np.array([3.]))
        paths=np.array([[[[.5,0,.5],[2.5,0,.5]]]])
        g=pack([[0,1]],paths,[0],[GROUND],np.zeros((1,1,5)))
        physical=dict(span_status=np.array([1],np.uint8))
        self.assertFalse(certify(water,g,physical,self.body,.8)['accepted'][0])
        g['constraints'][:]=AIR
        self.assertFalse(certify(water,g,physical,self.body,.8)['accepted'][0])

    def test_cached_maintenance_does_not_decode_action_payloads(self):
        from mygi.preprocessing.storage import load
        source,_=self.source();first=self.build(source)
        def guarded(path,fields=None):
            self.assertIsNotNone(fields,'cached maintenance decoded an action or raw path payload')
            return load(path,fields)
        with patch.object(layers,'load',side_effect=guarded),patch.object(layers,'check_phase_links',side_effect=AssertionError('cached phases rescanned')):
            self.assertEqual(self.build(source),first)

    def test_retired_swimming_is_rejected_at_the_capability_boundary(self):
        self.assertNotIn('swim_dash',Target().allowed)
        with self.assertRaisesRegex(ValueError,'Unimplemented.*swim_dash'):
            Target(('swim','swim_dash'))

    def test_cell_crossing_rejects_dry_holes_and_different_levels(self):
        water=WaterSurface(np.array([[0,0],[2,0]]),np.array([3.,3.]))
        y=3-self.body.height*self.body.swim_height_ratio
        self.assertFalse(water.supported([.5,y,.5],[2.5,y,.5],self.body))
        water=WaterSurface(np.array([[0,0],[1,0]]),np.array([3.,4.]))
        self.assertFalse(water.supported([.5,y,.5],[1.5,y,.5],self.body))
        self.assertTrue(water.supported([.1,y,.5],[.9,y,.5],self.body))

    def aquatic(self,source,scene):
        water=WaterSurface(np.array([[i,0] for i in range(4,10)]),np.full(6,3.))
        inputs=dict(cells=water.cells.tolist(),levels=water.levels.tolist())
        directory=self.settings.surface_graphs/'fixture/water'/digest(inputs)
        directory.mkdir(parents=True)
        np.savez_compressed(directory/'water.npz',cells=water.cells,levels=water.levels)
        complete(directory,inputs,['water.npz'])
        facts={'water.npz':directory/'water.npz'}
        state=StateSource('float',dict(water=directory.name),lambda:swimming.sample(water,scene,self.body))
        action=CandidateSource('swim',('float','float'),dict(water=directory.name),
            lambda local:swimming.generate(local,'swim',2.,water,self.body),facts=facts)
        return state,action,facts

    def test_new_water_domain_reuses_land_and_survives_independent_compilation(self):
        source,scene=self.source()
        base=self.build(source)
        state,action,facts=self.aquatic(source,scene)
        with patch.object(layers,'convert',side_effect=AssertionError('land regenerated')):
            added=self.build(source,target=Target(('walk','swim')),generators=(action,),state_sources=(state,))
        a,b=SurfaceGraph(base),SurfaceGraph(added)
        # This fixture changes dry facts to wet facts: solid proofs still reuse,
        # but the newly introduced medium must be checked for the old layer.
        ar=a.meta['layers'][0];br=b.meta['layers'][0]
        self.assertEqual(ar['geometry'],br['geometry'])
        ac=json.loads((base.parent.parent/ar['checks']/'manifest.json').read_text(encoding='utf-8'))
        bc=json.loads((added.parent.parent/br['checks']/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(ac['inputs']['physical'],bc['inputs']['physical'])
        compact=compile_graph(b,self.root/'compiled',cell_metres=8.,guidance_step=.01,progress=lambda *a,**k:None)
        runtime=RuntimeGraph(compact)
        self.assertEqual(len(runtime.float_ids),6)
        np.testing.assert_array_equal(b.points[b.float_ids],runtime.points[runtime.float_ids])
        scene.fact_files=runtime.fact_files
        start=runtime.points[runtime.float_ids[0]];goal=runtime.points[runtime.float_ids[-1]]
        result=route(runtime,scene,start,goal)
        self.assertEqual(result['status'],'complete')
        self.assertTrue(all(a['mode']=='swim' for a in result['actions']))
        self.assertGreater(result['peak_stamina'],0)
        self.assertEqual(result['stored_edge_checks'],0)
        surface_start=start.copy();surface_goal=goal.copy()
        surface_start[1]=3.004;surface_goal[1]=2.996
        self.assertEqual(route(runtime,scene,surface_start,surface_goal)['status'],'complete')
        self.assertEqual(route(runtime,scene,start,goal,allowed=('walk',))['status'],'endpoint_unattached')
        runtime.meta['usable_stamina']=1.
        self.assertEqual(route(runtime,scene,start,goal)['status'],'resource_disconnected')
        with patch.object(layers,'certify',side_effect=AssertionError('old certificate reran')):
            self.assertEqual(self.build(source),base)
            restored=self.build(source,target=Target(('walk','swim')),generators=(action,),state_sources=(state,))
            self.assertEqual(restored,added)

    def test_shoreline_does_not_accept_unsupported_bank(self):
        source,scene=self.source()
        state,action,facts=self.aquatic(source,scene)
        scene.fact_files=facts
        scene.swim_start_ratio=.8
        y=3-self.body.height*self.body.swim_height_ratio
        with patch.object(scene,'ground_support_mask',return_value=np.array([False])):
            self.assertFalse(shore_supported(scene,np.array([[[3.5,3.,.5],[4.5,y,.5]]]),self.body)[0])

    def test_batched_shoreline_matches_scalar_feet_and_support_with_dry_cells(self):
        source,scene=self.source()
        water=WaterSurface(np.array([[x,z] for x in range(3) for z in range(2)]),np.full(6,1.2))
        path=self.root/'shore-water.npz'
        np.savez_compressed(path,cells=water.cells,levels=water.levels)
        scene.fact_files={'water.npz':path};scene.swim_start_ratio=.8
        rng=np.random.default_rng(88621)
        paths=rng.uniform([-1,-.2,-1],[4,.2,3],(313,2,3))
        paths[::2,0,1]=1.2-self.body.height*self.body.swim_height_ratio
        paths[::3,1,[0,2]]=paths[::3,0][:,[0,2]]
        paths[::5,1,1]=paths[::5,0,1]
        expected=[]
        for a,b in paths:
            height=water.height((a+b)/2);valid=height is not None
            if valid:
                depths=height-np.array([a[1],b[1]])
                wet=np.isclose(depths,self.body.height*self.body.swim_height_ratio,rtol=0,atol=1e-6)
                valid=bool(wet.any() and depths.min()>=self.body.height*self.body.stop_swim_height_ratio-1e-6
                    and depths.max()<=self.body.height*.8+1e-6)
                if valid:
                    if np.allclose(a[[0,2]],b[[0,2]],rtol=0,atol=1e-8):
                        foot=(a,b)[int(np.flatnonzero(~wet)[0])] if not wet.all() else a
                        valid=scene.ground_support_mask([foot],[foot],self.body.height/2,self.body.stand_slope)[0]
                    else:valid=scene.ground_support_mask([a],[b],self.body.height/2,self.body.stand_slope)[0]
            expected.append(valid)
        with patch.object(scene,'ground_support_mask',wraps=scene.ground_support_mask) as support:
            np.testing.assert_array_equal(shore_supported(scene,paths,self.body),expected)
            self.assertEqual(support.call_count,1)
        self.assertTrue(any(expected))
        self.assertFalse(all(expected))

    def test_sloping_bank_has_certified_entry_and_exit(self):
        mesh=trimesh.Trimesh(vertices=[[-2,2,-2],[-2,2,2],[10,-4,-2],[10,-4,2]],
                             faces=[[0,1,2],[2,1,3]],process=False)
        scene=scene_for(mesh)
        water=WaterSurface(np.array([[x,0] for x in range(2,10)]),np.zeros(8))
        path=self.root/'water.npz'
        np.savez_compressed(path,cells=water.cells,levels=water.levels)
        scene.fact_files={'water.npz':path}
        scene.swim_start_ratio=.8
        _,bank=surface_pose([3.,-.5,.5],[.5,1.,0],self.body)
        local=dict(points=np.array([bank,[4.5,-self.body.height*self.body.swim_height_ratio,.5]]),
                   modes=np.array([0,2]))
        for action in ('enter_water','leave_water'):
            g=swimming.generate(local,action,2.,water,self.body,scene)
            good=verify_spans(scene,g['paths'],g['constraints'],self.body)
            self.assertTrue(good.all(),(action,good))
            self.assertEqual(len(g['edges']),1)

    def test_float_never_restores_budget_and_endpoint_costs_count(self):
        g=resource_graph([(0,1),(1,2),(2,3)],[1,1,1],[5,5,5],[0,2,2,0])
        self.assertIsNone(resource_path(g,[0],[0],[3],[0],None))
        g=resource_graph([(0,1)],[1],[4],[2,2])
        self.assertIsNone(resource_path(g,[0],[0],[1],[0],None,[4],[4]))

    def test_missing_state_domain_is_not_an_empty_success(self):
        source,scene=self.source()
        _,action,_=self.aquatic(source,scene)
        with self.assertRaisesRegex(ValueError,'Missing floating state source'):
            self.build(source,target=Target(('walk','swim')),generators=(action,))

    def test_mixed_water_phases_use_the_shared_time_and_resource_law(self):
        from mygi.preprocessing import pricing,water_pricing
        from mygi.movement.timing import MotionTiming
        models=pricing.PhaseModels.water(self.settings.project)
        timing=MotionTiming.load(self.settings.data/'reference/motion-audit/cost-coefficients.json')
        paths=np.array([[[[0.,0,0],[3.,0,0]],[[3.,0,0],[12.,0,0]],[[12.,0,0],[24.,0,0]]]])
        geometry=swimming.geometry([[0,1]],paths,[0,8,5],[GROUND,WATER,AIR])
        result=water_pricing.price(geometry,timing,models)
        expected=np.array([3/timing.speeds['run'],9/timing.speeds['swim'],12/models.resources.glide.horizontal_speed])
        np.testing.assert_allclose(result['phase_seconds'],expected)
        self.assertAlmostEqual(result['seconds'][0],expected.sum())
        self.assertAlmostEqual(result['stamina'][0],expected[1]*models.swimming.stamina_per_second+
                               expected[2]*models.resources.glide.stamina_per_second)
        # No other timing or resource parameter is owned by this mixed layer.
        inputs=water_pricing.dependencies(geometry,timing,models)
        self.assertEqual(set(inputs['timing']),{'run'})
        self.assertNotIn('climb',inputs)
