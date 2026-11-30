"""Completed map facts persist; interrupted work resumes without negative facts."""
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase
from unittest.mock import Mock, patch
import json
import ast

import numpy as np
import trimesh

from mygi.movement.types import ActionSegment
from mygi.navigation.atlas import NavigationMap
from mygi.navigation.route import Connection
from mygi.navigation.combined import plan_combined
from mygi.navigation.ground import GroundNavigator, build_region
from mygi.movement.climbing.geometry import SurfaceClimbs, WallLaunch
from mygi.navigation.limits import SearchLimits
from mygi.world.geometry import GeometryRegion


class NavigationAtlasChecks(TestCase):
    def test_air_fact_uses_actual_landing_component_not_proposed_sample(self):
        atlas=NavigationMap.__new__(NavigationMap)
        atlas.resources=None;atlas.seed_connections=();atlas.climbs={}
        atlas.ledges=SimpleNamespace(connections=())
        atlas.labels=np.array([1,2])
        atlas.boundaries=Mock()
        atlas.boundaries.component.side_effect=lambda p:5 if p[1]>0 else 7
        action=ActionSegment('drop',((0.,10.,0.),(0.,0.,0.)),(),10.)
        atlas.air={str((0,1,'drop')):action}
        connection,=atlas.connections(('drop',))
        self.assertEqual((connection.source,connection.target),(5,7))

    def test_offline_climb_slices_continue_launch_queue(self):
        from mygi.navigation.ledge_layer import LedgeLayer
        from mygi.movement.ledges import REVISION
        atlas=NavigationMap.__new__(NavigationMap)
        atlas.resources=None
        atlas.boundaries=SimpleNamespace(labels=np.array([0]))
        atlas.geometry=Mock();atlas.launches={};atlas.climbs={}
        atlas.ledges=LedgeLayer(dict(revision=REVISION,completed=True))
        atlas.climber=Mock();atlas.climb_preparation=None
        launches=[WallLaunch((float(x),0.,0.),(1.,0.)) for x in range(3)]
        atlas.climber.launches.return_value=iter(launches)
        clock=[0.];visited=[]
        def advance(nav,climber,launch,*args,**kwargs):
            visited.append(launch)
            clock[0]+=1.
            return None,False,True
        atlas.advance_trace=advance
        with patch('mygi.navigation.atlas.perf_counter',side_effect=lambda:clock[0]):
            for _ in launches:
                atlas.prepare_climbs(Mock(),[(0,False)],.5,resume=True)
            report=atlas.prepare_climbs(Mock(),[(0,False)],.5,resume=True)
        self.assertTrue(report['completed'])
        self.assertEqual(visited,launches)
        atlas.climber.launches.assert_called_once_with(0,False)

    def test_unsupported_glide_is_not_manufactured_or_reused_from_old_cache(self):
        with TemporaryDirectory() as temporary:
            base=Path(temporary);directory=base/'nav';cache=base/'cache'
            floor=trimesh.creation.box([100.,.2,100.]);floor.apply_translation([0.,-.1,0.])
            tower=trimesh.creation.box([8.,8.,8.]);tower.apply_translation([0.,4.,0.])
            mesh=trimesh.util.concatenate([floor,tower])
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-51,-1,-51],[51,12,51]]),
                'collision',('interior-landing',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                atlas=NavigationMap(nav,SearchLimits(),cache)
                fake=ActionSegment('glide',((0.,8.,0.),(12.,0.,0.)),(),14.4)
                atlas.seed_connections=(Connection(0,1,fake),)
                self.assertFalse(tuple(atlas.connections(('glide',))))
                atlas.air[str((0,atlas.departure_count,'glide'))]=fake
                atlas.dirty=True;atlas.flush()
                links,_=NavigationMap.prepared_connections(nav.metadata,SearchLimits(),cache)
                self.assertNotIn('glide',[c.action.mode for c in links])
                restored=NavigationMap(nav,SearchLimits(),cache)
                route=plan_combined(nav,[0,8,0],[12,0,0],('walk','glide'),navigation_map=restored)
                self.assertFalse(route.segments)
                self.assertTrue(route.search['unavailable_capabilities'])

    def test_partial_cached_graph_feeds_missing_connection_discovery(self):
        with TemporaryDirectory() as temporary:
            base=Path(temporary);directory=base/'nav'
            parts=[]
            for size,center in (([10.,.2,8.],[-5.,-.1,0.]),
                                ([4.,4.,8.],[2.,2.,0.]),
                                ([8.,.2,8.],[8.,-.1,0.])):
                box=trimesh.creation.box(size);box.apply_translation(center);parts.append(box)
            mesh=trimesh.util.concatenate(parts)
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-11,-1,-5],[13,8,5]]),
                         'collision',('partial-atlas',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                atlas=NavigationMap(nav,SearchLimits(),base/'cache')
                prepared=plan_combined(nav,[-3,0,0],[2,4,0],('walk','climb'),navigation_map=atlas)
                self.assertEqual(prepared.status,'conditional')
                source=atlas.boundaries.component([-3,0,0]);middle=atlas.boundaries.component([2,4,0])
                atlas.climbs={k:v for k,v in atlas.climbs.items() if v is not None and
                    json.loads(k)[:2]==[source,False] and v[0]==middle}
                self.assertTrue(atlas.climbs)
                atlas.air.clear()
                # Only A -> B is prepared. B -> C must be discovered using the
                # cached arrival, without repeating the A -> B wall search.
                with patch.object(atlas,'advance_trace',return_value=(None,False,True)):
                    route=plan_combined(nav,[-4,0,1],[9,0,1],('walk','climb','drop'),navigation_map=atlas)
                self.assertEqual(route.status,'conditional')
                self.assertGreater(route.search['cached_connections_used'],0)
                self.assertIn('climb',[s.mode for s in route.segments])
                self.assertIn('drop',[s.mode for s in route.segments])

    def test_preparation_cancellation_keeps_only_completed_facts(self):
        atlas=NavigationMap.__new__(NavigationMap)
        atlas.resources=None
        atlas.boundaries=SimpleNamespace(labels=np.array([0]))
        atlas.geometry=Mock()
        from mygi.navigation.ledge_layer import LedgeLayer
        from mygi.movement.ledges import REVISION
        atlas.ledges=LedgeLayer(dict(revision=REVISION,completed=True))
        atlas.climbs={};atlas.launches={}
        atlas.climber=Mock()
        launch=WallLaunch((0.,0.,0.),(1.,0.))
        atlas.climber.launches.return_value=(launch,)
        def completed(*args,**kwargs):
            atlas.climbs['completed']=None
            return None,False,True
        atlas.advance_trace=completed
        checks=Mock(side_effect=[None,None,InterruptedError('cancelled')])
        with self.assertRaisesRegex(InterruptedError,'cancelled'):
            atlas.prepare_climbs(Mock(),[(0,False)],10.,check=checks)
        self.assertEqual(atlas.climbs,{'completed':None})

    def test_incremental_trace_resumes_without_requerying_entry_support(self):
        atlas=NavigationMap.__new__(NavigationMap)
        atlas.resources=None
        atlas.climbs={};atlas.climb_aliases={};atlas.dirty=False
        launch=WallLaunch((0.,0.,0.),(1.,0.))
        nav=Mock();nav.route.return_value=Mock(status='complete',points=(launch.foot,))
        climber=Mock();climber.advance.side_effect=[(None,False),(None,True)]
        result,cached,complete=atlas.advance_trace(nav,climber,launch,0,False,perf_counter()+1)
        self.assertFalse(complete)
        self.assertFalse(atlas.climbs)
        nav.route.side_effect=AssertionError('Resumption repeated support query')
        result,cached,complete=atlas.advance_trace(nav,climber,launch,0,False,perf_counter()+1)
        self.assertTrue(complete)
        self.assertEqual(list(atlas.climbs.values()),[None])
        self.assertEqual(climber.advance.call_count,2)

    def test_interrupted_trace_is_not_a_negative_map_fact(self):
        atlas=NavigationMap.__new__(NavigationMap)
        atlas.resources=None
        atlas.climbs={};atlas.climb_aliases={};atlas.dirty=False
        launch=WallLaunch((0.,0.,0.),(1.,0.))
        climber=Mock();climber.trace.return_value=None
        nav=Mock();nav.route.return_value=Mock(status='complete',points=(launch.foot,))
        atlas.trace(nav,climber,launch,0,False,perf_counter()-1)
        self.assertFalse(atlas.climbs)
        atlas.trace(nav,climber,launch,0,False,perf_counter()+10)
        self.assertEqual(len(atlas.climbs),1)
        nav.route.side_effect=AssertionError('Repeated cached support query')
        _,cached=atlas.trace(nav,climber,launch,0,False,perf_counter()+10)
        self.assertTrue(cached)
        self.assertEqual(climber.trace.call_count,2)

    def test_map_revision_and_geometry_invalidate_facts_but_time_budget_does_not(self):
        metadata=dict(geometry_sha256='g',navmesh_sha256='n',exclusions_sha256='e',
                      profile={'radius':.45},bounds=[[0,0,0],[5,5,5]])
        limits=SearchLimits()
        a=NavigationMap.fingerprint(metadata,limits)
        self.assertEqual(a,NavigationMap.fingerprint(metadata,replace(limits,seconds=90)))
        self.assertNotEqual(a,NavigationMap.fingerprint(dict(metadata,geometry_sha256='changed'),limits))
        self.assertNotEqual(a,NavigationMap.fingerprint(metadata,replace(limits,spacing=1.)))
        with patch.object(NavigationMap,'revision','changed-motion-model'):
            self.assertNotEqual(a,NavigationMap.fingerprint(metadata,limits))

    def test_persisted_phased_connections_survive_map_reload(self):
        with TemporaryDirectory() as temporary:
            base=Path(temporary)
            floor=trimesh.creation.box([10.,.2,10.]);floor.apply_translation([-5.,-.1,0.])
            ledge=trimesh.creation.box([4.,4.,10.]);ledge.apply_translation([2.,2.,0.])
            mesh=trimesh.util.concatenate([floor,ledge])
            directory=base/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-11,-2,-6],[5,8,6]]),
                         'collision',('atlas',),'test_fixture'),directory)
            limits=SearchLimits()
            with GroundNavigator(directory) as nav:
                atlas=NavigationMap(nav,limits,base/'cache')
                first=plan_combined(nav,[-3,0,0],[2,4,0],('walk','climb'),navigation_map=atlas)
                self.assertEqual(first.status,'conditional')
                atlas.flush()
                restored=NavigationMap(nav,limits,base/'cache')
                with patch.object(SurfaceClimbs,'trace',side_effect=AssertionError('Recomputed cached wall')):
                    second=plan_combined(nav,[-3,0,0],[2,4,0],('walk','climb'),navigation_map=restored)
                self.assertEqual(first.segments,second.segments)
                self.assertGreater(second.search['climb_cache_hits'],0)
                before=dict(restored.climbs)
                rejected=plan_combined(nav,[-3,0,0],[2,4,0],('walk','climb'),navigation_map=restored,
                    limits=SearchLimits(max_candidates=0),action_blockers=lambda action: ('Observation unavailable',))
                self.assertFalse(rejected.segments)
                self.assertGreater(rejected.search['perception_pruned'],0)
                self.assertEqual(restored.climbs,before)
                report=restored.prepare_climbs(nav,[(restored.boundaries.component([-3,0,0]),False),
                    (restored.boundaries.component([2,4,0]),True)],30.)
                self.assertTrue(report['completed'])
                self.assertGreater(report['checked'],0)
                restored.flush()
                baked=NavigationMap(nav,limits,base/'cache')
                with patch.object(SurfaceClimbs,'trace',side_effect=AssertionError('Recomputed prepared map')):
                    changed=plan_combined(nav,[-4,0,.5],[2.5,4,.5],('walk','climb'),navigation_map=baked)
                self.assertEqual(changed.status,'conditional')
                # A new sight line may add exact entrances between the baked
                # samples. Reuse the sealed map facts while testing those.
                self.assertGreater(changed.search['climb_cache_hits'],0)
                for key,value in restored.climbs.items():
                    self.assertEqual(baked.climbs[key],value)

    def test_service_preparation_and_new_endpoint_query_share_the_map_owner(self):
        from mygi.config import load_settings
        from mygi.navigation.planner import Planner
        with TemporaryDirectory() as temporary:
            base=Path(temporary)
            floor=trimesh.creation.box([10.,.2,10.]);floor.apply_translation([-5.,-.1,0.])
            ledge=trimesh.creation.box([4.,4.,10.]);ledge.apply_translation([2.,2.,0.])
            mesh=trimesh.util.concatenate([floor,ledge])
            directory=base/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-11,-2,-6],[5,8,6]]),
                         'collision',('service-preparation',),'test_fixture'),directory)
            settings=replace(load_settings(),state=base/'state')
            scenes=Mock()
            scenes.get.return_value=SimpleNamespace(kind='test_fixture',execution_blockers=())
            scenes.directory.return_value=directory
            planner=Planner(settings,scenes)
            report=planner.prepare_climbs('fixture',30.,check=lambda:None,progress=lambda **kw:None)
            self.assertTrue(report['completed'])
            self.assertGreater(report['valid_connections'],0)
            original=next(iter(planner.maps.values()))
            with patch.object(SurfaceClimbs,'trace',side_effect=AssertionError('Repeated offline work')):
                plan=planner._plan('fixture',[-4,0,.5],[2.5,4,.5],('walk','climb'),
                                   portal_id=None,field_trial=False)
            self.assertEqual(plan.route.status,'conditional')
            self.assertGreater(plan.route.search['climb_cache_hits'],0)
            self.assertIs(original,next(iter(planner.maps.values())))
            self.assertTrue(Path(report['cache_file']).is_file())

    def test_resource_limited_failure_does_not_poison_geometry_for_another_actor(self):
        atlas=NavigationMap.__new__(NavigationMap)
        atlas.resources=None
        atlas.climbs={};atlas.climb_aliases={};atlas.dirty=False
        launch=WallLaunch((0.,0.,0.),(1.,0.))
        nav=Mock();nav.route.return_value=Mock(status='complete',points=(launch.foot,))
        climber=Mock();climber.advance.return_value=(None,True)
        atlas.advance_trace(nav,climber,launch,0,False,perf_counter()+1,max_length=2.)
        self.assertFalse(atlas.climbs)
        action=ActionSegment('climb',((0.,0.,0.),(0.,3.,0.)),(),3.)
        climber.advance.return_value=((1,action),True)
        result,_,_=atlas.advance_trace(nav,climber,launch,0,False,perf_counter()+1,max_length=4.)
        self.assertEqual(result,(1,action))
        self.assertTrue(atlas.climbs)
