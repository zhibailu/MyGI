"""Native block meshes and original collision geometry across a storage seam."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock
import json

import numpy as np
import trimesh

from mygi.config import load_settings
from mygi.navigation.combined import plan_combined
from mygi.navigation.ground import build_region, GroundRoute
from mygi.navigation.limits import SearchLimits
from mygi.navigation.neighborhood import NeighborhoodNavigator, covering_anchor, window_metadata
from mygi.navigation.route import Connection
from mygi.movement.types import ActionSegment
from mygi.world.geometry import GeometryRegion


class NeighborhoodChecks(TestCase):
    def test_batch_can_leave_and_reenter_the_same_source(self):
        nav=NeighborhoodNavigator.__new__(NeighborhoodNavigator)
        a,b=(1.,0.,1.),(2.,0.,1.)
        local=Mock();local.routes.return_value=(GroundRoute('disconnected',(),0.),)
        nav.maps={'0_0':local,'1_0':Mock()};nav.owner=lambda p:'0_0'
        nav.surface=Mock();expected=GroundRoute('complete',(a,b),0.,1.)
        nav.surface.route.return_value=expected
        self.assertEqual(nav.routes([(a,b)]),(expected,))
        nav.surface.route.assert_called_once_with('0_0','0_0',a,b)

    @classmethod
    def setUpClass(cls):
        cls.temporary=TemporaryDirectory();cls.addClassCleanup(cls.temporary.cleanup)
        cls.base=Path(cls.temporary.name);cls.settings=load_settings()
        floor=trimesh.creation.box([8.,.2,8.]);floor.apply_translation([4.,-.1,4.])
        ledge=trimesh.creation.box([8.,4.,8.]);ledge.apply_translation([12.,2.,4.])
        mesh=trimesh.util.concatenate([floor,ledge]);cls.builds={}
        for key,lo,hi in [('0_0',-1.,12.),('1_0',4.,17.)]:
            directory=cls.base/key
            report=build_region(GeometryRegion(mesh.vertices,mesh.faces,
                np.array([[lo,-2.,-1.],[hi,8.,9.]]),'collision',('cross-seam-fixture',),'test_fixture'),directory)
            cls.builds[key]=(directory,report)
        cls.ground=dict(scope=dict(block_size=8.),seams=[],blocks=[
            dict(key=key,status='built_candidate',layers=dict(ground=dict(polygons=report['polygons'])))
            for key,(_,report) in cls.builds.items()])
        cls.regions=SimpleNamespace(ground=lambda region:cls.ground,
            layer_directory=lambda region,key:cls.builds[key])

    def test_cross_seam_climb_persists_and_serves_a_different_endpoint(self):
        cache=self.base/'cache';limits=SearchLimits(seconds=8.)
        with NeighborhoodNavigator(self.regions,'fixture','0_0',self.settings) as nav:
            atlas=nav.atlas(limits,cache)
            first=plan_combined(nav,[2.,0.,4.],[14.,4.,4.],('walk','climb'),
                                limits=limits,navigation_map=atlas)
            self.assertEqual(first.status,'conditional')
            climbs=[c for c in atlas.connections(('climb',))]
            self.assertTrue(climbs)
            self.assertTrue(any(nav.owner(c.action.points[0])!=nav.owner(c.action.points[-1]) for c in climbs))
            atlas.flush();identity=atlas.path
        with NeighborhoodNavigator(self.regions,'fixture','0_0',self.settings) as nav:
            atlas=nav.atlas(limits,cache)
            self.assertEqual(atlas.path,identity)
            second=plan_combined(nav,[2.,0.,4.],[12.,4.,5.],('walk','climb'),
                                 limits=limits,navigation_map=atlas)
            self.assertEqual(second.status,'conditional')
            self.assertGreater(second.search['known_connections'],0)
            self.assertGreater(second.search['climb_cache_hits'],0)

    def test_window_identity_ignores_endpoint_but_tracks_every_source_mesh(self):
        builds={k:r for k,(_,r) in self.builds.items()}
        before=window_metadata(builds)
        changed=json.loads(json.dumps(builds));changed['1_0']['geometry_sha256']='changed'
        self.assertNotEqual(before['geometry_sha256'],window_metadata(changed)['geometry_sha256'])
        self.assertEqual(covering_anchor('14_-8','13_-7'),'13_-8')
        self.assertIsNone(covering_anchor('14_-8','12_-7'))

    def test_interior_overlap_does_not_create_a_second_sample_owner(self):
        with NeighborhoodNavigator(self.regions,'fixture','0_0',self.settings) as nav:
            points,labels=nav.boundaries.interior_samples()
            self.assertLess(len(points),len(nav.boundaries.centers))
            nav.boundaries.prime_components(points)
            self.assertEqual(list(labels),[nav.boundaries.component(p) for p in points])

    def test_reused_window_can_import_later_block_discoveries(self):
        limits=SearchLimits();cache=self.base/'later-facts'
        action=ActionSegment('climb',((2.,0.,4.),(12.,4.,4.)),(),12.)
        fact=Connection(0,1,action)
        with NeighborhoodNavigator(self.regions,'fixture','0_0',self.settings) as nav:
            atlas=nav.atlas(limits,cache)
            self.assertFalse(atlas.seed_connections)
            with patch('mygi.navigation.atlas.NavigationMap.prepared_connections',return_value=([fact],False)):
                atlas.seed_connections=nav.seed_connections(limits,cache)
            imported=[c for c in atlas.connections(('climb',)) if c.action==action]
            self.assertTrue(imported)
            self.assertEqual(imported[0].source,nav.boundaries.component(action.points[0]))
            self.assertEqual(imported[0].target,nav.boundaries.component(action.points[-1]))
