"""Ground navigation contracts through the real Recast/Detour executable."""

from mygi.config import load_settings
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from mygi.world.geometry import GeometryRegion
from mygi.navigation.ground import GroundNavigator, build_region, AgentShape, ground_entry

ROOT = Path(__file__).resolve().parents[2]


def box(extents, position):
    mesh = trimesh.creation.box(extents)
    mesh.apply_translation(position)
    return mesh


class GroundNavigationChecks(unittest.TestCase):

    def test_observed_start_cannot_snap_across_a_wall_into_a_valid_route(self):
        # Reproduce an observed start in a model hole next to a usable floor.
        # A broad nearest-poly query succeeds but must not authorize movement.
        mesh = box([20.,.2,20.],[0.,-.1,0.])
        bounds = np.array([[-15.,-2.,-15.],[15.,5.,15.]])
        region = GeometryRegion(mesh.vertices,mesh.faces,bounds,
                                'collision',('fixture',),'test_fixture')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            out=Path(tmp)
            build_region(region,out/'body',AgentShape(radius=.45))
            build_region(region,out/'plan',AgentShape(radius=1.25))
            with GroundNavigator(out/'plan') as nav, GroundNavigator(out/'body') as body:
                self.assertEqual(nav.route([-11.,0.,0.],[0.,0.,0.],
                                 horizontal_tolerance=3.).status,'complete')
                with self.assertRaisesRegex(ValueError,'Observed start lacks body-mesh support'):
                    ground_entry(nav,body,[-11.,0.,0.],[0.,0.,0.])
                # Radius erosion may legitimately offset the planning entrance,
                # provided the observed foot is supported and its connector is clear.
                pose,route=ground_entry(nav,body,[-9.,0.,0.],[0.,0.,0.])
                self.assertLess(abs(pose[0]+9.),.8)
                self.assertEqual(route.status,'complete')

    def test_swimming_support_keeps_dry_cells_and_joins_banks(self):
        from mygi.world.water import WaterTile
        from mygi.world.geometry import combine_regions
        masks = np.zeros((128,128),np.uint64)
        masks[48:80,60:68] = 1
        water = WaterTile('test-water',(-64.,-64.),masks,np.array([0.]),'fixture')
        bounds = [[-15.,-3.,-15.],[15.,5.,15.]]
        self.assertIsNone(water.height_at(-10.,0.))
        self.assertEqual(water.height_at(0.,0.),0.)
        surface = water.region(bounds)
        normals = np.cross(surface.vertices[surface.faces[:,1]]-surface.vertices[surface.faces[:,0]],
                           surface.vertices[surface.faces[:,2]]-surface.vertices[surface.faces[:,0]])
        self.assertTrue(np.all(normals[:,1]>0))
        banks = trimesh.util.concatenate([box([11.,.2,30.],[-9.5,-.1,0.]),
                                         box([11.,.2,30.],[9.5,-.1,0.])])
        land = GeometryRegion(banks.vertices,banks.faces,np.array(bounds),
                              'collision',('fixture',),'test_fixture')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            out=Path(tmp)/'nav'
            build_region(combine_regions(land,surface),out)
            with GroundNavigator(out) as nav:
                route=nav.route([-10.,0.,0.],[10.,0.,0.],vertical_tolerance=.4)
                self.assertEqual(route.status,'complete')
                self.assertTrue(route.direct_walk)
                nav.water=[water]
                self.assertEqual(nav.surface_medium([0.,0.,0.]),'swimming')
                self.assertEqual(nav.surface_medium([0.,3.,0.]),'walking')
                self.assertEqual(nav.surface_medium([-10.,0.,0.]),'walking')

    def test_live_boundary_pose_supports_prediction_without_losing_its_floor(self):
        # Frozen failure from near-multi-07: follow_ground accepted this edge,
        # then every forward ray returned incomplete_surface_trace.
        with GroundNavigator(load_settings().resources/'navigation/windrise-body') as nav:
            pose = [1939.1503,196.23743,-1254.6626]
            for heading in (280.,290.,299.5,310.,320.):
                forecast = nav.predict_forward(pose,heading,.6,6.,grounded=True)
                self.assertIsNotNone(forecast.end, forecast)
                self.assertIn(forecast.status, ('blocked_by_model','ground_motion_estimate'))
                self.assertLess(abs(forecast.end[1]-pose[1]),2.)

    def test_forward_prediction_stops_at_wall_and_retains_current_floor(self):
        mesh=trimesh.util.concatenate([box([30,.2,30],[0,-.1,0]),
            box([1,4,18],[0,2,0]),box([20,.2,20],[0,5,0])])
        region=GeometryRegion(mesh.vertices,mesh.faces,mesh.bounds+[[-1,-1,-1],[1,1,1]],
                              'collision',('fixture',),'test_fixture')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            out=Path(tmp)/'nav';build_region(region,out)
            with GroundNavigator(out) as nav:
                estimate=nav.predict_forward([-8,0,0],0,2,6,grounded=True)
                self.assertEqual(estimate.status,'blocked_by_model')
                self.assertLess(estimate.end[0],-.7)
                self.assertLess(abs(estimate.end[1]),.3)
                self.assertLess(estimate.reachable_fraction,1)
                upper=nav.predict_forward([-8,5.1,0],0,1,4,grounded=True)
                self.assertEqual(upper.status,'ground_motion_estimate')
                self.assertAlmostEqual(upper.end[0],-4,places=2)
                self.assertGreater(upper.end[1],4.9)
                self.assertIsNone(nav.predict_forward([-8,0,0],0,1,4,grounded=False).end)

    def test_water_blocks_flooded_ground_but_preserves_elevated_bridge(self):
        from mygi.world.geometry import SurfaceExclusion
        mesh=trimesh.util.concatenate([box([30,.2,30],[0,-.1,0]),box([20,.2,4],[0,4.9,0])])
        region=GeometryRegion(mesh.vertices,mesh.faces,mesh.bounds+[[-1,-1,-1],[1,1,1]],
                              'collision',('fixture',),'test_fixture')
        water=[SurfaceExclusion(((-2,-1,-14),(2,1,14)),'water','fixture')]
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            out=Path(tmp)/'nav';build_region(region,out,exclusions=water)
            with GroundNavigator(out) as nav:
                wet=nav.route([-8,0,0],[8,0,0],vertical_tolerance=.3)
                bridge=nav.route([-8,5,0],[8,5,0],vertical_tolerance=.3)
                self.assertTrue(wet.status!='complete' or wet.length>30)
                self.assertEqual(bridge.status,'complete')
                self.assertTrue(bridge.direct_walk)

    def test_real_water_mask_matches_river_without_merging_secondary_table(self):
        from mygi.world.water import load_water_exports
        bounds=[[1780,170,-1400],[2020,280,-1100]]
        tiles,rejected=load_water_exports([load_settings().resources/'client-data/client-windrise-water-02'],bounds)
        tile=next(t for t in tiles if t.name.endswith('_54'))
        self.assertEqual(int(tile.masks[31,68]),64)
        self.assertAlmostEqual(float(tile.levels[6]),194.9749756,places=4)
        blocks=tile.exclusions(bounds)
        self.assertTrue(any(b.bounds[0][0]<=1860<b.bounds[1][0] and
                            b.bounds[0][2]<=-1249<b.bounds[1][2] for b in blocks))
        sparse,skipped=load_water_exports([load_settings().resources/'client-data/client-windrise-water-01'],bounds)
        self.assertFalse(skipped)
        tile53=next(t for t in sparse if t.name.endswith('_53'))
        self.assertEqual(int(tile53.masks[99,0])&1,1)
        self.assertTrue(np.allclose(tile53.levels,[232.5500183]))
        self.assertTrue(np.allclose(tile53.secondary_levels,[272.4590149]))

    def test_secondary_table_does_not_flood_dry_domain_entrance(self):
        from mygi.world.water import WaterTile
        path=load_settings().resources/'client-data/water-prefabs-13138169/CAB-dbac0ae398b79bf9d9d388cb02fc6397/-2207382299676728394.raw'
        tile=WaterTile.load('BigWorld_1_-1_WaterTile_13',path)
        self.assertIsNone(tile.height_at(1679.492,-888.012))
        self.assertEqual(int(tile.secondary_masks[8,15]),8192)
        self.assertAlmostEqual(float(tile.secondary_levels[13]),269.059021,places=4)
        bounds=[[1678.,250.,-890.],[1681.,280.,-886.]]
        self.assertFalse(any(e.bounds[0][0]<=1679.492<e.bounds[1][0] and
                             e.bounds[0][2]<=-888.012<e.bounds[1][2]
                             for e in tile.exclusions(bounds)))

    def test_native_height_grid_preserves_axes_winding_and_missing_tiles(self):
        from mygi.world.heightfield import HeightAtlas, HeightTile
        heights = np.add.outer(np.arange(9)*.2,np.arange(9)*.1)
        tile = HeightTile('grid',(0,0),(1.,1.,1.),heights,Path('fixture'),0,'fixture')
        atlas = HeightAtlas([tile])
        region = atlas.region([[1,-1,2],[7,5,6]])
        triangles = region.vertices[region.faces]
        self.assertTrue(np.all(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])[:,1]>0))
        self.assertTrue(np.allclose(region.vertices[:,1],region.vertices[:,0]*.2+region.vertices[:,2]*.1))
        self.assertEqual(len(atlas.region([[20,-1,20],[30,5,30]]).faces),0)
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            out=Path(tmp)/'terrain'
            build_region(region,out)
            with GroundNavigator(out) as nav:
                route=nav.route([2,.7,3],[6,1.7,5],vertical_tolerance=.3)
                self.assertEqual(route.status,'complete')
                self.assertGreater(route.points[-1][1]-route.points[0][1],.7)

    def test_height_region_parts_preserve_each_tile_source_and_combined_geometry(self):
        from mygi.world.heightfield import HeightAtlas, HeightTile
        heights=np.zeros((9,9))
        atlas=HeightAtlas([HeightTile('left',(0,0),(1.,1.,1.),heights,Path('left'),0,'aaa'),
                          HeightTile('right',(1,0),(1.,1.,1.),heights+1,Path('right'),0,'bbb')])
        bounds=[[1,-1,1],[15,3,7]]
        parts=list(atlas.region_parts(bounds));combined=atlas.region(bounds)
        self.assertEqual([p.sources for p in parts],[('left sha256:aaa',),('right sha256:bbb',)])
        np.testing.assert_array_equal(combined.vertices,np.concatenate([p.vertices for p in parts]))
        np.testing.assert_array_equal(combined.faces,np.concatenate([parts[0].faces,
            parts[1].faces+len(parts[0].vertices)]))

    def query_fixture(self, meshes, start, end):
        mesh = trimesh.util.concatenate(meshes)
        bounds = mesh.bounds.copy()+[[-.5,-.5,-.5],[.5,.5,.5]]
        region = GeometryRegion(mesh.vertices,mesh.faces,bounds,'collision',('test_fixture',),'test_fixture')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            out = Path(tmp)/'nav'
            build_region(region,out)
            with GroundNavigator(out) as nav:
                return nav.route(start,end,vertical_tolerance=.3)

    def test_wall_causes_geometric_detour_instead_of_straight_motion(self):
        route = self.query_fixture([box([30,.2,30],[0,-.1,0]),box([1,4,18],[0,2,0])],
                                   [-8,0,0],[8,0,0])
        self.assertEqual(route.status,'complete')
        self.assertFalse(route.direct_walk)
        self.assertGreater(route.length,25)
        self.assertGreater(max(abs(p[2]) for p in route.corners),9)
        self.assertGreater(abs(route.next_waypoint[2]),9)

    def test_stacked_floors_do_not_create_a_vertical_shortcut(self):
        route = self.query_fixture([box([20,.2,20],[0,-.1,0]),box([20,.2,20],[0,4.9,0])],
                                   [-4,0,0],[4,5,0])
        self.assertEqual(route.status,'no_complete_walk_path')
        self.assertIsNone(route.next_waypoint)
        self.assertEqual(route.points,())

    def test_gap_has_no_invented_jump_or_flight_connection(self):
        route = self.query_fixture([box([9,.2,20],[-5.5,-.1,0]),box([9,.2,20],[5.5,-.1,0])],
                                   [-5,0,0],[5,0,0])
        self.assertEqual(route.status,'no_complete_walk_path')

    def test_insufficient_headroom_rejects_destination(self):
        route = self.query_fixture([box([30,.2,30],[0,-.1,0]),box([8,.2,8],[0,1.2,0])],
                                   [-10,0,0],[0,0,0])
        self.assertEqual(route.status,'endpoint_not_on_surface')

    def test_real_city_route_has_a_detour_and_world_height(self):
        with GroundNavigator(load_settings().resources/'navigation/city-regression') as nav:
            route = nav.route([2361.2,251.6,-759.1],[2265.7,236.8,-722.2])
            pose = route.points[0]
            # Exact corridor edges must not make grounded continuation fail.
            for a,b in zip(np.array(route.points[:-1]),np.array(route.points[1:])):
                for t in np.linspace(0,1,max(2,int(np.linalg.norm(b-a)/.4)+1))[1:]:
                    point = a+t*(b-a)
                    estimate = nav.follow_ground(pose,point[[0,2]],grounded=True)
                    self.assertEqual(estimate.status,'ground_surface_estimate')
                    self.assertLess(abs(estimate.xyz[1]-point[1]),.5)
                    pose = estimate.xyz
        self.assertEqual(route.status,'complete')
        self.assertFalse(route.direct_walk)
        self.assertGreater(route.length,170)
        self.assertLess(route.length,190)
        self.assertGreater(np.ptp(np.array(route.points)[:,1]),10)
        self.assertGreater(len(route.corners),3)

    def test_ground_height_follows_connected_ramp_from_xz_only(self):
        ramp = box([24,.2,20],[0,0,0])
        angle = np.arctan(.25)
        ramp.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))
        region = GeometryRegion(ramp.vertices,ramp.faces,ramp.bounds+[[-1,-1,-1],[1,1,1]],
                                'collision',('test_ramp',),'test_fixture')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            out = Path(tmp)/'nav'
            build_region(region,out)
            with GroundNavigator(out) as nav:
                pose = (-6.,-1.5+.1/np.cos(angle),0.)
                for x in np.arange(-5.5,6.01,.5):
                    estimate = nav.follow_ground(pose,(x,0),grounded=True)
                    self.assertEqual(estimate.status,'ground_surface_estimate')
                    self.assertLess(abs(estimate.xyz[1]-(x*.25+.1/np.cos(angle))),.3)
                    pose = estimate.xyz
                self.assertIsNone(nav.follow_ground(pose,(6,0),grounded=False).xyz)
                self.assertEqual(nav.follow_ground(pose,(50,0),grounded=True).status,'requires_relocalization')
