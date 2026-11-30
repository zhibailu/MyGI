"""Action direction, full-body clearance and production route composition."""
from collections import OrderedDict
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import numpy as np
import trimesh

from mygi.app import create_app
from mygi.config import load_settings
from mygi.navigation.combined import plan_combined
from mygi.navigation.ground import build_region, GroundNavigator
from mygi.navigation.limits import SearchLimits
from mygi.navigation.transitions import TransitionGeometry
from mygi.world.body import swept_body_clear
from mygi.navigation.ground import GroundRoute
from mygi.movement.types import ActionSegment
from mygi.movement.planning import PlanningResources
from mygi.movement.climbing.geometry import WallLaunch
from mygi.movement.climbing.geometry import SurfaceClimbs
from mygi.navigation.atlas import NavigationMap
from mygi.navigation.boundaries import WalkBoundaries
from mygi.world.geometry import GeometryRegion, TriangleScene


def scene_for(mesh):
    scene = TriangleScene.__new__(TriangleScene)
    scene.index = dict(kind='collision', tiles=[dict(file='fixture', bounds=mesh.bounds.tolist(),
        pieces=[dict(name='fixture', triangles=len(mesh.faces))])])
    scene.kind = 'collision'; scene.loaded = {'fixture': mesh}; scene.ray_regions = OrderedDict()
    return scene


class CombinedNavigationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        ground = trimesh.creation.box([10., .2, 10.]); ground.apply_translation([-5., -.1, 0.])
        ledge = trimesh.creation.box([4., 4., 10.]); ledge.apply_translation([2., 2., 0.])
        mesh = trimesh.util.concatenate([ground, ledge])
        cls.directory = Path(cls.temporary.name)/'nav'
        build_region(GeometryRegion(mesh.vertices, mesh.faces, np.array([[-11,-2,-6],[5,8,6]]),
            'collision', ('isolated-test',), 'test_fixture'), cls.directory)

    def test_cold_combined_query_discovers_wall_without_prepared_actions(self):
        with GroundNavigator(self.directory) as nav:
            atlas=NavigationMap(nav,SearchLimits())
            start=np.array([-3.,0.,0.]);goal=np.array([2.,4.,0.])
            self.assertFalse(tuple(atlas.connections(('climb','drop','glide'))))
            result=plan_combined(nav,start,goal,limits=SearchLimits(seconds=5),navigation_map=atlas)
            self.assertEqual(result.status,'conditional')
            self.assertGreater(result.search['surface_traces'],0)
            self.assertIn('climb',[s.mode for s in result.segments])

    def test_sight_line_adds_exact_entrances_between_regular_samples(self):
        with GroundNavigator(self.directory) as nav:
            boundaries=WalkBoundaries(nav)
            start=np.array([-3.,0.,.37]);goal=np.array([2.,4.,.37])
            rows=boundaries.heading_launches(boundaries.component(start),start,goal)
            self.assertGreater(len(rows),0)
            # The boundary is eroded inward along its own normal; undo that
            # existing nudge before checking the unsampled visibility crossing.
            crossings=rows[:,:3].copy();crossings[:,[0,2]]+=rows[:,3:]*.15
            np.testing.assert_allclose(crossings[:,2],.37,atol=1e-9)
            self.assertTrue(np.all((crossings[:,0]>=-3.)&(crossings[:,0]<=2.)))
            np.testing.assert_allclose(np.linalg.norm(rows[:,3:],axis=1),1.)

    def test_goal_heading_discovers_intermediate_floor_before_an_uphill_goal(self):
        from mygi.movement.flight import GlideDynamics
        from mygi.navigation.candidates import CandidateIndex
        with TemporaryDirectory() as temporary:
            meshes=[]
            for size,center in [([4.,4.,8.],[0.,2.,0.]),
                                ([16.,.2,8.],[10.,-.1,0.]),
                                ([6.,6.,8.],[21.,3.,0.])]:
                box=trimesh.creation.box(size);box.apply_translation(center);meshes.append(box)
            mesh=trimesh.util.concatenate(meshes)
            directory=Path(temporary)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-3,-2,-5],[25,9,5]]),
                'collision',('flight-then-climb',),'test_fixture'),directory)
            resources=PlanningResources(200.,15.,('synthetic movement fixture',),
                GlideDynamics(4.,2.,3.,('synthetic movement fixture',)))
            with GroundNavigator(directory) as nav, patch.object(CandidateIndex,'ranked_batches',return_value=iter(())):
                result=plan_combined(nav,[0.,4.,0.],[21.,6.,0.],
                    limits=SearchLimits(seconds=10),resources=resources)
            self.assertEqual(result.status,'conditional')
            modes=[s.mode for s in result.segments]
            self.assertIn('glide',modes);self.assertIn('climb',modes)
            for a,b in zip(result.segments,result.segments[1:]):
                np.testing.assert_allclose(a.points[-1],b.points[0],atol=.01)

    def test_native_batch_matches_individual_corridors_and_failures(self):
        pairs=[([-3.,0.,0.],[-1.,0.,2.]),([-3.,0.,0.],[2.,4.,0.]),
               ([2.,4.,0.],[3.,4.,2.]),([200.,0.,0.],[2.,4.,0.])]
        with GroundNavigator(self.directory) as nav:
            batch=nav.routes(iter(pairs))
            single=[nav.route(a,b,horizontal_tolerance=.25,vertical_tolerance=.4) for a,b in pairs]
        self.assertEqual(len(batch),len(pairs))
        for a,b in zip(batch,single):
            self.assertEqual((a.status,a.points,a.length,a.corners),(b.status,b.points,b.length,b.corners))

    def test_batched_attachment_probes_preserve_individual_collision_hits(self):
        with GroundNavigator(self.directory) as nav:
            atlas=NavigationMap(nav,SearchLimits())
            climber=SurfaceClimbs(nav,atlas.boundaries,atlas.geometry)
            launches=[WallLaunch((-.8,.05,z),(1.,0.)) for z in (-1.,1.)]
            for backward in (False,True):
                expected=[tuple(climber.scene.segments(*climber._probe_segments(launch,backward)))
                          for launch in launches]
                climber.probe_launches([*launches,*launches],backward=backward)
                self.assertEqual([climber.probes[(launch,backward)] for launch in launches],expected)

    def test_climb_and_reverse_drop_are_distinct_conditional_actions(self):
        with GroundNavigator(self.directory) as nav:
            a, b = [-3.,0.,0.], [2.,4.,0.]
            self.assertEqual(nav.route(a,b).status, 'no_complete_walk_path')
            climb = plan_combined(nav,a,b,('walk','climb'))
            self.assertEqual(climb.status, 'conditional')
            self.assertIn('climb', [s.mode for s in climb.segments])
            self.assertFalse(climb.execution_accepted)
            self.assertEqual(climb.actor.party_slot, 1)
            self.assertFalse(climb.actor.calibrated)
            down = plan_combined(nav,b,a,('walk','drop'))
            self.assertEqual(down.status, 'conditional')
            self.assertIn('drop', [s.mode for s in down.segments])
            up = plan_combined(nav,a,b,('walk','drop'))
            self.assertFalse(up.segments)
            for left,right in zip(climb.segments,climb.segments[1:]):
                np.testing.assert_allclose(left.points[-1], right.points[0], atol=.01)

    def test_unsearched_budget_does_not_become_unreachable(self):
        with GroundNavigator(self.directory) as nav:
            result = plan_combined(nav,[-3.,0,0],[2.,4,0],limits=SearchLimits(max_candidates=0))
            self.assertEqual(result.status, 'search_limit')
            self.assertTrue(result.search['budget_exhausted'])
            self.assertFalse(result.segments)
            with self.assertRaises(ValueError):
                plan_combined(nav,[float('nan'),0,0],[0,0,0])

    def test_climb_phases_meet_without_hidden_flight(self):
        with GroundNavigator(self.directory) as nav:
            result = plan_combined(nav,[-3.,0.,0.],[2.,4.,0.],('walk','climb'))
        climbs = [s for s in result.segments if s.mode == 'climb']
        self.assertTrue(climbs)
        for action in climbs:
            self.assertEqual([p.kind for p in action.phases],['attach','ascend','mantle'])
            np.testing.assert_allclose(action.phases[0].points[0],action.points[0])
            np.testing.assert_allclose(action.phases[-1].points[-1],action.points[-1])
            for a,b in zip(action.phases,action.phases[1:]):
                np.testing.assert_allclose(a.points[-1],b.points[0])
            # An upright character attaches from the floor, not from an
            # arbitrary point 1.35m above it found by an upper-body ray.
            self.assertLessEqual(abs(action.phases[0].points[-1][1]-action.points[0][1]),.35)

    def test_overhanging_roof_blocks_ascent_instead_of_moving_body_outward(self):
        with TemporaryDirectory() as temporary:
            meshes=[]
            for size,center in [([10.,.2,10.],[-5.,-.1,0.]),
                                ([4.,4.,10.],[2.,2.,0.]),
                                ([6.,.5,10.],[1.,4.25,0.])]:
                box=trimesh.creation.box(size);box.apply_translation(center);meshes.append(box)
            mesh=trimesh.util.concatenate(meshes)
            directory=Path(temporary)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-11,-2,-6],[5,8,6]]),
                'collision',('overhang',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                atlas=NavigationMap(nav,SearchLimits())
                climber=SurfaceClimbs(nav,atlas.boundaries,atlas.geometry)
                # The broad roof cannot be crossed by rising against this wall.
                start=(-.8,.05,0.)
                found=climber.trace(WallLaunch(start,(1.,0.)),atlas.boundaries.component(start))
                self.assertIsNone(found)
                # Outward tilt never increases allowed distance from contact.
                a=climber.axis((0.,2.,0.),(-1.,0.,0.))
                b=climber.axis((0.,2.,0.),(-.8,-.6,0.))
                self.assertAlmostEqual(a[0],b[0])

    def test_inward_slope_support_raises_feet_without_increasing_wall_distance(self):
        contact=np.array([0.,2.,0.]);normal=np.array([.8,.6,0.])
        tangent=np.array([-.6,.8,0.])*10;side=np.array([0.,0.,10.])
        vertices=np.array([contact-tangent-side,contact+tangent-side,
                           contact+tangent+side,contact-tangent+side])
        scene=scene_for(trimesh.Trimesh(vertices,[[0,1,2],[0,2,3]],process=False))
        geometry=TransitionGeometry(scene,dict(radius=.45,height=1.8))
        climber=SurfaceClimbs(Mock(),Mock(),geometry)
        foot=climber.axis(contact,normal)
        self.assertAlmostEqual(foot[0],climber.standoff)
        self.assertGreater(foot[1],contact[1]-climber.contact_height)
        self.assertTrue(scene.capsules_clear([foot+[0,.57,0]],
                                            [foot+[0,1.47,0]],.45))
        # The former fixed torso offset puts the lower body through this plane.
        old=foot.copy();old[1]=contact[1]-climber.contact_height
        self.assertFalse(scene.capsules_clear([old+[0,.57,0]],
                                             [old+[0,1.47,0]],.45))

    def test_production_wall_search_uses_lateral_input_around_a_shelf(self):
        from mygi.movement.capabilities import validate_action
        from mygi.movement.types import ActionSegment
        from dataclasses import asdict
        with TemporaryDirectory() as temporary:
            meshes = []
            for size, center in [([8.,.2,8.],[-4.,-.1,0.]),
                                 ([3.,6.,8.],[1.5,3.,0.]),
                                 ([1.4,.3,2.],[-.7,3.,0.])]:
                box = trimesh.creation.box(size); box.apply_translation(center); meshes.append(box)
            mesh = trimesh.util.concatenate(meshes)
            directory = Path(temporary)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-9,-2,-5],[4,9,5]]),
                         'collision',('shelf','wall','floor'),'test_fixture'), directory)
            with GroundNavigator(directory) as nav:
                atlas = NavigationMap(nav,SearchLimits())
                nearby = atlas.boundaries.nearby_landings
                # Query only the upper floor for this mechanism regression.
                atlas.boundaries.nearby_landings = lambda p, r: [row for row in nearby(p,r) if row[2][1] > 5.5]
                climber = SurfaceClimbs(nav,atlas.boundaries,atlas.geometry)
                launch = WallLaunch((-.8,.05,0.),(1.,0.))
                found = climber.trace(launch,atlas.boundaries.component(launch.foot))
                self.assertIsNotNone(found)
                action = found[1]
                validate_action(action)
                phase = action.phases[1]
                self.assertTrue(any('A' in keys or 'D' in keys for keys in phase.inputs))
                self.assertGreater(max(abs(p[2]) for p in phase.points),1.4)
                self.assertTrue(swept_body_clear(atlas.scene,action.points,
                                               atlas.geometry.radius,atlas.geometry.height))
                self.assertEqual(ActionSegment.from_document(asdict(action)),action)

    def test_reverse_discovery_does_not_authorize_a_blocked_forward_control(self):
        with GroundNavigator(self.directory) as nav:
            atlas=NavigationMap(nav,SearchLimits())
            launch=WallLaunch((.15,4.05,0.),(-1.,0.))
            component=atlas.boundaries.component(launch.foot)
            climber=SurfaceClimbs(nav,atlas.boundaries,atlas.geometry)
            self.assertIsNotNone(climber.trace(launch,component,backward=True))
            neighbors=climber.neighbors
            # A one-way contact response: S is possible, W is blocked. A
            # reversed S polyline must not become an accepted W ascent.
            climber.neighbors=lambda p,n: tuple(edge for edge in neighbors(p,n) if edge[0]==('S',))
            self.assertIsNone(climber.trace(launch,component,backward=True))

    def test_landing_between_sparse_samples_is_found_on_the_continuous_rim(self):
        nav=Mock(metadata={'profile':{'cellSize':.2}})
        nav.topology.return_value=[dict(reference=1,neighbours=[],boundaries=[0,1,2,3],
            vertices=[[0,4,-5],[4,4,-5],[4,4,5],[0,4,5]])]
        boundaries=WalkBoundaries(nav)
        foot=np.array([-.65,3.,0.])
        sparse=boundaries.samples(0,spacing=20.)
        self.assertGreater(np.linalg.norm(sparse-foot,axis=1).min(),2.)
        landings=boundaries.nearby_landings(foot,2.)
        self.assertTrue(landings)
        np.testing.assert_allclose(landings[0][2],[.15,4.,0.])

    def test_surface_ascent_discovers_two_landings_without_pair_connect(self):
        # The interior goal cannot serve as a wall endpoint. Each terrace is
        # found from local contact, then ordinary walking selects the next wall.
        with TemporaryDirectory() as temporary:
            meshes=[]
            for size,center in [([10.,.2,10.],[-5.,-.1,0.]),
                                ([4.,4.,10.],[2.,2.,0.]),
                                ([6.,8.,10.],[7.,4.,0.])]:
                box=trimesh.creation.box(size);box.apply_translation(center);meshes.append(box)
            mesh=trimesh.util.concatenate(meshes)
            directory=Path(temporary)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-11,-2,-6],[11,12,6]]),
                'collision',('terraces',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav, patch.object(TransitionGeometry,'connect',
                    side_effect=AssertionError('Climbing must not connect endpoint pairs')):
                result=plan_combined(nav,[-4.,0.,0.],[8.,8.,2.],('walk','climb'),
                    resources=PlanningResources(
                        200.,20.,('synthetic two-terrace resource fixture',)))
                self.assertEqual(result.status,'conditional')
                climbs=[s for s in result.segments if s.mode=='climb']
                self.assertEqual(len(climbs),2)
                self.assertEqual(result.search['cheap_candidates'],0)
                self.assertGreater(result.search['surface_traces'],0)
                for s in climbs:
                    for key in ('height_change','horizontal_distance','body_radius','body_height','foot_clearance'):
                        self.assertTrue(np.isfinite(s.requirements[key]))
                    self.assertTrue(swept_body_clear(TriangleScene.from_navigation(directory),
                                                    s.points,.45,1.8))
                for a,b in zip(result.segments,result.segments[1:]):
                    np.testing.assert_allclose(a.points[-1],b.points[0],atol=.05)

    def test_surface_trace_does_not_cross_a_detached_upper_wall(self):
        with TemporaryDirectory() as temporary:
            meshes=[]
            # A floating upper box has a floor at the goal, but the vertical
            # air gap cannot be crossed by maintaining wall contact with W.
            for size,center in [([10.,.2,10.],[-5.,-.1,0.]),
                                ([4.,2.,10.],[2.,1.,0.]),
                                ([4.,2.,10.],[2.,7.,0.])]:
                box=trimesh.creation.box(size);box.apply_translation(center);meshes.append(box)
            mesh=trimesh.util.concatenate(meshes)
            directory=Path(temporary)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-11,-2,-6],[5,10,6]]),
                'collision',('gap',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                result=plan_combined(nav,[-4.,0.,0.],[2.,8.,0.],('walk','climb'))
            self.assertFalse(result.segments)
            self.assertEqual(result.status,'no_candidate_at_resolution')

    def test_climb_shortcut_survives_a_distant_walkable_ramp_in_same_component(self):
        # The ramp connects the floors around the back of a wall. Ground
        # reachability must not suppress the much shorter climb at the front.
        with TemporaryDirectory() as temporary:
            floor=trimesh.creation.box([10.,.2,12.]);floor.apply_translation([-5.,-.1,0.])
            top=trimesh.creation.box([6.,4.,12.]);top.apply_translation([3.,2.,0.])
            vertices=[];faces=[]
            for x0,x1,y0,y1,z0,z1 in [(-10,-8,0,0,4,10),(-8,0,0,4,6,10),(0,6,4,4,4,10)]:
                i=len(vertices)
                vertices.extend([[x0,y0,z0],[x0,y0,z1],[x1,y1,z1],[x1,y1,z0]])
                faces.extend([[i,i+1,i+2],[i,i+2,i+3]])
            ramp=trimesh.Trimesh(vertices,faces,process=False)
            mesh=trimesh.util.concatenate([floor,top,ramp])
            directory=Path(temporary)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,np.array([[-11,-2,-7],[7,8,11]]),
                'collision',('connected-ramp',),'test_fixture'),directory)
            with GroundNavigator(directory) as nav:
                atlas=NavigationMap(nav,SearchLimits())
                start,goal=[-2.,0.,0.],[2.,4.,0.]
                component=atlas.boundaries.component(start)
                self.assertEqual(component,atlas.boundaries.component(goal))
                baseline=nav.route(start,goal)
                self.assertEqual(baseline.status,'complete')
                self.assertFalse(tuple(atlas.connections(('climb',))))
                result=plan_combined(nav,start,goal,('walk','climb'),navigation_map=atlas,
                                     limits=SearchLimits(seconds=5))
                self.assertEqual(result.status,'conditional')
                self.assertTrue(any(s.mode=='climb' for s in result.segments))
                self.assertLess(sum(s.length for s in result.segments),baseline.length)

    def test_validated_landing_expands_before_more_optimistic_edges(self):
        # A long walk reaches a valid climb. Cheap rejected proposals must not
        # consume the remaining budget before its landing can reach the goal.
        start, approach, landing, goal = map(np.array,[(0,0,0),(1,0,0),(2,2,0),(3,2,0)])
        boundaries = Mock()
        boundaries.heading_launches.return_value=()
        boundaries.labels = np.array([0,1])
        boundaries.centers = np.array([start,landing])
        boundaries.interior_samples.return_value=(boundaries.centers,boundaries.labels)
        boundaries.component.side_effect = lambda p: int(p[1] > 1)
        boundaries.samples.side_effect = lambda component, **kw: (
            np.array([approach,*[(1,0,z) for z in range(1,15)]]) if component == 0 else landing[None,:])
        nav = Mock(directory=Path('.'),metadata={'profile':{}},coverage_frontiers=())
        def walking(a,b,**kw):
            a,b = tuple(a),tuple(b)
            complete = a[1] == b[1]
            length = 100. if a == tuple(start) and b == tuple(approach) else float(np.linalg.norm(np.array(b)-a))
            return GroundRoute('complete' if complete else 'no_complete_walk_path', (a,b),0.,length,
                               False,corners=(a,b))
        nav.route.side_effect = walking
        nav.routes.side_effect=lambda pairs,**kw:tuple(walking(a,b,**kw) for a,b in pairs)
        geometry = Mock(limits=SearchLimits(max_candidates=1))
        geometry.air_radius.return_value = 0.
        geometry.scene.coverage_requests=set();geometry.scene.missing_blocks=set()
        geometry.kind.side_effect = lambda a,b,modes: 'climb' if b[1] > a[1] and np.array_equal(b,landing) else None
        geometry.kinds.side_effect = lambda a,bs,modes: np.array([
            geometry.kind(x,b,modes) or '' for x,b in zip(*np.broadcast_arrays(a,bs))])
        def connect(a,b,mode,**kw):
            if np.array_equal(a,approach) and np.array_equal(b,landing):
                pts = (tuple(a),tuple(b))
                return ActionSegment('climb',pts,pts,3.)
            return None
        geometry.connect.side_effect = connect
        surface = Mock()
        surface.attachments.side_effect=lambda *a,**kw:iter([(None,None)])
        surface.launches.side_effect = lambda component, backward: (
            [WallLaunch(tuple(approach),(1.,0.))] if component == 0 and not backward else [])
        surface.advance.side_effect = lambda launch, component, **kw: ((1,connect(approach,landing,'climb')), True)
        with patch('mygi.navigation.atlas.WalkBoundaries',return_value=boundaries), \
                patch('mygi.navigation.atlas.TriangleScene'), \
                patch('mygi.navigation.atlas.TransitionGeometry',return_value=geometry), \
                patch('mygi.navigation.combined.SurfaceClimbs',return_value=surface), \
                patch('mygi.navigation.ledge_layer.LedgeLayer.at_launch',return_value=()):
            result = plan_combined(nav,start,goal,('walk','climb'),limits=SearchLimits(max_candidates=1))
            from mygi.movement.planning import PlanningResources
            # Straight-line cost fits, but the validated wall path is longer.
            # Reject it before expanding a landing, not after choosing a route.
            rejected = plan_combined(nav,start,goal,('walk','climb'),
                limits=SearchLimits(max_candidates=1),
                resources=PlanningResources(12.,4.,('synthetic resource rejection fixture',)))
        self.assertEqual(result.status,'conditional')
        self.assertEqual(result.search['candidates_checked'],1)
        np.testing.assert_allclose(result.segments[0].points[0],start)
        np.testing.assert_allclose(result.segments[-1].points[-1],goal)
        self.assertFalse(rejected.segments)
        self.assertEqual(rejected.search['exact_resource_pruned'],1)
        self.assertEqual(rejected.search['candidates_checked'],1)

    def test_late_valid_portal_and_detour_outside_old_window_remain_searchable(self):
        # All first 32 geometric candidates fail. The usable wall is far outside
        # the old start/goal rectangle; ground connectivity makes it accessible.
        start, goal = np.array([0.,0.,0.]), np.array([1.,2.,0.])
        approaches = np.array([[float(x*3),0.,0.] for x in range(1,42)])
        landings = approaches+np.array([0.,2.,1.])
        boundaries = Mock(labels=np.array([0,1]),centers=np.array([start,goal]))
        boundaries.heading_launches.return_value=()
        boundaries.interior_samples.return_value=(boundaries.centers,boundaries.labels)
        boundaries.component.side_effect = lambda p: int(p[1] > 1.)
        boundaries.samples.side_effect = lambda component, **kw: approaches if component == 0 else landings
        nav = Mock(directory=Path('.'),metadata={'profile':{}},coverage_frontiers=())
        def walking(a,b,**kw):
            a,b = tuple(a),tuple(b)
            complete = a[1] == b[1]
            length = float(np.linalg.norm(np.array(b)-a))
            return GroundRoute('complete' if complete else 'no_complete_walk_path', (a,b),0.,length,
                               False,corners=(a,b))
        nav.route.side_effect = walking
        nav.routes.side_effect=lambda pairs,**kw:tuple(walking(a,b,**kw) for a,b in pairs)
        geometry = TransitionGeometry(Mock(coverage_requests=set(),missing_blocks=set()),dict(radius=.45,height=1.8),limits=SearchLimits())
        def connect(a,b,mode,**kw):
            if a[0] >= 120. and b[0] >= 120.:
                pts = (tuple(a),tuple(b))
                return ActionSegment('climb',pts,pts,float(np.linalg.norm(b-a)))
            return None
        geometry.connect = Mock(side_effect=connect)
        surface = Mock()
        surface.attachments.side_effect=lambda *a,**kw:iter([(None,None)])
        surface.launches.side_effect = lambda component, backward: (
            [WallLaunch(tuple(p),(1.,0.)) for p in approaches]
            if component == 0 and not backward else [])
        surface.advance.side_effect = lambda launch, component, **kw: (
            (1,connect(np.array(launch.foot),np.array(launch.foot)+[0.,2.,1.],'climb'))
            if launch.foot[0] >= 120. else None, True)
        with patch('mygi.navigation.atlas.WalkBoundaries',return_value=boundaries), \
                patch('mygi.navigation.atlas.TriangleScene'), \
                patch('mygi.navigation.atlas.TransitionGeometry',return_value=geometry), \
                patch('mygi.navigation.combined.SurfaceClimbs',return_value=surface), \
                patch('mygi.navigation.ledge_layer.LedgeLayer.at_launch',return_value=()):
            result = plan_combined(nav,start,goal,('walk','climb'),limits=SearchLimits(seconds=5))
        self.assertEqual(result.status,'conditional')
        self.assertGreater(result.search['candidates_checked'],32)
        self.assertGreater(next(s for s in result.segments if s.mode == 'climb').points[0][0],8.)
        for a,b in zip(result.segments,result.segments[1:]):
            np.testing.assert_allclose(a.points[-1],b.points[0])

    def test_swept_body_rejects_a_thin_obstacle_between_clear_endpoints(self):
        wall = trimesh.creation.box([.01,4.,4.]); wall.apply_translation([.037,2.,0])
        scene = scene_for(wall)
        self.assertFalse(swept_body_clear(scene,[[-2,0,0],[2,0,0]],.45,1.8))
        self.assertTrue(swept_body_clear(scene,[[-2,0,3],[2,0,3]],.45,1.8))

    def test_sweep_refines_inflation_instead_of_rejecting_clear_wall_travel(self):
        wall = trimesh.creation.box([.2,4.,4.])
        wall.apply_translation([-.1,2.,0.])
        scene = scene_for(wall)
        # Radius .45 has 3cm clearance from the wall. Coarse sampling's
        # extra 8cm overlaps it, but that is not a character collision.
        self.assertTrue(swept_body_clear(scene,[[.48,0,-1],[.48,0,1]],.45,1.8))
        self.assertFalse(swept_body_clear(scene,[[.43,0,-1],[.43,0,1]],.45,1.8))

    def test_batch_wall_evidence_preserves_torso_rays_and_rejects_missing_side(self):
        from tools.experiments.climbing_reference import wall_evidence_batch
        wall = trimesh.creation.box([2.,4.,4.]); wall.apply_translation([1.,2.,0.])
        scene = scene_for(wall)
        starts = np.array([[-1.,0.,0.],[-1.,0.,2.2]])
        ends = np.array([[1.,4.,0.],[1.,4.,2.2]])
        evidence = wall_evidence_batch(scene,starts,ends)
        self.assertEqual(len(evidence[0]),3)
        self.assertFalse(evidence[1])
        np.testing.assert_allclose(np.array(evidence[0])[:,0],0.)
        np.testing.assert_allclose(np.array(evidence[0])[:,1],1.)
        np.testing.assert_allclose(sorted(np.array(evidence[0])[:,2]),[-.35,0.,.35])
        geometry = TransitionGeometry(scene,dict(radius=.45,height=1.8))

    def test_unresolved_volume_blocks_air_connection(self):
        floor = trimesh.creation.box([30,.2,30]); floor.apply_translation([0,-.1,0])
        scene = scene_for(floor)
        geom = TransitionGeometry(scene,dict(radius=.45,height=1.8),
            exclusions=[dict(bounds=[[-1,0,-2],[1,10,2]])])
        self.assertIsNone(geom.connect([-5,4,0],[5,0,0],'glide'))

    def test_registered_original_scene_to_http_combination_without_input(self):
        settings = load_settings()
        example = json.loads((settings.project/'scenarios/01-combination.json').read_text(encoding='utf-8'))
        with TemporaryDirectory() as temporary:
            app = create_app(replace(settings,runs=Path(temporary)))
            app.state.manager.session_factory = Mock(side_effect=AssertionError('Preview acquired game'))
            with TestClient(app) as client:
                token = client.get('/api/session').json()['token']
                payload = {key:example[key] for key in ['scene_id','start','goal','modes']}
                response = client.post('/api/routes',json=payload,headers={'x-mygi-token':token})
                self.assertEqual(response.status_code,200,response.text)
                document = response.json(); route = document['route']
                self.assertEqual(document['scene']['geometry_sha256'],example['scene_geometry_sha256'])
                self.assertEqual(route['ground_status'],'no_complete_walk_path')
                self.assertIn('climb',[s['mode'] for s in route['segments']])
                self.assertFalse(route['search']['unavailable_capabilities'])
                for segment in route['segments']:
                    if segment['mode']=='glide':
                        self.assertGreaterEqual(segment['requirements']['duration'],0.)
                self.assertFalse(route['execution_accepted'])
                self.assertTrue(all(s['conditions'] for s in route['segments'] if s['mode']!='walk'))
                self.assertTrue(document['scene']['execution_blockers'])
                self.assertEqual(client.get('/api/runs').json(),[])
            app.state.manager.session_factory.assert_not_called()


if __name__ == '__main__':
    unittest.main()
