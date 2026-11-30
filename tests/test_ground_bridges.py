"""Raster gaps require original floor support and complete body clearance."""
from unittest import TestCase
import trimesh
from mygi.movement.grounding import bridge
from mygi.navigation.ground import AgentShape
from test_combined_navigation import scene_for


class GroundBridgeChecks(TestCase):
    def test_walkable_projection_vertices_do_not_hide_a_steep_span(self):
        # The narrow steep patch sits strictly between projection samples.
        profile=vars(AgentShape(cellSize=.2))
        floor=trimesh.Trimesh([[-2,0,-2],[-2,0,2],[2,0,2],[2,0,-2]],[[0,1,2],[0,2,3]],process=False)
        patch=trimesh.Trimesh([[.06,.02,-1],[.06,.02,1],[.14,.2,1],[.14,.2,-1]],[[0,1,2],[0,2,3]],process=False)
        self.assertIsNone(bridge(scene_for(trimesh.util.concatenate([floor,patch])),[0.,0.,0.],[.4,0.,0.],profile))

    def test_subcell_source_hole_does_not_become_a_walk_bridge(self):
        parts=[]
        for left,right in ((-2,.06),(.14,2)):
            parts.append(trimesh.Trimesh([[left,0,-2],[left,0,2],[right,0,2],[right,0,-2]],
                                        [[0,1,2],[0,2,3]],process=False))
        self.assertIsNone(bridge(scene_for(trimesh.util.concatenate(parts)),[0.,0.,0.],[.4,0.,0.],vars(AgentShape(cellSize=.2))))

    def test_continuous_floor_can_recover_a_short_raster_gap(self):
        floor=trimesh.creation.box([8.,.2,8.]);floor.apply_translation([0.,-.1,0.])
        result=bridge(scene_for(floor),[-.6,.1,0.],[.6,.1,0.],vars(AgentShape()))
        self.assertIsNotNone(result)
        self.assertEqual(result.mode,'walk')
        self.assertTrue(result.conditions)

    def test_clear_air_between_floors_is_never_ground_support(self):
        parts=[]
        for x in (-2.,2.):
            p=trimesh.creation.box([2.5,.2,4.]);p.apply_translation([x,-.1,0.]);parts.append(p)
        result=bridge(scene_for(trimesh.util.concatenate(parts)),[-.8,.1,0.],[.8,.1,0.],vars(AgentShape()))
        self.assertIsNone(result)

    def test_low_ceiling_blocks_a_supported_bridge(self):
        floor=trimesh.creation.box([8.,.2,8.]);floor.apply_translation([0.,-.1,0.])
        roof=trimesh.creation.box([1.,.2,4.]);roof.apply_translation([0.,1.5,0.])
        result=bridge(scene_for(trimesh.util.concatenate([floor,roof])),[-.6,.1,0.],[.6,.1,0.],vars(AgentShape()))
        self.assertIsNone(result)
