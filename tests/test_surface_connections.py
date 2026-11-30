"""Adjacency keeps partial shared edges, orientation, modes and empty surfaces."""
from unittest import TestCase
import numpy as np

from mygi.preprocessing.actions.surface_connections import connections


class SurfaceConnectionChecks(TestCase):
    def setUp(self):
        self.triangles=np.array([
            [[0,0,0],[2,0,0],[0,0,1]],
            [[0,0,0],[1,0,0],[0,0,-1]],
            [[1,0,0],[2,0,0],[2,0,-1]]],float)

    def test_t_junction_connects_both_partial_edges_but_not_a_single_vertex(self):
        pairs,portals=connections(self.triangles,np.zeros(3,np.uint8),np.zeros(3))
        np.testing.assert_array_equal(pairs,[[0,1],[0,2]])
        np.testing.assert_array_equal(portals,[[.5,0,0],[1.5,0,0]])

    def test_translation_reversed_winding_and_modes_preserve_the_shared_edge(self):
        shift=np.array([2600.,200.,-800.])
        triangles=self.triangles[:,::-1]+shift
        pairs,portals=connections(triangles,np.array([1,1,0]),shift)
        np.testing.assert_array_equal(pairs,[[0,1]])
        np.testing.assert_array_equal(portals,[[.5,0,0]+shift])

    def test_multiple_shared_edges_keep_the_first_portal_in_source_order(self):
        triangle=np.array([[0,0,0],[2,0,0],[0,0,2]],float)
        # Three shared edges still represent one pair of source states.
        pairs,portals=connections(np.stack([triangle,triangle[::-1]]),[0,0],np.zeros(3))
        np.testing.assert_array_equal(pairs,[[0,1]])
        np.testing.assert_array_equal(portals,[[1,0,0]])

    def test_degenerate_edges_and_empty_input_do_not_create_connections(self):
        for triangles in (np.empty((0,3,3)),np.zeros((2,3,3))):
            pairs,portals=connections(triangles,np.zeros(len(triangles),np.uint8),np.zeros(3))
            self.assertEqual(pairs.shape,(0,2))
            self.assertEqual(portals.shape,(0,3))

    def test_existing_overlap_tolerance_is_not_widened(self):
        for overlap,expected in ((5e-8,0),(2e-7,1)):
            triangles=np.array([[[0,0,0],[1,0,0],[0,0,1]],
                                [[1-overlap,0,0],[2,0,0],[2,0,-1]]])
            pairs,_=connections(triangles,[0,0],np.zeros(3))
            self.assertEqual(len(pairs),expected)
