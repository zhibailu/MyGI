"""Regression for cross-scale plant duplication; no game input or GPU needed."""
from pathlib import Path
import sys
import unittest

from mygi.perception.flowers import FlowerBox
from mygi.perception.flower_vision import merge_scales


class ScaleChecks(unittest.TestCase):
    def test_actual_nested_proposals_keep_the_tight_confident_plant(self):
        tight=FlowerBox(587.54,433.,689.05,605.70,.752)
        broad=FlowerBox(554.76,335.73,704.78,594.10,.269)
        edge=FlowerBox(-6.19,107.80,49.96,197.08,.858)
        self.assertEqual(merge_scales([tight,edge],[broad],.45),[tight,edge])

    def test_partly_overlapping_neighbours_are_not_merged(self):
        left=FlowerBox(500.,400.,600.,600.,.8)
        right=FlowerBox(550.,410.,650.,610.,.7)
        self.assertEqual(len(merge_scales([left],[right],.45)),2)

    def test_contained_native_proposal_does_not_prove_a_second_stem(self):
        small=FlowerBox(550.,450.,600.,550.,.8)
        large=FlowerBox(500.,400.,650.,650.,.7)
        self.assertEqual(merge_scales([small,large],[],.45),[large])


if __name__=='__main__':
    unittest.main()
