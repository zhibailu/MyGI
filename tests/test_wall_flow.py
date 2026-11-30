"""Wall movement must not be outvoted by stationary party HUD features."""
from unittest import TestCase

import cv2
import numpy as np

from mygi.perception.motion import WallFlow


class WallFlowChecks(TestCase):
    def frames(self, wall_shift, hud_shift):
        rng = np.random.default_rng(17)
        wall = rng.integers(80, 120, (360, 640), dtype=np.uint8)
        wall = cv2.GaussianBlur(wall, (5, 5), 0)
        hud = rng.integers(0, 256, (205, 40), dtype=np.uint8)
        first = wall.copy()
        second = np.roll(wall, wall_shift, axis=0)
        first[80:285, 520:560] = hud
        second[80:285, 520:560] = np.roll(hud, hud_shift, axis=0)
        return [cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in (first, second)]

    def measure(self, wall_shift, hud_shift):
        first, second = self.frames(wall_shift, hud_shift)
        flow = WallFlow()
        self.assertIsNone(flow.measure(first, 1.))
        return flow.measure(second, 1.4)

    def test_stationary_party_hud_cannot_hide_moving_wall(self):
        result = self.measure(8, 0)
        self.assertIsNotNone(result)
        self.assertTrue(result['moving'])

    def test_animated_party_hud_cannot_move_stationary_wall(self):
        result = self.measure(0, 8)
        self.assertIsNotNone(result)
        self.assertFalse(result['moving'])
