"""Known-angle rendering, absent/ambiguous sectors, and real terrain regressions."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from mygi.perception.camera_sector import CameraSectorDetector

ROOT = Path(__file__).resolve().parents[2]


def render_sector(angle, width=90, seed=42, occlude=False):
    """Synthetic terrain and rendered white overlay; angle is known by construction."""
    rng = np.random.default_rng(seed)
    terrain = cv2.GaussianBlur(rng.uniform(20, 235, (156, 156, 3)).astype(np.float32),
                              (0, 0), 3)
    for _ in range(10):
        points = rng.integers(-30, 186, (2, 2)).tolist()
        cv2.line(terrain, tuple(points[0]), tuple(points[1]),
                 tuple(rng.uniform(30, 240, 3).tolist()), int(rng.integers(1, 6)), cv2.LINE_AA)
    yy, xx = np.mgrid[:156, :156]
    radius = np.hypot(xx-78, yy-78)
    direction = np.degrees(np.arctan2(xx-78, 78-yy)) % 360
    outside = terrain*.93
    inside = 255-(255-outside)*np.clip((137+1.43*radius)/255, 0, 1)[:, :, None]
    sector = np.abs((direction-angle+180) % 360-180) < width/2
    image = np.clip(np.where(sector[:, :, None], inside, outside), 0, 255).astype(np.uint8)
    if occlude:
        for edge in [angle-45, angle+45]:
            x = round(78+45*np.sin(np.radians(edge)))
            y = round(78-45*np.cos(np.radians(edge)))
            cv2.circle(image, (x, y), 5, (245, 245, 245), -1)
    return image


class CameraSectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = CameraSectorDetector()

    def test_known_directions_across_zero_and_occluded_edges(self):
        for angle in [0, 1, 37, 89, 135, 179, 225, 271, 359]:
            for occlude in [False, True]:
                with self.subTest(angle=angle, occlude=occlude):
                    result = self.detector.measure(render_sector(angle, occlude=occlude))
                    self.assertIsNotNone(result.degrees, result.reason)
                    error = abs((result.degrees-angle+180) % 360-180)
                    self.assertLess(error, 2)

    def test_absent_sector_on_textured_terrain_has_no_direction(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                self.assertIsNone(self.detector.measure(render_sector(0, width=0, seed=seed)).degrees)

    def test_flat_images_and_body_arrow_do_not_establish_camera(self):
        for color in [0, 80, 190, 255]:
            self.assertIsNone(self.detector.measure(np.full((156, 156, 3), color, np.uint8)).degrees)
        image = np.full((156, 156, 3), (95, 140, 120), np.uint8)
        cv2.fillConvexPoly(image, np.array([[78, 66], [68, 86], [88, 86]]), (255, 240, 20))
        self.assertIsNone(self.detector.measure(image).degrees)

    def test_large_occlusion_does_not_fall_back_to_terrain(self):
        image = render_sector(30)
        cv2.circle(image, (78, 78), 65, (255, 255, 255), -1)
        result = self.detector.measure(image)
        self.assertIsNone(result.degrees)
        self.assertIn(result.reason, {'camera_sector_edges_missing', 'camera_sector_photometry_missing'})

    def test_two_equally_plausible_sectors_are_ambiguous(self):
        yy, xx = np.mgrid[:156, :156]
        radius = np.hypot(xx-78, yy-78)
        direction = np.degrees(np.arctan2(xx-78, 78-yy)) % 360
        outside = np.full((156, 156, 3), (95, 140, 120), np.float32)
        inside = 255-(255-outside)*np.clip((137+1.43*radius)/255, 0, 1)[:, :, None]
        mask = (np.abs((direction-30+180) % 360-180) < 45) | \
               (np.abs((direction-210+180) % 360-180) < 45)
        result = self.detector.measure(np.where(mask[:, :, None], inside, outside).astype(np.uint8))
        self.assertIsNone(result.degrees)
        self.assertEqual(result.reason, 'camera_sector_ambiguous')

    def test_wrong_sector_width_is_not_completed_using_terrain(self):
        for width in [45, 180, 270]:
            with self.subTest(width=width):
                self.assertIsNone(self.detector.measure(render_sector(0, width=width)).degrees)

    def test_strong_unpaired_edges_cannot_be_completed_by_a_weaker_road(self):
        # Failures discovered after the initial renderer examples. The detector
        # must explain both independent boundaries and the angular extent.
        for seed, width in [(1020, 45), (1070, 45), (1077, 180), (1079, 180), (1096, 180)]:
            with self.subTest(seed=seed, width=width):
                image = render_sector((seed*137.507764) % 360, width=width, seed=seed)
                self.assertIsNone(self.detector.measure(image).degrees)

    def test_real_terrain_does_not_replace_sector(self):
        # Broad independently visible ranges, not instrumented angle truth.
        # Snow/mountain boundaries were also exposed by stationary subtraction.
        for name, center in [('snow', 122), ('mountain', 165),
                             ('water', 141), ('ruins', 245), ('desert', 325), ('ridge', 49)]:
            with self.subTest(terrain=name):
                image = cv2.imread(str(ROOT/f'tests/fixtures/base/sector-{name}.png'))
                result = self.detector.measure(image)
                self.assertIsNotNone(result.degrees, result.reason)
                self.assertLess(abs((result.degrees-center+180) % 360-180), 8)

    def test_city_with_one_uncertain_boundary_requests_another_view(self):
        # This exact known-difficult image remains a regression. A correct
        # photometric guess is insufficient without two supported long rays.
        image = cv2.imread(str(ROOT/'tests/fixtures/base/sector-city.png'))
        result = self.detector.measure(image)
        self.assertIsNone(result.degrees)
        self.assertEqual(result.reason, 'camera_sector_edges_missing')

    def test_unsupported_crop_is_explicit(self):
        with self.assertRaisesRegex(ValueError, '156x156'):
            self.detector.measure(np.zeros((100, 100, 3), np.uint8))


if __name__ == '__main__':
    unittest.main()
