"""Real localization worker timing: slow results, rejection and cancellation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mygi.config import load_settings
from mygi.perception.localization import SurfacePosition, center_stability
from mygi.perception.position import Position


def result(x=1., elapsed=10.):
    return Position(x, 2. if x is not None else None, 'global', 20, 18, .9,
                    .5, .2, elapsed, None if x is not None else 'geometric_evidence_rejected')


class PositionRecoveryChecks(unittest.TestCase):
    def test_similarity_can_be_constrained_by_a_thin_river_without_hull_area(self):
        src=np.column_stack((np.linspace(20.,260.,24),np.full(24,250.)))
        matrix=np.array([[2.5,0.,30000.],[0.,2.5,20000.]])
        dst=src@matrix[:,:2].T+matrix[:,2]
        sensitivity,held_out=center_stability(src,dst,matrix,283)
        self.assertLess(sensitivity,1.)
        self.assertLess(held_out,1e-6)

    def test_tiny_cluster_and_repeated_sift_orientations_cannot_locate_center(self):
        matrix=np.array([[2.5,0.,30000.],[0.,2.5,20000.]])
        for src in [np.tile([20.,250.],(30,1)),
                    np.column_stack((np.linspace(20.,25.,24),np.linspace(247.,252.,24)))]:
            dst=src@matrix[:,:2].T+matrix[:,2]
            sensitivity,held_out=center_stability(src,dst,matrix,283)
            self.assertTrue(sensitivity>1. or held_out>1.)

    def test_one_biased_image_region_cannot_supply_a_precise_center(self):
        src=np.column_stack((np.linspace(20.,260.,24),np.full(24,250.)))
        matrix=np.array([[2.5,0.,30000.],[0.,2.5,20000.]])
        dst=src@matrix[:,:2].T+matrix[:,2]
        dst[src[:,0]>210,1]+=12.
        sensitivity,held_out=center_stability(src,dst,matrix,283)
        self.assertGreater(held_out,1.)

    def test_frozen_stationary_river_frames_recover_without_global_search(self):
        import cv2
        from mygi.perception.vision import MinimapVision
        root=Path(__file__).resolve().parents[2]
        session=SurfacePosition(load_settings().map_features,
            MinimapVision(load_settings().resources/'vision/paimon.png'))
        session.prior=(1938.8671875,-1284.62109375)
        fixed=[]
        for name in ('position-648.png','position-674.png'):
            recovered=session.measure(cv2.imread(str(root/'tests/fixtures/terrain/localization'/name)))
            self.assertEqual(recovered.mode,'local_3x3_similarity')
            self.assertIsNotNone(recovered.x,recovered.reason)
            self.assertLess(recovered.query_coverage,.06)
            fixed.append([recovered.x,recovered.z])
        self.assertLess(np.linalg.norm(np.subtract(*fixed)),.1)

    def test_rejected_global_fallback_preserves_context_but_never_returns_old_position(self):
        import cv2
        from mygi.perception.vision import MinimapVision
        root = Path(__file__).resolve().parents[2]
        session = SurfacePosition(load_settings().map_features,
            MinimapVision(load_settings().resources/'vision/paimon.png'))
        session.prior = (1938.9443359375,-1285.365234375)
        image = cv2.imread(str(root/'tests/fixtures/terrain/localization/position-530.png'))
        with patch.object(session, '_match', return_value=result(None)):
            self.assertIsNone(session.measure(image).x)
        self.assertEqual(session.prior,(1938.9443359375,-1285.365234375))
        recovered = session.measure(image)
        self.assertEqual(recovered.mode,'local_3x3_similarity')
        self.assertIsNotNone(recovered.x)
        self.assertLess(abs(recovered.x-1936.18),.5)
        # A teleport is an explicit new search context, not a stale old hint.
        session.prior = None
        self.assertIsNone(session.prior)

    def test_planar_fit_recovers_frozen_perspective_rejection(self):
        import cv2
        from mygi.perception.vision import MinimapVision
        root = Path(__file__).resolve().parents[2]
        session = SurfacePosition(load_settings().map_features,
            MinimapVision(load_settings().resources/'vision/paimon.png'))
        session.prior = (1937.7216796875,-1285.4296875)
        image = cv2.imread(str(root/'tests/fixtures/terrain/localization/position-693.png'))
        recovered = session.measure(image)
        self.assertEqual(recovered.mode,'local_3x3_similarity')
        self.assertIsNotNone(recovered.x)
        self.assertGreaterEqual(recovered.inliers,40)
        self.assertGreaterEqual(recovered.query_coverage,.06)
        self.assertLess(abs(recovered.x-1937.78),.5)
        self.assertLess(abs(recovered.z+1285.41),.5)
