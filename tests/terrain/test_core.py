"""Offline failure-boundary checks. Never discovers or controls the game."""
from mygi.config import load_settings
from pathlib import Path
import tempfile
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import trimesh

from mygi.world.coordinates import SurfaceMap, separated_heights
from mygi.perception.motion import MotionObserver
from mygi.control.sustained import ForwardMotion


class Window:
    hwnd = 1
    def validate(self):
        pass
    def require_renderable(self):
        pass


class Checks(unittest.TestCase):

    def test_missing_or_misaligned_prompts_are_unknown(self):
        observer = MotionObserver(load_settings().resources / "hud")
        image = np.zeros((1080,1920,3),np.uint8)
        self.assertEqual(observer.measure(image).candidate,'unknown')
        for name,x,y in [('x',1597,1028),('space',1685,1028)]:
            template = observer.templates[name]
            h,w = template.shape
            image[y:y+h,x:x+w] = cv2.cvtColor(template,cv2.COLOR_GRAY2BGR)
        self.assertEqual(observer.measure(image).candidate,'climbing')
        image[1028:,1685:1750] = 0
        self.assertEqual(observer.measure(image).candidate,'unknown')





    def test_transformed_instances_keep_multiple_levels(self):
        scene = trimesh.Scene()
        for height in (0.,5.):
            transform = trimesh.transformations.translation_matrix([3,height,4])
            scene.add_geometry(trimesh.creation.box(extents=[2,.1,2]),transform=transform)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'layers.glb'
            scene.export(path)
            geometry = SurfaceMap(path)
            columns = geometry.columns([[3,4],[0,0]])
            self.assertEqual(len(separated_heights(columns[0])),2)
            self.assertEqual(columns[1],[])
            self.assertAlmostEqual(separated_heights(columns[0])[1],4.95,places=4)


if __name__=='__main__':
    unittest.main(verbosity=2)
