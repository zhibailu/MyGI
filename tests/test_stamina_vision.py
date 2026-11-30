"""Fixed-mask contract tests; recorded labels are approximate visual estimates."""
from types import SimpleNamespace
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from mygi.perception.stamina import StaminaReader
from mygi.perception.state import VisualStateProvider
from mygi.state.types import Stamina
from mygi.movement.resources import stamina_checkpoint
from test_navigation_execution import profile


def arc(fraction=.6, *, capacity=1., red=False, background=(68,60,70)):
    reader = StaminaReader()
    image = np.full((1440,2560,3), background, np.uint8)
    x,y = reader.arc
    count = int(x.shape[1]*capacity)
    empty = np.rint(.6*np.array(background)+.4*np.array((18,65,170))).astype(np.uint8)
    image[y[:,:count],x[:,:count]] = empty
    start = count-int(count*fraction)
    image[y[:,start:count],x[:,start:count]] = (0,30,255) if red else (0,199,255)
    return image


class StaminaVisionChecks(TestCase):
    def test_visible_fill_empty_and_hidden_branches(self):
        reader = StaminaReader()
        for red in (False,True):
            reading = reader.measure(arc(.25,red=red))
            self.assertEqual(reading.reason,'visible_fill')
            self.assertAlmostEqual(reading.stamina.current,50.,delta=3.)
        empty = reader.measure(arc(0.))
        self.assertEqual(empty.reason,'visible_empty')
        self.assertEqual(empty.stamina.current,0.)
        hidden = reader.measure(np.full((1440,2560,3),(68,60,70),np.uint8))
        self.assertEqual(hidden.reason,'hidden_assumed_full')
        self.assertEqual((hidden.stamina.current,hidden.stamina.maximum),(200.,200.))

    def test_tiny_visible_arc_does_not_violate_resource_resolution(self):
        reading = StaminaReader().measure(arc(1.,capacity=.01))
        self.assertEqual(reading.reason,'visible_fill')
        self.assertLessEqual(reading.stamina.resolution,reading.stamina.maximum)

    def test_two_outside_samples_distinguish_empty_from_environment(self):
        reader = StaminaReader()
        for background in ((68,60,70),(150,150,150),(30,80,120)):
            self.assertEqual(reader.measure(arc(0.,background=background)).reason,'visible_empty')
            hidden = np.full((1440,2560,3),background,np.uint8)
            self.assertEqual(reader.measure(hidden).reason,'hidden_assumed_full')

    def test_no_other_pixels_contribute_to_stamina(self):
        reader = StaminaReader()
        image = arc()
        expected = reader.measure(image)
        changed = np.full_like(image,(0,199,255))
        for x,y in (reader.arc,reader.environment):
            changed[y,x] = image[y,x]
        self.assertEqual(reader.measure(changed),expected)

    def test_short_account_bar_keeps_amount_per_arc_length(self):
        reader = StaminaReader()
        long = reader.measure(arc(.5)).stamina
        short = reader.measure(arc(1.,capacity=.5)).stamina
        self.assertAlmostEqual(long.current,short.current,delta=3.)
        self.assertAlmostEqual(short.maximum,100.,delta=3.)

    def test_resolution_scaling(self):
        reader = StaminaReader()
        for size in ((1280,720),(1920,1080),(2560,1440)):
            reading = reader.measure(cv2.resize(arc(),size)).stamina
            self.assertAlmostEqual(reading.current,120.,delta=4.)
            self.assertAlmostEqual(reading.maximum,200.,delta=4.)
        self.assertIsNone(reader.measure(np.zeros((100,100,3),np.uint8)).stamina)

    def test_stable_recorded_fill_in_fixed_mask(self):
        reader = StaminaReader()
        for name,fraction in [('depleted-72',.72),('depleted-55',.55),
                              ('depleted-44',.44),('steady-44',.44),('depleted-25',.25)]:
            image = np.zeros((1080,1920,3),np.uint8)
            image[230:850,990:1240] = cv2.imread(str(
                Path(__file__).parent/f'fixtures/stamina/live/{name}.png'))
            reading = reader.measure(image)
            self.assertEqual(reading.reason,'visible_fill',name)
            self.assertAlmostEqual(reading.stamina.current,200*fraction,delta=8.,msg=name)

    def test_actual_capacity_controls_checkpoint(self):
        p = profile()
        self.assertEqual(stamina_checkpoint(70.,Stamina(100.,100.),p).decision,'ready')
        with self.assertRaisesRegex(ValueError,'choose another connection'):
            stamina_checkpoint(80.,Stamina(100.,100.),p)
        self.assertEqual(stamina_checkpoint(70.,Stamina(80.,100.),p).decision,'refill')

    def test_visual_adapter_gates_menu_without_changing_resource_contract(self):
        vision = Mock()
        vision.measure_heading.return_value = SimpleNamespace(
            hud_score=1.,camera_compass_degrees=0.,reason=None)
        position = Mock()
        position.measure.return_value = SimpleNamespace(x=1.,z=2.,reason=None)
        motion = Mock()
        motion.measure.return_value = SimpleNamespace(candidate='walking')
        provider = VisualStateProvider(vision,position,motion,StaminaReader())
        frame = SimpleNamespace(sequence=1,captured=10.,image=arc(.6,capacity=.5))
        reading = provider.sample(frame).stamina
        self.assertAlmostEqual(reading.current,60.,delta=3.)
        self.assertAlmostEqual(reading.maximum,100.,delta=3.)
        vision.measure_heading.return_value.hud_score = 0.
        self.assertIsNone(provider.sample(frame).stamina)
