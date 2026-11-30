"""A visible destination must not depend on opening the country menu."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from mygi.control.teleport import MapTravel
from mygi.world.landmarks import Teleport


class MapTravelChecks(TestCase):
    def test_registered_visible_portal_skips_country_selection(self):
        portal = Teleport(44, 'domain', 'country', 'MasteryDomain', 1., 2., 1., 2.)
        travel = MapTravel.__new__(MapTravel)
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        travel.open_map = Mock(return_value=image)
        travel.capture = Mock(return_value=image)
        travel.matcher = Mock()
        travel.matcher.measure.return_value.project.return_value = (800., 500.)
        travel.country = None
        travel.select_country = Mock(side_effect=AssertionError('Unnecessary menu interaction'))
        travel.focus = Mock()
        travel.lines = Mock(return_value=[SimpleNamespace(text='\u4f20\u9001', confidence=1., box=(0, 0, 80, 30))])
        travel.click = Mock()
        travel.vision = SimpleNamespace(hud_score=lambda image: 1.)
        result = SimpleNamespace(x=1., z=2., as_dict=lambda: {'x': 1., 'z': 2.})
        travel.position = SimpleNamespace(measure=lambda image: result)
        travel.event = Mock()
        travel.teleports = 0
        with TemporaryDirectory() as directory:
            travel.run_dir = Path(directory)
            with patch('mygi.control.teleport.MapTravel.wait'):
                self.assertIs(travel.travel(portal), result)
        travel.select_country.assert_not_called()
        travel.focus.assert_called_once_with(portal)

    def test_selected_pin_dismissal_does_not_fail_country_selection(self):
        travel = MapTravel.__new__(MapTravel)
        travel.capture = Mock(return_value=None)
        country = SimpleNamespace(text='\u8499\u5fb7', confidence=1., box=(0, 0, 20, 20))
        other = SimpleNamespace(text='\u7483\u6708', confidence=1., box=(0, 40, 20, 60))
        # First click only dismisses a selected pin; observe before trying again.
        travel.lines = Mock(side_effect=[[], [], [country, other], []])
        travel.click = Mock()
        travel.key = Mock()
        travel.event = Mock()
        with patch('mygi.control.teleport.time.perf_counter', side_effect=[0, 0, 3, 4, 4]), \
                patch('mygi.control.teleport.MapTravel.wait'):
            travel.select_country('\u8499\u5fb7')
        self.assertEqual(travel.click.call_args_list[0].args, (1840, 1015))
        self.assertEqual(travel.click.call_args_list[1].args, (1840, 1015))
        self.assertEqual(travel.country, '\u8499\u5fb7')
