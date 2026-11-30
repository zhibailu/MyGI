from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import cv2

from mygi.world.landmarks import Teleport, choose_next, load_teleports
from mygi.adapters.windows.mouse import ForegroundMouse
from mygi.control.teleport import MapTravel, MapRegistration, choose_drag_origin, landmark_center
from mygi.adapters.windows.window import Cancelled


class RoutingTests(unittest.TestCase):
    def portal(self, id, x, z, arrival_x=None):
        return Teleport(id, 'test', 'A', 'TeleportWaypoint', x, z, x if arrival_x is None else arrival_x, z)

    def point(self, id, x, z):
        return {'id': id, 'x': x, 'z': z, 'area_name': 'A'}

    def test_nearby_flower_is_walked_instead_of_teleported(self):
        p = self.point(1, 10, 0)
        target, portal = choose_next((0, 0), [p], [self.portal(2, 10, 0)], set())
        self.assertEqual(target, p)
        self.assertIsNone(portal)

    def test_distant_flower_uses_landing_instead_of_map_marker(self):
        p = self.point(1, 1000, 0)
        misleading_marker = self.portal(2, 1000, 0, 200)
        good_landing = self.portal(3, 900, 0, 1001)
        _, portal = choose_next((0, 0), [p], [misleading_marker, good_landing], set())
        self.assertEqual(portal.id, 3)

    def test_unavailable_portal_is_removed_from_cost_comparison(self):
        _, portal = choose_next((0, 0), [self.point(1, 1000, 0)], [self.portal(2, 1000, 0)], {2})
        self.assertIsNone(portal)

    def test_all_source_flowers_remain_eligible_without_radius_cutoff(self):
        import json
        root = Path(__file__).resolve().parents[2]
        points = json.loads((root/'tests/fixtures/base/windwheel-standing-points.json').read_text(encoding='utf-8'))
        remaining = [p for p in points if p['name'] == '\u98ce\u8f66\u83ca']
        expected = {p['id'] for p in remaining}
        portals = load_teleports(root/'data/teleports.json')
        visited = []
        current = (1934, -1267)
        while remaining:
            p, portal = choose_next(current, remaining, portals, set())
            remaining.remove(p)
            visited.append(p['id'])
            current = p['x'], p['z']
        self.assertEqual(len(visited), len(expected))
        self.assertEqual(set(visited), expected)


class MapInputTests(unittest.TestCase):
    def test_unidentified_coordinate_probe_still_requires_a_visible_landmark(self):
        terrain = np.zeros((1080, 1920, 3), np.uint8)
        cv2.circle(terrain, (900, 520), 8, (220, 180, 50), -1)
        diamond = np.array([[47, 568], [59, 580], [47, 592], [35, 580]])
        cv2.fillPoly(terrain, [diamond], (240, 240, 240))
        visible = terrain.copy()
        cv2.polylines(visible, [np.array([[900, 499], [921, 520],
                                        [900, 541], [879, 520]])], True, (240, 240, 240), 3)
        travel = object.__new__(MapTravel)
        travel.capture = Mock(side_effect=[terrain, terrain, terrain, visible])
        travel.lines=Mock(return_value=[])
        travel.key=Mock()
        travel.vision=SimpleNamespace(hud_score=lambda image:0.)
        registration = SimpleNamespace(project=lambda x, z: (900., 520.), inliers=50,
                                       reprojection_error=.1, coverage=.5)
        travel.matcher = SimpleNamespace(measure=Mock(return_value=registration))
        travel.game = SimpleNamespace(size=lambda: (1920, 1080))
        travel.mouse, travel.event, travel.guard, travel.click = Mock(), Mock(), Mock(), Mock()
        travel.run_dir = Path('unused-test-output')
        with patch('mygi.control.teleport.MapTravel.wait'), patch('mygi.control.teleport.write_image'):
            travel.focus(SimpleNamespace(id=36, name='target-domain', x=1., z=2.))
        travel.mouse.drag_client.assert_called_once()
        self.assertEqual(travel.click.call_count,2)
        travel.key.assert_called_once_with('ESC')
        self.assertEqual(travel.capture.call_count, 4)

    def test_occluded_landmark_is_accepted_only_after_destination_name_is_seen(self):
        travel=object.__new__(MapTravel)
        travel.capture=Mock(return_value=np.zeros((1080,1920,3),np.uint8))
        travel.matcher=SimpleNamespace(measure=lambda image:SimpleNamespace(
            project=lambda x,z:(900.,520.),inliers=50,reprojection_error=.1,coverage=.5))
        travel.lines=Mock(return_value=[SimpleNamespace(text='target-domain',confidence=.99)])
        travel.click,travel.event=Mock(),Mock()
        travel.focus(SimpleNamespace(id=44,name='target-domain',x=1.,z=2.))
        travel.click.assert_called_once_with(900.,520.)
        self.assertEqual(travel.event.call_args.args[0],'map_target_identified')

    def test_blue_terrain_is_not_a_landmark_without_an_icon_rim(self):
        image = np.full((120, 120, 3), (40, 80, 50), np.uint8)
        cv2.circle(image, (60, 60), 8, (220, 180, 50), -1)
        self.assertIsNone(landmark_center(image, 60, 60))
        diamond = np.array([[60, 39], [81, 60], [60, 81], [39, 60]])
        cv2.polylines(image, [diamond], True, (240, 240, 240), 3)
        self.assertLess(np.linalg.norm(np.array(landmark_center(image, 60, 60))-[60, 60]), 1.)

    def test_water_and_snow_terrain_leave_a_drag_origin(self):
        for color in [(190, 150, 40), (220, 220, 220)]:
            with self.subTest(color=color):
                image = np.full((1080, 1920, 3), color, np.uint8)
                image[480:520, 880:920] = (255, 255, 255)
                x, y = choose_drag_origin(image, 520, -330)
                self.assertTrue(560 <= x+520 <= 1360)
                self.assertTrue(180 <= y-330 <= 880)

    def test_drag_cancellation_releases_mouse_button(self):
        game = SimpleNamespace(wake_foreground=Mock(), is_foreground=lambda: True, size=lambda: (1920, 1080))
        mouse = ForegroundMouse(game)
        pressed = False

        def input_event(*args, **kwargs):
            nonlocal pressed
            if kwargs.get('flags') == 2:
                pressed = True

        def wait(seconds):
            if pressed:
                raise Cancelled('test')

        with patch.object(mouse, '_position'), patch('mygi.adapters.windows.mouse.send_mouse') as send, \
             patch('mygi.adapters.windows.mouse.interruptible_wait', side_effect=wait):
            send.side_effect = input_event
            with self.assertRaises(Cancelled):
                mouse.drag_client((500, 500), (800, 500))
        self.assertEqual([c.kwargs['flags'] for c in send.call_args_list], [2, 4])

    def test_map_drag_without_terrain_movement_is_rejected(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        registration = MapRegistration(np.eye(3), 30, .1, .5)
        travel = object.__new__(MapTravel)
        travel.game = SimpleNamespace(size=lambda: (1920, 1080))
        travel.mouse = SimpleNamespace(drag_client=Mock())
        travel.guard, travel.event = Mock(), Mock()
        travel.run_dir = Path('unused-test-output')
        travel.capture = Mock(return_value=image)
        travel.matcher = SimpleNamespace(measure=Mock(return_value=registration))
        with patch('mygi.control.teleport.write_image'), patch('mygi.control.teleport.MapTravel.wait'):
            with self.assertRaisesRegex(ValueError, 'no observed terrain movement'):
                travel.drag_map(image, registration, 320, 0)
        travel.mouse.drag_client.assert_called_once()
