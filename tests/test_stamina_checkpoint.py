"""Single-snapshot decisions and saved gameplay HUD regressions."""
from state_fixture import state, Stamina
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from mygi.config import load_settings
from mygi.movement.traversal import TraversalController
from mygi.movement.resources import ActionBudget, stamina_checkpoint
from mygi.perception.stamina import StaminaReader
from test_navigation_execution import profile


class StaminaCheckpointChecks(TestCase):
    def test_exact_three_quarters_boundary_and_refill(self):
        p = profile()
        ready = stamina_checkpoint(120., Stamina(160.,200.), p)
        self.assertEqual((ready.decision, ready.wait_seconds), ('ready', 0.))
        self.assertAlmostEqual(ready.usable, 120.)
        refill = stamina_checkpoint(121., Stamina(160.,200.), p)
        self.assertEqual(refill.decision, 'refill')
        self.assertAlmostEqual(refill.wait_seconds, 3.)  # delay 1 + missing 40 / rate 20
        self.assertEqual(stamina_checkpoint(150., Stamina(200.,200.), p).decision, 'ready')
        with self.assertRaisesRegex(ValueError, 'choose another connection'):
            stamina_checkpoint(150.01, Stamina(160.,200.), p)

    def test_unknown_stamina_cannot_be_replaced_with_a_timed_refill(self):
        decision = stamina_checkpoint(50., None, profile())
        self.assertEqual(decision.decision, 'unavailable')
        self.assertEqual(decision.wait_seconds, 0.)

    def controller(self):
        session = SimpleNamespace(observations=SimpleNamespace(closed=Mock()),
                                  keyboard=Mock(),mouse=Mock(),guard=Mock())
        return TraversalController(session, Mock(), Mock(), load_settings(), profile())

    def test_sufficient_stamina_starts_without_waiting(self):
        controller=self.controller()
        controller.obs.pose=state(stamina=Stamina(160.,200.))
        controller.recover_stamina=Mock()
        with patch('mygi.movement.traversal.perf_counter',return_value=10.):
            controller.checkpoint(ActionBudget(20.,120.),100.)
        controller.recover_stamina.assert_not_called()

    def test_unknown_stamina_rejects_without_input_or_wait(self):
        controller=self.controller()
        controller.obs.pose=state()
        with patch('mygi.movement.traversal.perf_counter',return_value=10.):
            with self.assertRaisesRegex(RuntimeError,'stamina unavailable'):
                controller.checkpoint(ActionBudget(20.,120.),100.)
        controller.session.keyboard.press.assert_not_called()
        controller.obs.closed.wait.assert_not_called()

    def test_recovery_finishes_on_observed_full_stamina(self):
        controller=self.controller()
        controller.pose=Mock(side_effect=[state(stamina=Stamina(160.,200.)),
                                          state(frame=2,stamina=Stamina(180.,200.)),
                                          state(frame=3,stamina=Stamina(200.,200.))])
        with patch('mygi.movement.traversal.perf_counter',return_value=10.):
            controller.checkpoint(ActionBudget(20.,121.),100.)
        controller.obs.closed.wait.assert_called_once()
        self.assertTrue(any(c.args[0]=='stamina_recovered' for c in controller.record.event.call_args_list))
        controller.session.keyboard.press.assert_not_called()

    def test_recovery_tolerates_unknown_frames_but_never_treats_them_as_full(self):
        controller=self.controller()
        controller.pose=Mock(side_effect=[state(), state(stamina=Stamina(.98,1.,.03))])
        with patch('mygi.movement.traversal.perf_counter', return_value=10.):
            controller.recover_stamina(100.)
        controller.obs.closed.wait.assert_called_once()
        self.assertEqual(controller.pose.call_count, 2)

    def test_recorded_hidden_slot_uses_authorized_full_assumption(self):
        frame = np.zeros((1080,1920,3), np.uint8)
        reading = StaminaReader().measure(frame)
        self.assertEqual(reading.reason, 'hidden_assumed_full')
        self.assertEqual(reading.stamina.current, 200.)
