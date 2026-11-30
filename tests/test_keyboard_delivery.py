"""Modifier delivery and release ownership, without sending real input."""
import sys
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch


@skipUnless(sys.platform == 'win32', 'Win32 adapter')
class KeyboardDeliveryChecks(TestCase):
    def test_modifier_requires_foreground_and_releases_after_focus_loss(self):
        from mygi.adapters.windows.keyboard import BackgroundKeyboard
        game = Mock()
        game.is_foreground.return_value = True
        keyboard = BackgroundKeyboard(game)
        with patch('mygi.adapters.windows.keyboard.send_key') as send:
            keyboard.press('SHIFT')
            game.wake_foreground.assert_called_once()
            send.assert_called_once_with(0x10, False)
            game.is_foreground.return_value = False
            keyboard.release('SHIFT')
            self.assertEqual(send.call_args.args, (0x10, True))
            self.assertFalse(keyboard.held)

    def test_lost_focus_rejects_modifier_before_native_keydown(self):
        from mygi.adapters.windows.keyboard import BackgroundKeyboard
        game = Mock(); game.is_foreground.return_value = False
        keyboard = BackgroundKeyboard(game)
        with patch('mygi.adapters.windows.keyboard.send_key') as send:
            with self.assertRaisesRegex(RuntimeError, 'foreground'):
                keyboard.press('SHIFT')
            send.assert_not_called()
        self.assertFalse(keyboard.held)

    def test_failed_ordinary_key_release_still_attempts_native_modifier_release(self):
        from mygi.adapters.windows.keyboard import BackgroundKeyboard
        keyboard = BackgroundKeyboard(Mock())
        keyboard.held = {ord('W'), 0x10}
        keyboard._post = Mock(side_effect=RuntimeError('window gone'))
        with patch('mygi.adapters.windows.keyboard.send_key') as send:
            with self.assertRaisesRegex(RuntimeError, 'release delivery'):
                keyboard.release_all()
            send.assert_called_once_with(0x10, True)
        self.assertEqual(keyboard.held, {ord('W')})
