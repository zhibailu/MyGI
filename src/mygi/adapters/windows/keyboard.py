"""Background ordinary keys; native modifiers require foreground, all holds release."""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w
from time import perf_counter

from mygi.adapters.windows.window import GameWindow, check_cancel, interruptible_wait, user32
from mygi.adapters.windows.native_input import send_key

KEYS = {**{letter: ord(letter) for letter in "WASDFM1"}, "SPACE": 0x20, "ESC": 0x1B, "SHIFT": 0x10}


class BackgroundKeyboard:
    def __init__(self, game: GameWindow):
        self.game, self.held = game, set()
        self.awake = False

    def _post(self, message: int, key: int, flags: int) -> None:
        self.game.validate()
        if not user32.PostMessageW(self.game.hwnd, message, key, flags):
            raise c.WinError(c.get_last_error())

    def press(self, key: str) -> None:
        """Keep a key down until release; the caller owns its lifetime."""
        vk = KEYS[key.upper()]
        self.game.require_renderable()
        check_cancel()
        if vk in self.held:
            return
        if key.upper() == 'SHIFT':
            # Modifier state is queried by the game, not established by a
            # WM_KEYDOWN message. Native modifiers require foreground focus.
            self.game.wake_foreground()
            if not self.game.is_foreground():
                raise RuntimeError('Game lost foreground before modifier input')
            send_key(vk, False)
            self.held.add(vk)
            return
        if not self.awake:
            self._post(0x6, 1, 0)
            self.awake = True
        self._post(0x100, vk, 0x1E0001)
        self.held.add(vk)

    def release(self, key: str) -> None:
        vk = KEYS[key.upper()]
        if vk in self.held:
            self._release(vk)
            self.held.remove(vk)

    def _release(self, vk):
        if vk == KEYS['SHIFT']:
            send_key(vk, True)
        else:
            self._post(0x101, vk, 0xC01E0001)

    def release_all(self) -> None:
        had_input = self.awake or bool(self.held)
        errors = []
        for key in tuple(self.held):
            try:
                self._release(key)
                self.held.remove(key)
            except (OSError, RuntimeError) as exc:
                errors.append(str(exc))
        if had_input:
            self._release_game_clip()
        if errors:
            raise RuntimeError("Key release delivery failed: " + "; ".join(errors))

    def _release_game_clip(self) -> None:
        # Only release a clip confined to this game, never reposition the real cursor.
        if self.game.is_foreground():
            return
        rect, origin = w.RECT(), w.POINT()
        if user32.GetClipCursor(c.byref(rect)) and user32.ClientToScreen(self.game.hwnd, c.byref(origin)):
            width, height = self.game.size()
            if (origin.x <= rect.left <= rect.right <= origin.x + width and
                    origin.y <= rect.top <= rect.bottom <= origin.y + height):
                user32.ClipCursor(None)

    def hold(self, key: str, milliseconds: float) -> dict:
        if key.upper() not in KEYS or not 0 < milliseconds <= 3000:
            raise ValueError("Supported keys: W/A/S/D/F/M/1/SPACE/ESC/SHIFT; hold must be (0,3000] ms")
        self.game.require_renderable()
        check_cancel()
        vk, foreground_before = KEYS[key.upper()], int(user32.GetForegroundWindow() or 0)
        start = perf_counter()
        try:
            self.press(key)
            interruptible_wait(milliseconds / 1000)
        finally:
            self.release_all()
        return {"key": key.upper(), "planned_ms": milliseconds,
                "actual_ms": (perf_counter() - start) * 1000,
                "foreground_before": foreground_before,
                "foreground_after": int(user32.GetForegroundWindow() or 0),
                "held_keys_after": sorted(self.held), "backend": "SendInput" if key.upper() == 'SHIFT' else "PostMessage",
                "game_was_background": foreground_before != self.game.hwnd,
                "delivery_only": True}
