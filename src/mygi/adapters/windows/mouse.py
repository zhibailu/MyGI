"""Foreground mouse primitives. Every action establishes and checks focus."""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w

from mygi.adapters.windows.window import GameWindow, bind, check_cancel, interruptible_wait, user32
from mygi.adapters.windows.native_input import send_mouse, send_mouse_absolute

bind(user32, "SetCursorPos", w.BOOL, c.c_int, c.c_int)


class ForegroundMouse:
    def __init__(self, game: GameWindow, *, wake=True):
        self.game = game
        self.wake = wake

    def _focus(self) -> None:
        check_cancel()
        if self.wake:
            self.game.wake_foreground()
        if not self.game.is_foreground():
            raise RuntimeError("Game lost foreground before mouse input")

    def move_relative(self, dx: int, dy: int = 0) -> dict:
        if abs(dx) > 2000 or abs(dy) > 2000:
            raise ValueError("Relative mouse displacement exceeds experiment limit")
        self._focus()
        # Give the game frames to consume/recenter relative input. One large
        # packet can be clipped at a desktop edge after leaving a map/menu.
        steps=max(1,(max(abs(dx),abs(dy))+79)//80)
        previous_x=previous_y=0
        for step in range(1,steps+1):
            check_cancel()
            if not self.game.is_foreground():
                raise RuntimeError("Game lost foreground during mouse movement")
            x,y=round(dx*step/steps),round(dy*step/steps)
            send_mouse(x-previous_x,y-previous_y)
            previous_x,previous_y=x,y
            if step<steps:interruptible_wait(.02)
        return {"dx": dx, "dy": dy, "foreground_verified": self.game.is_foreground(),
                "backend": "SendInput", "delivery_only": True}

    def click_client(self, x: int, y: int) -> dict:
        self._focus()
        self._position(x, y)
        if not self.game.is_foreground():
            raise RuntimeError("Game lost foreground before click")
        send_mouse(flags=2)
        try:
            interruptible_wait(.06)
        finally:
            send_mouse(flags=4)
        return {"client_x": x, "client_y": y, "backend": "SendInput", "delivery_only": True}

    def _position(self, x: int, y: int) -> None:
        width, height = self.game.size()
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Click lies outside game client area")
        point = w.POINT(x, y)
        if not user32.ClientToScreen(self.game.hwnd, c.byref(point)):
            raise c.WinError(c.get_last_error())
        # Deliver a movement packet to the game before its button/wheel packet.
        # SetCursorPos alone can leave the game's own UI cursor on the previous
        # frame's position, even though the desktop cursor has moved.
        send_mouse_absolute(point.x, point.y)
        interruptible_wait(.08)

    def scroll_client(self, x: int, y: int, notches: int) -> None:
        if not -12 <= notches <= 12 or notches == 0:
            raise ValueError('Wheel notches must be within [-12,12] and nonzero')
        self._focus()
        self._position(x, y)
        send_mouse(flags=0x800, data=120*notches)

    def drag_client(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        self._focus()
        width, height = self.game.size()
        if not all(0 <= x < width and 0 <= y < height for x, y in (start, end)):
            raise ValueError('Drag lies outside game client')
        self._position(*start)
        interruptible_wait(.1)
        if not self.game.is_foreground():
            raise RuntimeError('Game lost foreground before drag')
        send_mouse(flags=2)
        try:
            interruptible_wait(.08)
            for i in range(1, 17):
                check_cancel()
                if not self.game.is_foreground():
                    raise RuntimeError('Game lost foreground during drag')
                x = round(start[0]+(end[0]-start[0])*i/16)
                y = round(start[1]+(end[1]-start[1])*i/16)
                # UI dragging uses client pixels. Relative input is accelerated
                # by Windows, so its units cannot represent this pixel contract.
                point = w.POINT(x, y)
                if not user32.ClientToScreen(self.game.hwnd, c.byref(point)):
                    raise c.WinError(c.get_last_error())
                send_mouse_absolute(point.x, point.y)
                interruptible_wait(.025)
        finally:
            send_mouse(flags=4)
