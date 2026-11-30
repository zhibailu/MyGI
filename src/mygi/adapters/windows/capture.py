"""Client-area PrintWindow capture; never falls back to the desktop."""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

from mygi.adapters.windows.window import GameWindow, bind, user32

gdi32 = c.WinDLL("gdi32", use_last_error=True)
bind(user32, "GetDC", w.HDC, w.HWND)
bind(user32, "ReleaseDC", c.c_int, w.HWND, w.HDC)
bind(user32, "PrintWindow", w.BOOL, w.HWND, w.HDC, w.UINT)
bind(gdi32, "CreateCompatibleDC", w.HDC, w.HDC)
bind(gdi32, "CreateCompatibleBitmap", w.HBITMAP, w.HDC, c.c_int, c.c_int)
bind(gdi32, "SelectObject", w.HGDIOBJ, w.HDC, w.HGDIOBJ)
bind(gdi32, "DeleteObject", w.BOOL, w.HGDIOBJ)
bind(gdi32, "DeleteDC", w.BOOL, w.HDC)


class _HEADER(c.Structure):
    _fields_ = [("size", w.DWORD), ("width", w.LONG), ("height", w.LONG),
                ("planes", w.WORD), ("bits", w.WORD), ("compression", w.DWORD),
                ("image_size", w.DWORD), ("xppm", w.LONG), ("yppm", w.LONG),
                ("colors", w.DWORD), ("important", w.DWORD)]


class _INFO(c.Structure):
    _fields_ = [("header", _HEADER), ("color", w.DWORD * 3)]


bind(gdi32, "GetDIBits", c.c_int, w.HDC, w.HBITMAP, w.UINT, w.UINT, w.LPVOID, c.POINTER(_INFO), w.UINT)


@dataclass(frozen=True)
class Frame:
    bgr: np.ndarray
    started_at_utc: str
    finished_at_utc: str
    started_monotonic: float
    capture_ms: float
    foreground: bool

    def metadata(self) -> dict:
        return {"size": [self.bgr.shape[1], self.bgr.shape[0]],
                "started_at_utc": self.started_at_utc, "finished_at_utc": self.finished_at_utc,
                "capture_ms": self.capture_ms, "foreground": self.foreground,
                "backend": "PrintWindow/client-area", "exposure_time_known": False}


def grab(game: GameWindow) -> Frame:
    game.require_renderable()
    width, height = game.size()
    if width < 320 or height < 240:
        raise RuntimeError(f"Game client area is too small: {width}x{height}")
    start, stamp = perf_counter(), datetime.now(timezone.utc).isoformat()
    foreground = game.is_foreground()
    dc = user32.GetDC(game.hwnd)
    memory = bitmap = previous = None
    try:
        if not dc:
            raise c.WinError(c.get_last_error())
        memory = gdi32.CreateCompatibleDC(dc)
        bitmap = gdi32.CreateCompatibleBitmap(dc, width, height)
        if not memory or not bitmap:
            raise c.WinError(c.get_last_error())
        previous = gdi32.SelectObject(memory, bitmap)
        if not user32.PrintWindow(game.hwnd, memory, 3):  # CLIENTONLY | RENDERFULLCONTENT
            raise RuntimeError("PrintWindow failed; no desktop-image fallback")
        info = _INFO()
        info.header = _HEADER(c.sizeof(_HEADER), width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
        buffer = c.create_string_buffer(width * height * 4)
        if gdi32.GetDIBits(memory, bitmap, 0, height, buffer, c.byref(info), 0) != height:
            raise RuntimeError("GetDIBits returned an incomplete frame")
        bgr = np.frombuffer(buffer, np.uint8).reshape(height, width, 4)[:, :, :3].copy()
        if bgr.max() < 8:
            raise RuntimeError("Captured frame is black")
        return Frame(bgr, stamp, datetime.now(timezone.utc).isoformat(), start,
                     (perf_counter() - start) * 1000, foreground)
    finally:
        if previous:
            gdi32.SelectObject(memory, previous)
        if bitmap:
            gdi32.DeleteObject(bitmap)
        if memory:
            gdi32.DeleteDC(memory)
        if dc:
            user32.ReleaseDC(game.hwnd, dc)
