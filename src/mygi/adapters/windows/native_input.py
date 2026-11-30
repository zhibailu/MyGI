"""Shared, pointer-size-correct Win32 INPUT packets. No window policy here."""
import ctypes as c
from ctypes import wintypes as w

user32 = c.WinDLL("user32", use_last_error=True)


class _MOUSE(c.Structure):
    _fields_ = [("dx", w.LONG), ("dy", w.LONG), ("data", w.DWORD),
                ("flags", w.DWORD), ("time", w.DWORD), ("extra", c.c_size_t)]


class _KEY(c.Structure):
    _fields_ = [("vk", w.WORD), ("scan", w.WORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", c.c_size_t)]


class _UNION(c.Union):
    _fields_ = [("mouse", _MOUSE), ("key", _KEY)]


class _INPUT(c.Structure):
    _anonymous_ = ("value",)
    _fields_ = [("type", w.DWORD), ("value", _UNION)]


user32.SendInput.argtypes = (w.UINT, c.POINTER(_INPUT), c.c_int)
user32.SendInput.restype = w.UINT
user32.GetSystemMetrics.argtypes = (c.c_int,)
user32.GetSystemMetrics.restype = c.c_int


def _send(event):
    if user32.SendInput(1, c.byref(event), c.sizeof(event)) != 1:
        raise c.WinError(c.get_last_error())


def send_key(vk: int, up: bool) -> None:
    event = _INPUT(type=1)
    event.key = _KEY(vk, 0, 2 if up else 0, 0, 0)
    _send(event)


def send_mouse(dx: int = 0, dy: int = 0, flags: int = 1, data: int = 0) -> None:
    event = _INPUT(type=0)
    event.mouse = _MOUSE(dx, dy, data & 0xffffffff, flags, 0, 0)
    _send(event)


def send_mouse_absolute(screen_x: int, screen_y: int) -> None:
    """Physical desktop pixels through SendInput, independent of pointer acceleration."""
    left, top, width, height = (user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))
    if width <= 0 or height <= 0 or not (left <= screen_x < left+width and top <= screen_y < top+height):
        raise ValueError('Absolute mouse position lies outside virtual desktop')
    # Pixel centers avoid the 65535/(size-1) endpoint bias on multi-monitor desktops.
    nx = min(65535, int((screen_x-left+.5)*65536/width))
    ny = min(65535, int((screen_y-top+.5)*65536/height))
    send_mouse(nx, ny, flags=0xC001)
