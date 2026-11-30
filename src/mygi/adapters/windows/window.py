"""Game window identity, DPI, foreground ownership and privilege preconditions."""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import time

from mygi.adapters.windows.native_input import send_key
from mygi.errors import Cancelled

user32 = c.WinDLL("user32", use_last_error=True)
kernel32 = c.WinDLL("kernel32", use_last_error=True)
advapi32 = c.WinDLL("advapi32", use_last_error=True)
shell32 = c.WinDLL("shell32", use_last_error=True)


def bind(dll, name, result, *arguments):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, arguments
    return fn


ENUMPROC = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
bind(user32, "EnumWindows", w.BOOL, ENUMPROC, w.LPARAM)
bind(user32, "IsWindow", w.BOOL, w.HWND)
bind(user32, "IsWindowVisible", w.BOOL, w.HWND)
bind(user32, "IsIconic", w.BOOL, w.HWND)
bind(user32, "GetWindowThreadProcessId", w.DWORD, w.HWND, c.POINTER(w.DWORD))
bind(user32, "GetForegroundWindow", w.HWND)
bind(user32, "SetForegroundWindow", w.BOOL, w.HWND)
bind(user32, "ShowWindow", w.BOOL, w.HWND, c.c_int)
bind(user32, "AttachThreadInput", w.BOOL, w.DWORD, w.DWORD, w.BOOL)
bind(user32, "GetClientRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
bind(user32, "ClientToScreen", w.BOOL, w.HWND, c.POINTER(w.POINT))
bind(user32, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
bind(user32, "GetAsyncKeyState", c.c_short, c.c_int)
bind(user32, "GetClipCursor", w.BOOL, c.POINTER(w.RECT))
bind(user32, "ClipCursor", w.BOOL, c.POINTER(w.RECT))
bind(kernel32, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
bind(kernel32, "CloseHandle", w.BOOL, w.HANDLE)
bind(kernel32, "QueryFullProcessImageNameW", w.BOOL, w.HANDLE, w.DWORD, w.LPWSTR, c.POINTER(w.DWORD))
bind(kernel32, "GetCurrentThreadId", w.DWORD)
bind(kernel32, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
bind(kernel32, "GetExitCodeProcess", w.BOOL, w.HANDLE, c.POINTER(w.DWORD))
bind(advapi32, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD, c.POINTER(w.HANDLE))
bind(advapi32, "GetTokenInformation", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD, c.POINTER(w.DWORD))
bind(shell32, "IsUserAnAdmin", w.BOOL)


def check_cancel() -> None:
    if user32.GetAsyncKeyState(0x7B) & 0x8000:  # F12
        raise Cancelled("F12: run cancelled")


def interruptible_wait(seconds: float) -> None:
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        check_cancel()
        time.sleep(min(.01, max(0, deadline - time.perf_counter())))


def enable_dpi_awareness() -> None:
    # Must run before window discovery, capture or any UI is created.
    try:
        fn = bind(user32, "SetProcessDpiAwarenessContext", w.BOOL, w.HANDLE)
        fn(c.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    except AttributeError:
        user32.SetProcessDPIAware()


def process_name(pid: int) -> str:
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return ""
    try:
        buffer, size = c.create_unicode_buffer(32768), w.DWORD(32768)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, c.byref(size)):
            return ""
        return Path(buffer.value).name.lower()
    finally:
        kernel32.CloseHandle(handle)


def process_elevated(pid: int) -> bool:
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        raise c.WinError(c.get_last_error())
    token = w.HANDLE()
    try:
        if not advapi32.OpenProcessToken(handle, 8, c.byref(token)):
            raise c.WinError(c.get_last_error())
        elevated, size = w.DWORD(), w.DWORD()
        if not advapi32.GetTokenInformation(token, 20, c.byref(elevated), c.sizeof(elevated), c.byref(size)):
            raise c.WinError(c.get_last_error())
        return bool(elevated.value)
    finally:
        if token:
            kernel32.CloseHandle(token)
        kernel32.CloseHandle(handle)


@dataclass(frozen=True)
class GameWindow:
    hwnd: int
    pid: int
    executable: str

    def validate(self) -> None:
        pid = w.DWORD()
        user32.GetWindowThreadProcessId(self.hwnd, c.byref(pid))
        if not user32.IsWindow(self.hwnd) or pid.value != self.pid:
            raise RuntimeError("Game window changed; rediscover it before continuing")

    def size(self) -> tuple[int, int]:
        self.validate()
        rect = w.RECT()
        if not user32.GetClientRect(self.hwnd, c.byref(rect)):
            raise c.WinError(c.get_last_error())
        return rect.right, rect.bottom

    def is_foreground(self) -> bool:
        return user32.GetForegroundWindow() == self.hwnd

    def require_renderable(self) -> None:
        self.validate()
        if user32.IsIconic(self.hwnd):
            raise RuntimeError("Game is minimized; use --foreground to restore it automatically")

    def wake_foreground(self) -> None:
        """Restore, overcome foreground restrictions, then verify actual focus."""
        self.validate()
        user32.ShowWindow(self.hwnd, 9)  # SW_RESTORE
        if self.is_foreground():
            return

        def wait_for_focus(timeout: float) -> bool:
            # Focus is delivered through window queues; the Win32 return value is
            # not proof that the target has processed the activation yet.
            deadline = time.perf_counter()+timeout
            stable_since = None
            while time.perf_counter() < deadline:
                self.validate()
                if self.is_foreground():
                    stable_since = stable_since or time.perf_counter()
                    if time.perf_counter()-stable_since >= .1:
                        return True
                else:
                    stable_since = None
                interruptible_wait(.02)
            return False

        user32.SetForegroundWindow(self.hwnd)
        if wait_for_focus(.6):
            return
        send_key(0x12, False)
        try:
            interruptible_wait(.05)
            user32.SetForegroundWindow(self.hwnd)
        finally:
            send_key(0x12, True)
        if wait_for_focus(1.5):
            return
        current = kernel32.GetCurrentThreadId()
        foreground = user32.GetForegroundWindow()
        other = user32.GetWindowThreadProcessId(foreground, None)
        attached = other != current and user32.AttachThreadInput(current, other, True)
        try:
            user32.SetForegroundWindow(self.hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(current, other, False)
        if not wait_for_focus(1.5):
            actual = int(user32.GetForegroundWindow() or 0)
            raise RuntimeError(f"Cannot bring game to foreground (current HWND={actual}); no mouse input was sent")


def find_game() -> GameWindow:
    matches = []

    @ENUMPROC
    def visit(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            pid = w.DWORD()
            user32.GetWindowThreadProcessId(hwnd, c.byref(pid))
            name = process_name(pid.value)
            if name in {"yuanshen.exe", "genshinimpact.exe", "yuanshen_release.exe"}:
                matches.append(GameWindow(int(hwnd), pid.value, name))
        return True

    user32.EnumWindows(visit, 0)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one game window, found {len(matches)}; start Genshin first")
    return matches[0]


class _SHELLEXECUTEINFO(c.Structure):
    _fields_ = [("cbSize", w.DWORD), ("fMask", w.ULONG), ("hwnd", w.HWND),
                ("lpVerb", w.LPCWSTR), ("lpFile", w.LPCWSTR), ("lpParameters", w.LPCWSTR),
                ("lpDirectory", w.LPCWSTR), ("nShow", c.c_int), ("hInstApp", w.HINSTANCE),
                ("lpIDList", w.LPVOID), ("lpClass", w.LPCWSTR), ("hkeyClass", w.HKEY),
                ("dwHotKey", w.DWORD), ("hIcon", w.HANDLE), ("hProcess", w.HANDLE)]


def run_elevated(script: Path, arguments: list[str]) -> int:
    """One-shot child. Parent waits; child writes evidence to the same run directory."""
    info = _SHELLEXECUTEINFO()
    info.cbSize, info.fMask = c.sizeof(info), 0x40  # SEE_MASK_NOCLOSEPROCESS
    info.lpVerb, info.lpFile = "runas", sys.executable
    info.lpParameters = subprocess.list2cmdline([str(script), *arguments])
    info.lpDirectory, info.nShow = str(script.parent.parent), 0
    execute = bind(shell32, "ShellExecuteExW", w.BOOL, c.POINTER(_SHELLEXECUTEINFO))
    if not execute(c.byref(info)):
        raise c.WinError(c.get_last_error())
    try:
        while True:
            try:
                if kernel32.WaitForSingleObject(info.hProcess, 250) != 0x102:
                    break
            except KeyboardInterrupt:
                print("正在等待输入子进程收尾；F12 可中止游戏动作。", flush=True)
        code = w.DWORD()
        if not kernel32.GetExitCodeProcess(info.hProcess, c.byref(code)):
            raise c.WinError(c.get_last_error())
        return code.value
    finally:
        kernel32.CloseHandle(info.hProcess)
