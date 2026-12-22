"""Capture and replay Windows keyboard input used by LDPlayer key mappings."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import wintypes
from typing import Callable, Dict, List, Optional, Tuple

HOST_KEY_EVENT = 4
KEY_VIRTUAL_CODES = tuple(
    sorted(
        set(range(0x30, 0x3A))
        | set(range(0x41, 0x5B))
        | set(range(0x70, 0x7C))
        | {0x09, 0x0D, 0x10, 0x11, 0x12, 0x1B, 0x20, 0x25, 0x26, 0x27, 0x28}
    )
)


def is_host_keyboard_event(event_type: int, code: int) -> bool:
    return event_type == HOST_KEY_EVENT and code in KEY_VIRTUAL_CODES


def is_ldplayer_foreground() -> bool:
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return False
    title = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, title, len(title))
    lowered = title.value.casefold()
    return "雷电" in title.value or "ldplayer" in lowered


def focus_ldplayer_window() -> None:
    if os.name != "nt":
        raise RuntimeError("雷电键盘回放只支持 Windows。")
    user32 = ctypes.windll.user32
    matches = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def collect(hwnd, _):
        title = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, title, len(title))
        lowered = title.value.casefold()
        if user32.IsWindowVisible(hwnd) and ("雷电" in title.value or "ldplayer" in lowered):
            matches.append(hwnd)
        return True

    user32.EnumWindows(collect, 0)
    if len(matches) != 1:
        raise RuntimeError("无法唯一定位雷电模拟器窗口，请只保留一个雷电窗口后重试。")
    user32.SetForegroundWindow(matches[0])
    if not is_ldplayer_foreground():
        raise RuntimeError("无法切换雷电模拟器到前台；请手动切到雷电窗口后重试。")


def send_host_key_events(events: List[Tuple[int, int, int]], require_focus: bool = True) -> None:
    if not events:
        return
    if os.name != "nt":
        raise RuntimeError("雷电键盘回放只支持 Windows。")
    if require_focus and not is_ldplayer_foreground():
        focus_ldplayer_window()

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("union", INPUTUNION)]

    inputs = []
    for event_type, virtual_key, value in events:
        if not is_host_keyboard_event(event_type, virtual_key):
            raise ValueError(f"无效的雷电键盘事件: {event_type}/{virtual_key}")
        flags = 0 if value else 0x0002
        inputs.append(INPUT(1, INPUTUNION(ki=KEYBDINPUT(virtual_key, 0, flags, 0, 0))))
    input_array = (INPUT * len(inputs))(*inputs)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    sent = user32.SendInput(len(inputs), input_array, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        raise ctypes.WinError(ctypes.get_last_error())


class HostKeyboardRecorder:
    def __init__(
        self,
        key_states: Optional[Callable[[], Dict[int, bool]]] = None,
        is_focused: Optional[Callable[[], bool]] = None,
        clock: Callable[[], float] = time.monotonic,
        interval: float = 0.005,
    ):
        self._key_states = key_states or self._read_key_states
        self._is_focused = is_focused or is_ldplayer_foreground
        self._clock = clock
        self._interval = interval
        self._supported = os.name == "nt" or key_states is not None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._t0: Optional[float] = None
        self._last_states: Dict[int, bool] = {}
        self._was_focused = False
        self._pressed = set()
        self._events: List[Tuple[float, int, int]] = []
        self._error = ""

    @staticmethod
    def _read_key_states() -> Dict[int, bool]:
        if os.name != "nt":
            raise RuntimeError("雷电键盘录制只支持 Windows。")
        user32 = ctypes.windll.user32
        return {
            virtual_key: bool(user32.GetAsyncKeyState(virtual_key) & 0x8000)
            for virtual_key in KEY_VIRTUAL_CODES
        }

    def start(self) -> None:
        if not self._supported:
            return
        if self._thread is not None:
            raise RuntimeError("Windows 键盘录制器已经启动。")
        self._last_states = self._key_states()
        self._was_focused = self._is_focused()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def mark_start(self, started_at: float) -> None:
        if not self._supported:
            return
        with self._lock:
            self._t0 = started_at
            self._events.clear()
            self._last_states = self._key_states()
            self._was_focused = self._is_focused()
            self._pressed = {
                key for key, down in self._last_states.items() if down and self._was_focused
            }
            if self._pressed:
                self._events.extend(
                    (0.0, key, 1) for key in sorted(self._pressed)
                )

    def check_running(self) -> None:
        if not self._supported:
            return
        if self._error:
            raise RuntimeError(f"Windows 键盘采集失败：{self._error}")
        if self._thread is None or not self._thread.is_alive():
            raise RuntimeError("Windows 键盘采集线程意外结束。")

    def stop(self) -> List[Tuple[float, int, int]]:
        if not self._supported:
            return []
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        with self._lock:
            if self._t0 is not None and self._pressed:
                t = max(0.0, round(self._clock() - self._t0, 3))
                self._events.extend((t, key, 0) for key in sorted(self._pressed))
            self._pressed.clear()
            return sorted(self._events, key=lambda event: event[0])

    def _read_loop(self) -> None:
        try:
            while not self._stop_event.wait(self._interval):
                self._poll_once()
        except OSError as exc:
            self._error = str(exc)
            self._stop_event.set()

    def _poll_once(self) -> None:
        states = self._key_states()
        focused = self._is_focused()
        now = self._clock()
        with self._lock:
            if self._t0 is not None:
                if self._was_focused and focused:
                    for key in KEY_VIRTUAL_CODES:
                        down = states.get(key, False)
                        if down != self._last_states.get(key, False):
                            self._events.append(
                                (max(0.0, round(now - self._t0, 3)), key, int(down))
                            )
                            if down:
                                self._pressed.add(key)
                            else:
                                self._pressed.discard(key)
                elif self._was_focused and not focused and self._pressed:
                    t = max(0.0, round(now - self._t0, 3))
                    self._events.extend((t, key, 0) for key in sorted(self._pressed))
                    self._pressed.clear()
            self._last_states = states
            self._was_focused = focused
