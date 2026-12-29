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
    raise RuntimeError("已停用自动抢占雷电前台窗口")


def send_host_key_events(events, require_focus=True) -> None:
    if events:raise RuntimeError("系统键盘回放已停用，请转换为游戏后台触控")

class HostKeyboardRecorder:
    def __init__(
        self,
        key_states: Optional[Callable[[], Dict[int, bool]]] = None,
        is_focused: Optional[Callable[[], bool]] = None,
        clock: Callable[[], float] = time.perf_counter,
        interval: float = 0.002,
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
        self._pre_events: List[Tuple[float, int, int]] = []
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
            focused=self._is_focused();states=self._key_states();now=self._clock()
            # Keep only the short game-focused pre-roll. The screenshot's
            # actual capture timestamp precedes mark_start(); retain even a
            # complete key tap that occurred in that gap instead of losing it.
            recent=[] if not focused else [e for e in self._pre_events if e[0]>=started_at]
            if focused and self._was_focused:
                recent.extend((now,k,int(states.get(k,False))) for k in KEY_VIRTUAL_CODES if states.get(k,False)!=self._last_states.get(k,False))
            recent.sort()
            final_keys={k for k,down in states.items() if down and focused}
            initial=set(final_keys)
            for t,key,down in reversed(recent):
                if down:initial.discard(key)
                else:initial.add(key)
            self._events.extend((0.0,key,1) for key in sorted(initial))
            self._events.extend((max(0.,round(t-started_at,3)),key,down) for t,key,down in recent)
            self._pressed=final_keys;self._last_states=states;self._was_focused=focused
            self._pre_events.clear()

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
            from nmd3.core.host_pointer import precise_windows_timer
            # Windows' default timer resolution may exceed a 2 ms polling
            # interval by an entire game frame. Use the same timer as replay.
            with precise_windows_timer():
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
            if self._t0 is None:
                if self._was_focused and focused:
                    self._pre_events.extend((now,k,int(states.get(k,False))) for k in KEY_VIRTUAL_CODES if states.get(k,False)!=self._last_states.get(k,False))
                    self._pre_events=[e for e in self._pre_events if e[0]>=now-1.0]
                elif not focused:self._pre_events.clear()
            else:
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
