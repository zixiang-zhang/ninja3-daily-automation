"""Helpers for capturing and replaying Android touch and keyboard input events."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

CANONICAL_W = 1280
CANONICAL_H = 720

_DEVICE_RE = re.compile(r"add device \d+:\s*(/dev/input/event\d+)")
_AXIS_RE = re.compile(
    r"\b(ABS_MT_POSITION_X|ABS_MT_POSITION_Y|ABS_X|ABS_Y)\s*:\s*"
    r"value\s*-?\d+,\s*min\s*(-?\d+),\s*max\s*(-?\d+)"
)
_GETEVENT_RE = re.compile(
    r"\[\s*\d+(?:\.\d+)?\]\s+(\S+):\s+"
    r"(EV_SYN|EV_ABS|EV_KEY)\s+([A-Z0-9_]+)\s+([0-9a-fA-F]+)"
)
_GETEVENT_RAW_RE = re.compile(
    r"\[\s*\d+(?:\.\d+)?\]\s+(\S+):\s+"
    r"([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)"
)

_TYPE_CODES = {"EV_SYN": 0, "EV_KEY": 1, "EV_ABS": 3}
_EVENT_CODES = {
    "SYN_REPORT": 0,
    "SYN_MT_REPORT": 2,
    "BTN_TOOL_FINGER": 325,
    "BTN_TOUCH": 330,
    "ABS_X": 0,
    "ABS_Y": 1,
    "ABS_PRESSURE": 24,
    "ABS_MT_SLOT": 47,
    "ABS_MT_TOUCH_MAJOR": 48,
    "ABS_MT_TOUCH_MINOR": 49,
    "ABS_MT_WIDTH_MAJOR": 50,
    "ABS_MT_WIDTH_MINOR": 51,
    "ABS_MT_ORIENTATION": 52,
    "ABS_MT_POSITION_X": 53,
    "ABS_MT_POSITION_Y": 54,
    "ABS_MT_TOOL_TYPE": 55,
    "ABS_MT_BLOB_ID": 56,
    "ABS_MT_TRACKING_ID": 57,
    "ABS_MT_PRESSURE": 58,
    "ABS_MT_DISTANCE": 59,
}
_KEY_CODES = {
    "KEY_ESC": 1,
    "KEY_1": 2, "KEY_2": 3, "KEY_3": 4, "KEY_4": 5, "KEY_5": 6,
    "KEY_6": 7, "KEY_7": 8, "KEY_8": 9, "KEY_9": 10, "KEY_0": 11,
    "KEY_MINUS": 12, "KEY_EQUAL": 13, "KEY_BACKSPACE": 14, "KEY_TAB": 15,
    "KEY_Q": 16, "KEY_W": 17, "KEY_E": 18, "KEY_R": 19, "KEY_T": 20,
    "KEY_Y": 21, "KEY_U": 22, "KEY_I": 23, "KEY_O": 24, "KEY_P": 25,
    "KEY_ENTER": 28, "KEY_LEFTCTRL": 29,
    "KEY_A": 30, "KEY_S": 31, "KEY_D": 32, "KEY_F": 33, "KEY_G": 34,
    "KEY_H": 35, "KEY_J": 36, "KEY_K": 37, "KEY_L": 38,
    "KEY_LEFTSHIFT": 42, "KEY_Z": 44, "KEY_X": 45, "KEY_C": 46,
    "KEY_V": 47, "KEY_B": 48, "KEY_N": 49, "KEY_M": 50,
    "KEY_RIGHTSHIFT": 54, "KEY_LEFTALT": 56, "KEY_SPACE": 57,
    "KEY_RIGHTCTRL": 97, "KEY_RIGHTALT": 100, "KEY_HOME": 102,
    "KEY_UP": 103, "KEY_LEFT": 105, "KEY_RIGHT": 106, "KEY_DOWN": 108,
}
_ABS_CODES = {0, 1, 24, *range(47, 60)}
_SYN_CODES = {0, 2}
_SYSTEM_KEY_CODES = {102, 113, 114, 115, 116, 142, 143, 158}


@dataclass(frozen=True)
class TouchDevice:
    path: str
    x_min: int
    x_max: int
    y_min: int
    y_max: int
    x_code: int
    y_code: int

    @property
    def multitouch(self) -> bool:
        return self.x_code == 53 and self.y_code == 54


def parse_touch_devices(getevent_output: str) -> list[TouchDevice]:
    matches = list(_DEVICE_RE.finditer(getevent_output))
    devices = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(getevent_output)
        block = getevent_output[match.end():end]
        axes = {}
        for axis_name, minimum, maximum in _AXIS_RE.findall(block):
            axes[axis_name] = (int(minimum), int(maximum))
        mt_x = axes.get("ABS_MT_POSITION_X")
        mt_y = axes.get("ABS_MT_POSITION_Y")
        single_x = axes.get("ABS_X")
        single_y = axes.get("ABS_Y")
        is_mt = bool(mt_x and mt_y)
        if is_mt:
            x_range, y_range = mt_x, mt_y
        elif single_x and single_y and "BTN_TOUCH" in block:
            x_range, y_range = single_x, single_y
        else:
            continue
        device = TouchDevice(
            path=match.group(1),
            x_min=x_range[0],
            x_max=x_range[1],
            y_min=y_range[0],
            y_max=y_range[1],
            x_code=53 if is_mt else 0,
            y_code=54 if is_mt else 1,
        )
        devices.append(device)
    return devices


def parse_getevent_line(line: str) -> Optional[Tuple[str, int, int, int]]:
    match = _GETEVENT_RE.search(line)
    if match is not None:
        path, event_type, event_name, raw_value = match.groups()
        event_type_code = _TYPE_CODES[event_type]
        event_code = _EVENT_CODES.get(event_name)
        if event_code is None and event_type == "EV_KEY":
            event_code = _KEY_CODES.get(event_name)
        if event_code is None:
            return None
        if event_type_code == 0 and event_code not in _SYN_CODES:
            return None
        if event_type_code == 1 and event_code not in (325, 330) and not is_keyboard_event(
            event_type_code, event_code
        ):
            return None
        if event_type_code == 3 and event_code not in _ABS_CODES:
            return None
        value = int(raw_value, 16)
    else:
        raw_match = _GETEVENT_RAW_RE.search(line)
        if raw_match is None:
            return None
        path, raw_type, raw_code, raw_value = raw_match.groups()
        event_type_code = int(raw_type, 16)
        event_code = int(raw_code, 16)
        if event_type_code == 0 and event_code not in _SYN_CODES:
            return None
        if event_type_code == 1 and event_code not in (325, 330) and not is_keyboard_event(
            event_type_code, event_code
        ):
            return None
        if event_type_code == 3 and event_code not in _ABS_CODES:
            return None
        if event_type_code not in (0, 1, 3):
            return None
        value = int(raw_value, 16)
    if event_type_code == 3 and event_code == 57 and value == 0xFFFFFFFF:
        value = -1
    return path, event_type_code, event_code, value


def is_keyboard_event(event_type: int, code: int) -> bool:
    return event_type == 1 and 0 < code < 256 and code not in _SYSTEM_KEY_CODES


def normalize_touch_event(
    event: Tuple[int, int, int],
    device: TouchDevice,
) -> Tuple[int, int, int]:
    event_type, code, value = event
    if event_type == 3 and code in (device.x_code, device.y_code):
        minimum, maximum, size = (
            (device.x_min, device.x_max, CANONICAL_W)
            if code == device.x_code
            else (device.y_min, device.y_max, CANONICAL_H)
        )
        if maximum > minimum:
            value = round((value - minimum) * (size - 1) / (maximum - minimum))
            value = max(0, min(size - 1, value))
    return event_type, code, value


def scale_touch_event(
    event: Tuple[int, int, int],
    device: TouchDevice,
) -> Tuple[int, int, int]:
    event_type, code, value = event
    if event_type == 3 and code in (device.x_code, device.y_code):
        minimum, maximum, size = (
            (device.x_min, device.x_max, CANONICAL_W)
            if code == device.x_code
            else (device.y_min, device.y_max, CANONICAL_H)
        )
        if maximum > minimum:
            value = minimum + round(value * (maximum - minimum) / (size - 1))
            value = max(minimum, min(maximum, value))
    return event_type, code, value
