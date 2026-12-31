"""Regression tests for freeze_auto_restart camping protection & post-restart boot recovery."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nmd3.core.navigator import GameNavigator


def _make_nav(page_name: str = "unknown"):
    adb = MagicMock()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    adb.screencap.return_value = frame
    adb.is_game_foreground.return_value = True
    vision = MagicMock()
    vision.screen_diff.return_value = 0.0
    cfg = {
        "safety": {
            "freeze_auto_restart": True,
            "freeze_restart_seconds": 60,
            "crash_auto_restart": False,
        },
        "emulator": {"auto_launch_game": True},
    }
    nav = GameNavigator(adb, vision, cfg)
    nav._last_img = frame
    nav._last_change_ts = time.time() - 300.0
    nav._last_fg_check_ts = time.time()
    nav.detect_page = MagicMock(return_value=page_name)
    nav.boot_game_to_home = MagicMock(return_value=True)
    nav.sleep = MagicMock()
    return nav, adb


class TestFreezeGuard(unittest.TestCase):
    def test_freeze_inhibited_never_kills_game(self):
        nav, adb = _make_nav("unknown")
        nav._freeze_inhibited = True
        nav.capture(handle_interrupts=False, check_drift=False)
        adb.force_stop_game.assert_not_called()

    def test_wudao_knockout_static_screen_never_kills_game(self):
        nav, adb = _make_nav("wudao_knockout")
        nav.capture(handle_interrupts=False, check_drift=False)
        adb.force_stop_game.assert_not_called()

    def test_clan_war_camping_never_kills_game(self):
        nav, adb = _make_nav("unknown")
        nav._in_clan_war = True
        nav.capture(handle_interrupts=False, check_drift=False)
        adb.force_stop_game.assert_not_called()

    def test_real_freeze_restarts_and_calls_boot_game_to_home(self):
        nav, adb = _make_nav("unknown")
        nav.capture(handle_interrupts=False, check_drift=False)
        adb.force_stop_game.assert_called_once()
        adb.launch_game.assert_called_once()
        nav.boot_game_to_home.assert_called_once_with(max_wait_sec=120.0, launch_if_needed=False)


if __name__ == "__main__":
    unittest.main()
