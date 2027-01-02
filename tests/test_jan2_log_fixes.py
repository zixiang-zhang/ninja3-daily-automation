"""Regression tests for 2027-01-02 live gui.log bug fixes:
1. 讨伐鬼族 3-star header ROI (>x=1040), delayed room polling, failed-entry leave_room, and non-swallowed 恭喜获得.
2. Navigator detect_page: 讨伐鬼族 room (with 「战斗部署」) never misclassified as village_trial; exit_to_hub_or_home confirms 确定离开队伍.
3. BaseTask seamless hub handoff when a hub task skips after navigating into the hub (e.g. absent 雪落忍界 -> 周末活动).
4. CombatAdapter: mid-left Ult gauge or 讨伐鬼族 label never false-triggers top-left (63, 67) icon.
5. Assembly carousel scan stops once both left and right edges are reached.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nmd3.core.navigator import GameNavigator
from nmd3.core.vision import TextBox
from nmd3.tasks.assembly import find_and_tap_assembly_card
from nmd3.tasks.base import BaseTask, CombatAdapter, TaskResult
from nmd3.tasks.ghost_hunt import Board, GhostHunt
from nmd3.tasks.weekend_events import WeekendEventTask


def _board(kills):
    return Board(kills, ((152, 192), (368, 300), (580, 188)), sum(n * 30 * i for i, n in enumerate(kills, 1)))


def _make_hunt():
    nav = Mock()
    nav.vision = Mock()
    nav.capture = Mock(return_value="frame")
    task = WeekendEventTask(nav, {"assembly": {"weekend_events": {"auto_play_matches": True, "max_matches": 7}}})
    return GhostHunt(task)


class TestJan2LogFixes(unittest.TestCase):
    def test_ghost_3star_wide_header_roi_and_retry_poll(self):
        h = _make_hunt()
        seen_rois = []

        def fake_text(img, roi):
            seen_rois.append(roi)
            if roi[1] == 0:
                return "讨伐鬼族 三 星 枯竭 狂暴 贡献度+90"
            return "队长 战斗部署 出发"

        h.text = fake_text
        h.safe_button = Mock(return_value=(1109, 663))
        btn = h.room_button("room3", 3)
        self.assertEqual(btn, (1109, 663))
        self.assertGreaterEqual(seen_rois[0][2], 1250)  # must NOT clip at x=1040!
        self.assertGreaterEqual(seen_rois[0][3], 160)

        # Delayed room load: frame 1 still transitioning -> frame 2 verified!
        h2 = _make_hunt()
        h2.frame = Mock(side_effect=["loading", "room3"])
        h2.room_button = Mock(side_effect=[None, (1109, 663)])
        h2._room_header_ok = Mock(return_value=(False, "", ""))
        start, landed, needs_recruit = h2.wait_room(3, tries=4)
        self.assertEqual(start, (1109, 663))
        self.assertEqual(landed, "room3")
        self.assertFalse(needs_recruit)

        # 3-star solo room shows 「队伍至少需要二人」 -> wait_room signals needs_recruit=True!
        h3 = _make_hunt()
        h3.frame = Mock(return_value="room3_solo")
        h3.room_button = Mock(return_value=None)
        h3._room_header_ok = Mock(return_value=(True, "讨伐鬼族三星贡献度+90", "队长队伍至少需要二人战斗部署"))
        start3, _, needs_rec3 = h3.wait_room(3, tries=4)
        self.assertIsNone(start3)
        self.assertTrue(needs_rec3)

    def test_ghost_3star_recruit_timeout_falls_back_to_lower_stars(self):
        h = _make_hunt()
        h.enter = Mock(return_value=_board((1, 1, 0)))
        h.claim = Mock(return_value=True)
        # 3-star recruit times out -> falls back to 2-star -> completes 2-star!
        h.board = Mock(side_effect=[_board((1, 1, 0)), _board((1, 1, 0)), _board((1, 2, 0))])
        h.wait_board = Mock(return_value=_board((1, 1, 0)))
        h.fight = Mock(side_effect=["recruit_timeout", _board((1, 2, 0)), _board((1, 3, 0))])
        h.cfg = {"auto_play_matches": True, "max_matches": 2}
        res = h.run()
        # First tried 3-star, timed out, then successfully moved on to 2-star!
        called_stars = [c.args[1] for c in h.fight.call_args_list]
        self.assertEqual(called_stars, [3, 2, 2])
        self.assertEqual(res.status, "partial")

    def test_ghost_failed_room_verify_leaves_open_team_room(self):
        h = _make_hunt()
        h.wait_room = Mock(return_value=(None, "stuck_room", False))
        h.text = Mock(side_effect=["讨伐鬼族 三星", "队长 战斗部署"])
        h.leave_room = Mock(return_value=True)
        res = h.fight(_board((1, 1, 0)), 3)
        self.assertIsNone(res)
        h.leave_room.assert_called_once()

    def test_mimic_reserve_morning_point_window(self):
        from datetime import datetime, timezone, timedelta
        from nmd3.tasks.mimic_training import MimicTrainingTask
        cn = timezone(timedelta(hours=8))
        t_on = MimicTrainingTask(Mock(), {"region": {"seasonal_configs": {"拟态特训": {"reserve_morning_point": True}}}})
        self.assertEqual(t_on._morning_point_reserve(datetime(2027, 1, 2, 2, 30, tzinfo=cn)), 1)
        self.assertEqual(t_on._morning_point_reserve(datetime(2027, 1, 2, 5, 4, tzinfo=cn)), 1)
        self.assertEqual(t_on._morning_point_reserve(datetime(2027, 1, 2, 5, 5, tzinfo=cn)), 0)
        self.assertEqual(t_on._morning_point_reserve(datetime(2027, 1, 2, 14, 0, tzinfo=cn)), 0)
        t_off = MimicTrainingTask(Mock(), {"region": {"seasonal_configs": {"拟态特训": {"reserve_morning_point": False}}}})
        self.assertEqual(t_off._morning_point_reserve(datetime(2027, 1, 2, 2, 30, tzinfo=cn)), 0)

    def test_ghost_claim_captures_without_auto_interrupt_swallow(self):
        h = _make_hunt()
        cur = _board((1, 1, 0))
        capture_calls = []

        def fake_capture(*, handle_interrupts=True, check_drift=False):
            capture_calls.append(handle_interrupts)
            return "pop" if not handle_interrupts else "map"

        h.nav.capture.side_effect = fake_capture
        h.board = Mock(return_value=cur)
        h.text = Mock(return_value="恭喜获得 任务币x500")
        h.tap = Mock()
        self.assertTrue(h.claim(cur))
        self.assertIn(False, capture_calls)
        self.assertIn("已领取50点贡献礼包", h.notes)
        h.nav.dismiss_reward_popups.assert_called_once_with(2)

    def test_navigator_ghost_room_not_village_trial_and_exit_confirms_leave(self):
        # 1. Layer 2: 讨伐鬼族 room header classifies as weekend_event (never village_trial!)
        nav = GameNavigator.__new__(GameNavigator)
        nav.vision = SimpleNamespace(
            match_template=lambda *a, **kw: None,
            ocr=lambda img, roi=None: [
                TextBox("讨伐鬼族", 0.99, 120, 22, 320, 71),
                TextBox("战斗部署", 0.99, 410, 681, 505, 710),
            ] if roi == nav.TOP_ZONE_ROI else [],
            read_text_concat=lambda img, roi=None: "",
            has_text=lambda *a, **kw: False,
        )
        nav._is_home_fast = lambda img: False
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertEqual(nav.detect_page(img), "weekend_event")

        # 2. Layer 3 fallback: even if artistic title is missed, 队长 + 战斗部署 must NOT return village_trial!
        nav_l3 = GameNavigator.__new__(GameNavigator)
        nav_l3.vision = SimpleNamespace(
            match_template=lambda *a, **kw: None,
            ocr=lambda img, roi=None: [],
            read_text_concat=lambda img, roi=None: "贡献度+90 沐沐 队长 允许队员邀请好友 战斗部署 出发",
            has_text=lambda *a, **kw: False,
        )
        nav_l3._is_home_fast = lambda img: False
        self.assertNotEqual(nav_l3.detect_page(img), "village_trial")

        # 2b. 讨伐鬼族活动地图常见美术字 OCR（讨代电旅 + 活动商店 + 全国排名 + 个人贡献点）也必须识别为 weekend_event
        nav_board = GameNavigator.__new__(GameNavigator)
        nav_board.vision = SimpleNamespace(
            match_template=lambda *a, **kw: None,
            ocr=lambda img, roi=None: [],
            read_text_concat=lambda img, roi=None: "讨代电旅 活动商店 全国排名 个人贡献点 240",
            has_text=lambda *a, **kw: False,
        )
        nav_board._is_home_fast = lambda img: False
        self.assertEqual(nav_board.detect_page(img), "weekend_event")

        # 3. exit_to_hub_or_home confirms 「确定离开队伍?」 -> lands cleanly on assembly
        nav2 = GameNavigator.__new__(GameNavigator)
        nav2.vision = Mock()
        nav2.clear_expected_pages = Mock()
        nav2.tap = Mock()
        nav2.capture = Mock(side_effect=["room", "leave_modal", "assembly"])
        nav2.detect_page = Mock(side_effect=["weekend_event", "unknown", "assembly"])
        nav2.vision.read_text_concat.side_effect = ["", "提示 确定离开队伍? 取消 确定"]
        nav2.vision.find_text.return_value = TextBox("确定", 0.99, 790, 520, 860, 560)
        ok = nav2.exit_to_hub_or_home("assembly", stay_in_hub=True, max_steps=4)
        self.assertTrue(ok)
        tapped_xys = [c.args[:2] for c in nav2.tap.call_args_list]
        self.assertEqual(tapped_xys, [(60, 52), (825, 540)])

    def test_skipped_hub_task_preserves_assembly_handoff(self):
        class _SkipAsmTask(BaseTask):
            task_id = "skip_asm_demo"
            display_name = "跳过集会所测试"
            hub_key = "assembly"

            def is_enabled(self):
                return True

            def run(self):
                return TaskResult(self.display_name, "skipped", "集会所未找到雪落忍界，本轮跳过")

        nav = Mock()
        nav.adb = Mock()
        nav._last_img = "asm_frame"
        nav._last_capture_ts = 1e18
        nav.ensure_known_page.return_value = "home"
        nav.detect_page.return_value = "assembly"
        nav.is_home.return_value = False
        nav._hub_handoff_key = ""
        nav._last_task_ended_home = True

        t = _SkipAsmTask(nav, {"safety": {"resume_skip_completed": False}})
        t.stay_in_hub = True
        res = t.execute(force=True)
        self.assertEqual(res.status, "skipped")
        self.assertEqual(nav._hub_handoff_key, "assembly")
        self.assertFalse(nav._last_task_ended_home)
        nav.return_home.assert_not_called()

    def test_mid_left_gauge_blocks_top_left_63_67_false_ult_trigger(self):
        # Frame has a glowing circle at top-left (63, 67) AND a charging mid-left Ult gauge at (74, 374)
        img = np.full((720, 1280, 3), 25, dtype=np.uint8)
        # Top-left avatar/status bright gold+white ring at (63, 67)
        cv2.circle(img, (63, 67), 56, (10, 10, 10), -1)
        cv2.circle(img, (63, 67), 42, (20, 140, 250), -1)
        cv2.circle(img, (63, 67), 54, (255, 255, 255), 6)

        # Mid-left charging gauge at (74, 374) (dark casing + partial yellow arc -> gauge() detects it, NOT ready!)
        cv2.circle(img, (74, 374), 64, (15, 15, 15), -1)
        cv2.ellipse(img, (74, 374), (56, 56), 0, 0, 200, (20, 210, 240), 4)
        cv2.circle(img, (74, 374), 48, (15, 15, 15), -1)

        self.assertIsNone(CombatAdapter.detect_ultimate_ready_xy(img, is_bounty=True, allow_top=True))

        # Even without mid-left gauge, 讨伐鬼族 label forbids top-left (63, 67)
        top_only = np.full((720, 1280, 3), 25, dtype=np.uint8)
        cv2.circle(top_only, (63, 67), 56, (10, 10, 10), -1)
        cv2.circle(top_only, (63, 67), 42, (20, 140, 250), -1)
        cv2.circle(top_only, (63, 67), 54, (255, 255, 255), 6)
        nav = SimpleNamespace(adb=Mock())
        ca = CombatAdapter(nav)
        ca._perform_auto_combat_tick(
            top_only, tick=0, label="讨伐鬼族2星", boss_exposed=True, hud_elapsed=33.0,
            ult_burst_until=0.0, last_slot_tap={}, is_arena=False,
        )
        tapped = [c.args[:2] for c in nav.adb.tap.call_args_list]
        self.assertNotIn(CombatAdapter.ULTIMATE_TOP_XY, tapped)

    def test_assembly_carousel_stops_once_both_edges_reached(self):
        swipes = []

        class _Vis:
            def has_text(self, img, kws, roi=None):
                return False

            def find_text(self, img, kws, roi=None):
                return None

            def screen_diff(self, a, b, roi=None):
                # Identical frames when hitting an edge -> 0.0, moving -> 25.0
                return 0.0 if a == b else 25.0

        class _Nav:
            vision = _Vis()

            def __init__(self):
                self.pos = 0  # 0 = left edge, 1 = right edge

            def capture(self, **kw):
                return f"page_{self.pos}"

            def wait_stable(self, **kw):
                return self.capture()

            def swipe(self, x1, y1, x2, y2, ms=400, **kw):
                direction = "left" if x2 < x1 else "right"
                swipes.append(direction)
                if direction == "left":
                    self.pos = min(1, self.pos + 1)
                else:
                    self.pos = max(0, self.pos - 1)

        res = find_and_tap_assembly_card(_Nav(), ["雪落忍界"], swipe_left_first=False)
        self.assertIsNone(res)
        # Page 0 -> right (hits left edge) -> left (page 1) -> left (hits right edge) -> STOP!
        # Must NOT swipe back right 3 redundant times!
        self.assertEqual(swipes, ["right", "left", "left"])

    def test_silver_coin_row_blocks_blind_jump_in_boss_and_arena(self):
        from pathlib import Path
        fixtures = Path(__file__).parent / "fixtures"
        coins_img = cv2.imdecode(np.fromfile(str(fixtures / "nt_f028_coins_live.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        boss_img = cv2.imdecode(np.fromfile(str(fixtures / "nt_f036_boss2_live.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertTrue(CombatAdapter.has_coin_row_ahead(coins_img))
        self.assertFalse(CombatAdapter.has_coin_row_ahead(boss_img))
        self.assertIn("weekend_event", CombatAdapter.LOBBY_PAGES)

        # 1) 讨伐鬼族 opening/inter-boss silver-coin runway (no enemy):
        #    ZERO jumping, ZERO flipping, ZERO wasted cards/weapons!
        nav = SimpleNamespace(adb=Mock())
        ca = CombatAdapter(nav)
        ca._perform_ghost_hunt_combat_tick(
            coins_img, tick=0, label="讨伐鬼族2星", hud_elapsed=22.0,
            ult_burst_until=0.0, last_slot_tap={}, ult_ready_since=0.0, last_any_weapon_ts=0.0, ms={},
        )
        self.assertEqual(nav.adb.tap.call_args_list, [])

        # 1b) 讨伐鬼族 with populated 2-row cards & enemy HP bar: fires cards and skips silenced 🚫 weapons!
        ghost_sim = np.full((720, 1280, 3), (85, 35, 65), dtype=np.uint8)  # purple night sky
        # Floating green enemy HP bar at x=750, y=230
        cv2.rectangle(ghost_sim, (720, 224), (780, 236), (30, 230, 80), -1)
        # Populated upper card U1 (522, 566) + lower skill L2 (635, 668)
        for cx, cy in ((522, 566), (635, 668)):
            cv2.circle(ghost_sim, (cx, cy), 38, (15, 15, 15), -1)
            cv2.circle(ghost_sim, (cx, cy), 22, (240, 220, 80), -1)
        # Silenced 🚫 weapon at W_LEFT (381, 626)
        cv2.circle(ghost_sim, (381, 626), 40, (245, 245, 245), 6)
        cv2.line(ghost_sim, (351, 656), (411, 596), (245, 245, 245), 7)
        self.assertTrue(CombatAdapter.is_ghost_slot_silenced(ghost_sim, 381, 626))
        self.assertEqual(CombatAdapter.detect_ghost_enemy_x(ghost_sim), 750)
        nav_g = SimpleNamespace(adb=Mock())
        ca_g = CombatAdapter(nav_g)
        ca_g._perform_ghost_hunt_combat_tick(
            ghost_sim, tick=0, label="讨伐鬼族2星", hud_elapsed=10.0,
            ult_burst_until=0.0, last_slot_tap={}, ult_ready_since=0.0, last_any_weapon_ts=0.0, ms={},
        )
        tapped_g = [c.args[:2] for c in nav_g.adb.tap.call_args_list]
        self.assertIn((522, 566), tapped_g)
        self.assertIn((635, 668), tapped_g)
        self.assertNotIn((381, 626), tapped_g)

        # 2) Arena on flat horizontal silver-coin row with NO danger ahead -> ZERO blind jump!
        nav2 = SimpleNamespace(adb=Mock())
        ca2 = CombatAdapter(nav2)
        ca2.has_danger_ahead = lambda img: False
        ca2.is_skill_slot_ready = lambda *a, **kw: False
        ca2._perform_auto_combat_tick(
            coins_img, tick=0, label="竞技场", boss_exposed=False, hud_elapsed=25.0,
            ult_burst_until=0.0, last_slot_tap={}, is_arena=True,
        )
        tapped2 = [c.args[:2] for c in nav2.adb.tap.call_args_list]
        self.assertNotIn(CombatAdapter.JUMP_XY, tapped2)
        self.assertNotIn(CombatAdapter.FLIP_XY, tapped2)

    def test_legacy_weekend_config_migrates_to_full_clear(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from nmd3.core.config import load_config, save_config

        with TemporaryDirectory() as d:
            p = Path(d) / "config.yaml"
            save_config({"assembly": {"weekend_events": {"enabled": True, "auto_play_matches": False, "max_matches": 4}}}, p)
            loaded = load_config(p)
            self.assertTrue(loaded["assembly"]["weekend_events"]["auto_play_matches"])
            self.assertEqual(loaded["assembly"]["weekend_events"]["max_matches"], 9)


if __name__ == "__main__":
    unittest.main()
