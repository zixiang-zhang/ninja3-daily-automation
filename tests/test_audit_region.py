import base64
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nmd3.core.vision import VisionEngine
from nmd3.tasks.region_hangup import (
    RegionHangupTask, match_region_card, parse_boss_level, seasonal_invite_matches_config,
)

ROOT = Path(__file__).resolve().parents[1]


class RegionAuditTest(unittest.TestCase):
    def test_rich_switch_authoritative_and_constraints(self):
        event = {"enabled": False, "min_level": 90, "max_level": 130, "accept_invite": True}
        cfg = {"story_boss": True, "seasonal_events": {"异鬼活动": True},
               "seasonal_configs": {"异鬼活动": event}}
        card = "异鬼活动首领 Lv.110 点击加入"
        self.assertIsNone(match_region_card(card, cfg))
        self.assertNotIn("event:异鬼活动", RegionHangupTask._collect_enabled_categories(cfg))
        self.assertEqual(seasonal_invite_matches_config(card, cfg), "")
        event["enabled"] = True
        self.assertEqual(match_region_card(card, cfg)[0], "event:异鬼活动")
        self.assertEqual(seasonal_invite_matches_config(card, cfg), "异鬼活动")
        self.assertIsNone(match_region_card("异鬼活动首领 点击加入", cfg))
        self.assertIsNone(match_region_card("异鬼活动首领 Lv.150 点击加入", cfg))
        cfg["enabled"] = False
        self.assertIsNone(match_region_card(card, cfg))
        self.assertEqual(seasonal_invite_matches_config(card, cfg), "")

    def test_explicit_rank_and_difficulty(self):
        event = {"enabled": True, "accept_invite": True, "difficulties": ["炼狱"],
                 "rank_limit": "影忍"}
        cfg = {"seasonal_configs": {"镜界百器": event, "海音长鸣": {"enabled": True}}}
        self.assertIsNone(match_region_card("镜界百器炼狱点击加入", cfg))
        self.assertIsNone(match_region_card("镜界百器炼狱狂忍点击加入", cfg))
        self.assertEqual(match_region_card("镜界百器炼狱极忍点击加入", cfg)[0], "event:镜界百器")
        self.assertEqual(seasonal_invite_matches_config("邀请你参加镜界百器炼狱", cfg), "")
        self.assertEqual(seasonal_invite_matches_config("邀请你参加镜界百器炼狱极忍", cfg), "镜界百器")
        self.assertIsNone(match_region_card("镜界百器普通极忍点击加入", cfg))
        self.assertIsNone(match_region_card("明镜单人模式点击加入", cfg))
        self.assertIsNone(match_region_card("幻音塔普通点击加入", cfg))
        event["difficulties"] = []
        self.assertIsNone(match_region_card("镜界百器炼狱极忍点击加入", cfg))

    def test_plain_chat_no_join_and_level_ratio(self):
        cfg = {"clan_boss": True, "story_boss": True}
        self.assertIsNone(match_region_card("家族首领今天真难", cfg))
        self.assertIsNone(match_region_card("家族首领今天没有人协助我", cfg))
        self.assertIsNone(match_region_card("首领 Lv.110今天真难", cfg))
        self.assertEqual(match_region_card("家族首领 困难 点击加入 1/5", cfg)[0], "clan_boss")
        self.assertIsNone(match_region_card("3V3家族首领点击加入", cfg))
        self.assertIsNone(match_region_card("精英首领前往助战", cfg))
        self.assertIsNone(parse_boss_level("首领130/150"))

    def test_golden_chat_selected(self):
        path = ROOT / "tests/golden/chat.jpg.b64"
        img = cv2.imdecode(np.frombuffer(base64.b64decode(path.read_bytes()), np.uint8), 1)
        self.assertEqual(RegionHangupTask._active_chat_tab(img), "clan")

    def test_filter_ring_geometry_and_live_optional(self):
        img = np.full((720, 1280, 3), 236, np.uint8)
        for cy in (267, 330):
            cv2.circle(img, (766, cy), 12, (94, 94, 94), 4)
        cv2.circle(img, (766, 330), 6, (96, 96, 96), -1)
        task = RegionHangupTask.__new__(RegionHangupTask)
        task.nav = SimpleNamespace(vision=Mock())
        task.nav.vision.find_text.side_effect = [SimpleNamespace(x1=821, cy=267), SimpleNamespace(x1=799, cy=330)]
        first, second = task._locate_filter_radios(img)
        self.assertLessEqual(abs(first[0]-766), 2)
        self.assertLessEqual(abs(second[0]-766), 2)
        self.assertFalse(task._is_radio_checked(img, *first))
        self.assertTrue(task._is_radio_checked(img, *second))
        folder = ROOT / "logs/audit_live"
        if (folder / "48_chat_filter_expanded.jpg").is_file():
            task.nav.vision = VisionEngine(ROOT / "assets/templates")
            collapsed = cv2.imread(str(folder / "47_chat_region.jpg"))
            expanded = cv2.imread(str(folder / "48_chat_filter_expanded.jpg"))
            self.assertEqual(task._active_chat_tab(collapsed), "region")
            self.assertTrue(task._activity_only_banner(collapsed))
            self.assertFalse(task._is_filter_panel_expanded(collapsed))
            first, second = task._locate_filter_radios(expanded)
            self.assertLessEqual(abs(first[0]-766), 2)
            self.assertLessEqual(abs(second[0]-766), 2)
            self.assertFalse(task._is_radio_checked(expanded, *first))
            self.assertTrue(task._is_radio_checked(expanded, *second))

    def test_no_reward_not_cap_and_checkpoint(self):
        task = RegionHangupTask.__new__(RegionHangupTask)
        for text in ("今日奖励次数：3/5", "体力不足", "无奖励"):
            self.assertFalse(task._authoritative_cap(text))
        self.assertTrue(task._authoritative_cap("今日奖励次数已用完"))
        task.cfg = {"region": {"clan_boss": True}}
        self.assertFalse(task._checkpoint_can_skip({"summary": "无车等待超时"}))
        self.assertFalse(task._checkpoint_can_skip({"summary": "已核验全部启用目标达到次数上限"}))
        summary = {"summary": "已核验全部启用目标达到次数上限；上限类别:clan_boss"}
        self.assertTrue(task._checkpoint_can_skip(summary))
        task.cfg["region"]["story_boss"] = True
        self.assertFalse(task._checkpoint_can_skip(summary))

    def test_unverified_reward_and_repeat_loading_never_settle(self):
        task = RegionHangupTask.__new__(RegionHangupTask)
        task.cfg = {}
        task.nav = Mock()
        task.nav.adb.screencap_fast.return_value = np.zeros((720, 1280, 3), np.uint8)
        task.nav.vision.read_text_concat.return_value = "奖励"
        task.nav.vision.read_text_zones.return_value = ""
        task.nav.detect_page.return_value = "combat_settle"
        task._looks_like_in_combat = Mock(return_value=False)
        ticks = [0.0]
        task.nav.sleep.side_effect = lambda sec: ticks.__setitem__(0, ticks[0] + sec)
        with patch("nmd3.tasks.region_hangup.time.monotonic", side_effect=lambda: ticks[0]), \
             patch("nmd3.tasks.region_hangup.BossRoomHelper") as helper:
            helper.check_abort_reason.return_value = None
            helper.is_loading_screen.return_value = False
            helper.is_team_room.return_value = False
            result = task._ready_and_fight_room("家族BOSS", {"room_wait_timeout_sec":25})
            self.assertEqual(result[0], "unsettled")
            helper.ensure_ready.assert_not_called()
            helper.clear_post_battle_and_exit.assert_not_called()
            ticks[0] = 0.0
            task.nav.detect_page.return_value = "unknown"
            task.nav.vision.read_text_concat.return_value = "0%"
            helper.is_loading_screen.return_value = True
            result = task._ready_and_fight_room("家族BOSS", {"room_wait_timeout_sec":25})
            self.assertEqual(result[0], "unsettled")
            self.assertGreaterEqual(ticks[0], 240)
            self.assertLess(ticks[0], 245)
            helper.clear_post_battle_and_exit.assert_not_called()


    def test_patrol_reward_currency_and_purchase_are_distinct(self):
        from nmd3.tasks.cabin_patrol import BeastPatrolTask
        for txt in ("通灵兽巡逻奖励 勾玉 龙玉 充值", "购买记录 奖励 勾玉", "奖励不足以领取说明"):
            self.assertFalse(BeastPatrolTask._patrol_payment_request(txt), txt)
        for txt in ("是否购买兽粮", "确认购买 30勾玉", "兽粮不足", "龙玉不足"):
            self.assertTrue(BeastPatrolTask._patrol_payment_request(txt), txt)

    def test_region_payment_preempts_cap_and_no_blind_confirm(self):
        task = RegionHangupTask.__new__(RegionHangupTask)
        task.cfg = {}
        task.nav = Mock()
        task.nav.adb.screencap_fast.return_value = np.zeros((720, 1280, 3), np.uint8)
        task.nav.vision.read_text_zones.return_value = ""
        task.nav.vision.read_text_concat.return_value = "今日奖励次数已用完 是否购买次数 30勾玉"
        task.nav.detect_page.return_value = "unknown"
        task.nav.tap_text.return_value = False
        with patch("nmd3.tasks.region_hangup.BossRoomHelper") as helper:
            helper.check_abort_reason.return_value = "cap_reached"
            self.assertEqual(task._ready_and_fight_room("家族BOSS", {})[0], "unsettled")
            helper.ensure_ready.assert_not_called()
            helper.check_abort_reason.assert_not_called()
            task.nav.tap.assert_not_called()
            task.nav.tap_text.assert_called_once()
            self.assertEqual(task.nav.tap_text.call_args.args[0], ["取消", "关闭"])


if __name__ == "__main__":
    unittest.main()
