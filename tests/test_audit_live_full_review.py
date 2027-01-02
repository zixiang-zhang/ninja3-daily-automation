"""Regression tests for full-codebase + live-emulator audit fixes (2026-12-29)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from nmd3.core.adb_client import AdbClient, EmulatorInstance
from nmd3.core.config import DEFAULT_CONFIG
from nmd3.core.doctor import run_doctor
from nmd3.core.gift_codes import GiftCodeLedger, fetch_custom_url_codes
from nmd3.core.history import HistoryStore
from nmd3.core.instance_lock import InstanceLock
from nmd3.core.navigator import GameNavigator, KickedOfflineError
from nmd3.core.route import parse_delay_route_text
from nmd3.core.runner import DailyRunner
from nmd3.core.vision import TextBox, VisionEngine, WinOcrBackend
from nmd3.tasks.base import TaskResult
from nmd3.tasks.basic_daily import DailySignInTask, FriendRiceBallTask, LimitedEventTask, RedDotSweepTask
from nmd3.tasks.clan import ClanDailyTask
from nmd3.tasks.region_hangup import RegionHangupTask, parse_solo_mode_target


class CoreSafetyAuditTests(unittest.TestCase):
    def test_dismiss_reward_popups_blocks_non_reward_yellow_confirm_and_branch_b_ocr_fail(self):
        nav = object.__new__(GameNavigator)
        nav._expected_pages = None
        nav.adb = Mock()
        nav.adb.screencap_fast.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        nav._is_home_fast = Mock(return_value=False)
        nav.tap = Mock()
        nav.tap_text = Mock(return_value=False)
        nav.vision = Mock()
        nav.vision.last_ocr_failed = False
        nav.vision.has_paid_currency.return_value = False
        # Branch A: yellow confirm button WITHOUT a reward title (e.g. leave/dissolve dialog) must NOT be tapped!
        nav.vision.match_template.return_value = (640, 650, 0.95)
        nav.vision.read_text_concat.side_effect = ["确认解散队伍", "解散队伍后将退出当前房间", "取消 确定"]
        self.assertEqual(nav.dismiss_reward_popups(1), 0)
        nav.tap.assert_not_called()

        # Branch B: reward title text present, but body OCR fails -> fail closed, NEVER tap 确定!
        nav.vision.match_template.return_value = None
        call_n = [0]
        def _read(_img, roi=None):
            call_n[0] += 1
            if call_n[0] == 1:
                nav.vision.last_ocr_failed = False
                return ""
            if call_n[0] == 2:
                nav.vision.last_ocr_failed = False
                return "恭喜获得"
            nav.vision.last_ocr_failed = True
            return ""
        nav.vision.read_text_concat.side_effect = _read
        self.assertEqual(nav.dismiss_reward_popups(1), 0)
        nav.tap.assert_not_called()

    def test_win_ocr_error_json_fails_closed(self):
        backend = WinOcrBackend()
        fake_proc = Mock()
        fake_proc.poll.return_value = None
        fake_proc.stdin = Mock()
        fake_proc.stdout = Mock()
        backend._proc = fake_proc
        backend._ensure_worker = Mock(return_value=fake_proc)
        backend._readline_timeout = Mock(return_value='{"error":"ocr_failed"}\n')
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        out = backend.recognize(img)
        self.assertEqual(out, [])
        self.assertTrue(backend.last_failed)

    def test_vision_ocr_slice_overlap_list_roi_and_dedup(self):
        v = VisionEngine()
        fake_backend = Mock()
        fake_backend.backend_name = "rapidocr"
        fake_backend.last_failed = False
        # Wide box crossing left edge of ROI (550, 500, 780, 560) with >40% overlap
        wide = TextBox("¥30购买", 0.95, 510, 515, 760, 550)
        fake_backend.recognize.return_value = [wide]
        v._ocr_backend = fake_backend
        img = np.full((720, 1280, 3), 128, dtype=np.uint8)
        # Warm full-frame cache
        self.assertEqual(len(v.ocr(img, roi=None)), 1)
        # List ROI must not raise TypeError and must match overlapping wide box!
        got = v.ocr(img, roi=[550, 500, 780, 560])
        self.assertEqual([b.text for b in got], ["¥30购买"])
        # Overlapping multi-ROI must deduplicate
        multi = v.ocr_multi_roi(img, [(500, 500, 780, 560), (540, 505, 770, 555)])
        self.assertEqual(len(multi), 1)

    def test_undimmed_chat_drawer_skips_fake_kicked_offline(self):
        nav = object.__new__(GameNavigator)
        nav.adb = Mock()
        nav.strict_no_rmb = True
        nav._is_home_fast = Mock(return_value=False)
        nav.handle_invite_overlay = Mock(side_effect=lambda im, **kw: (False, im))
        nav.vision = Mock()
        nav.vision.match_template.return_value = None
        nav.vision.read_text_concat.side_effect = lambda im, roi=None: (
            "私聊 家族 竞技场 福建省" if roi == nav.TOP_ZONE_ROI else "玩家A: 我刚被顶号了 确定"
        )
        nav.vision.read_text_zones.return_value = "私聊 家族 确定"
        # Live-calibrated bright beige chat pane (~209) -> NO modal open -> must NOT raise KickedOfflineError!
        bright = np.full((720, 1280, 3), 210, dtype=np.uint8)
        nav.vision.mean_brightness.return_value = 209.0
        with patch("nmd3.core.navigator.handle_arena_rank_rise", return_value=None):
            res = nav._handle_global_popups_inner(bright)
        self.assertIs(res, bright)

        # Dimmed modal over Chat (brightness ~90) -> REAL kicked modal MUST still raise KickedOfflineError!
        nav.vision.mean_brightness.return_value = 90.0
        with patch("nmd3.core.navigator.handle_arena_rank_rise", return_value=None):
            with self.assertRaises(KickedOfflineError):
                nav._handle_global_popups_inner(bright)

    def test_adb_pinned_index_never_falls_back_and_non_ldplayer_returns_none(self):
        inst = SimpleNamespace(index=0, name="LD0", running=True, port=5555, width=1280, height=720)
        client = AdbClient({"instance_index": 2, "auto_launch_emulator": True, "ldplayer_dir": ""})
        client.list_instances = Mock(return_value=[inst])
        with self.assertRaises(RuntimeError):
            client.connect()

        client2 = AdbClient({"instance_index": -1, "adb_serial": "127.0.0.1:16384"})
        client2.ldconsole_path = __file__  # exists on disk
        client2.list_instances = Mock(return_value=[inst])
        self.assertIsNone(client2._resolve_ld_instance_index())

    def test_history_and_gift_codes_oserror_safe_and_url_spoof_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            h = HistoryStore(base)
            h.json_path.write_text('[{"mode": "ok"}]', encoding="utf-8")
            with patch.object(Path, "read_text", side_effect=PermissionError("locked")):
                self.assertEqual(h.load_all(), [])
            # Healthy file MUST NOT be moved to .corrupt!
            self.assertTrue(h.json_path.exists())
            self.assertEqual(list(base.glob("history.corrupt.*")), [])

            ledger = GiftCodeLedger(base / "redeemed_codes.json")
            ledger.path.write_text('{"version":1,"codes":{"ABC":{"status":"ok"}}}', encoding="utf-8")
            with patch.object(Path, "read_text", side_effect=PermissionError("locked")):
                ledger.load()
            self.assertTrue(ledger.path.exists())
            self.assertFalse(ledger.path.with_suffix(".json.bak").exists())

        self.assertEqual(fetch_custom_url_codes("http://localhost.evil.com/codes.txt"), [])

    def test_doctor_checks_real_instance_lock_filename(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "assets" / "templates").mkdir(parents=True)
            InstanceLock(base).path.write_text("1234", encoding="utf-8")
            res = run_doctor(DEFAULT_CONFIG, base)
            lock_chk = next(c for c in res["checks"] if "实例锁" in c["name"])
            self.assertIn("存在锁文件", lock_chk["detail"])

    def test_delay_route_parser_does_not_match_1char_alias_inside_words(self):
        # 'press' contains 's', 'tap' does not -> word-boundary guard ensures 'press' isn't misread as 's' (slide)!
        acts = parse_delay_route_text("delay 500 press 1090 622\n1.20 s\n")
        self.assertEqual(len(acts), 2)
        self.assertEqual((acts[0].x, acts[0].y), (1090, 622))
        self.assertEqual((acts[1].x, acts[1].y), (190, 622))


class LiveAuditTaskFixesTests(unittest.TestCase):
    def test_friend_rice_ball_daily_send_cap_toast_returns_ok_immediately(self):
        nav = Mock()
        nav.goto_home_entry.return_value = True
        nav.detect_page.return_value = "friends"
        nav.capture.return_value = "friends_img"
        nav.adb.screencap_fast.return_value = "toast_img"
        nav.vision.has_orange_send_arrow.return_value = True
        nav.vision.read_text_concat.side_effect = lambda im, roi=None: (
            "每日最多赠送15个饭团" if im == "toast_img" else ""
        )
        cfg = {"daily": {"friend_rice_ball": False, "friend_list_extra_send": True}}
        res = FriendRiceBallTask(nav, cfg).run()
        self.assertEqual(res.status, "ok")
        self.assertIn("已达每日赠送上限", res.summary)
        # Stopped after the 1st row's cap toast; never tapped rows 2..5!
        nav.tap.assert_called_once()
        nav.swipe.assert_not_called()

    def test_daily_signin_day25_never_taps_nonexistent_day26(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        nav = Mock()
        nav.goto_home_entry.return_value = True
        nav.detect_page.return_value = "activity"
        nav.capture.return_value = frame
        nav.tap_text.return_value = False
        nav.return_home.return_value = True
        nav.vision.read_text_concat.side_effect = lambda im, roi=None: "本月累计签到 25 次" if roi == (540, 215, 930, 280) else ""
        nav.vision.find_text.return_value = None
        res = DailySignInTask(nav, {}).run()
        self.assertEqual(res.status, "partial")
        self.assertIn("绝不盲点第26天", res.summary)
        # Only close-X tap (1235, 45); never tapped a card coordinate!
        self.assertTrue(all(c.args[:2] == (1235, 45) for c in nav.tap.call_args_list))

    def test_detect_page_scrolled_limited_event_wudao_and_maotai_tabs(self):
        nav = object.__new__(GameNavigator)
        nav.vision = Mock()
        nav.vision.match_template.return_value = None
        nav.vision.has_text.return_value = False
        nav.vision.ocr_multi_roi.return_value = []
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        for sample in (
            "武道大会 【活动时间】2026年12月28日-2027年1月7日 参加天枢组武道大会 已领取",
            "雪原剑客行 【活动时间】2026年12月10日-2027年1月14日 不为人知的忍界秘闻",
            "猫太酬宾礼 【活动时间】2026年12月10日-2027年1月6日 每日限购1个礼包",
        ):
            nav.vision.read_text_zones.return_value = sample
            nav.vision.read_text_concat.return_value = sample
            self.assertEqual(nav.detect_page(img), "limited_event", sample)

    def test_red_dot_sweep_cap_reached_via_3_fails_stays_verified(self):
        nav = Mock()
        nav.goto_home_entry.return_value = True
        nav.detect_page.return_value = "chat"
        nav.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        nav.tap_text.return_value = True
        nav.return_home.return_value = True
        task = RedDotSweepTask(nav, {"daily": {"red_dot_sweep": True}})
        task._claim_pouches_in_current_chat = Mock(return_value=(0, False, True))
        task._sweep_visible_unread = Mock(return_value=(0, 3, True, 3, np.zeros((720, 1280, 3), dtype=np.uint8)))
        task._has_private_tab_unread = Mock(return_value=False)
        task._sweep_clan_chat_opportunistic = Mock(return_value=([], []))
        res = task.run()
        self.assertEqual(res.status, "ok")
        self.assertIn("私聊领取状态已核验", res.summary)

    def test_runner_pending_rice_ball_cleared_when_partial_without_rice_retry(self):
        runner = object.__new__(DailyRunner)
        runner._pending_rice_ball_ids = ["arena_daily"]
        runner._pending_daily_retry_ids = []
        cls = SimpleNamespace(task_id="arena_daily", idempotent=True)
        res = TaskResult("竞技场", "partial", "非饭团原因未核验", needs_rice_ball_retry=False)
        runner._remember_safe_daily_retry(cls, res)
        self.assertNotIn("arena_daily", runner._pending_rice_ball_ids)

    def test_region_hangup_floor_regex_and_solo_only_categories(self):
        self.assertEqual(parse_solo_mode_target("打10层每日"), 10)
        self.assertEqual(parse_solo_mode_target("打30局"), 30)
        cats = RegionHangupTask._collect_enabled_categories({
            "seasonal_events": {"镜界百器": True},
            "seasonal_configs": {"镜界百器": {"enabled": True, "solo_mode_enabled": True, "multi_mode_enabled": False}},
        })
        self.assertEqual(cats, {"event:镜界百器单人"})

    def test_clan_war_submit_score_without_fight_returns_failed(self):
        nav = Mock()
        nav.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        nav.vision.read_text_zones.return_value = "团队战 提交成绩 成绩总和"
        nav.vision.read_text_concat.return_value = "团队战 提交成绩 成绩总和"
        nav.vision.ocr.return_value = []
        task = ClanDailyTask(nav, {})
        task._capture_clan_war_clean = Mock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
        task.combat = SimpleNamespace(_looks_like_active_combat_hud=lambda _i: False)
        self.assertEqual(task._handle_team_battle_inside(), "failed")

    def test_limited_event_checkpoint_requires_cum_recharge_when_enabled(self):
        task = LimitedEventTask(Mock(), {"daily": {"cum_recharge_daily": True, "limited_event_claim": True}})
        self.assertFalse(task._checkpoint_can_skip({"summary": "顶部武道大会:天枢已领取；限时活动巡检领取 0 项"}))
        self.assertFalse(task._checkpoint_can_skip({"summary": "累充页今日无可领免费奖励；顶部武道大会:天枢已领取"}))
        self.assertTrue(task._checkpoint_can_skip({"summary": "累充每日免费奖励今日已领取；顶部武道大会:天枢已领取"}))

    def test_settings_screen_not_closed_as_login_ad(self):
        nav = object.__new__(GameNavigator)
        nav.adb = Mock()
        nav.strict_no_rmb = True
        nav._is_home_fast = Mock(return_value=False)
        nav.handle_invite_overlay = Mock(side_effect=lambda im, **kw: (False, im))
        nav._find_close_x = Mock(return_value=(1169, 86))
        nav.tap = Mock()
        nav.tap_text = Mock(return_value=False)
        nav.vision = Mock()
        nav.vision.match_template.return_value = None
        nav.vision.read_text_concat.return_value = "兑换码 切换账号"
        nav.vision.read_text_zones.return_value = "兑换码 切换账号"
        nav.vision.mean_brightness.return_value = 180.0
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch("nmd3.core.navigator.handle_arena_rank_rise", return_value=None):
            out = nav._handle_global_popups_inner(img)
        self.assertIs(out, img)
        nav.tap.assert_not_called()

    def test_daily_signin_verified_already_signed_via_gold_check_and_no_glow(self):
        import cv2
        from nmd3.core.vision import TextBox
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Draw real gold checkmark circle + dark tick on Day 2 card lower-right (box cx=558, cy=311)
        cv2.circle(frame, (635, 486), 15, (0, 220, 255), -1)
        cv2.line(frame, (627, 486), (633, 492), (0, 0, 0), 4)
        cv2.line(frame, (633, 492), (643, 478), (0, 0, 0), 4)
        nav = Mock()
        nav.goto_home_entry.return_value = True
        nav.detect_page.return_value = "activity"
        nav.capture.return_value = frame
        nav.tap_text.return_value = False
        nav.return_home.return_value = True
        nav.vision.read_text_concat.side_effect = lambda im, roi=None: "本月累计签到 2 次" if roi == (540, 215, 930, 280) else ""
        def _find(im, kw, roi=None):
            if kw == "第3天":
                return TextBox("第3天", 0.99, 730, 298, 784, 324)
            if kw == "第2天":
                return TextBox("第2天", 0.99, 530, 298, 586, 324)
            return None
        nav.vision.find_text.side_effect = _find
        res = DailySignInTask(nav, {}).run()
        self.assertEqual(res.status, "ok")
        self.assertIn("今日已签到", res.summary)

    def test_cabin_auto_heals_missing_portrait_while_locked_ninja_running(self):
        import tempfile
        from pathlib import Path
        from nmd3.tasks.cabin_patrol import NinjaCabinTrainingTask
        rng = np.random.default_rng(42)
        frame = rng.integers(30, 220, size=(720, 1280, 3), dtype=np.uint8)
        nav = Mock()
        nav.goto_home_entry.return_value = True
        nav.capture.return_value = frame
        nav.return_home.return_value = True
        nav.vision.read_text_concat.return_value = ""
        task = NinjaCabinTrainingTask(nav, {"daily": {"ninja_cabin_training": True, "ninja_cabin_training_target": "风铭·戌时"}})
        with tempfile.TemporaryDirectory() as td:
            png_p = Path(td) / "cabin_last_ninja.png"
            json_p = Path(td) / "cabin_last_ninja.json"
            json_p.write_text('{"fragment_name": "风铭·戌时碎片"}', encoding="utf-8")
            with (
                patch.object(task, "_memory_paths", return_value=(png_p, json_p)),
                patch.object(task, "read_cabin_training_status", return_value=(True, False, "9小时20分")),
            ):
                res = task.run()
            self.assertEqual(res.status, "ok")
            self.assertTrue(png_p.exists())
            self.assertIn("修炼进行中", res.summary)

    def test_arena_weekly_settle_modals_and_lockout_detection(self):
        import cv2
        from nmd3.core.navigator import (
            arena_settlement_lockout_text,
            arena_weekly_settle_layout,
            arena_weekly_settle_text,
            handle_arena_weekly_settle,
        )
        from nmd3.core.vision import TextBox
        from nmd3.tasks.duel_arena import ArenaDailyTask

        # Text classification: match weekly settle & lockout, never normal lobby countdown or paid popups
        self.assertTrue(arena_weekly_settle_text("上次成绩 黄金组 高阶 确定"))
        self.assertTrue(arena_weekly_settle_text("奖杯结算 -21 黄金组高阶 第36名 确定"))
        self.assertFalse(arena_weekly_settle_text("距离奖杯结算 01小时49分"))
        self.assertFalse(arena_weekly_settle_text("上次成绩 消耗100勾玉 确定"))

        self.assertTrue(arena_settlement_lockout_text("排位结算中，请稍候"))
        self.assertTrue(arena_settlement_lockout_text("竞技场已封榜，暂时无法进入"))
        self.assertTrue(arena_settlement_lockout_text("奖杯结算中"))
        self.assertFalse(arena_settlement_lockout_text("距离奖杯结算 01小时49分"))

        # Visual layout + safe Confirm tap on synthetic Modal 1 ('上次成绩') and Modal 2 ('奖杯结算')
        m1 = np.zeros((720, 1280, 3), dtype=np.uint8)
        m1[642:695, 530:750] = (0, 210, 255)  # yellow confirm button at y=669
        self.assertTrue(arena_weekly_settle_layout(m1))
        nav = Mock()
        nav.vision.read_text_concat.side_effect = lambda im, roi=None: "上次成绩 黄金组 高阶" if roi == (150, 30, 1100, 155) else "确定"
        nav.vision.find_text.return_value = TextBox("确定", 0.99, 600, 647, 680, 691)
        nav.vision.has_paid_currency.return_value = False
        self.assertTrue(handle_arena_weekly_settle(nav, m1))
        nav.tap.assert_called_once_with(640, 669, wait=1.4, check_drift=False)

        m2 = np.zeros((720, 1280, 3), dtype=np.uint8)
        m2[592:645, 540:740] = (0, 210, 255)  # yellow confirm button at y=619
        self.assertTrue(arena_weekly_settle_layout(m2))
        nav2 = Mock()
        nav2.vision.read_text_concat.side_effect = lambda im, roi=None: "奖杯结算 -21 黄金组高阶 第36名" if roi == (280, 190, 1000, 475) else ""
        nav2.vision.find_text.return_value = TextBox("确定", 0.99, 600, 597, 680, 641)
        nav2.vision.has_paid_currency.return_value = False
        self.assertTrue(handle_arena_weekly_settle(nav2, m2))
        nav2.tap.assert_called_once_with(640, 619, wait=1.4, check_drift=False)

        # run_single_arena_match stops cleanly with 'settlement_lockout' on freeze bar
        nav3 = Mock()
        nav3.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        nav3.vision.read_text_concat.return_value = "排位结算中 00:12:30"
        out = ArenaDailyTask.run_single_arena_match(nav3, Mock(), {}, "经典模式", "test")
        self.assertEqual(out, "settlement_lockout")
        nav3.tap.assert_not_called()

    def test_renshu_qiwen_generic_future_weapon_lore_bottom_tab(self):
        from nmd3.core.vision import TextBox
        # Future version event with brand-new weapon lore title (not '雪原剑客行')
        self.assertTrue(LimitedEventTask._is_weapon_lore_page("不为人知的忍书奇闻，将带来惊喜的礼物。前往获取"))
        self.assertTrue(LimitedEventTask._is_weapon_lore_page("全新武器 雷刃传说 前往获取"))
        nav = Mock()
        nav.goto_home_entry.return_value = True
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        nav.capture.return_value = frame
        nav.return_home.return_value = True
        nav.is_home.return_value = False
        nav.detect_page.return_value = "limited_event"
        nav.vision.find_text.return_value = None
        nav.vision.screen_diff.return_value = 0.0
        nav.vision.ocr.return_value = [
            TextBox("猫太酬宾礼", 0.99, 60, 230, 190, 265),
            TextBox("雷刃幻影录", 0.99, 60, 430, 190, 465),  # Future-version lore NOT at the very bottom!
            TextBox("问卷调查", 0.99, 60, 630, 190, 665),    # Unrelated non-lore tab sitting below it!
        ]
        # Bottommost tab ('问卷调查') is NOT a lore page -> must probe next tab up ('雷刃幻影录') and find it!
        nav.vision.find_text.side_effect = lambda im, kws, roi=None: (
            TextBox("雷刃幻影录", 0.99, 60, 430, 190, 465) if isinstance(kws, list) and "雷刃幻影录" in kws else None
        )
        tapped_ys = []
        def _record_tap(x, y, **kw):
            tapped_ys.append(y)
        nav.tap.side_effect = _record_tap
        def _read_txt(im, roi=None):
            if tapped_ys and tapped_ys[-1] == 447:
                return "不为人知的忍界秘闻，将带来惊喜的礼物。 前往获取 幻化"
            return "参与问卷调研赢取奖励"
        nav.vision.read_text_concat.side_effect = _read_txt
        task = LimitedEventTask(nav, {"daily": {"cum_recharge_daily": False, "limited_event_claim": True, "maotai_daily_gift": False}})
        with (
            patch.object(task, "_recover_top_payment_overlay", return_value=("clean", frame)),
            patch.object(task, "_read_weapon_lore_rows", return_value=[(800, 310, "一", True), (800, 370, "二", True), (800, 430, "三", True), (800, 490, "四", True)]),
            patch.object(task, "_weapon_lore_complete", return_value=True),
            patch.object(task, "claim_wudao_top_in_hub", return_value=("absent", "顶部武道大会活动页签未出现", 0)),
        ):
            res = task.run()
        self.assertEqual(res.status, "ok")
        self.assertIn("忍书奇闻(雷刃幻影录)4章已核验", res.summary)
        self.assertIn(447, tapped_ys)

    def test_recheck_skips_completed_friends_cap_and_settled_arena_checkpoint(self):
        import tempfile
        from pathlib import Path
        from nmd3.core.resilience import CheckpointStore
        from nmd3.tasks.basic_daily import FriendRiceBallTask
        from nmd3.tasks.duel_arena import ArenaDailyTask

        with tempfile.TemporaryDirectory() as td:
            cp_path = Path(td) / "checkpoint.json"
            cp = CheckpointStore(cp_path)
            cfg = {"safety": {"checkpoint_path": str(cp_path)}}
            nav = Mock()
            nav.is_home.return_value = True
            nav.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
            day = FriendRiceBallTask(nav, cfg)._game_day()
            cp.mark_completed(
                "friend_rice_ball",
                summary="饭团今日已领取: 15/15；已点全部回赠(已达每日赠送上限)；列表补送: 0人(已达每日赠送上限)",
                day=day,
            )
            cp.mark_completed(
                "arena_daily",
                summary="排行榜奖励今日已领(已核验)；今日问答已核验全部答完；竞技场周常挑战已全完成(3/3)",
                day=day,
            )
            cp.mark_completed(
                "_scheduled_arena_rank_reward",
                summary="排行榜奖励今日已领(已核验)",
                day=day,
            )

            runner = DailyRunner.__new__(DailyRunner)
            runner.nav, runner.vision, runner.cfg = nav, Mock(), cfg
            runner.vision.has_red_dot.return_value = True
            runner._is_task_preskipped = Mock(return_value=False)
            runner._notify = Mock()
            runner._active_result_slots = {
                "friend_rice_ball": ([TaskResult("好友饭团回赠与领取", "skipped", "今日已完成(checkpoint 2027-01-03T00:30:01+08:00)，断点续做跳过")], 0),
                "arena_daily": ([TaskResult("竞技场一站式", "skipped", "今日已完成(checkpoint 2027-01-02T23:56:08+08:00)，断点续做跳过")], 0),
            }
            with (
                patch.object(FriendRiceBallTask, "execute") as friends_exec,
                patch.object(ArenaDailyTask, "recheck_daily_rewards") as arena_recheck,
            ):
                runner._recheck_daily_rewards()
            friends_exec.assert_not_called()
            arena_recheck.assert_not_called()


if __name__ == "__main__":
    unittest.main()
