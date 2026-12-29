"""12/28 audit: simulate actual page evidence without launching game or paying."""
import unittest
from datetime import date, datetime, timezone, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nmd3.core.vision import TextBox
from nmd3.tasks.assembly import BountyDailyTask, WorkshopDailyTask, SnowRealmEventTask
from nmd3.tasks.clan import ClanDailyTask
from nmd3.tasks.village_trial import VillageTrialTask


def _nav():
    return SimpleNamespace(
        vision=Mock(), strict_no_jade=True, adb=Mock(),
        capture=Mock(return_value="frame"), tap=Mock(), tap_text=Mock(return_value=True), return_home=Mock(return_value=True),
        save_shot=Mock(), close_verified_recharge_page=Mock(return_value=True),
        exit_to_hub_or_home=Mock(return_value=True), enter_or_reuse_hub=Mock(return_value=True),
        is_home=Mock(return_value=False), detect_page=Mock(return_value="village_trial"),
        set_expected_pages=Mock(), dismiss_reward_popups=Mock(), swipe=Mock(), sleep=Mock(),
        note_task_progress=Mock(return_value=True), check_control=Mock(),
    )


class VillageAuditTests(unittest.TestCase):
    def test_recoverable_home_shortage_protects_cabin_and_never_enters(self):
        nav = _nav()
        nav.is_home.return_value = True
        nav.vision.read_rice_balls.return_value = 9
        task = VillageTrialTask(nav, {"daily":{"ninja_cabin_training":True}})
        self.assertEqual(task.required_sweep_balance(), 10)
        result = task.run()
        self.assertEqual(result.status, "partial")
        self.assertTrue(result.needs_rice_ball_retry)
        self.assertIn("预留5饭团给小屋", result.summary)
        nav.enter_or_reuse_hub.assert_not_called()
        nav.tap.assert_not_called()

    def test_cabin_disabled_requires_only_five(self):
        nav = _nav()
        nav.is_home.return_value = True
        nav.vision.read_rice_balls.return_value = 5
        nav.enter_or_reuse_hub.return_value = False
        task = VillageTrialTask(nav, {"daily":{"ninja_cabin_training":False}})
        self.assertEqual(task.required_sweep_balance(), 5)
        result = task.run()
        nav.enter_or_reuse_hub.assert_called_once()
        self.assertEqual(result.status, "error")  # mocked unavailable hub, not low rice
        self.assertFalse(result.needs_rice_ball_retry)

    def _sweep_case(self, before, after, rem_before, rem_after, text="恭喜获得", jade=False):
        nav = _nav()
        nav.vision.read_text_concat.return_value = text
        nav.vision.has_jade_icon.return_value = jade
        task = VillageTrialTask(nav, {"daily":{"ninja_cabin_training":True,"village_trial":{"resource_priority":["忍币", "锤子"]}}})
        task._read_rice_balls = Mock(side_effect=[before,before,before,after])
        task._find_visible_cards = Mock(return_value=[(900,800,1000,.95)])
        task._read_card_remaining = Mock(return_value=rem_before)
        task._read_card_floor_name = Mock(return_value="第43关")
        task._find_sweep_button_xy = Mock(return_value=(879,649))
        task._read_selected_remaining = Mock(side_effect=[rem_before,rem_after])
        with patch("nmd3.tasks.assembly.find_and_tap_assembly_card",return_value="frame"):
            result = task.run()
        sweep_taps = [c for c in nav.tap.call_args_list if c.args[:2] == (879,649)]
        return result, sweep_taps, nav

    def test_green_trial_resource_or_generic_purchase_label_not_payment(self):
        result,taps,nav = self._sweep_case(10,5,2,1,text="忍村试炼 随机纹石 购买 勾玉",jade=True)
        self.assertEqual(len(taps),1)
        self.assertIn("第43关(忍币)×1",result.summary)
        nav.tap_text.assert_not_called()

    def test_actual_paid_sweep_request_stops_without_confirm_or_retry(self):
        result,taps,nav = self._sweep_case(10,5,2,1,text="是否消耗30勾玉 确认购买")
        self.assertEqual(len(taps),1)
        self.assertEqual(result.status,"partial")
        self.assertFalse(result.needs_rice_ball_retry)
        self.assertIn("未授权付费提示",result.summary)
        nav.dismiss_reward_popups.assert_not_called()
        nav.tap_text.assert_called_once()
        self.assertEqual(nav.tap_text.call_args.args[0],["取消","关闭","返回"])
        self.assertTrue(nav.tap_text.call_args.kwargs["exact"])

    def test_reserve_checked_after_real_sweep(self):
        result, taps, nav = self._sweep_case(10,5,2,1)
        self.assertEqual(len(taps),1)
        self.assertEqual(result.status,"partial")
        self.assertTrue(result.needs_rice_ball_retry)
        self.assertIn("第43关(忍币)×1",result.summary)
        self.assertIn("预留5饭团给小屋",result.summary)
        nav.note_task_progress.assert_called_once()

    def test_debit_does_not_prove_sweep_and_no_second_resource_clicked(self):
        result, taps, nav = self._sweep_case(15,10,2,2)
        self.assertEqual(len(taps),1)
        self.assertEqual(result.status,"partial")
        self.assertFalse(result.needs_rice_ball_retry)
        self.assertNotIn("×1",result.summary)
        self.assertIn("剩余次数未核验减少",result.summary)
        nav.note_task_progress.assert_not_called()

    def test_unknown_rice_refuses_sweep(self):
        nav = _nav()
        task = VillageTrialTask(nav,{"daily":{"ninja_cabin_training":True}})
        task._read_rice_balls = Mock(side_effect=[10,None])
        with patch("nmd3.tasks.assembly.find_and_tap_assembly_card", return_value="frame"):
            result=task.run()
        self.assertEqual(result.status,"partial")
        self.assertIn("真实饭团余额未核验",result.summary)
        nav.tap.assert_not_called()


class ClanAssemblyAuditTests(unittest.TestCase):
    def _pray_task(self, text, jade, paid_count=0, want_free=True):
        nav = _nav()
        nav.vision.read_text_concat.return_value = text
        nav.vision.read_text_zones.return_value = text
        nav.vision.has_jade_icon.return_value = jade
        task = ClanDailyTask(nav,{"clan":{"pray_jade_count":paid_count,"pray_free":want_free}})
        task._dismiss_stray_profile=Mock(return_value=False)
        task._safe_back_to_clan_hall=Mock()
        return task,nav

    def test_pray_paid_legacy_count_cannot_override_strict_guard(self):
        task,nav=self._pray_task("家族祈福 今日已祈福次数：1/5 30 祈福",True,paid_count=4)
        msg=task._do_clan_pray()
        self.assertIn("已完成",msg)
        self.assertIn("严格零勾玉",msg)
        self.assertEqual(nav.tap.call_count,1)  # navigation to prayer screen only

    def test_pray_unknown_count_and_jade_is_not_completed(self):
        task,nav=self._pray_task("家族祈福 30 祈福",True)
        msg=task._do_clan_pray()
        self.assertIn("未能核验",msg)
        self.assertNotIn("已完成",msg)
        self.assertEqual(nav.tap.call_count,1)

    def test_actual_pray_count_increments_before_success(self):
        task,nav=self._pray_task("家族祈福",False)
        nav.vision.read_text_zones.return_value="家族祈福"
        nav.vision.read_text_concat.side_effect=["今日已祈福次数:0/5 免费祈福","今日已祈福次数:1/5 30 祈福"]
        nav.vision.find_text.return_value=SimpleNamespace(text="免费祈福",cx=305,cy=650)
        nav.vision.is_safe_non_jade_roi.return_value=True
        msg=task._do_clan_pray()
        self.assertIn("免费祈福已完成(已核验)",msg)
        self.assertEqual(nav.tap.call_count,2)
        nav.note_task_progress.assert_called_once()

    def test_pray_no_safe_text_button_never_blind_taps(self):
        task,nav=self._pray_task("家族祈福 今日已祈福次数:0/5 免费祈福",False)
        nav.vision.find_text.return_value=None
        msg=task._do_clan_pray()
        self.assertIn("按钮未核验",msg)
        self.assertEqual(nav.tap.call_count,1)

    def test_clan_war_lobby_with_commerce_labels_continues_real_battle_flow(self):
        nav=_nav(); task=ClanDailyTask(nav,{})
        task.combat=SimpleNamespace(_looks_like_active_combat_hud=lambda img:False)
        frame=np.zeros((720,1280,3),dtype=np.uint8)
        task._capture_clan_war_clean=Mock(return_value=frame)
        frames=[
            "胜方将获得5积分 团队战 剩余可参战时间55秒 加入战斗 充值 购买 勾玉",
            "挑战结束 本局贡献120个 点击任意位置继续 获得勾玉",
            "胜方将获得5积分 团队战 成绩总和 再次挑战",
            "本场积分 团队战 查看战报 先锋战1",
        ]
        nav.vision.read_text_zones.side_effect=frames
        nav.vision.ocr.return_value=[TextBox("加入战斗",.99,823,658,941,691)]
        nav.vision.is_safe_non_jade_roi.return_value=True
        self.assertEqual(task._handle_team_battle_inside(),"joined")
        self.assertIn((882,674),[c.args[:2] for c in nav.tap.call_args_list])
        self.assertIn((60,52),[c.args[:2] for c in nav.tap.call_args_list])
        nav.tap_text.assert_not_called()

    def test_clan_war_actual_charge_request_only_cancels(self):
        nav=_nav(); task=ClanDailyTask(nav,{})
        frame=np.zeros((720,1280,3),dtype=np.uint8)
        task._capture_clan_war_clean=Mock(return_value=frame)
        nav.vision.read_text_zones.return_value="是否消耗30勾玉 确认购买 取消"
        self.assertEqual(task._handle_team_battle_inside(),"unknown")
        nav.tap.assert_not_called()
        nav.tap_text.assert_called_once()
        self.assertEqual(nav.tap_text.call_args.args[0],["取消","关闭","返回"])
        self.assertTrue(nav.tap_text.call_args.kwargs["exact"])

    def test_clan_war_actual_recharge_shop_uses_verified_exit(self):
        nav=_nav();task=ClanDailyTask(nav,{})
        frame=np.zeros((720,1280,3),dtype=np.uint8)
        task._capture_clan_war_clean=Mock(return_value=frame)
        txt="龙玉充值 一个龙玉 一箱龙玉"
        nav.vision.read_text_zones.return_value=txt
        self.assertEqual(task._handle_team_battle_inside(),"unknown")
        nav.close_verified_recharge_page.assert_called_once()
        nav.tap.assert_not_called()
        nav.tap_text.assert_not_called()

    def test_abyss_window_is_beijing_not_host_japan(self):
        jst=timezone(timedelta(hours=9))
        self.assertFalse(ClanDailyTask._abyss_schedule_active(datetime(2027,1,1,20,59,tzinfo=jst)))
        self.assertTrue(ClanDailyTask._abyss_schedule_active(datetime(2027,1,1,21,0,tzinfo=jst)))
        self.assertTrue(ClanDailyTask._abyss_schedule_active(datetime(2027,1,1,21,59,tzinfo=jst)))
        self.assertFalse(ClanDailyTask._abyss_schedule_active(datetime(2027,1,1,22,0,tzinfo=jst)))
        self.assertFalse(ClanDailyTask._abyss_schedule_active(datetime(2027,1,2,21,0,tzinfo=jst)))

    def test_abyss_priority_disabled_or_off_window_never_enters(self):
        nav=_nav()
        task=ClanDailyTask(nav,{"clan":{"abyss_enabled":False}})
        task._do_abyss_friday=Mock()
        self.assertEqual(task.run_abyss_only().status,"skipped")
        task.cfg={"clan":{"abyss_enabled":True}}
        with patch.object(task,"_abyss_schedule_active",return_value=False):
            self.assertEqual(task.run_abyss_only().status,"skipped")
        task._do_abyss_friday.assert_not_called()
        nav.return_home.assert_not_called()

    def test_abyss_priority_requires_verified_settlement_and_home(self):
        nav=_nav()
        task=ClanDailyTask(nav,{"clan":{"abyss_enabled":True}})
        task._do_abyss_friday=Mock(return_value="深渊挑战完成 1 场（已结算）；深渊卡牌装配已关闭")
        with patch.object(task,"_abyss_schedule_active",return_value=True):
            self.assertEqual(task.run_abyss_only().status,"ok")
            nav.return_home.return_value=False
            self.assertEqual(task.run_abyss_only().status,"partial")
            nav.return_home.return_value=True
            task._do_abyss_friday.return_value="深渊未核验完成战斗（防卡房退出/无队伍/未结算）"
            self.assertEqual(task.run_abyss_only().status,"partial")
        self.assertFalse(getattr(nav,"_preempt_inhibited",False))

    def test_camp_game_day_delegates_to_shared_china_reset(self):
        task=BountyDailyTask(_nav(),{})
        with patch.object(task,"_game_day",return_value=date(2026,12,27)) as day:
            self.assertEqual(task._current_game_day(),"2026-12-27")
        day.assert_called_once_with()

    def test_quick_join_not_used_for_selected_grade_subset(self):
        self.assertFalse(BountyDailyTask._quick_join_matches_all_grades(["A","S","SS+"]))
        self.assertFalse(BountyDailyTask._quick_join_matches_all_grades(["D","C","A"]))
        self.assertTrue(BountyDailyTask._quick_join_matches_all_grades(["D","C","B","A"]))

    def test_daily_badges_match_only_selected_grade_in_mixed_board(self):
        task = BountyDailyTask(_nav(), {})
        hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
        points = [(404, 304), (780, 304), (1155, 501)]
        task._find_bounty_join_plus_buttons = Mock(return_value=points)
        # Synthetic dark outlines and lighter strokes at the badge offsets.
        for (x, y), hue in zip(points, [95, 34, 150]):
            badge = hsv[y-120:y-40, x-302:x-228]
            badge[10:68, 17:63] = (hue, 180, 90)
            badge[15:63, 22:58] = 0
            badge[25:50, 25:50] = (hue, 90, 215)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertEqual([task._daily_card_grade(img, *p) for p in points], ["B", "C", "A"])
        self.assertTrue(task._try_join_visible_card(img, ["A"]))
        task.nav.adb.tap.assert_called_once_with(1155, 501, jitter=2, delay_after=0.0)
        task.nav.vision.ocr.assert_not_called()
        task.nav.adb.tap.reset_mock()
        self.assertFalse(task._try_join_visible_card(img, ["D"]))
        self.assertFalse(task._try_join_visible_card(img, []))
        task.nav.adb.tap.assert_not_called()

    def test_daily_badge_ocr_requires_single_isolated_label(self):
        task = BountyDailyTask(_nav(), {})
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        for label, grade in [("D", "D"), ("A级", "A"), ("BOSS", None), ("2", None), ("AAA", None)]:
            task.nav.vision.ocr.return_value = [TextBox(label, .99, 119, 195, 166, 248)]
            self.assertEqual(task._daily_card_grade(img, 404, 304), grade)
        task.nav.vision.ocr.assert_called_with(img, roi=(102, 184, 176, 264), min_score=.90)

    def test_daily_quick_join_selects_checked_grade_and_aborts_on_unverified_filter(self):
        nav = _nav()
        task = BountyDailyTask(nav, {})
        nav.vision.read_text_zones.return_value = "创建队伍 快捷加入"
        task._is_daily_board = Mock(return_value=True)
        task._read_daily_remaining = Mock(return_value=3)
        # If ⚙ difficulty modal fails to verify 3 rounds in a row, MUST abort and NEVER tap 快捷加入!
        task._ensure_daily_difficulty = Mock(return_value=False)
        self.assertEqual(task._run_daily_bounties({"target_grades": ["A", "S", "SS+"]}), (0, 3))
        self.assertEqual(task._ensure_daily_difficulty.call_count, 3)
        task._ensure_daily_difficulty.assert_called_with("A", board_img=None)
        nav.adb.tap.assert_not_called()

    def test_daily_bounty_difficulty_modal_selection_and_quick_join(self):
        def _make_diff_modal(selected_grade: str) -> np.ndarray:
            hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
            for g, y in BountyDailyTask.DAILY_DIFFICULTY_ROW_Y.items():
                hsv[y - 16 : y + 16, 440:580] = (23, 160, 255) if g == selected_grade else (15, 182, 206)
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        self.assertEqual(BountyDailyTask._detect_selected_daily_difficulty(_make_diff_modal("A")), "A")
        self.assertEqual(BountyDailyTask._detect_selected_daily_difficulty(_make_diff_modal("D")), "D")

        board_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        board_img[640:690, 785:1210] = 220
        modal_b = _make_diff_modal("B")
        modal_a = _make_diff_modal("A")
        room_img = np.ones((720, 1280, 3), dtype=np.uint8) * 120

        state = {"screen": "board", "grade": "B", "taps": []}

        class _MockVis:
            def has_text(self, img, kws, roi=None):
                ks = kws if isinstance(kws, (list, tuple)) else [kws]
                if state["screen"] == "board":
                    return any(k in ("快捷加入", "创建队伍") for k in ks)
                if state["screen"] == "modal":
                    return any("选择每日悬赏难度" in k or "每日悬赏难度" in k for k in ks)
                return False

            def find_text(self, img, kws, roi=None):
                ks = kws if isinstance(kws, (list, tuple)) else [kws]
                if state["screen"] == "board":
                    if "创建队伍" in ks:
                        return TextBox("创建队伍", 0.99, 821, 652, 932, 685)
                    if "快捷加入" in ks:
                        return TextBox("快捷加入", 0.99, 1064, 650, 1173, 683)
                if state["screen"] == "modal" and "确定" in ks:
                    return TextBox("确定", 0.99, 611, 474, 667, 508)
                return None

            def read_text_concat(self, img, roi=None):
                return "等待房主 取消准备" if img is room_img else ""

        class _MockAdb:
            def screencap_fast(self):
                if state["screen"] == "board":
                    return board_img
                if state["screen"] == "modal":
                    return modal_a if state["grade"] == "A" else modal_b
                return room_img

            def tap(self, x, y, jitter=0, delay_after=0.0):
                state["taps"].append((x, y))
                if state["screen"] == "board" and 700 <= x <= 760 and 635 <= y <= 700:
                    state["screen"] = "modal"
                elif state["screen"] == "modal" and abs(y - 422) <= 20:
                    state["grade"] = "A"
                elif state["screen"] == "modal" and abs(y - 491) <= 25:
                    state["screen"] = "board"
                elif state["screen"] == "board" and x >= 1040 and y >= 620:
                    state["screen"] = "room"

        nav = SimpleNamespace(
            adb=_MockAdb(),
            vision=_MockVis(),
            sleep=lambda s: None,
            check_control=lambda: None,
        )
        task = BountyDailyTask(nav, {})
        got_room, status = task._try_quick_join_daily("A")
        self.assertEqual(status, "joined")
        self.assertIs(got_room, room_img)
        self.assertEqual(state["grade"], "A")
        # A later board visit must verify the grade again, even after a successful join.
        self.assertIsNone(task._verified_daily_grade)
        # Taps: 1) gear (733,668), 2) A row (636,422), 3) 确定 (639,491), 4) 快捷加入 (1118,666)
        self.assertEqual(len(state["taps"]), 4)
        self.assertEqual(state["taps"][-1], (1118, 666))

    def test_daily_board_rejects_dimmed_buttons_even_when_ocr_reads_quick_join(self):
        task = BountyDailyTask(_nav(), {})
        task.nav.vision.has_text.return_value = True
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[640:690, 785:1210] = 90
        self.assertFalse(task._is_daily_board(img))
        img[640:690, 785:1210] = 220
        self.assertTrue(task._is_daily_board(img))

    def test_grade_picker_disappears_after_row_tap_no_repeat_or_blind_close(self):
        task = BountyDailyTask(_nav(), {})
        task._verified_daily_grade = "A"
        task._is_daily_board = Mock(return_value=True)
        task._locate_daily_difficulty_gear_xy = Mock(return_value=(732, 667))
        task._fast_cap = Mock(side_effect=["modal", "home"])
        task._is_daily_difficulty_modal = Mock(side_effect=lambda img: img == "modal")
        task._detect_selected_daily_difficulty = Mock(return_value="A")
        self.assertFalse(task._ensure_daily_difficulty("B", board_img="board"))
        self.assertIsNone(task._verified_daily_grade)
        self.assertEqual([c.args for c in task.nav.adb.tap.call_args_list], [(732, 667), (636, 364)])

    def test_cached_grade_must_not_authorize_join_from_home(self):
        task = BountyDailyTask(_nav(), {})
        task._verified_daily_grade = "A"
        task._is_daily_board = Mock(return_value=False)
        task._is_daily_difficulty_modal = Mock(return_value=False)
        self.assertEqual(task._try_quick_join_daily("A", board_img="home"), (None, "filter_failed"))
        self.assertIsNone(task._verified_daily_grade)
        task.nav.adb.tap.assert_not_called()

    def test_quick_join_does_not_count_a_home_screen_or_fade_as_a_room(self):
        task = BountyDailyTask(_nav(), {})
        task._verified_daily_grade = "A"
        task._is_daily_board = Mock(side_effect=lambda img: img == "board")
        task.nav.vision.find_text.return_value = TextBox("快捷加入", .99, 1064, 650, 1173, 683)
        task._fast_cap = Mock(side_effect=["board", "fade", "home"])
        task._is_in_bounty_team_room = Mock(return_value=False)
        with patch("nmd3.tasks.assembly.time.time", side_effect=[100., 100.1, 100.2, 103.]):
            self.assertEqual(task._try_quick_join_daily("A", "board"), (None, "no_btn"))
        self.assertIsNone(task._verified_daily_grade)
        self.assertEqual(task.nav.adb.tap.call_count, 1)

    def test_create_room_failure_stops_without_quick_join_or_inviting(self):
        task = BountyDailyTask(_nav(), {})
        task.nav.vision.read_text_zones.return_value = "创建队伍"
        task.nav.tap_text = Mock(side_effect=[True] * 3)
        task._is_daily_board = Mock(return_value=True)
        task._read_daily_remaining = Mock(return_value=3)
        task._ensure_daily_difficulty = Mock(return_value=True)
        task._wait_for_daily_room = Mock(return_value=(None, "no_btn"))
        task._try_quick_join_daily = Mock()
        task._invite_clan_and_friends_in_room = Mock()
        cfg = {"target_grades": ["A"], "team_mode": "create_room"}
        self.assertEqual(task._run_daily_bounties(cfg), (0, 3))
        self.assertEqual(task._wait_for_daily_room.call_count, 3)
        task._try_quick_join_daily.assert_not_called()
        task._invite_clan_and_friends_in_room.assert_not_called()

    def test_missing_join_button_is_bounded_for_daily_and_helper(self):
        for helping in (False, True):
            with self.subTest(helping=helping):
                task = BountyDailyTask(_nav(), {})
                task.nav.vision.read_text_zones.return_value = "创建队伍"
                task._is_daily_board = Mock(return_value=True)
                task._read_daily_remaining = Mock(return_value=3)
                task._try_quick_join_daily = Mock(side_effect=[(None, "no_btn")] * 3)
                if helping:
                    self.assertEqual(task._run_helper_bounties({"helper_grades": ["A"]}), 0)
                else:
                    self.assertEqual(task._run_daily_bounties({"target_grades": ["A"]}), (0, 3))
                self.assertEqual(task._try_quick_join_daily.call_count, 3)
                task.nav.adb.tap.assert_not_called()

    def test_free_bounty_full_label_requires_safe_button_and_an_actual_claim(self):
        for safe, after, success in [(True, 4, True), (True, 3, False), (False, 3, False)]:
            nav = _nav()
            task = BountyDailyTask(nav, {})
            task._is_daily_board = Mock(return_value=True)
            task._read_daily_remaining = Mock(side_effect=[3, after])
            nav.vision.read_text_concat.return_value = "购买奖励次数 今日已购买次数 0/4 首次购买免费"
            nav.vision.find_text.side_effect = [
                TextBox("获取", .99, 372, 159, 412, 183), TextBox("首次购买免费", .99, 564, 464, 712, 492)
            ]
            nav.vision.has_text.return_value = False
            nav.vision.has_paid_currency.return_value = False
            nav.vision.is_safe_non_jade_roi.return_value = safe
            self.assertEqual(task._claim_free_daily_count()[0], success)
            self.assertEqual(nav.tap.call_count, 2 if safe else 1)
            if safe:
                nav.tap.assert_called_with(638, 478, wait=1.3)

    def test_free_bounty_no_board_not_success_or_click(self):
        task=BountyDailyTask(_nav(),{})
        task.nav.vision.read_text_concat.return_value=""
        task._is_daily_board=Mock(return_value=False)
        ok,msg=task._claim_free_daily_count()
        self.assertFalse(ok)
        self.assertIn("未核验每日悬赏卷轴",msg)
        task.nav.tap.assert_not_called()

    def test_free_bounty_no_confirm_button_not_spent_or_completed(self):
        nav=_nav()
        task=BountyDailyTask(nav,{})
        task._is_daily_board=Mock(return_value=True)
        task._read_daily_remaining=Mock(return_value=0)
        nav.vision.read_text_concat.side_effect=lambda img,roi=None:"购买奖励次数 首次购买免费" if roi==(430,155,860,545) else "获取"
        nav.vision.find_text.side_effect=lambda img,w,roi=None:SimpleNamespace(cx=391,cy=170,text="获取") if roi==(290,135,500,215) else None
        nav.vision.is_safe_non_jade_roi.return_value=True
        nav.vision.has_text.return_value=False
        ok,msg=task._claim_free_daily_count()
        self.assertFalse(ok)
        self.assertIn("未核验领取",msg)
        self.assertEqual(nav.tap.call_count,1)
        nav.dismiss_reward_popups.assert_not_called()


    def test_checkpoint_requires_current_enabled_bounty_evidence(self):
        task=BountyDailyTask(_nav(),{"assembly":{"bounty":{"claim_daily_200_blood":True,"claim_free_reward_count":True,"clear_own_s_bounty":True}}})
        base={"summary":"200龙血任务今日已全领(2/2)，免费奖励次数今日已领"}
        self.assertFalse(task._checkpoint_can_skip(base))
        base["summary"]+="；免费奖励次数今日已领(弹窗已核验需勾玉)"
        self.assertFalse(task._checkpoint_can_skip(base))
        base["summary"]+="；已核验背包无剩余普通S悬赏"
        self.assertTrue(task._checkpoint_can_skip(base))

    def test_own_s_inventory_requires_verified_page_and_card_or_empty(self):
        nav=_nav(); task=BountyDailyTask(nav,{})
        nav.vision.read_text_concat.return_value=""
        nav.vision.find_all_text.return_value=[]
        self.assertIsNone(task._own_s_inventory("loading"))
        nav.vision.read_text_concat.return_value="我的召令悬赏"
        self.assertIsNone(task._own_s_inventory("loading"))
        nav.vision.read_text_concat.return_value="我的召令悬赏 暂无悬赏令"
        self.assertEqual(task._own_s_inventory("empty"),[])
        ss=SimpleNamespace(text="SS+级悬赏令")
        nav.vision.read_text_concat.return_value="我的召令悬赏 寻找队伍"
        nav.vision.find_all_text.return_value=[ss]
        self.assertEqual(task._own_s_inventory("only_ss"),[])
        s1=SimpleNamespace(text="S级悬赏令")
        s2=SimpleNamespace(text="S级悬赏令")
        nav.vision.find_all_text.return_value=[ss,s1,s2]
        task._card_region_has_ss=Mock(return_value=False)
        self.assertEqual(task._own_s_inventory("mixed"),[s1,s2])
        task._card_region_has_ss.return_value=True
        self.assertIsNone(task._own_s_inventory("ambiguous_ss"))

    def test_unknown_settlement_never_blindly_taps_old_coordinate(self):
        nav=_nav(); task=BountyDailyTask(nav,{})
        task._is_on_call_bounty_scroll=Mock(return_value=False)
        nav.vision.read_text_concat.return_value=""
        nav.vision.read_text_zones.return_value=""
        self.assertFalse(task._clear_call_settlement())
        nav.tap.assert_not_called()
        nav.dismiss_reward_popups.assert_not_called()
        nav.vision.read_text_concat.return_value="是否消耗30勾玉购买次数"
        self.assertFalse(task._clear_call_settlement())
        nav.tap.assert_not_called()
        nav.tap_text.assert_called_once()
        self.assertEqual(nav.tap_text.call_args.args[0],["取消","关闭","返回"])

    def test_call_join_normal_currency_label_or_shop_link_not_blocked(self):
        nav=_nav(); task=BountyDailyTask(nav,{})
        nav.vision.read_text_concat.return_value="召令悬赏 当前队伍 勾玉 龙玉 充值 购买"
        self.assertEqual(task._call_join_modal("normal"),"unknown")
        nav.tap.assert_not_called()
        self.assertEqual(task._call_join_notice("充值 勾玉 购买饭团"),"unknown")

    def test_call_settlement_with_jade_reward_not_rejected(self):
        nav=_nav();task=BountyDailyTask(nav,{})
        task._is_on_call_bounty_scroll=Mock(side_effect=[False,True])
        nav.vision.read_text_zones.return_value="恭喜获得"
        nav.vision.read_text_concat.return_value="勾玉×10"
        self.assertTrue(task._clear_call_settlement())
        nav.dismiss_reward_popups.assert_called_once_with(2)
        nav.tap_text.assert_not_called()

    def test_paid_only_bounty_modal_is_verified_without_confirmation(self):
        nav=_nav(); task=BountyDailyTask(nav,{})
        task._is_daily_board=Mock(return_value=True)
        task._read_daily_remaining=Mock(return_value=0)
        nav.vision.read_text_concat.side_effect=lambda img,roi=None:"购买奖励次数 消耗勾玉" if roi==(430,155,860,545) else "获取"
        nav.vision.find_text.side_effect=lambda img,w,roi=None:SimpleNamespace(cx=391,cy=170,text="获取") if roi==(290,135,500,215) else None
        nav.vision.is_safe_non_jade_roi.return_value=False
        nav.vision.has_text.return_value=False
        nav.vision.has_paid_currency.return_value=True
        ok,msg=task._claim_free_daily_count()
        self.assertTrue(ok)
        self.assertIn("弹窗已核验需勾玉",msg)
        self.assertEqual(nav.tap.call_count,1)
        nav.dismiss_reward_popups.assert_not_called()


class WorkshopSnowAuditTests(unittest.TestCase):
    def test_actual_golden_workshop_sidebar_selected_indicator(self):
        import base64
        import cv2
        import numpy as np
        from pathlib import Path
        raw=base64.b64decode((Path(__file__).parent / "golden" / "workshop.jpg.b64").read_text(encoding="ascii"))
        img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        self.assertFalse(WorkshopDailyTask._workshop_bounty_tab_selected(img))
        # The same game's genuine selected 地图作品 stripe supplies the
        # expected selected 工坊赏金 color, not an arbitrary color threshold.
        selection=img.copy()
        selection[505:604,5:221]=img[99:198,5:221]
        self.assertTrue(WorkshopDailyTask._workshop_bounty_tab_selected(selection))

    def test_workshop_empty_loading_region_is_never_clicked(self):
        nav=_nav()
        nav.vision.read_text_concat.side_effect=lambda img,roi=None:"创意工坊" if roi==(55,0,410,100) else ""
        task=WorkshopDailyTask(nav,{})
        self.assertIsNone(task._open_verified_workshop_card("blank"))
        nav.tap.assert_not_called()

    def test_workshop_visible_category_then_open_card(self):
        nav=_nav()
        nav.vision.read_text_concat.side_effect=lambda img,roi=None:"创意工坊" if roi==(55,0,410,100) else "金币 合作"
        task=WorkshopDailyTask(nav,{})
        self.assertEqual(task._open_verified_workshop_card("loaded"),"frame")
        nav.tap.assert_called_once_with(490,315,wait=1.4,check_drift=False)

    def test_workshop_start_requires_exact_button_and_free_guard(self):
        nav=_nav()
        nav.vision.find_text.return_value=SimpleNamespace(text="开始挑战",cx=956,cy=682,x1=900,x2=1000,y1=650,y2=710)
        nav.vision.read_text_concat.return_value="地图作者 挑战"
        nav.vision.is_safe_non_jade_roi.return_value=False
        task=WorkshopDailyTask(nav,{})
        self.assertFalse(task._tap_verified_workshop_start("detail"))
        nav.tap.assert_not_called()
        nav.vision.is_safe_non_jade_roi.return_value=True
        self.assertTrue(task._tap_verified_workshop_start("detail"))
        nav.tap.assert_called_once()

    def test_snow_task_modal_not_open_no_swipe_or_reward_tap(self):
        nav=_nav()
        nav.vision.find_text.return_value=SimpleNamespace(text="任务",cx=1100,cy=80)
        nav.vision.read_text_concat.return_value="雪落忍界 商店"
        task=SnowRealmEventTask(nav,{})
        with patch("nmd3.tasks.assembly.find_and_tap_assembly_card",return_value="snow"):
            result=task.run()
        self.assertEqual(result.status,"partial")
        self.assertIn("未核验打开任务弹窗",result.summary)
        nav.swipe.assert_not_called()
        self.assertEqual(nav.tap.call_count,1)


if __name__ == "__main__":
    unittest.main()
