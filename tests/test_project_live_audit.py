"""Regressions from the 1280x720 LDPlayer review. No device or account required."""
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from nmd3.core.navigator import GameNavigator
from nmd3.core.page_graph import shortest_path
from nmd3.core.runner import DailyRunner
from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
from nmd3.tasks.parrot_parity import WudaoDahuiTask
from nmd3.tasks.shop_summon import MaotaiGiftTask
from nmd3.tasks.village_trial import VillageTrialTask


class NavigationTests(unittest.TestCase):
    def test_wudao_notice_requires_action_and_close_button(self):
        nav = GameNavigator(None, Mock(), {})
        nav._find_close_x = Mock(return_value=(1219, 192))
        self.assertIsNone(nav._wudao_notice_close(None, "武道大会 小队 商店"))
        nav._find_close_x.assert_not_called()
        text = "武道大会 天璇组 前往 查看 商店 召唤"
        self.assertEqual(nav._wudao_notice_close(None, text), (1219, 192))
        nav._find_close_x.return_value = (1234, 45)
        self.assertIsNone(nav._wudao_notice_close(None, text))

    def test_dynamic_maotai_never_falls_back_to_wudao(self):
        nav = GameNavigator(None, Mock(), {})
        with patch.object(MaotaiGiftTask, "_find_home_maotai_icon", side_effect=[(138, 444), None]):
            self.assertEqual(nav._locate_home_entry_xy("maotai", "img"), (138, 444))
            self.assertIsNone(nav._locate_home_entry_xy("maotai", "img"))
        self.assertIsNone(nav._locate_home_entry_xy("maotai", None))
        self.assertIsNone(shortest_path("home", "maotai"))

    def test_modal_and_abyss_returns(self):
        for src, xy in (("mail", (1170, 92)), ("settings", (1166, 86)), ("maotai", (76, 63))):
            edge, = shortest_path(src, "home")
            self.assertEqual((edge.x, edge.y), xy)
        self.assertEqual([e.dst for e in shortest_path("clan_prep", "home")],
                         ["abyss_home", "clan_hub", "home"])

    def test_graph_stops_if_home_arrives_during_ocr(self):
        nav = GameNavigator(Mock(), Mock(), {})
        nav.capture = Mock(return_value="previous")
        nav.detect_page = Mock(return_value="arena")
        nav.adb.screencap_fast.return_value = "home"
        nav._is_home_fast = Mock(return_value=True)
        nav.tap = Mock()
        self.assertTrue(nav.navigate_via_graph("home"))
        self.assertFalse(nav.navigate_via_graph("duel"))
        self.assertEqual(nav._last_img, "home")
        nav.tap.assert_not_called()

    def test_floor_count_excludes_departure_cost(self):
        nav = Mock()
        task = VillageTrialTask(nav, {})
        nav.vision.read_text_concat.side_effect = ["剩余挑战次数： 1", "出发 5", "剩余挑战次数：0"]
        self.assertEqual(task._read_selected_remaining(None), 1)
        _, top, _, bottom = nav.vision.read_text_concat.call_args.kwargs["roi"]
        self.assertLessEqual(top, 580)
        self.assertTrue(618 <= bottom <= 625)
        self.assertIsNone(task._read_selected_remaining(None))
        self.assertEqual(task._read_selected_remaining(None), 0)

    def test_preview_throttle_without_starting_tk(self):
        from run_gui import Nmd3AssistantGUI
        gui = SimpleNamespace(after=Mock())
        with patch("run_gui.time.monotonic", return_value=30.0):
            for _ in range(2):
                Nmd3AssistantGUI._update_preview(gui, np.zeros((10, 10, 3), np.uint8))
        gui.after.assert_called_once()


class ArenaTests(unittest.TestCase):
    def test_loading_leaderboard_is_read_again_before_deferring(self):
        nav = Mock()
        task = ArenaDailyTask(nav, {})
        task.rank_reward_window = Mock(return_value=True)
        task.is_verified_arena_lobby = Mock(side_effect=lambda frame, _: frame != "shop")
        task.is_pre_group_splash = Mock(return_value=False)
        task.find_daily_rank_reward_bar = Mock(return_value=None)
        nav.capture.side_effect = ["loaded", "shop", "loading"]
        nav.vision.read_text_concat.side_effect = lambda frame, **_: (
            "当前排名奖励 x1330 20小时43分" if frame == "loaded" else "")
        for expected in ("already", "partial", "partial"):
            _, status, _ = task._claim_rank_reward_from_lobby("loading")
            self.assertEqual(status, expected)
        self.assertEqual(nav.capture.call_count, 3)
        nav.tap.assert_not_called()


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.cfg = {"duel": {"arena": {"enabled": False}, "mode_3v3": {
            "enabled": True, "difficulty": "困难", "auto_match_enabled": True, "task_count": "4"}}}
        self.task = Mode3v3Task(self.nav, self.cfg)

    def test_difficulty_uses_selection_not_list_or_config(self):
        parse = self.task._selected_difficulty
        self.assertEqual(parse("当前选择：新争 难度选择 困难"), "新手")
        self.assertEqual(parse("已选难度：音通"), "普通")
        self.assertEqual(parse("选择战场难度 新手 普通 困难 无法选择"), "")
        self.nav.vision.read_text_concat.return_value = "匹配大厅"
        self.assertEqual(self.task._select_difficulty_if_needed(), "")
        self.nav.tap.assert_not_called()

    def test_selection_verified_from_fresh_frames(self):
        self.nav.capture.side_effect = ["lobby", "dialog", "chosen", "returned"]
        self.nav.vision.read_text_concat.side_effect = [
            "当前选择：新手 难度选择", "选择战场难度", "可选择", "当前选择：困难"]
        self.nav.vision.find_text.return_value = SimpleNamespace(cy=394)
        self.assertEqual(self.task._select_difficulty_if_needed(), "困难")
        self.assertEqual(self.nav.tap_text.call_args.kwargs["img"], "chosen")
        self.assertEqual(self.nav.vision.read_text_concat.call_args.args[0], "returned")

    def test_missing_or_locked_dialog_never_taps_row(self):
        self.nav.vision.find_text.return_value = SimpleNamespace(cy=394)
        for label, expected in (("换卡", ""), ("选择战场难度", "新手")):
            self.nav.vision.read_text_concat.side_effect = [
                "当前选择：新手 难度选择", label, "当前段位无法选择"]
            self.assertEqual(self.task._select_difficulty_if_needed(), expected)
        self.nav.tap.assert_not_called()

    def test_late_queue_and_unrelated_confirmations(self):
        self.task.can_start_new_match = Mock(return_value=False)
        for label in ("开始匹配", "单人匹配", "确认购买", "已准备", "排位确认", "拒绝接受"):
            self.nav.vision.find_all_text.return_value = [SimpleNamespace(text=label, cx=600, cy=600)]
            self.assertFalse(self.task._tap_match_loop_button("frame"))
        self.nav.tap.assert_not_called()
        self.nav.vision.find_all_text.return_value = [SimpleNamespace(text="接受（8秒）", cx=600, cy=600)]
        self.assertTrue(self.task._tap_match_loop_button("frame"))

    def test_raising_daily_target_invalidates_old_summary(self):
        summary = "3V3打了1场，领奖/宝箱1项，每日任务已全部完成（目标{}条）"
        self.assertFalse(self.task.verified_daily_summary(summary.format(1), self.cfg))
        self.assertTrue(self.task.verified_daily_summary(summary.format(4), self.cfg))

    def test_failed_home_does_not_interrupt_camp_again_immediately(self):
        runner = DailyRunner.__new__(DailyRunner)
        runner.cfg, runner.nav = self.cfg, self.nav
        runner._checkpoint_store = Mock()
        runner._checkpoint_store.return_value.get_record.return_value = None
        self.nav.return_home.return_value = False
        now = datetime(2027, 1, 2, 11, 30, tzinfo=timezone(timedelta(hours=8)))
        self.assertTrue(runner.is_mode_3v3_camp_interrupt_due(now))
        self.assertEqual(runner._run_due_scheduled_game_events(now), 0)
        self.assertFalse(runner.is_mode_3v3_camp_interrupt_due(now))
        runner._checkpoint_store.return_value.mark_completed.assert_not_called()


class TournamentTests(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.nav.detect_page.side_effect = lambda frame: "wudao" if frame == "overview" else "unknown"
        self.nav.return_home.return_value = True
        self.task = WudaoDahuiTask(self.nav, {})
        self.task._capture_raw = Mock(return_value="overview")
        self.task._bracket = Mock(side_effect=lambda frame: frame == "bracket")
        self.task._knockout = Mock(side_effect=lambda frame: frame == "round")
        self.task._group_states = Mock(return_value=[
            ("天枢", "knockout", "冠军竞猜"), ("天璇", "countdown", "后开启"),
            ("天玑", "future", "开放时间"), ("天权", "future", "开放时间")])

    def test_champion_guess_is_not_a_settled_podium(self):
        self.assertEqual(self.task.group_state("冠军竞猜"), "knockout")
        self.assertEqual(self.task.group_state("武道会冠军"), "settled")
        self.nav.vision.read_text_concat.side_effect = ["半决赛", "已结束"]
        self.assertEqual(self.task._read_knockout_round_header(None), ("4强赛", "已结束"))

    def test_do_not_finish_during_intermission_or_spectating(self):
        finished = self.task._knockout_round_is_finished
        self.assertFalse(finished(None, "已结束 20秒后比赛开始", "冠军赛"))
        self.nav.vision.read_text_concat.return_value = "观战"
        self.assertFalse(finished(None, "已结束", "冠军赛"))
        self.nav.vision.read_text_concat.return_value = "胜利"
        self.assertTrue(finished(None, "已结束", "冠军赛"))

    def test_unreadable_group_keeps_event_open(self):
        self.task._group_states.return_value[0] = ("天枢", "unknown", "")
        self.assertEqual(self.task.run_knockout_camp().status, "partial")

    def test_champion_phase_requires_verified_return(self):
        self.task._enter_group = Mock(return_value="bracket")
        self.task._run_bracket_group = Mock(return_value=True)
        self.nav.return_home.return_value = False
        self.assertEqual(self.task.run_knockout_camp("champion").status, "partial")

    def test_lost_group_during_reconnect_is_not_a_finished_final(self):
        self.task._capture_raw.side_effect = ["overview", "overview", "lost", "exit", "exit"]
        self.task._enter_group = Mock(side_effect=["round", None])
        self.task._enter_event = Mock(return_value=("entered", []))
        self.task._dismiss_player_profile_modal = Mock(return_value=False)
        with patch("datetime.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 29, 20, 20, tzinfo=timezone(timedelta(hours=8)))
            result = self.task.run_knockout_camp()
        self.assertEqual(result.status, "partial")
        self.assertIn("重连后未能回到淘汰赛分组", result.details)

    def test_scheduled_guess_never_starts_a_points_match(self):
        self.task._group_states.return_value[0] = ("天枢", "active", "积分赛")
        self.task._enter_event = Mock(return_value=("entered", []))
        self.task._enter_group = Mock(return_value="points")
        self.task._detail = Mock(return_value=True)
        self.task._run_points_group = Mock(return_value=True)
        self.task.knockout_only = True
        self.task.run()
        self.task._enter_group.assert_not_called()
        self.task.knockout_only = False
        self.task.run()
        self.task._run_points_group.assert_called_once()

    def test_failed_preemption_does_not_cache_home(self):
        runner = DailyRunner.__new__(DailyRunner)
        runner.nav, runner.cfg = self.nav, {}
        self.nav.adb = None
        self.nav.return_home.return_value = False
        runner._notify = Mock()
        with patch.object(WudaoDahuiTask, "run_knockout_camp") as camp:
            self.assertEqual(runner._execute_preempted_wudao_knockout("test").status, "partial")
        camp.assert_not_called()
        self.assertFalse(self.nav._last_task_ended_home)
        self.assertGreater(runner._wudao_preempt_retry_after, 0)
