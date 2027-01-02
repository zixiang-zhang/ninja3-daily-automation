"""拟态特训实机回归，所有交互都在本地截图或模拟设备上执行。"""
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import time
import unittest

import cv2
import numpy as np

from nmd3.core.adb_client import AdbClient
from nmd3.core.navigator import snow_spectate_scoreboard_layout
from nmd3.core.runner import DailyRunner
from nmd3.core.task_progress import progress_state
from nmd3.core.vision import VisionEngine
from nmd3.tasks import ssplus
from nmd3.tasks.base import CombatAdapter, TaskResult
from nmd3.tasks.mimic_training import MimicTrainingTask as Training


def image(name):
    frame = cv2.imread(str(Path(__file__).parent / "fixtures" / f"nt_{name}.png"))
    assert frame is not None
    return frame


def config(**kw):
    return {"region": {"seasonal_configs": {"拟态特训": dict(enabled=True, **kw)}}}


class TestReturningTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vision = VisionEngine(Path(__file__).resolve().parents[1] / "assets/templates")

    def test_settlement_two_resolutions(self):
        adb = AdbClient({"serial": "test"}, {})
        for name, x, y, width in (("loss_1600", 642, 588, 1600), ("win_settle_live", 388, 586, 1280)):
            raw = image(name)
            h, w = raw.shape[:2]
            self.assertEqual(w, width)
            frame = adb._normalize_frame(raw, w, h)
            self.assertEqual(frame.shape[:2], (720, 1280))
            nav = Mock(vision=self.vision, _expected_pages=None)
            nav.detect_page.side_effect = ["unknown", "mimic_training", "mimic_training"]
            main = image("main_live")
            nav.adb.screencap.side_effect = [frame, main, main]
            self.assertTrue(CombatAdapter(nav)._clear_settlement_screens("拟态特训-入门", frame, False))
            nav.tap.assert_called_once()
            px, py = nav.tap.call_args.args
            self.assertAlmostEqual(x, px, delta=5)
            self.assertAlmostEqual(y, py, delta=5)
            self.assertEqual(adb._scale_xy(1205, 240), (round(1205*w/1280), round(240*h/720)))
            self.assertAlmostEqual(adb._scale_xy(px, py)[1], y*h/720, delta=6)

    def test_team_count_and_last_seat_preview(self):
        boxes = [SimpleNamespace(cy=cy, text=text) for cy, text in
                 [(240, "组队中2/3"), (345, "组队中3/3"), (450, "4／5"), (555, "战斗中1/3")]]
        self.assertEqual(Training._open_rooms(boxes), [(4, 450), (2, 240)])
        nav = Mock(vision=self.vision)
        nav.adb = None
        preview = np.zeros((720, 1280, 3), np.uint8)
        preview[95:152, 450:820] = image("preview_countdown")
        preview[560:718, 900:1270] = image("preview_ready")
        nav.capture.side_effect = [image("elite_lobby_live"), preview]
        self.assertEqual(Training(nav, {})._room_after_tap(), "room")
        nav.tap.assert_not_called()

    def test_points_delta_required_and_last_point_stops(self):
        for remaining, expected in ((None, (0, None)), (0, (1, 0)), (1, (0, 1))):
            task = Training(Mock(), config())
            task._enter_difficulty_lobby = Mock(side_effect=["lobby", None])
            task._read_lobby_points = Mock(return_value=1)
            task._join_or_create_room = Mock(return_value=True)
            task._wait_room_and_fight = Mock(return_value=("settled", "已结算"))
            task._is_diff_lobby = Mock(return_value=False)
            task._is_normal_diff_select = Mock(return_value=False)
            task._is_mimic_main = Mock(return_value=True)
            task._read_main_points = Mock(return_value=None if remaining is None else (remaining, 3))
            self.assertEqual(task._run_normal_clears("入门", "auto", False, 1)[:2], expected)
            task._join_or_create_room.assert_called_once()

    def test_narrow_one_and_upper_ult_at_1600(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[6:46, 902:970] = image("pts1_scaled")
        task = Training(Mock(vision=self.vision), {})
        self.assertEqual(task._read_lobby_points(frame), 1)
        frame[255:420, :160] = image("ult_upper_gap")
        self.assertIsNone(CombatAdapter.mimic_ult_ready_xy(frame))
        frame[255:420, :160] = image("ult_upper_full")
        self.assertEqual(CombatAdapter.mimic_ult_ready_xy(frame), CombatAdapter.ULTIMATE_XY)

    def test_mimic_spectate_small_teams(self):
        for count in range(2, 6):
            frame = np.zeros((720, 1280, 3), np.uint8)
            frame[646:689, 545:735] = (22, 205, 255)
            for row in range(count):
                y = 407 + 31 * (row * 2 - count + 1)
                frame[y-26:y+26, 420:875] = (130, 130, 130)
            self.assertTrue(snow_spectate_scoreboard_layout(frame, mimic=True))
        self.assertFalse(snow_spectate_scoreboard_layout(image("win_settle_live"), mimic=True))

    def test_failed_points_read_blocks_match(self):
        task = Training(Mock(), config())
        task._enter_difficulty_lobby = Mock(return_value="lobby")
        task._read_lobby_points = Mock(return_value=None)
        task._is_diff_lobby = Mock(return_value=True)
        task._join_or_create_room = Mock()
        self.assertEqual(task._run_normal_clears("入门", "auto", False, 1)[:2], (0, None))
        task._join_or_create_room.assert_not_called()

    def test_unknown_progress_does_not_trigger_daily_actions(self):
        rows = [SimpleNamespace(cx=440, cy=325, text="在云游商人处出售一个道具"),
                SimpleNamespace(cx=440, cy=425, text="分享自己小屋的云游商人一次")]
        self.assertEqual(Training.parse_daily_targets(rows), {"sell": "unknown", "share": "unknown"})

    def test_changed_price_cancels_sale(self):
        nav = Mock()
        nav.vision.read_text_concat.side_effect = ["拥有5 今日回收价格：450", "拥有5 今日回收价格：320"]
        task = Training(nav, config())
        task._open_cabin_merchant = Mock(return_value="own")
        task._close_merchant_modal = Mock()
        task._scan_clan_chat_candidates = Mock(return_value=[])
        task._sell_all_in_open_merchant = Mock()
        self.assertEqual(task._sell_cores_at_highest_price(400)[:2], (0, 5))
        task._sell_all_in_open_merchant.assert_not_called()

    def _merchant_task(self, *, daily=True, high=True, sell_state="todo"):
        cfg = config(do_daily_tasks=daily, auto_sell_highest=high, min_sell_price=480)
        nav = Mock()
        nav.vision.read_text_concat.return_value = "特训点 (0/3) 恢复1点能量还需：06小时13分"
        task = Training(nav, cfg)
        task._dismiss_first_visit_guide = Mock(return_value="main")
        task._is_event_ended = Mock(return_value=False)
        task._run_normal_clears = Mock()
        states = {"challenge": "done", "sell": sell_state, "visit": "done"}
        task._open_and_claim_daily_targets = Mock(return_value=(0, states, True))
        task._open_cabin_merchant = Mock(return_value="own")
        task._sell_one_core = Mock(return_value=(True, "出售1个β核心(10->9)"))
        task._claim_after_cabin = Mock(return_value=(1, dict(states, sell="done"), True))
        task._sell_cores_at_highest_price = Mock(return_value=(0, 9, ["保留9个β核心待高价"]))
        return task

    def test_event_ended_requires_complete_reward_evidence(self):
        for modal_ok, states, expected in (
            (False, {}, "partial"),
            (True, {}, "partial"),
            (True, {"challenge": "done", "sell": "done"}, "partial"),
            (True, {"challenge": "done", "sell": "claimable", "visit": "done"}, "partial"),
            (True, {"challenge": "done", "sell": "unknown", "visit": "done"}, "partial"),
            (True, {"challenge": "done", "sell": "todo", "visit": "done"}, "ok"),
            (True, {"challenge": "done", "share": "done", "visit": "done"}, "ok"),
        ):
            with self.subTest(modal_ok=modal_ok, states=states):
                task = self._merchant_task()
                task._is_event_ended.return_value = True
                task._open_and_claim_daily_targets.return_value = (0, states, modal_ok)
                with patch("nmd3.tasks.mimic_training.find_and_tap_assembly_card", return_value="main"):
                    result = task.run()
                self.assertEqual(result.status, expected)
                self.assertEqual(result.write_checkpoint, expected == "ok")
                self.assertEqual(task._checkpoint_can_skip({"summary": result.summary}), expected == "ok")
                self.assertEqual(progress_state(task.task_id, result.status, result.summary),
                                 "completed" if expected == "ok" else "partial")
                task._run_normal_clears.assert_not_called()
                task._open_cabin_merchant.assert_not_called()
                task._sell_cores_at_highest_price.assert_not_called()

    def test_daily_sale_reuses_own_cabin_before_one_final_claim(self):
        task = self._merchant_task()
        calls = Mock()
        calls.attach_mock(task._open_cabin_merchant, "own")
        calls.attach_mock(task._sell_one_core, "one")
        calls.attach_mock(task._claim_after_cabin, "claim")
        calls.attach_mock(task._sell_cores_at_highest_price, "bulk")
        with patch("nmd3.tasks.mimic_training.find_and_tap_assembly_card", return_value="main"):
            result = task.run()
        self.assertEqual([c[0] for c in calls.mock_calls], ["own", "one", "bulk", "claim"])
        task._sell_cores_at_highest_price.assert_called_once_with(480, own_modal=task.nav.capture.return_value, visits=None)
        task._run_normal_clears.assert_not_called()
        self.assertEqual(result.status, "partial")
        self.assertIn("每日目标已全领", result.summary)
        self.assertIn("保留9个", result.summary)
        self.assertEqual(progress_state(task.task_id, result.status, result.summary), "waiting")
        self.assertIn("6小时13分", result.summary)
        runner = DailyRunner.__new__(DailyRunner)
        runner.cfg, runner.nav = task.cfg, task.nav
        self.assertEqual(runner._daily_retry_ids([result], [task.task_id]), [task.task_id])
        uncertain = TaskResult(task.display_name, "partial", "出售后数量未核验减少")
        self.assertFalse(runner._daily_retry_ids([uncertain], [task.task_id]))

    def test_price_recheck_and_disabled_daily_do_not_sell_an_extra_core(self):
        for daily, state in ((True, "done"), (True, "claimable"), (True, "unknown"), (False, "todo")):
            with self.subTest(daily=daily, state=state):
                task = self._merchant_task(daily=daily, sell_state=state)
                with patch("nmd3.tasks.mimic_training.find_and_tap_assembly_card", return_value="main"):
                    task.run()
                task._sell_one_core.assert_not_called()
                task._sell_cores_at_highest_price.assert_called_once_with(480, own_modal=None, visits=None)

    def test_daily_only_claims_and_leaves_remaining_cores(self):
        task = self._merchant_task(high=False)
        with patch("nmd3.tasks.mimic_training.find_and_tap_assembly_card", return_value="main"):
            result = task.run()
        task._sell_one_core.assert_called_once()
        task._claim_after_cabin.assert_called_once()
        task._sell_cores_at_highest_price.assert_not_called()
        self.assertEqual(result.status, "ok")

    def test_uncertain_single_sale_blocks_bulk_and_price_retry(self):
        task = self._merchant_task()
        task._sell_one_core.return_value = False, "出售结果未知"
        task._claim_after_cabin.return_value = 0, {}, False
        with patch("nmd3.tasks.mimic_training.find_and_tap_assembly_card", return_value="main"):
            result = task.run()
        task._sell_one_core.assert_called_once()
        task._sell_cores_at_highest_price.assert_not_called()
        self.assertNotIn(task.PRICE_RECHECK, result.details)
        self.assertEqual(result.status, "partial")

    def test_timer_resume_and_never_replay_uncertain_results(self):
        self.assertEqual(Training.parse_recovery_seconds("特训点(0/3) 恢复1点能量还需：06小时13分"), 22380)
        self.assertEqual(Training.parse_recovery_seconds("恢复1点能量还需 5分20秒"), 320)
        self.assertIsNone(Training.parse_recovery_seconds("刷新倒计时14小时15分"))
        self.assertIsNone(Training.parse_recovery_seconds("恢复1点能量还需 85分"))
        runner = DailyRunner.__new__(DailyRunner)
        runner.nav, runner.cfg, runner.vision = Mock(), config(), Mock()
        runner._safe_is_enabled = lambda task: isinstance(task, Training)
        rec = {"summary": "特训点已清零(0/3)；特训点复查倒计时6小时13分0秒",
               "completed_at": datetime.now().isoformat()}
        with patch.object(Training, "_checkpoint_store") as store:
            read = store.return_value.get_record
            read.return_value = rec
            self.assertEqual(runner._due_timer_task_ids("home"), [])
            rec["completed_at"] = (datetime.now() - timedelta(hours=6, minutes=14)).isoformat()
            self.assertEqual(runner._due_timer_task_ids("home"), [Training.task_id])
            self.assertEqual(runner._due_timer_task_ids("home", {Training.task_id}), [])
            runner._daily_retry_ids([TaskResult(Training.display_name, "error")], [Training.task_id])
            self.assertEqual(runner._due_timer_task_ids("home"), [])
            runner._mimic_timer_blocked = False
            read.return_value = None
            self.assertEqual(runner._due_timer_task_ids("home"), [])

    def test_no_input_on_coin_runway_during_boss_grace(self):
        nav = Mock()
        for name in ("f028_coins_live", "f031_ultfull_live"):
            for age in (.5, 2.5):
                combat = CombatAdapter(nav)
                combat.is_upside_down_hud = Mock(return_value=True)
                combat._perform_mimic_combat_tick(
                    image(name), 5, "拟态特训", False, 18, 0, {}, 0, 0,
                    {"last_boss_seen_ts": time.time() - age, "mimic_boss_was_alive": True},
                )
        nav.adb.tap.assert_not_called()

    def test_ice_flash_and_silenced_summon(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[250:460, :150] = image("ice")
        frame[570:674, 848:952] = image("silenced_summon")
        self.assertIsNone(CombatAdapter.mimic_ult_ready_xy(frame))
        self.assertTrue(CombatAdapter.is_skill_slot_silenced(frame, 900, 622))

    def test_weili_only_middle_sword(self):
        for dy in (0, 41):
            i = image("f036_boss2_live")
            for name, x, y in (("weili", 80, 338+dy), ("flying_sword", 218, 350+dy)):
                g = ssplus._template(name)
                h, w = g.shape
                x, y = x-w//2, y-h//2
                i[y:y+h, x:x+w] = g[:, :, None]
            nav = Mock()
            combat = CombatAdapter(nav)
            combat.detect_ult_sub_orbs = Mock(return_value=[(205, 305), (205, 405)])
            combat._perform_mimic_combat_tick(i, 5, "拟态特训", True, 12, time.time()+8, {}, 0, 0, {})
            self.assertEqual([c.args[:2] for c in nav.adb.tap.call_args_list if c.args[0] < 300 and c.args[1] < 490],
                             [(218, 350+dy)])
