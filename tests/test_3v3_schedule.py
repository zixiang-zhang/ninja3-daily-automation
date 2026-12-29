import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nmd3.core.runner import DailyRunner, TASK_CLASSES, prioritize_closing_tasks, scheduled_game_event_ids
from nmd3.tasks.base import TaskResult
from nmd3.tasks.duel_arena import Mode3v3Task


class Mode3v3ScheduleTests(unittest.TestCase):
    cfg = {"duel": {"arena": {"enabled": False}, "mode_3v3": {"enabled": True, "auto_match_enabled": True}}}
    cn = timezone(timedelta(hours=8))
    jp = timezone(timedelta(hours=9))
    complete = "3V3打了2场，领奖/宝箱3项，每日任务已全部完成（目标5条）"
    claim_only = "3V3奖励/宝箱领取 2 项（仅领奖模式）"

    def test_beijing_opening_boundaries_and_disabled(self):
        # 2027-01-02 is Saturday (Sat~Sun: Beijing 11:00~20:00)
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,2,11,59,tzinfo=self.jp)), [])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,2,12,0,tzinfo=self.jp)), ["mode_3v3_open"])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,2,19,59,tzinfo=self.cn)), ["mode_3v3_open"])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,2,20,0,tzinfo=self.cn)), [])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,3,4,59,tzinfo=self.cn)), [])
        # 2027-01-04 is Monday (Mon~Fri: Beijing 11:00~23:00; JST 00:00 next day == Beijing 23:00 closed!)
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,4,10,59,tzinfo=self.cn)), [])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,4,11,0,tzinfo=self.cn)), ["mode_3v3_open"])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,4,22,59,tzinfo=self.cn)), ["mode_3v3_open"])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,4,23,0,tzinfo=self.cn)), [])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,5,0,0,tzinfo=self.jp)), [])
        self.assertEqual(scheduled_game_event_ids({"duel":{"arena":{"enabled":False},"mode_3v3":{"enabled":False}}},datetime(2027,1,4,11,0,tzinfo=self.cn)), [])

    def test_before_open_does_not_enter_game_even_claim_only(self):
        for only in (False,True):
            task=Mode3v3Task.__new__(Mode3v3Task)
            task.cfg={"duel":{"mode_3v3":{"claim_rewards_only":only,"auto_match_enabled":True}}}
            task.nav=Mock()
            with patch.object(Mode3v3Task,"daily_open_window",return_value=False):
                self.assertEqual(task.run().status,"skipped")
            task.nav.enter_or_reuse_hub.assert_not_called()

    def test_receipts_distinguish_claim_only_from_matching(self):
        self.assertTrue(Mode3v3Task.verified_daily_summary(self.complete,self.cfg))
        self.assertFalse(Mode3v3Task.verified_daily_summary(self.claim_only,self.cfg))
        claim_cfg={"duel":{"mode_3v3":{"enabled":True,"auto_match_enabled":True,"claim_rewards_only":True}}}
        self.assertTrue(Mode3v3Task.verified_daily_summary(self.claim_only,claim_cfg))
        self.assertFalse(Mode3v3Task.verified_daily_summary(self.claim_only+"未核验",claim_cfg))
        self.assertFalse(Mode3v3Task.verified_daily_summary("3V3当前未开放",self.cfg))

    def test_safe_scheduled_retry_then_verified_skip(self):
        runner=DailyRunner.__new__(DailyRunner)
        runner.cfg=self.cfg
        runner.nav=SimpleNamespace(check_control=Mock(),return_home=Mock(return_value=True))
        runner._notify=Mock()
        records={}
        store=Mock()
        store.get_record.side_effect=lambda key,day=None:records.get((key,day))
        store.mark_completed.side_effect=lambda key,summary,day:records.update({(key,day):{"summary":summary}})
        runner._checkpoint_store=Mock(return_value=store)
        dt=datetime(2027,1,2,11,0,tzinfo=self.cn)
        with patch.object(Mode3v3Task,"execute",side_effect=[TaskResult(Mode3v3Task.display_name,"partial","未核验"),TaskResult(Mode3v3Task.display_name,"ok",self.complete)]) as execute:
            self.assertEqual(runner._run_due_scheduled_game_events(dt),1)
            self.assertFalse(records)
            self.assertEqual(runner._run_due_scheduled_game_events(dt),1)
            self.assertTrue(records)
            self.assertEqual(runner._run_due_scheduled_game_events(dt),0)
            self.assertEqual(execute.call_count,2)
            self.assertFalse(execute.call_args.kwargs["force"])

    def test_normal_daily_checkpoint_prevents_scheduled_duplicate(self):
        runner=DailyRunner.__new__(DailyRunner)
        runner.cfg=self.cfg
        runner.nav=Mock()
        store=Mock()
        store.get_record.side_effect=lambda key,day=None:{"summary":self.complete} if key=="mode_3v3" else None
        runner._checkpoint_store=Mock(return_value=store)
        with patch.object(Mode3v3Task,"execute") as execute:
            self.assertEqual(runner._run_due_scheduled_game_events(datetime(2027,1,2,11,0,tzinfo=self.cn)),0)
            execute.assert_not_called()
            runner.nav.return_home.assert_not_called()

    def test_closing_margin_and_seconds_until_open(self):
        # Saturday (2027-01-02): closes 20:00 Beijing Time -> 10-min cutoff at 19:50
        self.assertAlmostEqual(Mode3v3Task.remaining_open_minutes(datetime(2027,1,2,19,50,tzinfo=self.cn)), 10.0)
        self.assertTrue(Mode3v3Task.can_start_new_match(datetime(2027,1,2,19,50,tzinfo=self.cn)))
        self.assertFalse(Mode3v3Task.can_start_new_match(datetime(2027,1,2,19,51,tzinfo=self.cn)))
        self.assertTrue(Mode3v3Task.daily_open_window(datetime(2027,1,2,19,51,tzinfo=self.cn)))
        # Monday (2027-01-04): closes 23:00 Beijing Time -> 10-min cutoff at 22:50
        self.assertTrue(Mode3v3Task.can_start_new_match(datetime(2027,1,4,22,50,tzinfo=self.cn)))
        self.assertFalse(Mode3v3Task.can_start_new_match(datetime(2027,1,4,22,51,tzinfo=self.cn)))
        self.assertTrue(Mode3v3Task.daily_open_window(datetime(2027,1,4,22,51,tzinfo=self.cn)))
        # Seconds until 11:00 open
        self.assertAlmostEqual(Mode3v3Task.seconds_until_open(datetime(2027,1,4,10,55,tzinfo=self.cn)), 300.0)
        self.assertIsNone(Mode3v3Task.seconds_until_open(datetime(2027,1,4,11,0,tzinfo=self.cn)))
        self.assertIsNone(Mode3v3Task.seconds_until_open(datetime(2027,1,4,2,0,tzinfo=self.cn)))

    def test_prioritize_closing_tasks_promotes_3v3_within_3h_of_close(self):
        # Saturday 16:59 Beijing (>3h left before 20:00) -> normal order
        sat_early = datetime(2027,1,2,16,59,tzinfo=self.cn)
        self.assertEqual(prioritize_closing_tasks(TASK_CLASSES, self.cfg, now=sat_early), list(TASK_CLASSES))
        # Saturday 17:00 Beijing (<=3h left before 20:00) -> Mode3v3Task moves to index 0
        sat_close = datetime(2027,1,2,17,0,tzinfo=self.cn)
        promoted = prioritize_closing_tasks(TASK_CLASSES, self.cfg, now=sat_close)
        self.assertIs(promoted[0], Mode3v3Task)
        self.assertEqual(len(promoted), len(TASK_CLASSES))
        # Monday 19:59 Beijing (>3h left before 23:00) -> normal order; 20:00 -> promoted
        self.assertEqual(prioritize_closing_tasks(TASK_CLASSES, self.cfg, now=datetime(2027,1,4,19,59,tzinfo=self.cn)), list(TASK_CLASSES))
        self.assertIs(prioritize_closing_tasks(TASK_CLASSES, self.cfg, now=datetime(2027,1,4,20,0,tzinfo=self.cn))[0], Mode3v3Task)
        # Already completed today -> do NOT reorder
        self.assertEqual(prioritize_closing_tasks(TASK_CLASSES, self.cfg, now=sat_close, mode_3v3_done=True), list(TASK_CLASSES))
        # Explicit custom execution order -> respect user order
        custom_cfg = {**self.cfg, "parrot": {"settings": {"execution_order_enabled": True}}}
        self.assertEqual(prioritize_closing_tasks(TASK_CLASSES, custom_cfg, now=sat_close), list(TASK_CLASSES))

    def test_final_10min_before_close_claims_rewards_without_starting_new_match(self):
        task = Mode3v3Task.__new__(Mode3v3Task)
        task.cfg = {"duel": {"mode_3v3": {"enabled": True, "auto_match_enabled": True, "claim_limited": False, "claim_charging": False}}}
        task.stay_in_hub = False
        task.nav = SimpleNamespace(
            enter_or_reuse_hub=Mock(return_value=True),
            capture=Mock(return_value="frame"),
            exit_to_hub_or_home=Mock(),
        )
        task._dismiss_3v3_intro_popups = Mock()
        task._is_3v3_main = Mock(return_value=True)
        task._ensure_on_3v3_main = Mock(return_value=True)
        task._read_daily_progress = Mock(return_value=({"参加3场": (1, 3), "击杀": (1, 4), "金鱼币": (500, 3000), "伤害": (100000, 600000)}, 1))
        task._play_one_match = Mock(return_value=True)
        task._record_reputation = Mock(return_value={})
        with patch.object(Mode3v3Task, "daily_open_window", return_value=True), \
             patch.object(Mode3v3Task, "can_start_new_match", return_value=False), \
             patch.object(Mode3v3Task, "remaining_open_minutes", return_value=6.0):
            res = task.run()
        self.assertEqual(res.status, "partial")
        task._play_one_match.assert_not_called()

    def test_camp_interrupt_and_preempt_restore_on_match_exit(self):
        runner = DailyRunner.__new__(DailyRunner)
        runner.cfg = self.cfg
        runner.nav = Mock()
        runner._mode_3v3_retry_after = 0.0
        store = Mock()
        store.get_record.return_value = None
        runner._checkpoint_store = Mock(return_value=store)
        # Open with safe margin & unfinished -> interrupt camping promptly!
        self.assertTrue(runner.is_mode_3v3_camp_interrupt_due(datetime(2027,1,2,11,1,tzinfo=self.cn)))
        # Inside final 10-min cutoff (19:55 Sat) -> don't interrupt camping for auto-match
        self.assertFalse(runner.is_mode_3v3_camp_interrupt_due(datetime(2027,1,2,19,55,tzinfo=self.cn)))
        # Verified done today -> never interrupt
        store.get_record.return_value = {"summary": self.complete}
        self.assertFalse(runner.is_mode_3v3_camp_interrupt_due(datetime(2027,1,2,11,1,tzinfo=self.cn)))
        # _play_one_match always restores _preempt_inhibited even if inner raises
        task = Mode3v3Task.__new__(Mode3v3Task)
        task.nav = SimpleNamespace(_preempt_inhibited=False)
        def _boom(**_kw):
            task.nav._preempt_inhibited = True
            raise RuntimeError("mid-match boom")
        task._play_one_match_inner = _boom
        with self.assertRaises(RuntimeError):
            task._play_one_match({})
        self.assertFalse(task.nav._preempt_inhibited)


if __name__ == "__main__":
    unittest.main()
