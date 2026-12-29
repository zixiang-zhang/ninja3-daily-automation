import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nmd3.core.runner import DailyRunner, scheduled_game_event_ids
from nmd3.tasks.base import TaskResult
from nmd3.tasks.duel_arena import Mode3v3Task


class Mode3v3ScheduleTests(unittest.TestCase):
    cfg = {"duel": {"arena": {"enabled": False}, "mode_3v3": {"enabled": True, "auto_match_enabled": True}}}
    cn = timezone(timedelta(hours=8))
    jp = timezone(timedelta(hours=9))
    complete = "3V3打了2场，领奖/宝箱3项，每日任务已全部完成（目标5条）"
    claim_only = "3V3奖励/宝箱领取 2 项（仅领奖模式）"

    def test_beijing_opening_boundaries_and_disabled(self):
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,2,11,59,tzinfo=self.jp)), [])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,2,12,0,tzinfo=self.jp)), ["mode_3v3_open"])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,3,4,59,tzinfo=self.cn)), ["mode_3v3_open"])
        self.assertEqual(scheduled_game_event_ids(self.cfg, datetime(2027,1,3,5,0,tzinfo=self.cn)), [])
        self.assertEqual(scheduled_game_event_ids({"duel":{"arena":{"enabled":False},"mode_3v3":{"enabled":False}}},datetime(2027,1,2,11,0,tzinfo=self.cn)), [])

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


if __name__ == "__main__":
    unittest.main()
