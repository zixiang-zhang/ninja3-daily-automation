import unittest
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nmd3.core.runner import DailyRunner, scheduled_game_event_ids
from nmd3.core.task_progress import progress_state
from nmd3.tasks.basic_daily import FriendRiceBallTask, RedeemCodeTask, RedDotSweepTask, BattlePassTask
from nmd3.tasks.duel_arena import ArenaDailyTask
from nmd3.tasks.parrot_parity import WudaoDahuiTask
from nmd3.tasks.clan import ClanDailyTask
from nmd3.core.resilience import CheckpointStore

CN=timezone(timedelta(hours=8))

class CompletionPolicy(unittest.TestCase):
    def test_daily_friend_requires_both_enabled_caps(self):
        task=FriendRiceBallTask(SimpleNamespace(),{})
        self.assertTrue(task._checkpoint_can_skip({"summary":"饭团今日已领取: 15/15；列表补送: 0人(已达每日赠送上限)"}))
        self.assertFalse(task._checkpoint_can_skip({"summary":"饭团今日已领取: 9/15；列表补送: 0人(已达每日赠送上限)"}))
        self.assertFalse(task._checkpoint_can_skip({"summary":"饭团今日已领取: 15/15；列表补送: 1人"}))
        self.assertTrue(FriendRiceBallTask(SimpleNamespace(),{"daily":{"friend_list_extra_send":False}})._checkpoint_can_skip({"summary":"饭团今日已领取: 10/15 → 15/15"}))

    def test_dynamic_mail_chat_and_codes_not_permanently_sealed(self):
        for cls in (RedeemCodeTask,RedDotSweepTask):
            self.assertFalse(cls(SimpleNamespace(),{})._checkpoint_can_skip({"summary":"已完成"}))
        self.assertEqual(progress_state("redeem_codes","ok","已核对最新兑换码"),"checked")
        self.assertEqual(progress_state("red_dot_sweep","ok","领2个钱袋"),"checked")

    def test_wudao_points_not_knockout_current_calendar(self):
        cfg={"parrot":{"duel":{"wudao_dahui":True,"wudao_guess":True}}}
        dt=datetime(2026,12,30,20,45,tzinfo=CN)
        self.assertIsNone(DailyRunner.is_wudao_knockout_preempt_due(cfg,now_utc=dt))
        self.assertIn("wudao_points_open",scheduled_game_event_ids(cfg,dt))
        self.assertFalse(any(x.startswith("wudao_guess_") for x in scheduled_game_event_ids(cfg,dt)))
        self.assertEqual(DailyRunner.is_wudao_knockout_preempt_due(cfg,now_utc=dt+timedelta(days=1))[0],"knockout")
        self.assertIn("wudao_guess_final_verify",scheduled_game_event_ids(cfg,datetime(2026,12,31,22,16,tzinfo=CN)))
        self.assertIn("wudao_guess_final_verify",scheduled_game_event_ids(cfg,datetime(2027,1,1,1,0,tzinfo=CN)))
        self.assertNotIn("wudao_guess_final_verify",scheduled_game_event_ids(cfg,datetime(2027,1,1,5,5,tzinfo=CN)))
        task=WudaoDahuiTask(SimpleNamespace(),cfg)
        self.assertFalse(task._checkpoint_can_skip({"summary":"按实际阶段复核；不标全天完成"}))
        self.assertTrue(task._checkpoint_can_skip({"summary":"武道大会今日全部已核验完成；领奖已核验"}))

    def test_arena_evening_receipt_completes_daytime_record(self):
        cfg={"duel":{"arena":{"enabled":True,"claim_daily_rank_reward":True,"boss_lady_quiz":False,"weekly_auto_run":False}}}
        task=ArenaDailyTask(SimpleNamespace(),cfg)
        store=Mock();task._checkpoint_store=Mock(return_value=store)
        dayrec={"summary":"未到北京时间21:00排行榜领奖时间，等待晚间调度"}
        with patch.object(task,"rank_reward_window",return_value=True):
            store.get_record.return_value=None
            self.assertFalse(task._checkpoint_can_skip(dayrec))
            store.get_record.return_value={"summary":"已领排行榜奖励"}
            self.assertTrue(task._checkpoint_can_skip(dayrec))

    def test_clan_and_battlepass_verified_completion(self):
        task=ClanDailyTask(SimpleNamespace(),{"clan":{"clan_war":False}})
        self.assertTrue(task._checkpoint_can_skip({"summary":"免费祈福已完成(已核验)；家族首领：本周首领全部击杀并核验领奖；备战副本3个模块奖励全部已领取"}))
        self.assertFalse(task._checkpoint_can_skip({"summary":"免费祈福已完成(已核验)；备战副本未全部完成"}))
        bp=BattlePassTask(SimpleNamespace(),{})
        self.assertTrue(bp._checkpoint_can_skip({"summary":"今日试炼进度 150"}))
        self.assertFalse(bp._checkpoint_can_skip({"summary":"今日试炼进度 140"}))

    def test_green_only_for_completed_game_day(self):
        for tid in ("daily_signin","snow_realm_event","friend_rice_ball","wudao_dahui"):
            self.assertEqual(progress_state(tid,"skipped","今日已完成(checkpoint 2026-12-30T10:00:00)，断点续做跳过"),"completed")
        self.assertEqual(progress_state("beast_patrol","ok","当前巡逻中(3小时)"),"waiting")
        self.assertEqual(progress_state("mode_3v3","skipped","未开放；待开放后定时补做"),"waiting")
        self.assertEqual(progress_state("arena_daily","ok","未到北京时间21:00排行榜领奖时间"),"waiting")
        self.assertEqual(progress_state("arena_daily","skipped","配置已关闭"),"skipped")
        self.assertEqual(progress_state("daily_signin","pending","新游戏日"),"pending")
        self.assertEqual(progress_state("snow_realm_event","partial","未核验"),"partial")

    def test_mimic_depletion_is_waiting_not_daily_completion(self):
        summary = "特训点已清零(0/3)；特训点复查倒计时1小时0分0秒"
        checkpoint = "今日已完成(checkpoint 2026-12-31T10:00:00)，断点续做跳过；"
        self.assertEqual(progress_state("mimic_training", "ok", summary), "waiting")
        self.assertEqual(progress_state("mimic_training", "skipped", checkpoint + summary), "waiting")
        self.assertEqual(progress_state("mimic_training", "ok", "特训点已清零(0/3)；恢复时间未读出，稍后复查"), "waiting")
        self.assertEqual(progress_state("mimic_training", "ok", "拟态特训活动已结束，任务奖励已核验无待领"), "completed")
        self.assertEqual(progress_state("mimic_training", "skipped", checkpoint + "拟态特训活动已结束，任务奖励已核验无待领"), "completed")
        self.assertEqual(progress_state("mimic_training", "skipped", checkpoint + "拟态特训活动已结束，已核验任务奖励并安全退出"), "checked")
        self.assertEqual(progress_state("mimic_training", "partial", "拟态特训活动已结束，任务奖励未完整核验或仍有待领"), "partial")
        self.assertEqual(progress_state("mimic_training", "skipped", "配置已关闭"), "skipped")
        self.assertEqual(progress_state("mimic_training", "partial", summary), "partial")
        self.assertEqual(progress_state("mimic_training", "skipped", checkpoint), "checked")

    def test_checkpoint_game_day_reset_japan_host(self):
        task=FriendRiceBallTask(SimpleNamespace(),{})
        jp=timezone(timedelta(hours=9))
        self.assertEqual(str(task._game_day(datetime(2026,12,31,6,4,tzinfo=jp))),"2026-12-30")
        self.assertEqual(str(task._game_day(datetime(2026,12,31,6,5,tzinfo=jp))),"2026-12-31")

if __name__=="__main__": unittest.main()
