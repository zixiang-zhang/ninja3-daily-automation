import unittest
from datetime import datetime,timezone,timedelta
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
import cv2
from nmd3.core.runner import DailyRunner,ready_rice_retry_ids,rice_retry_minimum,scheduled_game_event_ids
from nmd3.tasks.base import TaskResult
from nmd3.tasks.cabin_patrol import NinjaCabinTrainingTask,BeastPatrolTask

class SchedulerAuditTests(unittest.TestCase):
    def test_rice_reservation(self):
        ids=["village_trial","arena_daily","ninja_cabin_training"]
        self.assertEqual(ready_rice_retry_ids(ids,4),["arena_daily"])
        self.assertEqual(ready_rice_retry_ids(ids,5),["ninja_cabin_training","arena_daily"])
        self.assertEqual(ready_rice_retry_ids(ids,10),["ninja_cabin_training","arena_daily","village_trial"])
        self.assertEqual(rice_retry_minimum("village_trial",{"daily":{"ninja_cabin_training":False}}),5)
        self.assertEqual(ready_rice_retry_ids(ids,None),[])
    def test_scheduled_windows_beijing_even_on_other_pc_timezones(self):
        cn=timezone(timedelta(hours=8)); jp=timezone(timedelta(hours=9))
        cfg={"clan":{"enabled":True,"abyss_enabled":True},"duel":{"arena":{"enabled":True,"claim_daily_rank_reward":True}}}
        self.assertEqual(scheduled_game_event_ids(cfg,datetime(2027,1,1,20,59,tzinfo=jp)),[])
        self.assertEqual(scheduled_game_event_ids(cfg,datetime(2027,1,1,21,0,tzinfo=jp)),["abyss_friday"])
        self.assertEqual(scheduled_game_event_ids(cfg,datetime(2027,1,1,22,0,tzinfo=jp)),["arena_rank_reward"])
        self.assertEqual(scheduled_game_event_ids(cfg,datetime(2027,1,2,4,59,tzinfo=cn)),["arena_rank_reward"])
        self.assertEqual(scheduled_game_event_ids(cfg,datetime(2027,1,2,5,0,tzinfo=cn)),[])
        self.assertEqual(scheduled_game_event_ids({"clan":{"abyss_enabled":False},"duel":{"arena":{"enabled":False}}},datetime(2027,1,1,20,5,tzinfo=cn)),[])
    def test_timer_periodic_due_when_other_task_has_red_dot(self):
        runner=DailyRunner.__new__(DailyRunner);runner.cfg={};runner._pending_rice_ball_ids=[]
        runner.nav=SimpleNamespace(is_home=lambda im:True);runner.vision=SimpleNamespace(read_rice_balls=lambda im:5)
        def mock_cls(tid,still_running):
            t=Mock();t.task_id=tid;t.is_enabled.return_value=True;t._checkpoint_store.return_value.get_record.return_value={"summary":"running"};t._checkpoint_can_skip.return_value=still_running
            factory=Mock(return_value=t);factory.task_id=tid;return factory
        with patch("nmd3.core.runner.NinjaCabinTrainingTask",mock_cls("ninja_cabin_training",False)),patch("nmd3.core.runner.BeastPatrolTask",mock_cls("beast_patrol",True)):
            self.assertEqual(runner._due_timer_task_ids("home",exclude={"mail_claim"}),["ninja_cabin_training"])
            runner._pending_rice_ball_ids=["ninja_cabin_training"];runner.vision.read_rice_balls=lambda im:4
            self.assertEqual(runner._due_timer_task_ids("home"),[])
    def test_rice_pending_removed_only_after_verified_success(self):
        runner=DailyRunner.__new__(DailyRunner);runner._pending_rice_ball_ids=[];runner._pending_daily_retry_ids=[]
        runner._remember_safe_daily_retry(NinjaCabinTrainingTask,TaskResult("cabin","partial","饭团不足",needs_rice_ball_retry=True))
        self.assertEqual(runner._pending_rice_ball_ids,["ninja_cabin_training"])
        runner._remember_safe_daily_retry(NinjaCabinTrainingTask,TaskResult("cabin","error","进入失败"))
        self.assertEqual(runner._pending_rice_ball_ids,["ninja_cabin_training"])
        runner._remember_safe_daily_retry(NinjaCabinTrainingTask,TaskResult("cabin","ok","已继续修炼"))
        self.assertEqual(runner._pending_rice_ball_ids,[])
    def test_locked_target_identity_and_selected_preview(self):
        rng=np.random.default_rng(52);portrait=rng.integers(0,255,size=(44,46,3),dtype=np.uint8)
        preview=rng.integers(0,255,size=(60,66,3),dtype=np.uint8)
        c=NinjaCabinTrainingTask
        self.assertTrue(c.target_memory_verified("风铭·戌时",portrait,"风铭·戌时碎片"))
        self.assertFalse(c.target_memory_verified("风铭·戌时",portrait,"其他角色碎片"))
        frame=np.zeros((720,1280,3),dtype=np.uint8)
        pic=cv2.resize(portrait,None,fx=1.3,fy=1.3,interpolation=cv2.INTER_CUBIC); h,w=pic.shape[:2];frame[600:600+h,845:845+w]=pic
        self.assertIsNotNone(c.match_ninja_in_select_bar(frame,portrait,.82))
        self.assertFalse(c.selected_target_verified(frame,portrait,(875,630),preview))
        frame[:]=0;pic=cv2.resize(portrait,None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC);h,w=pic.shape[:2];frame[595:595+h,842:842+w]=pic
        frame[575:635,1140:1206]=preview
        self.assertTrue(c.selected_target_verified(frame,portrait,(875,630),preview))
        frame[575:635,1140:1206]=rng.integers(0,255,size=(60,66,3),dtype=np.uint8)
        self.assertFalse(c.selected_target_verified(frame,portrait,(875,630),preview))

if __name__=="__main__":unittest.main()
