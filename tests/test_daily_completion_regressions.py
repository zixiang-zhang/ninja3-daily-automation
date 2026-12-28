"""Regression tests for 2026-12-28 verified daily/weekly completion issues."""
import subprocess
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
import numpy as np
from nmd3.core.adb_client import AdbClient
from nmd3.core.runner import merge_top_event_tasks,arena_rank_reward_verified
from nmd3.tasks.base import TaskResult
from nmd3.tasks.assembly import BountyDailyTask
from nmd3.tasks.basic_daily import RankPrestigeTask,LimitedEventTask
from nmd3.tasks.duel_arena import ArenaDailyTask
from nmd3.tasks.shop_summon import MaotaiGiftTask,ShenlongContractTask
from nmd3.core.vision import TextBox

FIXTURES=Path(__file__).parent/'fixtures'

class DailyCompletionTests(unittest.TestCase):
    def test_clan_prep_abyss_lobby_is_valid_intermediate(self):
        from nmd3.tasks.clan import CLAN_DAILY_PAGES,ClanDailyTask
        from nmd3.core.navigator import GameNavigator
        self.assertIn("abyss_home",CLAN_DAILY_PAGES)
        self.assertNotIn("home",CLAN_DAILY_PAGES)
        self.assertNotIn("shop",CLAN_DAILY_PAGES)
        # Exercise the real prep navigation with its normal page guard.
        nav=SimpleNamespace(vision=Mock(),tap=Mock(),tap_text=Mock(return_value=True))
        frames=iter(("abyss", "prep"))
        def capture(*a,**kw):
            frame=next(frames)
            self.assertIn({"abyss":"abyss_home","prep":"clan_prep"}[frame],CLAN_DAILY_PAGES)
            return frame
        nav.capture=capture
        task=ClanDailyTask(nav,{})
        task._ensure_clan_right_room=Mock(return_value=True)
        task._dismiss_stray_profile=Mock(return_value=False)
        task._is_prep_page=lambda img:img=="prep"
        with patch("nmd3.tasks.clan.read_zones_safe",return_value="深渊冒险深渊卡牌"):
            self.assertEqual(task._enter_prep_page(),"prep")
        nav.tap_text.assert_called_once()
        self.assertEqual(nav.tap_text.call_args.args[0],"备战副本")

    def test_bounty_recheck_uses_verified_hall_and_resolves_partial(self):
        nav=SimpleNamespace(vision=Mock(),switch_squad_preset=Mock(),enter_or_reuse_hub=Mock(return_value=True),exit_to_hub_or_home=Mock())
        cfg={'assembly':{'bounty':{'buy_cd_books_ninbi':False,'claim_free_reward_count':False,'auto_join_daily':False,'join_call_bounty':False,'claim_daily_200_blood':True}}}
        task=BountyDailyTask(nav,cfg)
        task._enter_bounty_hall=Mock(return_value='hall')
        task._is_bounty_hall=Mock(return_value=True)
        task._claim_200_dragon_blood=Mock(side_effect=[(False,'200龙血任务未领满'),(True,'200龙血任务今日已全领(2/2)')])
        with patch.object(task,'read_hall_remaining_counts',return_value=(0,0,1)):
            result=task.run()
        self.assertEqual(result.status,'ok');self.assertIn('战后复核',result.summary)
        self.assertEqual(task._claim_200_dragon_blood.call_count,2)
        task._enter_bounty_hall.return_value=None
        self.assertFalse(task._recheck_200_dragon_blood()[0]);self.assertEqual(task._claim_200_dragon_blood.call_count,2)

    def test_200_blood_switch_off_never_rechecks(self):
        nav=SimpleNamespace(vision=Mock(),switch_squad_preset=Mock(),enter_or_reuse_hub=Mock(return_value=True),exit_to_hub_or_home=Mock())
        task=BountyDailyTask(nav,{'assembly':{'bounty':{'buy_cd_books_ninbi':False,'claim_free_reward_count':False,'auto_join_daily':False,'join_call_bounty':False,'claim_daily_200_blood':False}}})
        task._enter_bounty_hall=Mock(return_value='hall');task._claim_200_dragon_blood=Mock()
        with patch.object(task,'read_hall_remaining_counts',return_value=(0,0,1)):
            self.assertEqual(task.run().status,'ok')
        task._claim_200_dragon_blood.assert_not_called()

    def test_adb_focus_timeout_reconnects_same_serial_not_fake_empty(self):
        a=object.__new__(AdbClient);a._exec_shell_fast=Mock(return_value=None);a.ensure_connected=Mock(return_value='same');a.close_shell=Mock();a._connected=False
        a._run_adb=Mock(side_effect=[subprocess.TimeoutExpired('adb',8),SimpleNamespace(returncode=0,stdout=b'game')])
        with patch('nmd3.core.adb_client.time.sleep'):
            self.assertEqual(a.get_foreground_focus(),'game')
        self.assertEqual(a.ensure_connected.call_count,2)
        self.assertTrue(all(x.args[0][1]=='same' for x in a._run_adb.call_args_list))
        a._run_adb.side_effect=subprocess.TimeoutExpired('adb',8)
        with patch('nmd3.core.adb_client.time.sleep'),self.assertRaisesRegex(RuntimeError,'重连仍未恢复'):
            a.get_foreground_focus()

    def test_cat_disabled_actual_frame_is_dark_not_gray(self):
        frame=np.zeros((720,1280,3),np.uint8);frame[520:640,1050:1270]=cv2.imread(str(FIXTURES/'arena_cat_chest_disabled.png'))
        b=TextBox('一键领取',.99,1141,560,1241,591);vision=SimpleNamespace(has_red_dot=lambda *a:False)
        self.assertTrue(ArenaDailyTask._cat_chest_button_disabled(frame,b,vision))
        bright=frame.copy();bright[545:603,1100:1267]=(50,210,250)
        self.assertFalse(ArenaDailyTask._cat_chest_button_disabled(bright,b,vision))

    def test_contract_milestone_real_glow_and_counter_reset(self):
        strip=cv2.imread(str(FIXTURES/'shenlong_milestone_glow.png'));frames=[]
        for i in range(2):
            im=np.zeros((720,1280,3),np.uint8);im[510:605,1150:1268]=strip[i*95:(i+1)*95];frames.append(im)
        self.assertTrue(ShenlongContractTask._contract_milestone_glowing(frames[0]));self.assertFalse(ShenlongContractTask._contract_milestone_glowing(frames[1]))
        def read(im,roi):return ('已领取30次' if im is frames[0] else '已领取0次') if roi==(20,545,220,605) else '30次'
        nav=SimpleNamespace(vision=SimpleNamespace(read_text_concat=read),tap=Mock(),dismiss_reward_popups=Mock(),capture=Mock(return_value=frames[1]),sleep=Mock())
        task=ShenlongContractTask(nav,{});task._is_contract_modal_open=Mock(return_value=True)
        ok,msg=task._claim_contract_milestone(frames[0]);self.assertTrue(ok);self.assertIn('30→0',msg);nav.tap.assert_called_once()
        self.assertTrue(task._claim_contract_milestone(frames[1])[0]);self.assertEqual(nav.tap.call_count,1)

    def test_rank_weekly_live_prompt_and_post_claim_benefits(self):
        ready='ready';done='done'
        nav=SimpleNamespace(detect_page=lambda im:'rank',vision=SimpleNamespace(read_text_concat=lambda im,roi: '点击领取每周随机道具！' if im==ready else '得分加成+200% 忍币加成+200% 每周随机获得道具8个 接力次数增加到2次',has_text=lambda *a,**k:True),tap=Mock(),dismiss_reward_popups=Mock(),capture=Mock(return_value=done),sleep=Mock())
        task=RankPrestigeTask(nav,{'safety':{'_disable_checkpoint_write':True}});task._weekly_rank_record=Mock(return_value=None)
        self.assertTrue(task._check_weekly_rank_items(ready)[0]);nav.tap.assert_called_once()
        self.assertTrue(task._check_weekly_rank_items(done)[0]);self.assertEqual(nav.tap.call_count,1)

    def test_top_event_merge_only_when_both_selected_enabled(self):
        classes=[MaotaiGiftTask,LimitedEventTask];cfg={'daily':{'maotai_daily_gift':True,'limited_event_claim':True}}
        self.assertEqual(merge_top_event_tasks(classes,cfg),[LimitedEventTask]);self.assertEqual(merge_top_event_tasks([MaotaiGiftTask],cfg),[MaotaiGiftTask])
        cfg['daily'].update(limited_event_claim=False,cum_recharge_daily=False)
        self.assertEqual(merge_top_event_tasks(classes,cfg),classes)

    def test_rank_schedule_requires_rank_specific_verified_fact(self):
        name=ArenaDailyTask.display_name
        self.assertFalse(arena_rank_reward_verified([]))
        self.assertFalse(arena_rank_reward_verified([TaskResult(name,'partial','排行榜奖励点击后仍在（未核验）')]))
        self.assertFalse(arena_rank_reward_verified([TaskResult(name,'ok','周常已完成')]))
        self.assertTrue(arena_rank_reward_verified([TaskResult(name,'partial','其他任务部分完成',details=['已领排行榜奖励'])]))

    def test_game_day_uses_china_reset_even_with_japan_host(self):
        task=RankPrestigeTask(SimpleNamespace(),{})
        self.assertEqual(task._game_day(datetime(2026,12,28,5,30,tzinfo=timezone(timedelta(hours=9)))).isoformat(),'2026-12-27')
        self.assertEqual(task._game_day(datetime(2026,12,28,6,5,tzinfo=timezone(timedelta(hours=9)))).isoformat(),'2026-12-28')

    def test_timer_checkpoint_expires_without_reopening_panel(self):
        from nmd3.tasks.base import BaseTask
        rec={'summary':'当前巡逻中(2小时47分后巡逻结束)','completed_at':'2026-12-28T15:52:00'}
        self.assertTrue(BaseTask._checkpoint_timer_still_running(rec,datetime(2026,12,28,17,0)))
        self.assertFalse(BaseTask._checkpoint_timer_still_running(rec,datetime(2026,12,28,18,38)))
        self.assertFalse(BaseTask._checkpoint_timer_still_running({'summary':'修炼进行中，已保护取消','completed_at':rec['completed_at']},datetime(2026,12,28,17,0)))
        rec['summary']='已派遣巡逻并核验: 忍之谷(4小时, 3小时59分后巡逻结束)'
        self.assertTrue(BaseTask._checkpoint_timer_still_running(rec,datetime(2026,12,28,19,45)))
        self.assertFalse(BaseTask._checkpoint_timer_still_running(rec,datetime(2026,12,28,19,50)))

    def test_clan_war_requires_final_verified_scan_not_partial(self):
        from nmd3.tasks.clan import clan_war_verified_complete
        self.assertFalse(clan_war_verified_complete('家族战只查一轮：领箱1个，未见可领宝箱'))
        self.assertFalse(clan_war_verified_complete('家族战领箱完成，完整复查，2个宝箱未核验'))
        self.assertTrue(clan_war_verified_complete('家族战领箱完成：领箱5个，已从顶到底完整复查无剩余可领宝箱并退出（总结区奖励已核验领取，无需额外参战）'))

    def test_old_checkpoint_without_required_evidence_not_trusted(self):
        t=BountyDailyTask(SimpleNamespace(),{'assembly':{'bounty':{'claim_daily_200_blood':True}}})
        self.assertFalse(t._checkpoint_can_skip({'summary':'每日悬赏已为0'}))
        self.assertTrue(t._checkpoint_can_skip({'summary':'每日悬赏已为0；200龙血任务今日已全领(2/2，本次领取0项已核验)'}))
        t=ShenlongContractTask(SimpleNamespace(),{})
        self.assertFalse(t._checkpoint_can_skip({'summary':'神龙契约今日已领取(已核验)'}))
        self.assertTrue(t._checkpoint_can_skip({'summary':'神龙契约今日已领取(已核验)；神龙累计奖励进度0/30(未到领取条件)'}))

    def test_real_wudao_and_abyss_cards_are_not_combat(self):
        from nmd3.core.navigator import GameNavigator
        from nmd3.core.vision import VisionEngine
        nav=object.__new__(GameNavigator);nav.vision=VisionEngine(Path(__file__).resolve().parents[1]/'assets'/'templates');nav.cfg={};nav.safety={}
        w=cv2.imread(str(FIXTURES/'wudao_lobby.jpg'));a=cv2.imread(str(FIXTURES/'abyss_cards_closed.jpg'))
        self.assertEqual(nav.detect_page(w),'wudao')
        self.assertEqual(nav.detect_page(a),'abyss_cards')

if __name__=='__main__':unittest.main()
