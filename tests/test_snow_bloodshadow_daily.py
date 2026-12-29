"""Real Bloodshadow charge samples and fail-closed solo daily entry."""
import time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2,numpy as np
from nmd3.tasks.base import CombatAdapter
from nmd3.tasks.parrot_parity import SnowRealmDailyTask

class BloodshadowDailyTests(unittest.TestCase):
    def frames(self):
        strip=cv2.imread(str(Path(__file__).parent/'fixtures'/'snow_bloodshadow_ult_ring.png'))
        out=[]
        for i in range(4):
            f=np.zeros((720,1280,3),np.uint8);f[240:440,:165]=strip[i*200:(i+1)*200];out.append(f)
        return out
    def test_real_red_white_ring_full_vs_small_gap(self):
        f=self.frames()
        self.assertEqual(CombatAdapter.bloodshadow_ult_orb(f[0]),((83,340),True))
        self.assertEqual(CombatAdapter.seasonal_ult_ready_xy(f[0],solo=True),(83,340))
        for frame in f[1:3]:
            self.assertEqual(CombatAdapter.bloodshadow_ult_orb(frame),((83,340),False))
            self.assertIsNone(CombatAdapter.seasonal_ult_ready_xy(frame,solo=True))
        self.assertEqual(CombatAdapter.bloodshadow_ult_orb(f[3]),(None,False))
    def test_full_cast_precedes_swords_and_weapons_only_on_boss(self):
        nav=SimpleNamespace(adb=Mock());c=CombatAdapter(nav);f=self.frames()[0]
        with patch.object(c,'_bloodshadow_ult_tick',return_value=(False,0.)),patch.object(c,'seasonal_barrage_bands',return_value=(0,0)),patch.object(c,'seasonal_direct_hit_px',return_value=0),patch.object(c,'is_upside_down_hud',return_value=False):
            c._perform_auto_combat_tick(f,1,'雪落单人第1房',False,1,0,{},seasonal_event_combat=True,mvp_state={})
            nav.adb.tap.assert_not_called();nav.adb.tap_burst.assert_not_called()
            ms={};last={};c._perform_auto_combat_tick(f,1,'雪落单人第1房',True,1,0,last,seasonal_event_combat=True,mvp_state=ms)
            nav.adb.tap.assert_called_once_with(83,340,jitter=2,delay_after=.02)
            nav.adb.tap_burst.assert_not_called();self.assertIn('bloodshadow_cast_probe_ts',ms)
    def test_claimed_or_claimable_overrides_stale_ratio(self):
        rows={160:'在单人模式中累计获得3个圣物 0/3 已领取',265:'在单人模式中累计击杀3个怪物 领取奖励'}
        nav=SimpleNamespace(vision=SimpleNamespace(read_text_concat=lambda frame,roi:rows.get(roi[1],'')))
        task=SnowRealmDailyTask(nav,{})
        got=task._read_solo_daily_rows(None)
        self.assertEqual(got,[('圣物',3,3),('怪物',3,3)])
        self.assertEqual(task._daily_claimed_verified,{'圣物'})
        self.assertEqual(task._solo_daily_status(got),'done')
    def test_one_claimed_or_missing_row_is_not_work(self):
        task=SnowRealmDailyTask(Mock(),{})
        for rows in ([],[('圣物',3,3)],[('怪物',0,3)]):
            self.assertEqual(task._solo_daily_status(rows),'unverified')
            self.assertFalse(task._run_solo_roguelike_daily(1,time.time()+60,rows)[1])
        task.nav.tap.assert_not_called()
        self.assertEqual(task._solo_daily_status([('圣物',1,3),('怪物',3,3)]),'needs_work')
    def test_daily_evidence_survives_overlay_and_rejects_fake_sentinel(self):
        task=SnowRealmDailyTask(Mock(),{})
        self.assertEqual(task._merge_solo_daily_rows([('圣物',3,3),('怪物',3,3)],[('圣物',0,3)]),[('圣物',3,3),('怪物',3,3)])
        self.assertEqual(task._parse_daily_task_progress('每日任务 获得圣物 已领取 成就任务'),[])
    def test_home_rejects_tasks_and_statistics(self):
        task=SnowRealmDailyTask(Mock(),{})
        with patch.object(task,'_page_text',return_value='雪落忍界 单人模式 多人模式 每日任务 成就任务'):
            self.assertFalse(task._is_snow_entry_home(None))
        with patch.object(task,'_page_text',return_value='雪落忍界 单人模式 多人模式 战斗内用时 返回佛堂'):
            self.assertFalse(task._is_snow_entry_home(None))
        with patch.object(task,'_page_text',return_value='雪落忍界 单人模式 多人模式 任务'):
            self.assertTrue(task._is_snow_entry_home(None))

    def test_pending_badge_wakes_before_45_seconds(self):
        clock=[100.];sleeps=[]
        def sleep(seconds):sleeps.append(seconds);clock[0]+=seconds
        nav=SimpleNamespace(check_control=Mock(),sleep=sleep,vision=SimpleNamespace(has_red_dot_badge=Mock(side_effect=[False,True])))
        task=SnowRealmDailyTask(nav,{})
        task._capture_raw=Mock(return_value=np.zeros((720,1280,3),np.uint8))
        task._is_snow_entry_home=Mock(return_value=True)
        with patch('nmd3.tasks.parrot_parity.time.time',side_effect=lambda:clock[0]):
            task._wait_multi_settlement_signal(200.)
        self.assertEqual(sleeps,[3.]);self.assertTrue(task._pending_multi_badge_consumed)
        nav.vision.has_red_dot_badge.assert_called_with(task._capture_raw.return_value,(905,225,970,295),threshold=.60)

    def test_persistent_badge_cannot_cause_reentry_spin(self):
        clock=[100.];sleeps=[]
        def sleep(seconds):sleeps.append(seconds);clock[0]+=seconds
        nav=SimpleNamespace(check_control=Mock(),sleep=sleep,vision=SimpleNamespace(has_red_dot_badge=Mock(return_value=True)))
        task=SnowRealmDailyTask(nav,{});task._pending_multi_badge_consumed=True
        task._capture_raw=Mock(return_value=np.zeros((720,1280,3),np.uint8));task._is_snow_entry_home=Mock(return_value=True)
        with patch('nmd3.tasks.parrot_parity.time.time',side_effect=lambda:clock[0]):
            task._wait_multi_settlement_signal(200.,max_wait=9.)
        self.assertEqual(sleeps,[3.,3.,3.])


    def test_portal_route_changes_after_monster_deficit_is_filled(self):
        r=SnowRealmDailyTask._solo_portal_priority
        self.assertLess(r('圣物',True,100,True,True),r('圣物',False,200,True,True))
        self.assertLess(r('圣物',False,200,False,True),r('圣物',True,100,False,True))
        self.assertLess(r('战斗',True,100,True,False),r('圣物',False,200,True,False))

    def test_actual_shrine_and_transparent_portal(self):
        pair=cv2.imread(str(Path(__file__).parent/'fixtures'/'snow_shrine_portal_pair.png'))
        frames=[]
        for row in range(2):
            f=np.zeros((720,1280,3),np.uint8);f[270:580,600:1280]=pair[row*310:(row+1)*310];frames.append(f)
        self.assertIsNone(SnowRealmDailyTask._solo_ice_portal(frames[0]))
        self.assertIsNotNone(SnowRealmDailyTask._solo_healing_shrine(frames[0]))
        self.assertIsNotNone(SnowRealmDailyTask._solo_ice_portal(frames[1]))

if __name__=='__main__':unittest.main()
