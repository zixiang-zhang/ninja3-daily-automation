import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from nmd3.tasks.base import CombatAdapter
from nmd3.tasks.parrot_parity import SnowRealmDailyTask, _snow_ground_action_pair, _snow_ground_templates
from nmd3.core.vision import TextBox

class SnowStrategy(unittest.TestCase):
    def test_opening_and_between_bosses_conserve_swords_and_coins(self):
        taps=[]
        adb=SimpleNamespace(tap=lambda x,y,**kw:taps.append((x,y)),tap_burst=lambda pts,**kw:taps.extend(pts))
        c=CombatAdapter(SimpleNamespace(adb=adb))
        a=np.full((720,1280,3),30,np.uint8)
        a[500:570,272:342]=(30,130,235)
        a[500:570,938:1008]=(225,225,20)
        with patch.object(c,'is_upside_down_hud',return_value=False), patch.object(c,'seasonal_barrage_bands',return_value=(0,3000)),patch.object(c,'seasonal_direct_hit_px',return_value=1800):
            c._perform_auto_combat_tick(a,5,'雪落单人第1房',False,1,0,{},seasonal_event_combat=True,mvp_state={})
            self.assertEqual(taps,[])
            c._perform_auto_combat_tick(a,5,'雪落多人第1局',False,1,0,{},seasonal_event_combat=True,mvp_state={})
            self.assertEqual(taps,[])
            c._perform_auto_combat_tick(a,5,'雪落多人第1局',True,40,0,{},seasonal_event_combat=True,mvp_state={})
            self.assertIn(c.EVENT_SWORDS_XY,taps)
            taps.clear()
            c._perform_auto_combat_tick(a,5,'雪落单人第1房',True,40,0,{},seasonal_event_combat=True,mvp_state={})
            self.assertIn(c.EVENT_SWORDS_XY,taps)
    def test_multi_ult_layout_uses_actual_circular_core(self):
        import cv2
        img=np.full((720,1280,3), (170,140,70), np.uint8)
        with patch.object(CombatAdapter, '_check_ult_ring_at', return_value=True):
            self.assertIsNone(CombatAdapter.seasonal_ult_ready_xy(img))
            for xy in ((63,67),(74,376),(76,330)):
                a=img.copy()
                cv2.circle(a,xy,46,(0,0,0),-1)
                cv2.circle(a,xy,29,(20,150,250),-1)
                self.assertEqual(CombatAdapter.seasonal_ult_ready_xy(a),xy)

    def test_ground_pair_requires_both_buttons_and_correct_spacing(self):
        import cv2
        a=np.zeros((720,1280,3),np.uint8)
        t1,t2=_snow_ground_templates()
        a[500:550,500:550]=cv2.cvtColor(t1,cv2.COLOR_GRAY2BGR)
        self.assertIsNone(_snow_ground_action_pair(a))
        a[500:550,600:650]=cv2.cvtColor(t2,cv2.COLOR_GRAY2BGR)
        self.assertEqual(_snow_ground_action_pair(a),((525,525),(625,525)))
    def test_pending_match_only_clicks_once(self):
        taps=[]
        frames=iter(['雪落忍界 单人模式 多人模式','请等待战斗结束 雪落忍界 单人模式 多人模式'])
        vis=SimpleNamespace(read_text_zones=lambda img,roi:img,read_text_concat=lambda img,roi=None:img,find_text=lambda *a,**kw:TextBox('多人模式',.99,800,280,900,410))
        task=SnowRealmDailyTask(SimpleNamespace(vision=vis,tap=lambda x,y,**kw:taps.append((x,y)),sleep=lambda _:None),{})
        task._capture_raw=lambda:next(frames)
        self.assertFalse(task._enter_multi_lobby());self.assertTrue(task._multi_pending);self.assertEqual(len(taps),1)
    def test_back_to_snow_passes_frame_not_ocr_string(self):
        a=np.zeros((720,1280,3),np.uint8)
        def read(img,roi=None):
            self.assertIs(img,a);return ''
        nav=SimpleNamespace(vision=SimpleNamespace(read_text_concat=read,read_text_zones=read),sleep=lambda _:None,detect_page=lambda _: 'unknown')
        task=SnowRealmDailyTask(nav,{})
        task._capture_raw=lambda:a
        self.assertFalse(task._back_to_snow_home())

    def test_bloodshadow_free_stage_parallel_and_manual_finish(self):
        c=CombatAdapter(SimpleNamespace(adb=SimpleNamespace(),vision=SimpleNamespace(read_text_concat=lambda *a,**kw:'滑动屏幕')))
        taps=[]; swipes=[]
        c.nav.adb.tap_burst=lambda pts,**kw:taps.extend(pts)
        c.nav.adb.swipe=lambda *pts,**kw:swipes.append(pts)
        frame=np.zeros((720,1280,3),np.uint8); ms={}; last={}
        with patch.object(c,'bloodshadow_move_status',side_effect=[((True,True),(True,True)),((False,False),(True,True)),((False,False),(False,False))]),patch.object(c,'bloodshadow_cinematic',return_value=True),patch('nmd3.tasks.base.time.time',side_effect=[100.,101.,104.]):
            self.assertTrue(c._bloodshadow_ult_tick(frame,ms,last,100.,0.)[0])
            self.assertEqual(taps,[c.BLOODSHADOW_RIGHT_XY,c.BLOODSHADOW_LEFT_XY])
            self.assertTrue(c._bloodshadow_ult_tick(frame,ms,last,101.,102.)[0]);self.assertEqual(taps[-1],c.BLOODSHADOW_RIGHT_XY)
            self.assertTrue(c._bloodshadow_ult_tick(frame,ms,last,104.,103.)[0]);self.assertEqual(len(swipes),1)
    def test_solo_relic_fills_empty_and_chooses_slot_effect(self):
        state={'slot':0,'equipped':False}; taps=[]; img=np.zeros((720,1280,3),np.uint8)
        effects=['攻击力增加100%','普通效果','飞剑攻击加成','飞剑命中恢复生命，忍术能量增加']
        def tap(x,y,**kw):
            taps.append((x,y))
            if x==155: state['slot']=(164,285,405,525).index(y)
            elif x==1150: state['equipped']=True
        def read(img,roi=None):
            j=state['slot']; old='黄纸' if state['equipped'] else ('旧圣物' if j==0 else '未装备')
            if roi==(300,135,650,188):return old
            if roi==(725,135,1080,188):return '黄纸'
            if roi==(300,130,650,560):return old
            if roi==(725,130,1080,560):return '黄纸 '+effects[j]
            return '已获得秘籍 核心 力量 敏捷 功效 替换 400/1000'
        t=SnowRealmDailyTask(SimpleNamespace(vision=SimpleNamespace(read_text_concat=read),tap=tap),{});t._capture_raw=lambda:img
        self.assertEqual(t._choose_solo_relic(img,'400/1000'),'equipped')
        self.assertEqual(taps[-2:],[(155,525),(1150,547)])
    def test_solo_tome_select_then_confirm_not_refresh(self):
        stage={'n':0}; taps=[]; img=np.zeros((720,1280,3),np.uint8)
        def tap(x,y,**kw):taps.append((x,y));stage['n']+=1
        def read(img,roi=None):
            if roi:return '飞剑造成伤害时回复生命' if roi[0]<200 else '攻击加成'
            return '选择秘籍 确认领悟' if stage['n']<2 else '战斗内用时'
        v=SimpleNamespace(read_text_concat=read,find_text=lambda *a,**kw:TextBox('确认领悟',.99,700,660,846,695))
        t=SnowRealmDailyTask(SimpleNamespace(vision=v,tap=tap),{});t._capture_raw=lambda:img
        with patch.object(t,'_solo_tome_confirm_enabled',return_value=True):self.assertTrue(t._select_solo_tome(img))
        self.assertEqual(taps,[(313,380),(773,677)])

    def test_relic_self_damage_is_not_enemy_vulnerability(self):
        self.assertEqual(SnowRealmDailyTask._relic_self_damage_penalty('使敌人受到的伤害提升30%'),0)
        self.assertEqual(SnowRealmDailyTask._relic_self_damage_penalty('拾取飞镖球视为拾取2枚。受到的伤 害提升100%。'.replace(' ','')),100)
        safe=SnowRealmDailyTask._relic_effect_score('飞镖球命中造成已损失生命值30%的伤害',0,.4)
        unsafe=SnowRealmDailyTask._relic_effect_score('拾取飞镖球时视为拾取2枚。受到的伤害提升100%',0,.4)
        self.assertGreater(safe,unsafe)

    @staticmethod
    def _snow_hp_frames():
        import cv2
        from pathlib import Path
        strip = cv2.imread(str(Path(__file__).parent / "fixtures" / "snow_multi_boss_hud.png"))
        frames = []
        for y in range(0, strip.shape[0], 100):
            frame = np.zeros((720,1280,3), np.uint8)
            frame[:100,360:880] = strip[y:y+100]
            frames.append(frame)
        return frames

    def test_snow_multi_real_boss_level_and_hp_layers(self):
        expected = [(1,12),(2,14),(2,5),(2,2),(2,1),(3,23),(3,25),(None,None),(3,30),
                    (2,12),(2,8),(2,5),(2,2),(2,1),(None,None),(3,1),(2,6)]
        self.assertEqual([CombatAdapter.snow_multi_boss_health(f) for f in self._snow_hp_frames()],expected)
        bad = self._snow_hp_frames()[1].copy()
        bad[64:80,823:865] = 0
        self.assertEqual(CombatAdapter.snow_multi_boss_health(bad),(2,None))

    def test_snow_multi_ult_policy_holds_elite_tail_and_releases_final(self):
        frames = self._snow_hp_frames(); state={}; c=CombatAdapter
        self.assertTrue(c.snow_multi_ult_decision(frames[0],state,100,True)[0])
        self.assertTrue(c.snow_multi_ult_decision(frames[1],state,110,True)[0])
        self.assertFalse(c.snow_multi_ult_decision(frames[2],state,115,True)[0])
        self.assertFalse(c.snow_multi_ult_decision(frames[3],state,116,True)[0])
        self.assertFalse(c.snow_multi_ult_decision(frames[7],state,119,False)[0])
        self.assertFalse(c.snow_multi_ult_decision(frames[15],state,121,True)[0])
        self.assertTrue(c.snow_multi_ult_decision(frames[5],state,122,True)[0])
        self.assertTrue(c.snow_multi_ult_decision(frames[15],state,123,True)[0])
        self.assertTrue(c.snow_multi_ult_decision(frames[8],state,126,True)[0])
        self.assertFalse(c.snow_multi_ult_decision(frames[1],state,127,True)[0])
        # Replay the actual x6 late-burst regression from the third live run.
        state={}
        self.assertTrue(c.snow_multi_ult_decision(frames[9],state,100,True)[0])
        self.assertFalse(c.snow_multi_ult_decision(frames[16],state,106,True)[0])
        self.assertFalse(c.snow_multi_ult_decision(frames[16],state,115,True)[0])
        self.assertTrue(c.snow_multi_ult_decision(frames[8],state,120,True)[0])
        # A missed opening can still cast while healthy, not if rapidly dying.
        with patch.object(c,"snow_multi_boss_health",side_effect=[(2,14),(2,8),(2,8),(3,30)]):
            state={}
            self.assertTrue(c.snow_multi_ult_decision(frames[1],state,100,True)[0])
            self.assertFalse(c.snow_multi_ult_decision(frames[1],state,103,True)[0])
            # A pause or expired history must not undo the verified reserve.
            self.assertFalse(c.snow_multi_ult_decision(frames[1],state,115,True)[0])
            self.assertTrue(c.snow_multi_ult_decision(frames[5],state,118,True)[0])
        # Low entry counter is animation, not permanent hold if it rises.
        with patch.object(c,"snow_multi_boss_health",side_effect=[(1,5),(1,14),(1,5),(1,6),(2,16)]):
            state={}
            self.assertFalse(c.snow_multi_ult_decision(frames[0],state,100,True)[0])
            self.assertTrue(c.snow_multi_ult_decision(frames[0],state,102,True)[0])
            self.assertFalse(c.snow_multi_ult_decision(frames[0],state,110,True)[0])
            self.assertFalse(c.snow_multi_ult_decision(frames[0],state,112,True)[0])
            self.assertTrue(c.snow_multi_ult_decision(frames[1],state,130,True)[0])

    def test_snow_multi_burst_confirm_then_save_energy_and_keep_weapons(self):
        from contextlib import ExitStack
        frames=self._snow_hp_frames(); taps=[]; state={}; slots={}
        adb=SimpleNamespace(tap=lambda x,y,**kw:taps.append((x,y)),tap_burst=lambda pts,**kw:taps.extend(pts))
        c=CombatAdapter(SimpleNamespace(adb=adb))
        with ExitStack() as stack:
            for name,value in [("seasonal_ult_ready_xy",(74,376)),("is_upside_down_hud",False),
                               ("seasonal_barrage_bands",(0,0)),("seasonal_direct_hit_px",0),
                               ("is_seasonal_swords_ready",True),("is_seasonal_recall_ready",False),
                               ("is_flip_down_arrow_icon",True)]:
                stack.enter_context(patch.object(c,name,return_value=value))
            mono=stack.enter_context(patch.object(c,"is_ult_monochrome_active",return_value=False))
            subs=stack.enter_context(patch.object(c,"detect_ult_sub_orbs",return_value=[]))
            stack.enter_context(patch.object(c,"is_skill_slot_ready",side_effect=lambda img,x,y:x==380))
            clock=stack.enter_context(patch("nmd3.tasks.base.time.time",return_value=100.0))
            def tick(i,when,burst=0):
                clock.return_value=when;taps.clear()
                c._perform_auto_combat_tick(frames[i],1,"雪落多人第1局",True,40,burst,slots,seasonal_event_combat=True,mvp_state=state)
                return list(taps)
            # At second-boss entry, open; only confirmed animation consumes our policy's burst allowance.
            self.assertIn((74,376),tick(1,100))
            self.assertNotIn(2,state.get("snow_ult_used_stages",set()))
            mono.return_value=True;subs.return_value=[(185,250),(205,405)]
            self.assertIn((205,405),tick(1,102))
            self.assertIn(2,state["snow_ult_used_stages"])
            mono.return_value=False;subs.return_value=[]
            held=tick(1,116)
            self.assertNotIn((74,376),held);self.assertIn(c.EVENT_SWORDS_XY,held);self.assertIn((376,619),held)
            # A teammate's grey animation and apparent sub-orbs cannot bypass the hold.
            mono.return_value=True;subs.return_value=[(185,250),(205,405)]
            held=tick(2,118)
            self.assertNotIn((74,376),held);self.assertNotIn((205,405),held)
            mono.return_value=False;subs.return_value=[]
            self.assertIn((74,376),tick(5,120))
            # No earlier ult spent at low health even if the orb was fully charged.
            state.clear();slots.clear()
            self.assertNotIn((74,376),tick(3,130))

    def test_multi_counts_survive_lobby_reentry_and_preserve_match_limit(self):
        import time
        nav=SimpleNamespace(check_control=lambda:None,vision=SimpleNamespace(read_text_concat=lambda *a,**k:'造成伤害454万'))
        t=SnowRealmDailyTask(nav,{})
        t._multi_played_this_run=3;t._multi_claimed_this_run=2
        t._multi_pending=True;t._enter_multi_lobby=lambda:False
        self.assertEqual(t._run_multi_boss_daily(3,time.time()+600)[0],3)
        t._enter_multi_lobby=lambda:True;t._capture_raw=lambda:None
        t._is_multi_lobby=lambda _:True;t._page_text=lambda _:'造成伤害'
        t._dismiss_multi_settlement=lambda _:False
        t._claim_multi_milestones=lambda _:1
        t._locate_multi_milestone_slots=lambda _:[]
        t.parse_multi_damage_progress=lambda *_:(454,400)
        played,ok,msg=t._run_multi_boss_daily(3,time.time()+600)
        self.assertTrue(ok);self.assertEqual(played,3)
        self.assertIn('共打 3 局',msg);self.assertIn('逐档领奖 3 项',msg)
        t.parse_multi_damage_progress=lambda *_:(390,400)
        t._claim_multi_milestones=lambda _:0
        with patch.object(SnowRealmDailyTask,"auto_combat",True):
            played,ok,msg=t._run_multi_boss_daily(3,time.time()+600)
        self.assertFalse(ok);self.assertEqual(played,3);self.assertIn('当前伤害',msg)

    def test_pending_multi_retries_after_transient_lobby_miss(self):
        import time
        sleeps=[]
        nav=SimpleNamespace(check_control=lambda:None,sleep=lambda sec:sleeps.append(sec))
        t=SnowRealmDailyTask(nav,{})
        t._capture_raw=lambda:None;t._is_snow_entry_home=lambda _:True
        t._run_multi_boss_daily=__import__('unittest').mock.Mock(side_effect=[(0,False,'未能进入多人模式大厅'),(1,False,'队友仍在战斗'),(0,True,'多人日常伤害已达标(402万/400万)')])
        self.assertTrue(t._retry_pending_multi(10,time.time()+600)[0]);self.assertEqual(sleeps,[45.,45.])

if __name__=='__main__': unittest.main()
