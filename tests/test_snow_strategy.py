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

if __name__=='__main__': unittest.main()
