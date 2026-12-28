"""Wudao tournament regressions from 2026-12-28 live TianShu group."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
import numpy as np
from nmd3.core.vision import VisionEngine
from nmd3.core.navigator import GameNavigator
from nmd3.tasks.base import CombatAdapter
from nmd3.tasks.parrot_parity import WudaoDahuiTask

ROOT=Path(__file__).resolve().parents[1]

class WudaoTests(unittest.TestCase):
    def test_actual_group_active_and_other_stages(self):
        s=WudaoDahuiTask.group_state
        self.assertEqual(s("正在进行积分赛 出战忍者"),"active")
        self.assertEqual(s("开放时间 12月30日－12月31日 出战忍者"),"future")
        self.assertEqual(s("1小时后开始入场"),"countdown")
        self.assertEqual(s("正在进行淘汰赛"),"knockout")
        self.assertEqual(s("已结束 冠军"),"settled")
        self.assertEqual(s("出战忍者"),"unknown")

    def test_confirm_only_explicit_assigned_group_prompt(self):
        f=WudaoDahuiTask.is_group_confirmation
        self.assertTrue(f("分组确认 甲组 乙组 确认"))
        self.assertTrue(f("所属组：乙组 确定"))
        self.assertFalse(f("赛事流程 积分赛规则 甲组 乙组 确认"))
        self.assertFalse(f("确认购买 乙组 消耗勾玉"))
        self.assertFalse(f("甲组 乙组"))
        self.assertFalse(f("请选择分组 甲组 乙组 确认"))
        self.assertFalse(f("确认退出战场"))

    def test_verified_gift_progress(self):
        f=WudaoDahuiTask.parse_gift_progress
        self.assertEqual(f("1V1挑战赛积分赛获胜1次0/1","获胜",1),(0,1))
        self.assertEqual(f("1V1挑战赛积分赛参加3场 1/3","参加",3),(1,3))
        self.assertIsNone(f("1V1挑战赛积分赛参加3场 1/3","获胜",1))
        self.assertIsNone(f("1V1挑战赛积分赛参加3场 4/3","参加",3))
        self.assertIsNone(f("1V1挑战赛积分赛参加3场 1/3","参加",1))

    def test_real_gift_slots_distinguish_claimed_ready_unclaimed(self):
        v=VisionEngine(ROOT/'assets/templates')
        task=WudaoDahuiTask(SimpleNamespace(vision=v),{})
        fixtures=cv2.imread(str(ROOT/'tests/fixtures/wudao_gift_states.png'))
        for i,expected in enumerate(("unclaimed","ready","claimed")):
            frame=np.zeros((720,1280,3),np.uint8)
            frame[617:719,545:879]=fixtures[i*102:(i+1)*102]
            self.assertEqual(task._gift_visual_state(frame,712),expected)
            self.assertEqual(task._gift_visual_state(frame,600),"unclaimed")
            self.assertEqual(task._gift_visual_state(frame,824),"unclaimed")

    def test_claimed_gifts_and_claim_toggle_never_click(self):
        nav=SimpleNamespace(tap=Mock())
        task=WudaoDahuiTask(nav,{})
        task._capture_raw=Mock(return_value="lobby")
        task._detail=Mock(return_value=True)
        task._gift_visual_state=Mock(side_effect=["unclaimed","claimed","ready"])
        self.assertEqual(task._read_gifts(False),[("获胜",1,None,False),("参加",1,1,True),("参加",3,3,False)])
        nav.tap.assert_not_called()

    def test_wudao_detail_detected_and_settlement_stops(self):
        nav=object.__new__(GameNavigator)
        nav.vision=VisionEngine(ROOT/'assets/templates');nav.cfg={};nav.safety={}
        frame=np.zeros((720,1280,3),np.uint8)
        frame[12:103,108:406]=cv2.imread(str(ROOT/'assets/templates/wudao_detail_title.png'))
        self.assertEqual(nav.detect_page(frame),"wudao_detail")
        fake=SimpleNamespace(save_shot=Mock(),check_control=Mock(),
            detect_page=Mock(return_value="wudao_detail"),tap=Mock(),
            vision=SimpleNamespace(ocr=Mock(return_value=[SimpleNamespace(text="武道大会 乙组 赛事流程")])))
        self.assertTrue(CombatAdapter(fake)._clear_3v3_settlement("武道大会积分赛",frame,save_settlement=False))
        fake.tap.assert_not_called()

if __name__=="__main__":unittest.main()
