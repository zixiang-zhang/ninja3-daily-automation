"""Squad plan list numbering and activation verification (live 2026-12-30)."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from nmd3.core.navigator import GameNavigator
from nmd3.core.vision import TextBox

class SquadPresetTests(unittest.TestCase):
    def test_zero_skips_but_old_master_cannot_bypass_verification(self):
        nav = object.__new__(GameNavigator)
        nav.cfg = {"squad": {"enabled": False}}
        nav.goto_home_entry = Mock(return_value=False)
        self.assertTrue(nav.switch_squad_preset(0))
        self.assertFalse(nav.switch_squad_preset(12))
        nav.goto_home_entry.assert_not_called()
        self.assertFalse(nav.switch_squad_preset(1))
        nav.goto_home_entry.assert_called_once()

    def test_using_badge_must_belong_to_selected_name(self):
        nav=object.__new__(GameNavigator)
        img=np.zeros((720,1280,3),np.uint8);img[140:185,35:215]=(0,220,255)
        def b(t,x,y):return TextBox(t,.99,x-24,y-8,x+24,y+8)
        nav.vision=SimpleNamespace(ocr=Mock(return_value=[b("日常（勿动）",128,163),b("使用中",75,127)]),find_text=Mock(return_value=b("一键上阵",1136,679)))
        self.assertEqual(nav._squad_selection(img,"日常（勿动）"),(True,True))
        nav.vision.ocr.return_value=[b("日常（勿动）",128,163),b("使用中",75,263)]
        self.assertEqual(nav._squad_selection(img,"日常（勿动）"),(True,False))
        self.assertEqual(nav._squad_selection(img,"别的方案"),(False,False))

    def test_slot_two_activates_named_plan_after_confirmation(self):
        nav=object.__new__(GameNavigator);nav.cfg={"squad":{"enabled":True}}
        nav.goto_home_entry=Mock(return_value=True);nav.capture=Mock(side_effect=["squad","list","selected","preview","confirm","active"])
        nav.check_control=Mock();nav.sleep=Mock();nav.tap=Mock();nav.return_home=Mock(return_value=True);nav.clear_expected_pages=Mock()
        nav.detect_page=Mock(return_value="squad")
        nav._squad_gold=Mock(side_effect=lambda f,roi:f=="selected")
        nav._squad_selection=Mock(side_effect=lambda f,n:(f in ("preview","active"),f=="active"))
        def read(f,roi=None):
            if roi==(280,96,1000,155):return "方案选择" if f in ("list","selected") else ""
            if roi==(536,172,732,220):return "双焰-紫源"
            if roi==(280,250,1030,455):return "是否将双焰-紫源装备为当前方案？" if f=="confirm" else ""
            return ""
        nav.vision=SimpleNamespace(read_text_concat=Mock(side_effect=read),is_safe_non_jade_roi=Mock(return_value=True),find_text=Mock(side_effect=lambda f,t,roi=None,exact=False:TextBox(t,.99,roi[0]+10,roi[1]+10,roi[0]+40,roi[1]+30)))
        self.assertTrue(nav.switch_squad_preset(2))
        self.assertIn((634,196),[c.args[:2] for c in nav.tap.call_args_list])
        self.assertEqual(nav.tap.call_count,5)

if __name__=="__main__":unittest.main()
