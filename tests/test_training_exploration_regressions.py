"""Real solo Training navigation and safety regressions (2026-12-28)."""
import unittest
import tempfile
from pathlib import Path
import cv2
from nmd3.core.navigator import GameNavigator
from nmd3.core.vision import VisionEngine
from nmd3.core.route import Route,RouteAction,resolve_route
from nmd3.core.route_verify import _training_difficulty_action,_training_map_matches
from nmd3.tasks.base import CombatAdapter
FIX=Path(__file__).parent/'fixtures'
class TestSoloTraining(unittest.TestCase):
    def test_real_orange_setup_is_not_first_run_hud(self):
        im=cv2.imread(str(FIX/'training_flame_setup.jpg'))
        self.assertFalse(CombatAdapter._has_bottom_run_controls(im))
        self.assertFalse(CombatAdapter.is_3v3_boss_battle(im))
    def test_record_setup_before_complete_button_is_visible(self):
        # Real prep screenshot has a loading spinner, not a 完成 button yet.
        from nmd3.core.route_verify import recording_setup_status
        im=cv2.imread(str(FIX/'training_flame_setup.jpg'))
        v=VisionEngine(Path(__file__).resolve().parents[1]/'assets'/'templates')
        self.assertEqual(recording_setup_status(v,im,'单人训练','炎之窟','困难','前半段'),'ready')
        self.assertEqual(recording_setup_status(v,im,'单人训练','炎之窟','危险','前半段'),'mismatch')
        self.assertEqual(recording_setup_status(v,im,'单人训练','炎之窟','困难','后半段'),'mismatch')
        self.assertEqual(recording_setup_status(v,im,'单人训练 进入战场','炎之窟','困难','前半段'),'selection')
    def test_real_training_relay_overrides_background_false_hud(self):
        im=cv2.imread(str(FIX/'training_relay.jpg'))
        self.assertTrue(CombatAdapter.looks_like_relay_overlay(im))
        self.assertFalse(CombatAdapter._looks_like_active_combat_hud(im))
    def test_map_picker_current_tier_from_actual_center_title(self):
        im=cv2.imread(str(FIX/'training_maps.jpg'))
        v=VisionEngine(Path(__file__).resolve().parents[1]/'assets'/'templates')
        nav=object.__new__(GameNavigator);nav.vision=v;nav.cfg={};nav.safety={}
        self.assertEqual(nav.detect_page(im),'training_maps')
        hits=v.ocr(im)
        self.assertEqual(_training_difficulty_action(hits,'危险'),'ready')
        self.assertEqual(_training_difficulty_action(hits,'困难'),(403,110))
        self.assertTrue(_training_map_matches('零隐湖','雾隐湖'))
        self.assertFalse(_training_map_matches('随机地图','雾隐湖'))
    def test_legacy_menu_recording_not_valid_game_timeline(self):
        sample=[RouteAction(t=5,kind='tap',x=1139,y=594),RouteAction(t=6.5,kind='tap',x=429,y=350),RouteAction(t=6.5,kind='tap',x=1061,y=361),RouteAction(t=13,kind='tap',x=941,y=382)]
        sample.extend(RouteAction(t=47+i,kind='tap',x=190,y=620) for i in range(8))
        self.assertTrue(Route(name='legacy',actions=sample).legacy_menu_preamble())
        self.assertFalse(Route(name='aligned',actions=[RouteAction(t=i,kind='tap',x=1090,y=620) for i in range(12)]).legacy_menu_preamble())
    def test_exact_map_difficulty_and_new_recording_priority(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rd=root/'routes';rd.mkdir()
            def save(name,difficulty,segment,recorded_at):
                Route(name=name,map_name='鸦之巢',difficulty=difficulty,segment=segment,recorded_at=recorded_at,actions=[RouteAction(t=1,kind='tap',x=1090,y=620)]).save(rd/(name+'.json'))
            save('unknown','','first','2026-12-28 18:00')
            save('hard','困难','first','2026-12-28 18:30')
            save('danger_old','危险','first','2026-12-17 10:00')
            save('danger_new','危险','first','2026-12-28 18:30')
            save('danger_second','危险','second','2026-12-28 18:35')
            self.assertEqual(resolve_route('3v3','鸦之巢',root=root,difficulty='危险').stem,'danger_new')
            self.assertEqual(resolve_route('3v3','鸦之巢',root=root,difficulty='困难').stem,'hard')
            self.assertEqual(resolve_route('3v3','鸦之巢',root=root,difficulty='危险',segment='second').stem,'danger_second')
            self.assertIsNone(resolve_route('3v3','鸦之巢',root=root,difficulty='精锐'))
if __name__=='__main__':unittest.main()
