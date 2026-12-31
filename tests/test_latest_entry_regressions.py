"""Offline regressions for 2026-12-28 event entry failures."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from nmd3.tasks.basic_daily import BattlePassTask
from nmd3.tasks.parrot_parity import SnowRealmDailyTask

class BPVision:
    def read_text_concat(self, img, roi=None):
        if roi in ((330,580,520,695),(315,575,585,705)):
            return "今日试炼进度 200" if img=="daily" else ""
        return "试炼奖励 月度试炼 每日试炼" if roi==(520,45,1265,135) else ""
    def has_text(self,img,kws,roi=None):
        return img=="reward" and roi==(620,560,1265,718)
    def find_text(self,img,kws,roi=None):
        return SimpleNamespace(text="每日试炼",cx=1151,cy=92) if roi==(1040,45,1265,135) else None

class BPNav:
    def __init__(self,succeed=True):
        self.vision=BPVision();self.taps=[];self.succeed=succeed
    def capture(self,**kw):
        return "daily" if len(self.taps)>=2 and self.succeed else "reward"
    def tap(self,x,y,**kw):
        self.taps.append((x,y))
    def sleep(self,_): pass

class SnowVision:
    def read_text_concat(self,img,roi=None): return img
    def read_text_zones(self,img,rois): return img

class SnowNav:
    def __init__(self):
        self.vision=SnowVision();self.hubs=0
    def enter_or_reuse_hub(self,*a,**kw):
        self.hubs+=1;return True
    def clear_expected_pages(self): pass

class TestLatestEntryRegressions(unittest.TestCase):
    def test_daily_trial_retries_when_reward_tab_persists(self):
        nav=BPNav()
        self.assertEqual(BattlePassTask(nav,{})._open_daily_trial_tab(),("ready","daily","今日试炼进度 200"))
        self.assertEqual(nav.taps,[(1151,92)]*2)
    def test_daily_trial_never_infers_success_from_reward_tab(self):
        nav=BPNav(False)
        self.assertEqual(BattlePassTask(nav,{})._open_daily_trial_tab(),("unverified","reward",""))
        self.assertEqual(nav.taps,[(1151,92)]*3)
    def test_snow_entry_requires_both_modes_not_carousel_title(self):
        task=SnowRealmDailyTask(SnowNav(),{})
        self.assertFalse(task._is_snow_entry_home("集会所 雪落忍界 四象探秘"))
        self.assertFalse(task._is_snow_entry_home("雪落忍界 单人模式"))
        self.assertTrue(task._is_snow_entry_home("雪落忍界 单人模式 多人模式 任务"))
    def test_snow_missed_first_frame_retries_shared_carousel(self):
        nav=SnowNav();task=SnowRealmDailyTask(nav,{})
        page="雪落忍界 单人模式 多人模式 任务"
        with patch("nmd3.tasks.assembly.find_and_tap_assembly_card",side_effect=[None,page]) as locate:
            self.assertEqual(task._enter_event(),("entered",[]))
            self.assertEqual(locate.call_count,2)
            self.assertEqual(nav.hubs,2)
            self.assertTrue(locate.call_args.kwargs["verify_fn"](page))
            self.assertFalse(locate.call_args.kwargs["verify_fn"]("集会所 雪落忍界"))

    def test_assembly_carousel_uses_slow_inertia_free_drags_and_relocates_on_retry(self):
        from nmd3.tasks.assembly import find_and_tap_assembly_card
        swipes = []
        taps = []
        state = {"step": 0, "tap": 0}
        class _Vis:
            def has_text(self, img, kws, roi=None): return False
            def screen_diff(self, a, b, roi=None): return 20.0
            def find_text(self, img, kws, roi=None):
                if img == "page_mid":
                    return SimpleNamespace(text="悬赏令", cx=920, cy=165)
                if img == "page_settled":
                    return SimpleNamespace(text="悬赏令", cx=760, cy=165)
                return None
        class _Nav:
            vision = _Vis()
            def capture(self, **kw):
                if state["tap"] == 1:
                    return "page_settled"
                if state["tap"] >= 2:
                    return "bounty_hall"
                return "page_mid" if state["step"] == 1 else "page_0"
            def wait_stable(self, **kw): return self.capture()
            def swipe(self, x1, y1, x2, y2, ms=400, **kw):
                swipes.append((x1, x2, ms))
                state["step"] += 1
            def tap(self, x, y, **kw):
                taps.append((x, y))
                state["tap"] += 1
        res = find_and_tap_assembly_card(_Nav(), ["悬赏令"], verify_fn=lambda f: f == "bounty_hall", swipe_left_first=True)
        self.assertEqual(res, "bounty_hall")
        # Slow inertia-free drag (~500px in >=650ms) never leapfrogs middle cards
        self.assertEqual(len(swipes), 1)
        x1, x2, ms = swipes[0]
        self.assertLessEqual(abs(x1 - x2), 550)
        self.assertGreaterEqual(ms, 650)
        # Retry tap updated to settled cx=760 instead of stale cx=920
        self.assertEqual([x for x, _ in taps], [920, 760])

if __name__=="__main__": unittest.main()
