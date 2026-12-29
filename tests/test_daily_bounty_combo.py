"""双焰小椒每日悬赏 11 连招。只模拟帧和 ADB，不连接游戏。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from nmd3.tasks.base import CombatAdapter


class DailyBountyComboTests(unittest.TestCase):
    def setUp(self):
        self.ca = CombatAdapter(Mock())
        self.ca.has_boss_warning_banner = Mock(return_value=False)
        self.ca.is_skill_slot_ready = Mock(return_value=False)
        self.ca.has_danger_ahead = Mock(return_value=False)
        self.ca._has_top_left_ult_orb = Mock(return_value=False)
        self.ca.is_ult_monochrome_active = Mock(return_value=False)
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.state = {}
        self.slots = {}
        self.until = 0.0
        self.upper, self.lower = self.ca.ULT_SUB_ORBS
        self.open = self.ca.ULTIMATE_MID_LOW_XY
        self.third = self.ca.ULTIMATE_XY

    def tick(self, elapsed, *, charged=False, fork=False, ring=False, gold=False, hp=False,
             label="每日悬赏(A)"):
        self.ca.detect_ultimate_ready_xy = Mock(return_value=(
            self.third if gold else self.open if charged else None
        ))
        self.ca.active_ult_ring_sectors_81_338 = Mock(return_value=11 if ring else 0)
        self.ca.is_fire_fork_sub_orb1_ready = Mock(return_value=fork)
        self.ca.is_3rd_ult_finisher_ready = Mock(return_value=gold)
        with patch("nmd3.tasks.base.time.time", return_value=100.0 + elapsed):
            self.until, _, _ = self.ca._perform_auto_combat_tick(
                self.frame, tick=1, label=label, boss_exposed=hp, hud_elapsed=elapsed,
                ult_burst_until=self.until, last_slot_tap=self.slots,
                bounty_mvp_burst=True, mvp_state=self.state,
            )

    def ult_taps(self):
        return [call.args[:2] for call in self.ca.nav.adb.tap.call_args_list
                if call.args[:2] not in (self.ca.JUMP_XY, self.ca.FLIP_XY)]

    def start_11(self):
        self.tick(12, charged=True)
        self.tick(13.6, fork=True)
        self.tick(14)
        self.tick(16.45, fork=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper])

    def test_delayed_opening_uses_actual_taps_and_ring_when_fork_detection_misses(self):
        self.tick(11.99, charged=True)
        self.tick(12.1)
        self.assertEqual(self.ult_taps(), [])
        self.tick(13, charged=True)
        self.tick(13.7)
        self.tick(14.5, ring=True)
        self.assertEqual(self.ult_taps(), [self.open])
        self.tick(14.6, ring=True)
        self.tick(17.4, ring=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper])
        self.tick(17.46, ring=True)
        self.tick(17.8, ring=True, fork=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper])

    def test_no_blind_upper_and_retry_resets_timer(self):
        self.tick(12, charged=True)
        self.tick(13.7)
        self.assertEqual(self.ult_taps(), [self.open])
        self.tick(14, charged=True)
        self.tick(14.5, ring=True)
        self.assertEqual(self.ult_taps(), [self.open, self.open])
        self.tick(15.7, ring=True)
        self.assertEqual(self.ult_taps(), [self.open, self.open, self.upper])

    def test_flicker_and_lingering_glow_do_not_add_taps(self):
        self.tick(12, charged=True)
        self.tick(13.6, fork=True)
        self.tick(13.95, fork=True)
        self.tick(14)
        self.tick(14.5, fork=True)
        self.tick(15.8, fork=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper])
        self.tick(16.45, fork=True)
        self.tick(16.8, fork=True)
        self.tick(17.3, fork=True)
        self.tick(18.5, hp=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper])
        self.tick(18.9, hp=True, gold=True)
        self.tick(19.4, hp=True, gold=True)
        self.tick(21.1, hp=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper, self.third])

    def test_no_timeout_release_even_when_burst_window_expires(self):
        self.start_11()
        for t in (19, 23.6, 26.6):
            self.tick(t, gold=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper])
        self.tick(27, gold=True, hp=True)
        self.tick(27.3, gold=True, hp=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper, self.third])

    def test_previous_hp_or_previous_gold_is_insufficient(self):
        self.start_11()
        self.tick(18.4, hp=True)
        self.tick(18.9, gold=True)
        self.tick(19.3, hp=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper])
        self.tick(19.7, gold=True, hp=True)
        self.assertEqual(self.ult_taps()[-1], self.third)

    def test_early_warning_opens_as_soon_as_charged_then_waits_for_hp(self):
        self.ca.has_boss_warning_banner.return_value = True
        self.tick(5)
        self.tick(6.6)
        self.assertEqual(self.ult_taps(), [])
        self.tick(7, charged=True)
        self.tick(8.6, fork=True)
        self.tick(11.46, fork=True)
        self.tick(14, gold=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper])
        self.tick(16, gold=True, hp=True)
        self.assertEqual(self.ult_taps()[-1], self.third)

    def test_no_probe_after_finisher_and_next_charged_ult_resets_combo(self):
        self.start_11()
        self.tick(19, gold=True, hp=True)
        self.tick(27, hp=True)
        self.assertEqual(self.ult_taps(), [self.open, self.upper, self.upper, self.third])
        self.tick(36, charged=True, hp=True)
        self.tick(37.6, fork=True, hp=True)
        self.assertEqual(self.ult_taps()[-2:], [self.open, self.upper])

    def test_call_bounty_keeps_separate_short_runway(self):
        self.ca.has_boss_warning_banner.return_value = True
        self.tick(5, charged=True, label="召令悬赏(S)")
        self.tick(6.6, fork=True, label="召令悬赏(S)")
        self.assertEqual(self.ult_taps(), [self.open, self.upper])


class DailyBountyFrameTests(unittest.TestCase):
    def test_bounty_113_burst_rapid_1_ready_1_boss_3_and_no_false_orb(self):
        import cv2

        def _make_fork_frame(with_fork: bool, with_white_cyan_fake: bool = False, with_3rd_gold: bool = False) -> np.ndarray:
            hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
            if with_fork:
                for cx, cy in CombatAdapter.ULT_SUB_ORBS:
                    cv2.circle(hsv, (cx, cy), 32, (20, 190, 248), -1)
            if with_white_cyan_fake:
                hsv[290:370, 142:222] = (0, 0, 20)
                cv2.circle(hsv, (182, 330), 22, (90, 20, 240), -1)
            if with_3rd_gold:
                cv2.circle(hsv, CombatAdapter.ULTIMATE_XY, 40, (22, 200, 245), -1)
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        fork_img = _make_fork_frame(True)
        cd_img = _make_fork_frame(False, with_white_cyan_fake=True)
        fin3_img = _make_fork_frame(False, with_3rd_gold=True)
        # Crimson WARNING!! banner over the left side MUST NOT trigger fork detector!
        warn_hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
        warn_hsv[180:460, 120:260] = (3, 240, 240)
        warn_img = cv2.cvtColor(warn_hsv, cv2.COLOR_HSV2BGR)
        self.assertTrue(CombatAdapter.is_fire_fork_sub_orb1_ready(fork_img))
        self.assertFalse(CombatAdapter.is_fire_fork_sub_orb1_ready(cd_img))
        self.assertFalse(CombatAdapter.is_fire_fork_sub_orb1_ready(warn_img))
        self.assertTrue(CombatAdapter.is_3rd_ult_finisher_ready(fin3_img))
        self.assertFalse(CombatAdapter.is_3rd_ult_finisher_ready(cd_img))
        # Fake white-cyan orb (182, 330) MUST NOT fool is_fire_fork_sub_orb1_ready!
        self.assertIn((182, 330), CombatAdapter.detect_ult_sub_orbs(cd_img))

        taps = []
        nav = SimpleNamespace(
            adb=SimpleNamespace(tap=lambda x, y, **kw: taps.append((x, y))),
            vision=SimpleNamespace(read_text_concat=lambda img, roi=None: ""),
        )
        ca = CombatAdapter(nav)
        # Simulate main Ult orb STILL glowing after opening Ult (previously Bug A blocked 1式 for 1.5~2.9s!)
        ca.detect_ultimate_ready_xy = lambda img, is_bounty=False, allow_top=True: CombatAdapter.ULTIMATE_MID_LOW_XY
        ca.has_boss_warning_banner = lambda img: False
        ca.is_ult_monochrome_active = lambda img: True
        ca.is_skill_slot_ready = lambda img, cx, cy: (cx, cy) == CombatAdapter.SECONDARY_WEAPON_XY
        ca.has_danger_ahead = lambda img: False

        ms = {}
        slots = {}
        t_clock = [100.0]
        with patch("nmd3.tasks.base.time.time", side_effect=lambda: t_clock[0]):
            # 0) Runway before t=12s with no WARNING -> holds Ult!
            ub, ur, lw = ca._perform_auto_combat_tick(
                cd_img, tick=0, label="每日悬赏(A)", boss_exposed=False, hud_elapsed=8.0,
                ult_burst_until=0.0, last_slot_tap=slots, bounty_mvp_burst=True, mvp_state=ms,
            )
            self.assertEqual(taps, [])

            # 1) t=12.0s pre-Ult runway trigger -> IMMEDIATELY opens Ult BEFORE WARNING!!
            ub, ur, lw = ca._perform_auto_combat_tick(
                cd_img, tick=1, label="每日悬赏(A)", boss_exposed=False, hud_elapsed=12.1,
                ult_burst_until=0.0, last_slot_tap=slots, bounty_mvp_burst=True, mvp_state=ms,
            )
            self.assertEqual(taps, [CombatAdapter.ULTIMATE_MID_LOW_XY])
            taps.clear()

            # 2) +1.6s: 1st fork pops out while ult_ready is STILL True -> IMMEDIATELY taps 1式 (185, 250)!
            t_clock[0] = 101.6
            ub, ur, lw = ca._perform_auto_combat_tick(
                fork_img, tick=2, label="每日悬赏(A)", boss_exposed=False, hud_elapsed=13.7,
                ult_burst_until=ub, last_slot_tap=slots, bounty_mvp_burst=True, mvp_state=ms,
            )
            self.assertEqual(taps, [(185, 250)])
            self.assertEqual(ms["sub_stage"], 1)
            taps.clear()

            # 3) +2.0s: 1st 1式 cooling down (even with fake (182,330) orb!) -> marks cooldown seen, taps NOTHING!
            t_clock[0] = 102.0
            ub, ur, lw = ca._perform_auto_combat_tick(
                cd_img, tick=3, label="每日悬赏(A)", boss_exposed=False, hud_elapsed=14.1,
                ult_burst_until=ub, last_slot_tap=slots, bounty_mvp_burst=True, mvp_state=ms,
            )
            self.assertEqual(taps, [])
            self.assertTrue(ms["sub_orb_cooldown_seen"])

            # 4) +4.4s: 2nd 1式 lights up ("好了") -> IMMEDIATELY taps 2nd 1式 (185, 250)!
            t_clock[0] = 104.4
            ub, ur, lw = ca._perform_auto_combat_tick(
                fork_img, tick=4, label="每日悬赏(A)", boss_exposed=False, hud_elapsed=16.5,
                ult_burst_until=ub, last_slot_tap=slots, bounty_mvp_burst=True, mvp_state=ms,
            )
            self.assertEqual(taps, [(185, 250)])
            self.assertEqual(ms["sub_stage"], 2)
            taps.clear()

            # 5) +7.0s: 3式 golden Tiger Head ready, Boss NOT yet exposed -> HOLDS 3式 (0 taps)!
            t_clock[0] = 107.0
            ub, ur, lw = ca._perform_auto_combat_tick(
                fin3_img, tick=5, label="每日悬赏(A)", boss_exposed=False, hud_elapsed=19.1,
                ult_burst_until=ub, last_slot_tap=slots, bounty_mvp_burst=True, mvp_state=ms,
            )
            self.assertEqual(taps, [])
            self.assertTrue(ms["sub_2nd_consumed"])
            self.assertTrue(ms["finisher_3rd_seen"])

            # 6) +8.0s: Boss HP bar appears -> fires ready weapon + 3式 (76, 330) TOGETHER on Frame 1!
            t_clock[0] = 108.0
            ub, ur, lw = ca._perform_auto_combat_tick(
                fin3_img, tick=6, label="每日悬赏(A)", boss_exposed=True, hud_elapsed=20.1,
                ult_burst_until=ub, last_slot_tap=slots, bounty_mvp_burst=True, mvp_state=ms,
            )
            self.assertEqual(taps[:2], [CombatAdapter.SECONDARY_WEAPON_XY, CombatAdapter.ULTIMATE_XY])
