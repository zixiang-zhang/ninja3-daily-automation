"""Offline & live-fixture regressions for 拟态特训 (MimicTrainingTask)."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2

from nmd3.core.navigator import GameNavigator
from nmd3.core.vision import TextBox, VisionEngine
from nmd3.tasks.base import BossRoomHelper, CombatAdapter
from nmd3.tasks.mimic_training import MimicTrainingTask
from nmd3.tasks.region_hangup import RegionHangupTask, match_region_card

FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATES = Path(__file__).resolve().parents[1] / "assets" / "templates"


class TestMimicTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vision = VisionEngine(TEMPLATES)
        cls.nav = object.__new__(GameNavigator)
        cls.nav.vision = cls.vision
        cls.nav.cfg = {}
        cls.nav.safety = {}

    def test_live_fixtures_detect_pages_and_parse_ui(self):
        main_img = cv2.imread(str(FIXTURES / "nt_main_live.png"))
        lobby_img = cv2.imread(str(FIXTURES / "nt_elite_lobby_live.png"))
        task_img = cv2.imread(str(FIXTURES / "nt_task_claimable_live.png"))
        win_img = cv2.imread(str(FIXTURES / "nt_win_settle_live.png"))
        merc_img = cv2.imread(str(FIXTURES / "nt_merchant_live.png"))
        self.assertIsNotNone(main_img)
        self.assertIsNotNone(lobby_img)
        self.assertIsNotNone(task_img)
        self.assertIsNotNone(win_img)
        self.assertIsNotNone(merc_img)

        # Page detection: 拟态特训 main, elite lobby & victory settlement
        self.assertEqual(self.nav.detect_page(main_img), "mimic_training")
        self.assertEqual(self.nav.detect_page(lobby_img), "mimic_training")
        self.assertEqual(self.nav.detect_page(win_img), "combat_settle")
        self.assertEqual(self.nav.detect_page(merc_img), "cabin")

        # Settlement confirm button (388, 586) is inside _clear_settlement_screens ROI & passes non-jade safety
        win_btn = self.vision.find_text(win_img, ["确定", "确认"], roi=(160, 460, 1240, 718), exact=True)
        self.assertIsNotNone(win_btn)
        w_local = (max(0, win_btn.x1 - 50), max(0, win_btn.y1 - 35), min(1280, win_btn.x2 + 50), min(720, win_btn.y2 + 35))
        self.assertTrue(self.vision.is_safe_non_jade_roi(win_img, w_local, strict_no_jade=True))

        # Training points on main screen: (3/3) and on lobby screen (3x upscaled pill): 3
        pts_txt = self.vision.read_text_concat(main_img, roi=(960, 580, 1265, 695))
        self.assertEqual(MimicTrainingTask.parse_main_training_points(pts_txt), (3, 3))
        probe_task = MimicTrainingTask(self.nav, {})
        self.assertTrue(probe_task._is_diff_lobby(lobby_img))
        self.assertEqual(probe_task._read_lobby_points(lobby_img), 3)

        # Claimable daily targets modal
        boxes = self.vision.ocr(task_img, roi=(180, 160, 1120, 540))
        states = MimicTrainingTask.parse_daily_targets(boxes)
        self.assertEqual(states.get("share"), "claimable")
        self.assertEqual(states.get("challenge"), "todo")
        self.assertEqual(states.get("sell"), "todo")

        # 云游商人 owned β核心 count: 5
        own_txt = self.vision.read_text_concat(merc_img, roi=(460, 340, 740, 430))
        self.assertEqual(MimicTrainingTask.parse_merchant_owned(own_txt), 5)

    def test_sell_one_core_never_taps_sell_all_and_verifies_decrement(self):
        taps = []
        frames = iter(["before", "after"])
        vis = SimpleNamespace(
            read_text_concat=lambda f, roi=None: "拥有：5" if f == "before" else "拥有：4",
            find_text=lambda f, kws, roi=None: TextBox("出售一个", 0.99, 528, 590, 629, 624),
            is_safe_non_jade_roi=lambda f, r, **kw: True,
        )
        nav = SimpleNamespace(
            vision=vis,
            capture=lambda **kw: next(frames),
            tap=lambda x, y, **kw: taps.append((x, y)),
            dismiss_reward_popups=lambda n=2: None,
        )
        task = MimicTrainingTask(nav, {})
        ok, note = task._sell_one_core()
        self.assertTrue(ok)
        self.assertIn("5->4", note)
        self.assertEqual(taps, [(578, 607)])

        # An unexplained larger drop must not authorize a follow-up bulk sale.
        frames = iter(["before", "after"])
        vis.read_text_concat = lambda f, roi=None: "拥有：5" if f == "before" else "拥有：3"
        self.assertFalse(task._sell_one_core()[0])

        # Zero cores -> refuses to tap anything
        taps.clear()
        nav.capture = lambda **kw: "zero"
        vis.read_text_concat = lambda f, roi=None: "拥有：0"
        ok0, _ = task._sell_one_core()
        self.assertFalse(ok0)
        self.assertEqual(taps, [])

        # Missing exact '出售一个' (e.g. OCR returns '全部出售') -> refuses to tap!
        vis.read_text_concat = lambda f, roi=None: "拥有：5"
        vis.find_text = lambda f, kws, roi=None: TextBox("全部出售", 0.99, 769, 589, 873, 623)
        ok_all, _ = task._sell_one_core()
        self.assertFalse(ok_all)
        self.assertEqual(taps, [])

    def test_checkpoint_skip_requires_zero_points_and_dailies_if_enabled(self):
        cfg_no_daily = {"region": {"seasonal_configs": {"拟态特训": {"enabled": True, "do_daily_tasks": False}}}}
        cfg_daily = {"region": {"seasonal_configs": {"拟态特训": {"enabled": True, "do_daily_tasks": True}}}}
        cfg_sell = {"region": {"seasonal_configs": {"拟态特训": {"enabled": True, "auto_sell_highest": True}}}}
        t0 = MimicTrainingTask(SimpleNamespace(), cfg_no_daily)
        t1 = MimicTrainingTask(SimpleNamespace(), cfg_daily)
        t2 = MimicTrainingTask(SimpleNamespace(), cfg_sell)
        self.assertTrue(t0._checkpoint_can_skip({"summary": "普通模式·精英通关3场；特训点已清零(0/3)"}))
        self.assertFalse(t1._checkpoint_can_skip({"summary": "普通模式·精英通关3场；特训点已清零(0/3)"}))
        self.assertTrue(t1._checkpoint_can_skip({"summary": "特训点已清零(0/3)；每日目标已全领(已核验)"}))
        self.assertFalse(t1._checkpoint_can_skip({"summary": "拟态特训活动已结束，已核验任务奖励并安全退出"}))
        self.assertTrue(t1._checkpoint_can_skip({"summary": "拟态特训活动已结束，任务奖励已核验无待领"}))
        # When auto_sell_highest is enabled, retaining unsold cores must NOT skip later 24h runs!
        self.assertFalse(t2._checkpoint_can_skip({"summary": "特训点已清零(0/3)；保留4个β核心待高价"}))
        self.assertTrue(t2._checkpoint_can_skip({"summary": "特训点已清零(0/3)；家族好友高价(510β币)售出4个；核心已售空"}))

    def test_live_clan_chat_and_friend_vs_nonfriend_merchant_fixtures(self):
        c0 = cv2.imread(str(FIXTURES / "nt_chat_clan_0_live.png"))
        c1 = cv2.imread(str(FIXTURES / "nt_chat_clan_1_live.png"))
        m497 = cv2.imread(str(FIXTURES / "nt_merchant_497_live.png"))
        m485 = cv2.imread(str(FIXTURES / "nt_merchant_485_live.png"))
        m_own = cv2.imread(str(FIXTURES / "nt_merchant_live.png"))
        for im in (c0, c1, m497, m485, m_own):
            self.assertIsNotNone(im)

        probe = MimicTrainingTask(self.nav, {})
        # Clan chat page 0: excludes own 372 card (no 前往), parses 485 -> 510
        cards0 = MimicTrainingTask.parse_clan_merchant_cards(self.vision.ocr(c0, roi=(0, 78, 720, 650)))
        self.assertEqual(len(cards0), 1)
        self.assertEqual(cards0[0]["price"], 485)
        self.assertEqual(cards0[0]["effective_price"], 510)
        self.assertIn("忘忧", str(cards0[0]["sender"]))
        self.assertFalse(MimicTrainingTask.has_previous_day_timestamp(self.vision.ocr(c0, roi=(0, 78, 720, 650))))

        # Clan chat page 1: parses 497 -> 522
        cards1 = MimicTrainingTask.parse_clan_merchant_cards(self.vision.ocr(c1, roi=(0, 78, 720, 650)))
        self.assertEqual(len(cards1), 1)
        self.assertEqual(cards1[0]["price"], 497)
        self.assertEqual(cards1[0]["effective_price"], 522)
        self.assertIn("灰灰", str(cards1[0]["sender"]))

        # Own merchant (372): own cabin cues present, not non-friend
        self.assertTrue(probe._is_own_cabin(m_own))
        self.assertEqual(
            MimicTrainingTask.parse_merchant_price(self.vision.read_text_concat(m_own, roi=(280, 330, 860, 560))),
            (372, 372),
        )

        # Non-friend clanmate 497: detected via bottom '添加好友' AND modal '请先添加好友'
        self.assertTrue(probe._is_visited_cabin(m497))
        self.assertTrue(probe._is_non_friend_cabin(m497))
        t497 = self.vision.read_text_concat(m497, roi=(240, 330, 880, 620))
        self.assertEqual(MimicTrainingTask.parse_merchant_price(t497), (497, 522))
        self.assertEqual(MimicTrainingTask.parse_merchant_quota(t497), (30, 70))
        self.assertIn("请先添加好友", t497)

        # Clan friend 485: NOT non-friend, effective 510, quota 50/70, owned 4, '全部出售' safe
        self.assertTrue(probe._is_visited_cabin(m485))
        self.assertFalse(probe._is_non_friend_cabin(m485))
        t485 = self.vision.read_text_concat(m485, roi=(240, 330, 880, 620))
        self.assertEqual(MimicTrainingTask.parse_merchant_price(t485), (485, 510))
        self.assertEqual(MimicTrainingTask.parse_merchant_quota(t485), (50, 70))
        self.assertEqual(MimicTrainingTask.parse_merchant_owned(t485), 4)
        sell_all_btn = self.vision.find_text(m485, ["全部出售"], roi=(640, 560, 900, 660))
        self.assertIsNotNone(sell_all_btn)
        local = (max(0, sell_all_btn.x1 - 40), max(0, sell_all_btn.y1 - 25), min(1280, sell_all_btn.x2 + 40), min(720, sell_all_btn.y2 + 25))
        self.assertTrue(self.vision.is_safe_non_jade_roi(m485, local, strict_no_jade=True))

    def test_previous_day_clan_cards_ignored(self):
        old_boxes = [
            TextBox("旧族员[精英]", 0.99, 110, 120, 260, 148),
            TextBox("12-30", 0.99, 640, 120, 700, 148),
            TextBox("快来我的小屋出售β核心吧", 0.99, 160, 160, 410, 190),
            TextBox("今日回收价格：499", 0.99, 160, 200, 360, 228),
            TextBox("前往", 0.99, 250, 240, 320, 268),
        ]
        self.assertTrue(MimicTrainingTask.has_previous_day_timestamp(old_boxes))
        self.assertEqual(MimicTrainingTask.parse_clan_merchant_cards(old_boxes), [])

    def test_highest_price_sell_decision_tree(self):
        # 1) Own 372 < 400; Clan has non-friend 497(522), quota-full 490(515), valid friend 485(510)
        visited = []
        vis = SimpleNamespace(
            read_text_concat=lambda f, roi=None: {
                "own_372": "拥有：4 今日回收价格：372",
                "m_490": "拥有：4 今日回收价格：490(515) 家族加成5% 可回收次数：0/70",
                "m_485": "拥有：4 今日回收价格：485(510) 家族加成5% 可回收次数：50/70",
            }.get(f, ""),
        )
        nav = SimpleNamespace(vision=vis, capture=lambda **kw: visited[-1] if visited else "own_372")
        task = MimicTrainingTask(nav, {})
        cands = [
            {"sender": "灰灰", "price": 497, "effective_price": 522, "depth": 1},
            {"sender": "满额族员", "price": 490, "effective_price": 515, "depth": 1},
            {"sender": "忘忧", "price": 485, "effective_price": 510, "depth": 0},
        ]
        sold_calls = []

        def fake_visit(c):
            visited.append(c["sender"])
            return True

        with patch.object(task, "_open_cabin_merchant", return_value="own_372"), \
             patch.object(task, "_close_merchant_modal"), \
             patch.object(task, "_scan_clan_chat_candidates", return_value=cands), \
             patch.object(task, "_visit_clan_candidate", side_effect=fake_visit), \
             patch.object(task, "_is_non_friend_cabin", side_effect=lambda f: f == "灰灰"), \
             patch.object(task, "_open_merchant_in_current_cabin", side_effect=lambda: "m_490" if visited[-1] == "满额族员" else "m_485"), \
             patch.object(task, "_sell_all_in_open_merchant", side_effect=lambda m, **kw: (sold_calls.append(m) or (4, 0, "售出4个(4->0)"))):
            sold, rem, notes = task._sell_cores_at_highest_price(400)
        self.assertEqual(visited, ["灰灰", "满额族员", "忘忧"])
        self.assertEqual(sold_calls, ["m_485"])
        self.assertEqual((sold, rem), (4, 0))
        self.assertTrue(any("510" in n for n in notes))
        self.assertIn("核心已售空", notes)

        # 2) Own 445 >= 400 and no clanmate strictly beats 445 -> sells directly at own merchant!
        vis2 = SimpleNamespace(read_text_concat=lambda f, roi=None: "拥有：5 今日回收价格：445")
        nav2 = SimpleNamespace(vision=vis2, capture=lambda **kw: "own_445")
        task2 = MimicTrainingTask(nav2, {})
        own_sold = []
        with patch.object(task2, "_open_cabin_merchant", return_value="own_445"), \
             patch.object(task2, "_close_merchant_modal"), \
             patch.object(task2, "_scan_clan_chat_candidates", return_value=[]), \
             patch.object(task2, "_sell_all_in_open_merchant", side_effect=lambda m, **kw: (own_sold.append(m) or (5, 0, "售出5个"))):
            sold2, rem2, notes2 = task2._sell_cores_at_highest_price(400)
        self.assertEqual(own_sold, ["own_445"])
        self.assertEqual((sold2, rem2), (5, 0))
        self.assertTrue(any("自己高价小屋(445" in n for n in notes2))

        # 3) Own 350 < 400 and no clan friend >= 400 -> retains all cores (ZERO sold)!
        vis3 = SimpleNamespace(read_text_concat=lambda f, roi=None: "拥有：5 今日回收价格：350")
        nav3 = SimpleNamespace(vision=vis3, capture=lambda **kw: "own_350")
        task3 = MimicTrainingTask(nav3, {})
        with patch.object(task3, "_open_cabin_merchant", return_value="own_350"), \
             patch.object(task3, "_close_merchant_modal"), \
             patch.object(task3, "_scan_clan_chat_candidates", return_value=[]), \
             patch.object(task3, "_sell_all_in_open_merchant", side_effect=AssertionError("Must NOT sell below min_price!")):
            sold3, rem3, notes3 = task3._sell_cores_at_highest_price(400)
        self.assertEqual((sold3, rem3), (0, 5))
        self.assertNotIn("核心已售空", notes3)
        self.assertTrue(any("保留5个β核心待高价" in n for n in notes3))

    def test_region_matching_and_cap_for_mimic_training(self):
        rcfg = {
            "seasonal_events": {"拟态特训": True},
            "seasonal_configs": {"拟态特训": {"enabled": True, "difficulty": "精英"}},
        }
        self.assertEqual(
            match_region_card("拟态特训-精英 忍阶限制 上忍 队伍人数：2/5 加入队伍", rcfg),
            ("event:拟态特训", "拟态特训(精英)"),
        )
        # Challenge mode cards must NOT match Normal mode config!
        self.assertIsNone(match_region_card("挑战模式-困难 忍阶限制 上忍 队伍人数：1/5 加入队伍", rcfg))
        self.assertIsNone(match_region_card("拟态特训-标准 忍阶限制 上忍 队伍人数：2/5 加入队伍", rcfg))
        self.assertTrue(RegionHangupTask._authoritative_cap("当前特训点不足，无法加入"))

    def test_daily_targets_claims_stacked_rows_sliding_up(self):
        """When 2 rows are simultaneously claimable, claiming row 1 causes row 2 to slide
        into row 1's exact Y slot (y=228). Modal-level progress verification must claim BOTH!
        """
        state = {"step": 0}
        frames = [
            # Step 0: 2 claimable rows (y=228, y=326) + 1 done (y=424)
            [
                TextBox("成功挑战一次普通模式", 0.99, 260, 210, 560, 246),
                TextBox("领取", 0.99, 945, 212, 1015, 244),
                TextBox("在云游商人处出售一个道具", 0.99, 260, 308, 590, 344),
                TextBox("领取", 0.99, 945, 310, 1015, 342),
                TextBox("分享自己小屋的云游商人一次", 0.99, 260, 406, 610, 442),
                TextBox("已领取", 0.99, 940, 408, 1020, 440),
            ],
            # Step 1: Row 1 moved to bottom '已领取', Row 2 slid UP to exact y=228 with '领取'!
            [
                TextBox("在云游商人处出售一个道具", 0.99, 260, 210, 590, 246),
                TextBox("领取", 0.99, 945, 212, 1015, 244),
                TextBox("成功挑战一次普通模式", 0.99, 260, 308, 560, 344),
                TextBox("已领取", 0.99, 940, 310, 1020, 342),
                TextBox("分享自己小屋的云游商人一次", 0.99, 260, 406, 610, 442),
                TextBox("已领取", 0.99, 940, 408, 1020, 440),
            ],
            # Step 2: All 3 rows '已领取'
            [
                TextBox("成功挑战一次普通模式", 0.99, 260, 210, 560, 246),
                TextBox("已领取", 0.99, 940, 212, 1020, 244),
                TextBox("在云游商人处出售一个道具", 0.99, 260, 308, 590, 344),
                TextBox("已领取", 0.99, 940, 310, 1020, 342),
                TextBox("分享自己小屋的云游商人一次", 0.99, 260, 406, 610, 442),
                TextBox("已领取", 0.99, 940, 408, 1020, 440),
            ],
        ]
        taps = []

        def fake_tap(x, y, **kw):
            taps.append((x, y))
            if 900 <= x <= 1040 and 190 <= y <= 270 and state["step"] < 2:
                state["step"] += 1

        vis = SimpleNamespace(
            find_text=lambda f, kws, roi=None: TextBox("任务", 0.99, 1075, 50, 1118, 80) if "任务" in kws else None,
            read_text_concat=lambda f, roi=None: "每日目标",
            ocr=lambda f, roi=None: frames[state["step"]],
            is_safe_non_jade_roi=lambda f, r, **kw: True,
            find_close_x_button=lambda f, roi=None: (1128, 98),
        )
        nav = SimpleNamespace(
            vision=vis,
            capture=lambda **kw: f"frame_{state['step']}",
            tap=fake_tap,
            dismiss_reward_popups=lambda n=2: None,
        )
        task = MimicTrainingTask(nav, {})
        with patch.object(task, "_ensure_on_mimic_main", return_value="main"):
            claimed, states, ok = task._open_and_claim_daily_targets()
        self.assertTrue(ok)
        self.assertEqual(claimed, 2)
        self.assertEqual(states, {"challenge": "done", "sell": "done", "share": "done"})
        # Verify stuck button (no state change) still aborts cleanly instead of looping forever
        stuck_taps = []
        nav_stuck = SimpleNamespace(
            vision=SimpleNamespace(
                find_text=vis.find_text,
                read_text_concat=vis.read_text_concat,
                ocr=lambda f, roi=None: frames[1],
                is_safe_non_jade_roi=vis.is_safe_non_jade_roi,
                find_close_x_button=vis.find_close_x_button,
            ),
            capture=lambda **kw: "stuck",
            tap=lambda x, y, **kw: stuck_taps.append((x, y)),
            dismiss_reward_popups=lambda n=2: None,
        )
        task_stuck = MimicTrainingTask(nav_stuck, {})
        with patch.object(task_stuck, "_ensure_on_mimic_main", return_value="main"):
            c_s, s_s, ok_s = task_stuck._open_and_claim_daily_targets()
        self.assertTrue(ok_s)
        self.assertEqual(c_s, 0)
        self.assertEqual(s_s.get("sell"), "claimable")
        self.assertEqual(len([p for p in stuck_taps if 900 <= p[0] <= 1040]), 1)

    def test_mimic_combat_detectors_coin_runway_card_pickup_spectate_and_victory_exit(self):
        f_sil = cv2.imread(str(FIXTURES / "nt_f001_silenced_live.png"))
        f_card = cv2.imread(str(FIXTURES / "nt_f013_card_live.png"))
        f_coins = cv2.imread(str(FIXTURES / "nt_f028_coins_live.png"))
        f_full = cv2.imread(str(FIXTURES / "nt_f031_ultfull_live.png"))
        f_boss2 = cv2.imread(str(FIXTURES / "nt_f036_boss2_live.png"))
        f_flash = cv2.imread(str(FIXTURES / "nt_f049_flash_live.png"))
        f_spec = cv2.imread(str(FIXTURES / "nt_f056_spectate_live.png"))
        f_win = cv2.imread(str(FIXTURES / "nt_win_settle_live.png"))
        f_pts1 = cv2.imread(str(FIXTURES / "nt_lobby_pts1_live.png"))
        for im in (f_sil, f_card, f_coins, f_full, f_boss2, f_flash, f_spec, f_win, f_pts1):
            self.assertIsNotNone(im)

        # 1. Lobby points digit '1' reads cleanly via binary-thresholded 3x fallback
        self.assertEqual(MimicTrainingTask(self.nav, {})._read_lobby_points(f_pts1), 1)

        # 2. Strict Boss HP bar & strict 100%-white Ult ring calibration
        self.assertFalse(CombatAdapter.has_mimic_boss_hp_bar(f_coins))
        self.assertFalse(CombatAdapter.has_mimic_boss_hp_bar(f_full))
        self.assertTrue(CombatAdapter.has_mimic_boss_hp_bar(f_boss2))
        self.assertTrue(CombatAdapter.has_mimic_boss_hp_bar(f_flash))

        self.assertIsNone(CombatAdapter.mimic_ult_ready_xy(f_coins))   # 95% partial ring rejected!
        self.assertEqual(CombatAdapter.mimic_ult_ready_xy(f_full), (74, 376))
        self.assertEqual(CombatAdapter.mimic_ult_ready_xy(f_boss2), (74, 376))

        # 3. Silenced 🚫 slots rejected while genuine ready 主武器/连携技 pass
        self.assertTrue(CombatAdapter.is_skill_slot_silenced(f_sil, 380, 622))
        self.assertTrue(CombatAdapter.is_skill_slot_silenced(f_sil, 900, 622))
        self.assertFalse(CombatAdapter.is_skill_slot_silenced(f_flash, 380, 622))
        self.assertFalse(CombatAdapter.is_skill_slot_silenced(f_full, 636, 622))

        # 4. Floating parchment weapon card detected in catch zone
        card_xy = CombatAdapter.detect_mimic_floating_card(f_card)
        self.assertIsNotNone(card_xy)
        self.assertTrue(660 <= card_xy[0] <= 760 and 170 <= card_xy[1] <= 260)
        self.assertIsNone(CombatAdapter.detect_mimic_floating_card(f_coins))
        self.assertIsNone(CombatAdapter.detect_mimic_floating_card(f_boss2))

        # 5. Coin runway (f_coins & f_full): ZERO skills, ZERO Ult, ZERO 连携, ZERO jumping!
        taps = []
        fake_nav = SimpleNamespace(
            adb=SimpleNamespace(tap=lambda x, y, **kw: taps.append((x, y))),
            vision=self.vision,
            detect_page=self.nav.detect_page,
            check_control=lambda: None,
            sleep=lambda s: None,
        )
        combat = CombatAdapter(fake_nav)
        ms = {}
        last_tap = {}
        u_until, _, _ = combat._perform_mimic_combat_tick(f_coins, 0, "拟态特训-精英", False, 32.0, 0.0, last_tap, 0.0, 0.0, ms)
        self.assertEqual(taps, [])
        self.assertEqual(u_until, 0.0)
        # Even when Ult is 100% full AND 连携技(636,622) is glowing ready on f_full, hold ALL until Boss appears!
        combat._perform_mimic_combat_tick(f_full, 1, "拟态特训-精英", False, 35.8, 0.0, last_tap, 0.0, 0.0, ms)
        self.assertEqual(taps, [])

        # 6. Boss 2 arrives (f_boss2): IMMEDIATELY fires Ult (74,376) AND 连携技 (636,622)!
        combat._perform_mimic_combat_tick(f_boss2, 2, "拟态特训-精英", True, 41.2, 0.0, last_tap, 0.0, 0.0, ms)
        self.assertIn((74, 376), taps)
        self.assertIn((636, 622), taps)

        # 7. Floating weapon card during Boss fight (f_card): double-jumps to snatch the card!
        taps.clear()
        combat._perform_mimic_combat_tick(f_card, 3, "拟态特训-精英", True, 13.9, 0.0, {}, 0.0, 0.0, {"mimic_boss_was_alive": True})
        self.assertEqual(taps, [CombatAdapter.JUMP_XY, CombatAdapter.JUMP_XY])

        # 8. Post-death spectate board (f_spec) is NOT misclassified as lobby, waits without tapping 返回,
        #    and victory screen (f_win) IMMEDIATELY triggers _clear_settlement_screens!
        self.assertNotEqual(self.nav.detect_page(f_spec), "mimic_training")
        seq = iter([f_boss2, f_spec, f_win])
        spec_nav = SimpleNamespace(
            adb=SimpleNamespace(screencap_fast=lambda: next(seq), tap=lambda *a, **kw: None),
            vision=self.vision,
            detect_page=self.nav.detect_page,
            check_control=lambda: None,
            sleep=lambda s: None,
            tap=Mock(),
        )
        c2 = CombatAdapter(spec_nav)
        with patch.object(c2, "_clear_settlement_screens", return_value=True) as mock_clear:
            res = c2.run_until_settled(
                mode="auto", max_seconds=60, label="拟态特训-精英", save_settlement=False, mimic_training_combat=True,
            )
        self.assertTrue(res)
        mock_clear.assert_called_once()
        spec_nav.tap.assert_not_called()  # NEVER tapped '返回' on spectate board!

        # 9. Tightened 5-player READY_BTN_ROI sits strictly below Player #5 badge (y=560..595)
        self.assertGreaterEqual(BossRoomHelper.READY_BTN_ROI[1], 605)

    def test_absent_event_returns_skipped_cleanly(self):
        nav = SimpleNamespace(
            enter_or_reuse_hub=Mock(return_value=True),
            capture=Mock(return_value="asm"),
            detect_page=Mock(return_value="assembly"),
            exit_to_hub_or_home=Mock(),
        )
        task = MimicTrainingTask(nav, {"region": {"seasonal_configs": {"拟态特训": {"enabled": True}}}})
        with patch("nmd3.tasks.mimic_training.find_and_tap_assembly_card", return_value=None):
            res = task.run()
        self.assertEqual(res.status, "skipped")
        self.assertIn("未开放", res.summary)


if __name__ == "__main__":
    unittest.main()
