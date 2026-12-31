"""Per-mode squad choices and pre-battle checks. No ADB device is used."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np
from nmd3.core.config import load_config, save_config
from nmd3.core.navigator import GameNavigator
from nmd3.core.squad import SQUAD_CHOICES, event_slot, squad_slot
from nmd3.tasks.assembly import BountyDailyTask, CallBountyCampTask, WorkshopDailyTask
from nmd3.tasks.clan import ClanDailyTask
from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
from nmd3.tasks.mimic_training import MimicTrainingTask
from nmd3.tasks.parrot_parity import JueshengXialuTask, SnowRealmDailyTask, WudaoDahuiTask
from nmd3.tasks.region_hangup import ChatCard, RegionHangupTask
from nmd3.tasks.weekend_events import WeekendEventTask


class SquadRoutingTests(TestCase):
    def setUp(self):
        self.cfg = {
            "squad": {"default_slot": 1, "bounty_slot": 2, "mode_3v3_slot": 3,
                      "arena_slot": 4, "weekend_slot": 5, "clan_prep_slot": 6, "wudao_slot": 7,
                      "snow_slot": 8, "clan_abyss_slot": 9, "xialu_slot": 3},
            "duel": {"mode_3v3": {"auto_match_enabled": True}},
            "parrot": {"duel": {"wudao_points": True}},
            "parity": {"snow_realm_daily": {"auto_combat": True}, "juesheng_xialu": {"auto_combat": True}},
        }

    def test_disabled_override_inherits_without_forgetting_its_position(self):
        sq = self.cfg["squad"]
        sq["active"] = {"bounty_slot": False}
        self.assertEqual(squad_slot(self.cfg, "bounty_slot"), 1)
        sq["active"]["default_slot"] = False
        self.assertEqual(squad_slot(self.cfg, "bounty_slot"), 0)
        self.assertEqual(squad_slot(self.cfg, "arena_slot"), 4)
        sq["active"]["bounty_slot"] = True
        self.assertEqual(squad_slot(self.cfg, "bounty_slot"), 2)
        self.assertEqual(len(SQUAD_CHOICES), 13)

    def test_legacy_global_switch_and_old_extra_rows_migrate_once(self):
        old = {"squad": {"enabled": False, "default_slot": 1, "bounty_slot": 2},
               "parrot": {"squad_extra": {
                   "新版悬赏位置": {"enabled": True, "slot": 6},
                   "雪落忍界位置": {"enabled": True, "slot": 4},
                   "武道会位置": {"enabled": False, "slot": 7}}}}
        with TemporaryDirectory() as d:
            path = Path(d) / "config.yaml"
            save_config(old, path)
            cfg = load_config(path)
            self.assertEqual(squad_slot(cfg), 1)
            self.assertEqual(squad_slot(cfg, "bounty_slot"), 2)
            self.assertEqual(squad_slot(cfg, "snow_slot"), 4)
            self.assertEqual(squad_slot(cfg, "wudao_slot"), 1)
            self.assertEqual(cfg["squad"]["wudao_slot"], 7)
            self.assertNotIn("enabled", cfg["squad"])
            save_config(cfg, path)
            self.assertEqual(load_config(path)["squad"], cfg["squad"])

    def test_failed_switch_stops_before_entering_lobby(self):
        for cls, slot in ((BountyDailyTask, 2), (CallBountyCampTask, 2), (ArenaDailyTask, 4),
                          (Mode3v3Task, 3), (WorkshopDailyTask, 1), (MimicTrainingTask, 1),
                          (JueshengXialuTask, 3), (SnowRealmDailyTask, 8), (WudaoDahuiTask, 7)):
            with self.subTest(cls=cls):
                nav = Mock()
                nav.switch_squad_preset.return_value = False
                task = cls(nav, self.cfg)
                task.daily_open_window = Mock(return_value=True)
                task._enter_event = Mock(side_effect=AssertionError("must not enter"))
                task._enter_arena_lobby = Mock(side_effect=AssertionError("must not enter"))
                res = task.run()
                self.assertEqual(res.status, "partial")
                self.assertFalse(res.write_checkpoint)
                nav.switch_squad_preset.assert_called_once_with(slot)
                nav.enter_or_reuse_hub.assert_not_called()
                nav.goto_home_entry.assert_not_called()

    def test_claim_only_and_closed_match_do_not_change_squad(self):
        nav = Mock()
        task = Mode3v3Task(nav, self.cfg)
        task.daily_open_window = Mock(return_value=False)
        self.assertEqual(task.run().status, "skipped")
        task.daily_open_window.return_value = True
        self.cfg["duel"]["mode_3v3"]["claim_rewards_only"] = True
        nav.enter_or_reuse_hub.return_value = False
        task.run()
        self.cfg["duel"]["arena"] = {"first_group_entry": False, "run_until_weekly_done": False}
        self.assertEqual(ArenaDailyTask(nav, self.cfg).required_squad_slot(), 0)
        self.cfg["assembly"] = {"bounty": {"target_grades": []}}
        BountyDailyTask(nav, self.cfg).run()
        nav.switch_squad_preset.assert_not_called()

    def test_wrong_squad_after_maintenance_blocks_scroll_reentry(self):
        nav = Mock()
        nav.switch_squad_preset.return_value = False
        task = BountyDailyTask(nav, self.cfg)
        self.assertFalse(task._run_periodic_maintenance_and_reenter_bounty("3V3", "call"))
        nav._timed_maintenance_fn.assert_called_once_with("3V3")
        nav.switch_squad_preset.assert_called_once_with(2)
        nav.goto_home_entry.assert_not_called()
        nav.tap.assert_not_called()
        self.assertEqual(task._resume_blocked.status, "partial")

    def test_clan_boss_then_dedicated_preparation_and_friday(self):
        self.cfg["clan"] = {"pray_free": False, "clan_war": False}
        nav = Mock()
        nav.vision.read_text_zones.return_value = ""
        nav.detect_page.return_value = "clan"
        nav.switch_squad_preset.side_effect = [True, False, False]
        task = ClanDailyTask(nav, self.cfg)
        task._ensure_clan_right_room = Mock(return_value=True)
        task._do_clan_boss = Mock(return_value="已完成")
        task._do_prep_dungeon = Mock()
        self.assertEqual(task.run().status, "partial")
        task._do_clan_boss.assert_called_once()
        task._do_prep_dungeon.assert_not_called()
        task._abyss_schedule_active = Mock(return_value=True)
        self.assertIn("未核验", task._do_abyss_friday({}))
        self.assertEqual(nav.switch_squad_preset.call_args_list, [call(1), call(6), call(9)])

    def test_weekend_uses_live_event_and_rechecks_after_switch(self):
        self.cfg["assembly"] = {"weekend_events": {"auto_play_matches": True}}
        self.cfg["squad"]["treasure_map_slot"] = 8
        nav = Mock()
        task = WeekendEventTask(nav, self.cfg)
        task._find_event_card = Mock(side_effect=[(Mock(), "藏宝图", False, True), (None, "", False, False)])
        self.assertEqual(task.run().status, "partial")
        nav.switch_squad_preset.assert_called_once_with(8)
        nav.tap.assert_not_called()
        self.assertEqual(event_slot(self.cfg, "多人竞速", "weekend_slot"), 5)

    def test_region_rechecks_fresh_card_after_switch_and_aborts_when_missing(self):
        nav = Mock()
        nav._verified_squad_slot = 1
        self.cfg["squad"].update(counter_bounty_slot=7, treasure_map_slot=4, abyss_legion_slot=9)
        task = RegionHangupTask(nav, self.cfg)
        self.assertEqual([task._category_slot(k) for k in ("event:逆袭悬赏", "event:藏宝图",
                         "event:深渊军团", "clan_bounty_ss_plus", "story_boss")], [7, 4, 9, 2, 1])
        task._open_region_chat = Mock(return_value=(True, "地区"))
        task._region_filter_confirmed = True
        task._region_selected = task._activity_only_banner = Mock(return_value=True)
        old = ChatCard(100, 160, "藏宝图 点击加入", 253, 134, "sample")
        new = ChatCard(222, 280, old.text, 250, 264, old.signature)
        task._extract_chat_cards = Mock(side_effect=[[new], []])
        with patch("nmd3.tasks.region_hangup.is_card_visually_expired_gray", return_value=False):
            args = (old, ("event:藏宝图", "藏宝图"), {"seasonal_events": {"藏宝图": True}})
            self.assertEqual(task._prepare_card(*args), (new, ""))
            self.assertEqual(task._prepare_card(*args), (None, ""))
        nav.tap.assert_not_called()

    def test_invite_never_accepts_unverified_formation(self):
        nav = GameNavigator(Mock(), Mock(), self.cfg)
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        nav.vision.match_template.return_value = (450, 511)
        nav.vision.read_text_concat.return_value = "来自好友的组队邀请 悬赏令"
        nav.classify_team_invite = Mock(return_value="bounty")
        nav._accept_and_play_invite = Mock(return_value=img)
        nav.tap = Mock()
        nav._verified_squad_slot = 1
        nav.handle_invite_overlay(img)
        nav._accept_and_play_invite.assert_not_called()
        nav._verified_squad_slot = 2
        nav.handle_invite_overlay(img)
        nav._accept_and_play_invite.assert_called_once()

    def test_invalid_position_must_not_fall_back_to_wrong_team(self):
        self.cfg["squad"]["bounty_slot"] = "bad"
        nav = Mock()
        self.assertEqual(BountyDailyTask(nav, self.cfg).run().status, "partial")
        nav.switch_squad_preset.assert_not_called()
        nav.enter_or_reuse_hub.assert_not_called()
