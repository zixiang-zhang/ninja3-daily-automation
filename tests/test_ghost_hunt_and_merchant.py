from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from nmd3.core.vision import VisionEngine
from nmd3.tasks.ghost_hunt import Board, GhostHunt, parse_board, title
from nmd3.tasks.weekend_events import WeekendEventTask
from nmd3.tasks.mimic_training import MimicTrainingTask
from nmd3.tasks.parrot_parity import SnowRealmDailyTask


def hunt(auto=True, limit=9):
    task = WeekendEventTask(Mock(), {"assembly": {"weekend_events": {
        "auto_play_matches": auto, "max_matches": limit
    }}})
    return GhostHunt(task)


def board(kills):
    return Board(kills, ((152, 192), (368, 300), (580, 188)), sum(n*30*i for i,n in enumerate(kills, 1)))


def test_ghost_live_map_and_headings():
    img = np.zeros((720, 1280, 3), np.uint8)
    folder = Path(__file__).parent / "fixtures"
    img[260:470, :700] = cv2.imread(str(folder / "ghost_reward_counts.png"))
    v = VisionEngine(folder.parents[1] / "assets/templates")
    state = parse_board(v.ocr(img, roi=(0, 130, 1055, 580)))
    assert state.kills == (0, 0, 0) and state.next_star() == 1
    img[:142, 80:1040] = cv2.imread(str(folder / "ghost_room_header.png"))
    t = v.read_text_concat(img, roi=(80, 0, 1040, 142))
    assert title(t) and "一星" in t
    assert all(title(s) for s in ["讨代魂族", "讨代鬼旅", "付代电旅", "讨伐鬼族"])
    assert not title("拟态特训 1天11小时后结束")
    assert parse_board([]) is None


def test_ghost_unlock_caps_and_no_rank():
    b = board((0, 0, 0))
    stars = []
    while b.next_star():
        star = b.next_star()
        stars.append(star)
        used = list(b.kills)
        used[star-1] += 1
        b = board(tuple(used))
        assert len(stars) <= 9
    assert stars == [1, 2, 3, 3, 2, 2, 1, 1, 1]
    assert b.points == 480


def test_ghost_no_start_without_verified_captain_or_payment_guard():
    h = hunt()
    h.text = Mock(side_effect=["讨伐鬼族 一星 贡献度+30", "出发 战斗部署"])
    assert not h.room_button("room", 1)
    h.text = Mock(side_effect=["讨伐鬼族 四星 贡献度+30", "队长 战斗部署"])
    assert not h.room_button("room", 1)
    h.room_button = Mock(return_value=(1108, 662))
    h.text = Mock(return_value="是否消耗勾玉？")
    h.safe_button = Mock(return_value=(470, 530))
    h.combat = Mock()
    assert h.fight(board((0, 0, 0)), 1) is None
    h.combat.run_until_settled.assert_not_called()


def test_ghost_claim_only_limit_and_unverified_win():
    for auto in (False, True):
        h = hunt(auto, limit=2)
        h.enter = Mock(return_value=board((0, 0, 0)))
        h.claim = Mock(return_value=True)
        h.board = Mock(side_effect=[board((0, 0, 0)), board((1, 0, 0))])
        h.fight = Mock(side_effect=[board((1, 0, 0)), board((1, 1, 0))])
        h.run()
        assert h.fight.call_count == (2 if auto else 0)
    h = hunt()
    h.room_button = Mock(side_effect=[(1108, 662), None])
    h.text = Mock(return_value="")
    h.combat = Mock()
    h.wait_board = Mock(return_value=board((0, 0, 0)))
    assert h.fight(board((0, 0, 0)), 1) is None
    assert any("次数未核验" in s for s in h.notes)


def test_ghost_disabled_does_not_open_or_change_squad():
    h = hunt()
    h.task.cfg["parrot"] = {"weekend_detail": {"taofa_guizu_enabled": False}}
    h.task._find_event_card = Mock(return_value=(Mock(), "讨伐鬼族", False, True))
    assert h.task.run().status == "skipped"
    h.nav.switch_squad_preset.assert_not_called()
    h.nav.tap.assert_not_called()


def test_absent_snow_skips_without_switching_or_tapping_mimic():
    nav = Mock()
    nav._snow_absent_this_run = True
    t = SnowRealmDailyTask(nav, {})
    assert t.run().status == "skipped"
    nav.tap.assert_not_called()
    nav.switch_squad_preset.assert_not_called()
    nav.vision.find_text.return_value = None
    nav.vision.find_all_text.return_value = [SimpleNamespace(cx=700, cy=653, text="12天后结束")]
    nav.vision.read_text_concat.return_value = "拟态特训 12天后结束"
    assert t._find_entry_box("assembly") is None


@pytest.mark.parametrize("price", [450, 480])
def test_own_price_at_or_above_threshold_never_opens_clan(price):
    nav = Mock()
    nav.vision.read_text_concat.return_value = f"拥有9 今日回收价格：{price}"
    task = MimicTrainingTask(nav, {})
    task._open_cabin_merchant = Mock(return_value="own")
    task._close_merchant_modal = Mock()
    task._scan_clan_chat_candidates = Mock(side_effect=AssertionError("unexpected price search"))
    task._sell_all_in_open_merchant = Mock(return_value=(9, 0, "sold"))
    assert task._sell_cores_at_highest_price(450)[:2] == (9, 0)
    task._open_cabin_merchant.assert_called_once()
    task._sell_all_in_open_merchant.assert_called_once()


def test_first_qualifying_live_offer_stops_search_before_second_page():
    nav = Mock()
    nav.vision.read_text_concat.side_effect = ["拥有9 今日回收价格：350",
                                             "拥有9 今日回收价格：450 可回收次数：50/70"]
    task = MimicTrainingTask(nav, {})
    task._open_cabin_merchant = Mock(return_value="own")
    task._close_merchant_modal = Mock()
    nav.vision.ocr.return_value = []
    task._open_clan_chat_from_cabin = Mock(return_value="page1")
    task.parse_clan_merchant_cards = Mock(return_value=[
        dict(sender="first", price=430, effective_price=452, go_xy=(255, 510)),
        dict(sender="second", price=480, effective_price=504, go_xy=(245, 360))
    ])
    task._visit_clan_candidate = Mock(return_value=True)
    task._is_non_friend_cabin = Mock(return_value=False)
    task._open_merchant_in_current_cabin = Mock(return_value="friend")
    task._sell_all_in_open_merchant = Mock(return_value=(9, 0, "sold"))
    assert task._sell_cores_at_highest_price(450)[:2] == (9, 0)
    assert task._visit_clan_candidate.call_args.args[0]["sender"] == "first"
    task._visit_clan_candidate.assert_called_once()
    nav.adb.swipe.assert_not_called()


def test_friend_visit_retries_bad_page_once_and_skips_duplicate_home_hops():
    nav = Mock()
    nav.vision.read_text_concat.return_value = "拥有0 今日回收价格：410 可回收次数：20/50"
    task = MimicTrainingTask(nav, {})
    task._return_to_own_cabin = Mock(return_value="own")
    task._visit_listed_friend = Mock(side_effect=["first", "", "second", "third"])
    task._open_merchant_in_current_cabin = Mock(return_value="modal")
    task._close_merchant_modal = Mock()
    quotes = task._visit_friend_merchants()
    assert [q["sender"] for q in quotes] == ["first", "second", "third"]
    assert task._return_to_own_cabin.call_count == 2
    nav.tap.assert_not_called()


def test_daily_friend_visit_sells_in_place_without_going_to_clan():
    nav = Mock()
    nav.vision.read_text_concat.side_effect = ["拥有5 今日回收价格：350", "拥有5 今日回收价格：455 可回收次数：10/50"]
    task = MimicTrainingTask(nav, {})
    task._close_merchant_modal = Mock()
    task._sell_all_in_open_merchant = Mock(return_value=(5, 0, "sold"))
    task._scan_clan_chat_candidates = Mock(side_effect=AssertionError("should stop"))
    def visited(on_open):
        on_open("first", "offer")
        on_open("second", "other")
        return [{"sender": "first"}, {"sender": "second"}, {"sender": "third"}]
    task._visit_friend_merchants = visited
    visits = {}
    assert task._sell_cores_at_highest_price(450, own_modal="own", visits=visits)[:2] == (5, 0)
    task._sell_all_in_open_merchant.assert_called_once_with("offer", dry_run=False)
    assert len(visits["quotes"]) == 3


def test_ghost_checks_each_gift_once_when_map_moves():
    h = hunt()
    current = board((1, 1, 0))
    moved = Board(current.kills, ((160, 193), (375, 302), (588, 189)), current.points)
    h.board = Mock(return_value=moved)
    h.text = Mock(return_value="恭喜获得")
    h.tap = Mock()
    assert h.claim(current)
    assert h.claim(current)
    h.tap.assert_called_once_with((328, 652), .9)
    assert len(h.notes) == 1


def test_solo_victory_requires_expected_kill_increment():
    h = hunt()
    h.room_button = Mock(side_effect=[(1108, 662), (1108, 662)])
    h.leave_room = Mock(return_value=True)
    h.text = Mock(return_value="")
    h.combat = Mock()
    h.wait_board = Mock(return_value=board((1, 1, 0)))
    assert h.fight(board((1, 0, 0)), 2).kills == (1, 1, 0)
    h.combat.run_until_settled.assert_called_once()
    h.leave_room.assert_called_once()
