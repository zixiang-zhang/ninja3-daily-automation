"""跨日残留界面、拟态轮换任务及免费领奖回归。"""
from unittest.mock import Mock, patch

import numpy as np

from nmd3.core.navigator import GameNavigator
from nmd3.core.task_progress import progress_state
from nmd3.core.runner import DailyRunner, arena_rank_reward_verified
from nmd3.tasks.base import TaskResult
from nmd3.tasks.basic_daily import FriendRiceBallTask, BattlePassTask
from nmd3.tasks.duel_arena import ArenaDailyTask
from nmd3.tasks.mimic_training import MimicTrainingTask
from nmd3.tasks.shop_summon import ShenlongContractTask, ShopAllInOneTask


def test_quiz_weekly_progress_is_not_daily_completion():
    nav = Mock()
    nav.vision.read_text_concat.return_value = "本周累计答对39"
    task = ArenaDailyTask(nav, {})
    assert not task._is_quiz_done_screen("intro", "准备好了吗？")
    assert not task._is_quiz_done_screen("loading", "")
    assert not task._is_quiz_done_screen("question", "第10/10问：答完了？")
    assert task._is_quiz_done_screen("done", "今天的问题已经全部答完了，")


def test_daytime_reward_requires_explicit_row_and_never_seals_tonight():
    nav = Mock()
    task = ArenaDailyTask(nav, {})
    task.rank_reward_window = lambda: False
    task.is_verified_arena_lobby = lambda *a: True
    task.is_pre_group_splash = lambda *a: False
    task.find_daily_rank_reward_bar = lambda img, v: (793, 442) if img == "before" else None
    nav.vision.has_paid_currency.return_value = False
    nav.vision.read_text_concat.return_value = "当前排名奖励 09小时52分"
    assert task._claim_rank_reward_from_lobby("before")[1] == "wait"
    nav.tap.assert_not_called()
    nav.vision.read_text_concat.side_effect = lambda frame, roi: {
        "before": "当前排名奖励 现在点击领取！",
        "modal": "领取 x1325" if roi == (515, 540, 815, 620) else "36名排名奖励！ x1325",
        "receipt": "", "after": "当前排名奖励 09小时52分",
    }[frame]
    nav.capture.side_effect = ["modal", "receipt", "after"]
    _, status, msg = task._claim_rank_reward_from_lobby("before")
    assert status == "claimed" and "补领" in msg
    assert progress_state(task.task_id, "ok", msg) == "waiting"
    assert progress_state(task.task_id, "ok", msg + "；已领排行榜奖励") == "completed"
    assert nav.tap.call_count == 2
    assert not arena_rank_reward_verified([TaskResult(task.display_name, "ok", msg, details=[msg])])
    assert not task.rank_reward_claimed_text("当前排名奖励 x1332 1小时52分")


def test_rice_reopens_modal_after_gift_and_verifies_count():
    nav = Mock()
    nav.detect_page.return_value = "friends"
    nav.capture.side_effect = ["friends", "zero", "gift", "friends", "zero", "cap"]
    nav.vision.read_text_concat.side_effect = lambda f, **kw: {
        "friends": "收取饭团", "zero": "收取饭团 今日已领取：0/15",
        "gift": "每日最多赠送15个饭团", "cap": "今日已领取：15/15",
    }[f]
    result = FriendRiceBallTask(nav, {}).run()
    assert result.status == "ok"
    assert "0/15 → 15/15" in result.summary
    assert [c.args[0] for c in nav.tap_text.call_args_list] == ["全部回赠", "全部收取"]
    assert [c.args for c in nav.tap.call_args_list].count((1216, 70)) == 2
    nav.swipe.assert_not_called()


def test_rice_list_header_alone_never_confirms_cap():
    nav = Mock()
    nav.detect_page.return_value = "friends"
    nav.vision.read_text_concat.return_value = "收取饭团 15/15"
    assert FriendRiceBallTask(nav, {}).run().status == "partial"
    nav.tap_text.assert_not_called()


def test_bp_coin_background_cannot_fake_tick_above_chest():
    img = np.full((720, 1280, 3), 255, np.uint8)
    img[585:601, 840:854] = 10
    assert not BattlePassTask._is_bp_chest_claimed(img, 824)
    img[578:583, 840:854] = 10
    assert BattlePassTask._is_bp_chest_claimed(img, 824)


def test_verified_squad_reuse_expires_and_never_survives_failed_change():
    nav = GameNavigator.__new__(GameNavigator)
    nav._activate_squad_preset = Mock(side_effect=[True, True, False, True])
    with patch("nmd3.core.navigator.time.monotonic", return_value=100):
        assert nav.switch_squad_preset(1)
        assert nav.switch_squad_preset(1)
        nav._activate_squad_preset.assert_called_once_with(1)
    with patch("nmd3.core.navigator.time.monotonic", return_value=701):
        assert nav.switch_squad_preset(1)
        assert not nav.switch_squad_preset(4)
        assert nav._verified_squad_slot is None
        assert nav.switch_squad_preset(1)
        assert nav._activate_squad_preset.call_count == 4


def test_visit_task_rotates_instead_of_share_and_is_verified_after_return():
    cfg = {"region": {"seasonal_configs": {"拟态特训": {"do_daily_tasks": True}}}}
    nav = Mock()
    nav.vision.read_text_concat.return_value = "特训点 (0/3) 恢复1点能量还需：06小时13分"
    task = MimicTrainingTask(nav, cfg)
    task._is_event_ended = Mock(return_value=False)
    states = dict(challenge="done", sell="done", visit="todo")
    task._open_and_claim_daily_targets = Mock(side_effect=[
        (0, states, True), (1, dict(states, visit="done"), True)
    ])
    task._visit_friend_merchants = Mock(return_value=[{}, {}, {}])
    task._share_own_merchant = Mock()
    with patch("nmd3.tasks.mimic_training.find_and_tap_assembly_card", return_value="main"):
        result = task.run()
    assert result.status == "ok" and "每日目标已全领" in result.summary
    task._visit_friend_merchants.assert_called_once()
    task._share_own_merchant.assert_not_called()


def test_zero_quota_friend_is_not_a_buyer_even_above_floor():
    nav = Mock()
    task = MimicTrainingTask(nav, {})
    nav.vision.read_text_concat.return_value = "拥有：10 今日回收价格：460"
    task._open_cabin_merchant = Mock(return_value="own")
    task._close_merchant_modal = Mock()
    task._scan_clan_chat_candidates = Mock(return_value=[])
    task._visit_listed_friend = Mock()
    task._sell_all_in_open_merchant = Mock()
    sold, rem, _ = task._sell_cores_at_highest_price(480, friend_quotes=[
        dict(friend=True, sender="a", effective_price=498, quota=0),
        dict(friend=True, sender="b", effective_price=431, quota=50),
    ])
    assert (sold, rem) == (0, 10)
    task._visit_listed_friend.assert_not_called()
    task._sell_all_in_open_merchant.assert_not_called()


def test_recheck_only_free_routes_and_respect_manual_skip():
    runner = DailyRunner.__new__(DailyRunner)
    runner.nav, runner.vision, runner.cfg = Mock(), Mock(), {}
    runner._is_task_preskipped = Mock(return_value=False)
    runner._notify = Mock()
    runner._active_result_slots = {}
    for cls, status, msg in (
        (FriendRiceBallTask, "ok", "饭团今日已领取: 15/15"),
        (ArenaDailyTask, "ok", "今日问答已核验全部答完；等待北京时间21:00排行榜奖励"),
        (ShopAllInOneTask, "ok", "神龙契约续费提示态"),
        (BattlePassTask, "skipped", "用户手动预设跳过"),
    ):
        runner._active_result_slots[cls.task_id] = ([TaskResult(cls.display_name, status, msg)], 0)
    with patch.object(FriendRiceBallTask, "execute", return_value=TaskResult("好友")) as friends, \
         patch.object(BattlePassTask, "execute") as bp, patch.object(ShopAllInOneTask, "run") as shop, \
         patch.object(ShenlongContractTask, "claim_home_offer", return_value=TaskResult("神龙")) as contract, \
         patch.object(ArenaDailyTask, "run") as arena, \
         patch.object(ArenaDailyTask, "recheck_daily_rewards", return_value=TaskResult("问答")) as quiz:
        runner._recheck_daily_rewards()
    friends.assert_called_once_with(force=True)
    contract.assert_called_once()
    quiz.assert_called_once_with(quiz=True, rank=True)
    bp.assert_not_called()
    shop.assert_not_called()
    arena.assert_not_called()
