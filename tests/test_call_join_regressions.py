"""Regression cases from the live 12/29 call-bounty join receipts."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from nmd3.tasks.assembly import BountyDailyTask


class CallJoinTests(unittest.TestCase):
    def make_task(self, frames, texts):
        nav = SimpleNamespace(vision=Mock(), adb=Mock(), sleep=Mock(), tap=Mock(), check_control=Mock(), looks_like_purchase_dialog=Mock(return_value=False))
        task = BountyDailyTask(nav, {})
        task._fast_cap = Mock(side_effect=frames)
        task._is_call_scroll_fast = Mock(side_effect=lambda x: x == 'board')
        task._is_in_bounty_team_room = Mock(side_effect=lambda x: x == 'room')
        task._find_green_ready_button = Mock(side_effect=lambda x: (1113,664) if x == 'room' else None)
        task.combat._looks_like_active_combat_hud = Mock(return_value=False)
        task._wait_and_fight_in_team_room = Mock(return_value=False)
        task._clear_call_settlement = Mock()
        task._call_join_modal = Mock(return_value='unknown')
        nav.vision.read_text_concat.side_effect = texts
        return task,nav

    def join(self, task):
        times = iter(i*.16 for i in range(100))
        with patch('nmd3.tasks.assembly.time.monotonic', side_effect=lambda: next(times)):
            return task._join_call_room(400,306,'召令悬赏(S)','auto')

    def test_receipts(self):
        cases = {'加入失败，队伍人数已满':'full','加入失败，队伍已经开始战斗':'closed',
                 '加入失败，队伍已经解散':'closed','您已被踢出队伍':'closed',
                 '加入队伍成功':'success','加入队伍失败':'unknown','饭团不足':'blocked',
                 '剩余次数不足':'blocked','':'unknown'}
        for text,want in cases.items():
            with self.subTest(text=text):self.assertEqual(BountyDailyTask._call_join_notice(text),want)

    def test_full_not_blacklisted_and_later_closed(self):
        t,n=self.make_task(['board']*12,['加入失败，队伍人数已满'])
        self.assertEqual(self.join(t),('retry',False))
        n.adb.tap.assert_called_once_with(400,306,jitter=2,delay_after=0.0)
        t,n=self.make_task(['board']*12,['加入失败，队伍已经开始战斗'])
        self.assertEqual(self.join(t),('closed',False))
        n.adb.tap.assert_called_once()

    def test_first_empty_read_does_not_discard_delayed_toast(self):
        t,n=self.make_task(['board']*12,['','加入失败，队伍已经开始战斗'])
        self.assertEqual(self.join(t),('closed',False))
        self.assertEqual(n.vision.read_text_concat.call_count,2)
        n.adb.tap.assert_called_once()

    def test_success_waits_through_transition_no_extra_plus_if_kicked(self):
        t,n=self.make_task(['board','board','loading','room'],['加入队伍成功'])
        self.assertEqual(self.join(t),('entered',False))
        n.adb.tap.assert_called_once()
        t._wait_and_fight_in_team_room.assert_called_once()
        t._clear_call_settlement.assert_not_called()

    def test_observed_settlement_clears_once(self):
        t,n=self.make_task(['room'],[])
        t._wait_and_fight_in_team_room.return_value=True
        self.assertEqual(self.join(t),('entered',True))
        t._clear_call_settlement.assert_called_once()
        n.adb.tap.assert_called_once()

    def test_paid_or_capacity_block_stops_without_confirm(self):
        t,n=self.make_task(['loading'],[])
        t._call_join_modal.return_value='blocked'
        self.assertEqual(self.join(t),('blocked',False))
        t._wait_and_fight_in_team_room.assert_not_called()
        n.adb.tap.assert_called_once()

    def test_retry_order_and_stable_card_key(self):
        points=[(399,308),(775,306)]
        a=BountyDailyTask._call_slot(400,305)
        self.assertEqual(a,BountyDailyTask._call_slot(*points[0]))
        self.assertEqual(BountyDailyTask._call_retry_order(points,a),points[::-1])
        self.assertEqual(BountyDailyTask._call_retry_order(points[:1],a),points[:1])
        three=points+[(1150,306)]
        self.assertEqual(BountyDailyTask._call_retry_order(three,BountyDailyTask._call_slot(*points[1])),[three[2],three[0],three[1]])

    def test_old_toast_cannot_close_another_card(self):
        toast='加入失败，队伍已经开始战斗'
        t,n=self.make_task(['board']*16,[toast]*16)
        t._last_call_notice=(t._call_slot(775,306),toast,0)
        self.assertEqual(self.join(t),('retry',False))
        n.adb.tap.assert_called_once()

    def test_unknown_waits_for_new_frame_then_retries(self):
        t,n=self.make_task(['board']*16,['']*16)
        self.assertEqual(self.join(t),('retry',False))
        self.assertGreater(n.vision.read_text_concat.call_count,1)
        n.adb.tap.assert_called_once()


if __name__ == '__main__':unittest.main()
