"""Combat-event regression tests from 2026-12-28 safety audit (no game taps)."""
import unittest
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace as N
from unittest.mock import Mock

from nmd3.core.vision import TextBox
from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
from nmd3.tasks.parrot_parity import JueshengXialuTask, ClanLeagueTask
from nmd3.tasks.weekend_events import WeekendEventTask


def button(text="领取"):
    return N(text=text,cx=640,cy=400,x1=600,y1=380,x2=680,y2=420)


class CombatEventAuditTests(unittest.TestCase):
    def test_3v3_partial_ocr_cannot_satisfy_all_tasks(self):
        cls=Mode3v3Task
        self.assertFalse(cls.daily_target_met({"伤害":(1,1)},5,solo_mode=True))
        self.assertTrue(cls.daily_target_met({"伤害":(1,1)},1,solo_mode=True))
        self.assertFalse(cls.daily_target_met({"伤害":(0,0)},1,solo_mode=True))
        complete={"参加3场":(1,1),"击杀":(1,1),"金鱼币":(1,1),"伤害":(1,1)}
        self.assertTrue(cls.daily_target_met(complete,5,solo_mode=True))
        self.assertTrue(cls.daily_target_met({**complete,"组队参加":(0,1)},5,solo_mode=True))

    def test_3v3_disabled_claim_status_not_a_completed_task(self):
        cls=Mode3v3Task
        for state in ("不可领取","未领取","未完成","未达成"):
            boxes=[TextBox("累计对BOSS造成10万伤害",.99,540,217,790,243),TextBox(state,.99,1012,215,1072,248)]
            self.assertEqual(cls.parse_daily_progress_boxes(boxes),{})
            self.assertNotIn("伤害",cls.parse_daily_progress("伤害"+state))
        boxes=[TextBox("累计对BOSS造成10万伤害",.99,540,217,790,243),TextBox("领取",.99,1012,215,1072,248)]
        self.assertEqual(cls.parse_daily_progress_boxes(boxes),{"伤害":(1,1)})

    def test_3v3_top_icon_text_is_not_panel_proof(self):
        task=Mode3v3Task.__new__(Mode3v3Task)
        task.nav=N(vision=N(read_text_concat=lambda img,roi=None: img.get(roi,"")))
        main={(0,0,1280,720):"每日任务 赛季充电站 限定活动 个人数据",(620,75,980,133):"赛季充电站"}
        for label in ("每日任务","限定活动","个人数据","赛季充电站"):
            self.assertFalse(task._3v3_panel_verified(label,main), label)
        self.assertTrue(task._3v3_panel_verified("每日任务",{(400,113,880,189):"每日任务"}))
        self.assertTrue(task._3v3_panel_verified("限定活动",{(490,118,1160,190):"活动奖励 本周任务 赛季任务"}))
        self.assertTrue(task._3v3_panel_verified("个人数据",{(270,101,920,158):"基本资料 历史战绩 信誉分"}))
        self.assertTrue(task._3v3_panel_verified("赛季充电站",{(490,145,1160,600):"完成所有任务后可获得 生存任务"}))

    def test_lost_3v3_claim_panel_is_not_reported_as_granted(self):
        task=Mode3v3Task.__new__(Mode3v3Task)
        state={"tapped":False}
        v=N(find_all_text=lambda *a,**k:[button()] if not state["tapped"] else [],read_text_concat=lambda *a,**k:"",has_paid_currency=lambda *a,**k:False,is_safe_non_jade_roi=lambda *a,**k:True)
        task.nav=N(vision=v,strict_no_jade=True,capture=lambda **kw:"other" if state["tapped"] else "panel",tap=lambda *a,**k:state.update(tapped=True),dismiss_reward_popups=Mock(),sleep=Mock())
        task._3v3_panel_verified=lambda name,frame:frame=="panel"
        self.assertEqual(task._claim_rewards_and_chests(panel="每日任务"),0)
        self.assertTrue(task._claim_scan_unverified)

    def test_generic_event_entry_card_is_not_verified(self):
        for cls,name,hub in ((JueshengXialuTask,"决胜狭路","duel"),(ClanLeagueTask,"家族联赛","clan")):
            task=cls.__new__(cls)
            task.nav=N(detect_page=lambda img:hub,vision=N(read_text_concat=lambda *a,**k:name))
            self.assertFalse(task._verify_event_frame(object()))

    def test_generic_reward_disappearance_after_drift_is_not_success(self):
        task=JueshengXialuTask.__new__(JueshengXialuTask)
        state={"tapped":False}
        v=N(find_all_text=lambda *a,**k:[button()] if not state["tapped"] else [],read_text_concat=lambda img,roi=None:"决胜狭路" if img=="event" else "商城",has_paid_currency=lambda *a,**k:False,is_safe_non_jade_roi=lambda *a,**k:True)
        task.nav=N(vision=v,check_control=Mock(),capture=lambda **kw:"home" if state["tapped"] else "event",detect_page=lambda img:img,tap=lambda *a,**k:state.update(tapped=True),dismiss_reward_popups=Mock())
        self.assertEqual(task._claim_free_rewards(),(0,False,1))
        self.assertTrue(task._page_drifted)

    def test_weekend_event_and_disappearance_require_same_specific_page(self):
        task=WeekendEventTask.__new__(WeekendEventTask)
        state={"tapped":False}
        v=N(find_all_text=lambda *a,**k:[button()] if not state["tapped"] else [],read_text_concat=lambda img,roi=None:"忍界乱斗" if img=="event" else "任务奖励",has_paid_currency=lambda *a,**k:False,is_safe_non_jade_roi=lambda *a,**k:True)
        task.nav=N(vision=v,strict_no_jade=True,capture=lambda **kw:"other" if state["tapped"] else "event",detect_page=lambda img:img,tap=lambda *a,**k:state.update(tapped=True),dismiss_reward_popups=Mock())
        self.assertFalse(task._verify_event_frame("忍界乱斗","other"))
        self.assertEqual(task._claim_visible_free_rewards("忍界乱斗"),(0,1))

    def test_rank_reward_window_and_claimed_evidence_beijing(self):
        utc=timezone.utc; jst=timezone(timedelta(hours=9)); cn=timezone(timedelta(hours=8))
        cls=ArenaDailyTask
        self.assertFalse(cls.rank_reward_window(datetime(2026,12,28,21,59,tzinfo=jst))) # 20:59 CN
        self.assertTrue(cls.rank_reward_window(datetime(2026,12,28,22,0,tzinfo=jst)))
        self.assertTrue(cls.rank_reward_window(datetime(2026,12,29,4,59,tzinfo=cn)))
        self.assertFalse(cls.rank_reward_window(datetime(2026,12,28,21,0,tzinfo=utc))) # 05:00 next day CN
        self.assertTrue(cls.rank_reward_claimed_text("当前排名奖励 今日已领取"))
        self.assertTrue(cls.rank_reward_claimed_text("当前排名奖励 x 1330 21小时23分"))
        self.assertFalse(cls.rank_reward_claimed_text("当前排名奖励 x 1330 5小时10分"))
        self.assertFalse(cls.rank_reward_claimed_text("当前排名奖励 现在点击领取"))
        # Checkpoint skip must match the actual emitted summary string 「今日问答已核验全部答完」!
        t = cls(None, {"duel": {"arena": {"claim_daily_rank_reward": True, "cat_lottery_enabled": True, "cat_lottery_claim_chests": True, "boss_lady_quiz": True, "weekly_auto_run": True}}})
        t.rank_reward_window = lambda: True
        self.assertTrue(t._checkpoint_can_skip({"summary": "已领排行榜奖励；今日问答已核验全部答完；猫猫抽奖共7次，竞技币已抽完(剩余55)；已领累计箱(已核验灰置)；本周已进组；竞技场周常挑战已全完成(3/3)，无需跑图"}))
        # Real post-claim Arena lobby screenshot must detect already-claimed via 21小时23分 countdown!
        from pathlib import Path
        import cv2
        from nmd3.core.vision import VisionEngine
        root = Path(__file__).resolve().parents[1]
        im = cv2.imread(str(root / "tests/fixtures/arena_rank_claimed_countdown.png"))
        v = VisionEngine(root / "assets/templates")
        board_txt = v.read_text_concat(im, roi=(130, 185, 880, 640))
        self.assertTrue(cls.rank_reward_claimed_text(board_txt), board_txt)

    def test_rank_reward_only_uses_dedicated_verified_lobby_without_play(self):
        task=ArenaDailyTask.__new__(ArenaDailyTask)
        task.cfg={"duel":{"arena":{"enabled":True,"claim_daily_rank_reward":True}}}
        task.rank_reward_window=lambda:True
        task._enter_arena_lobby=Mock(return_value=("lobby",True,""))
        task._claim_rank_reward_from_lobby=Mock(return_value=("lobby","claimed","已领排行榜奖励"))
        task.nav=N(clear_expected_pages=Mock(),return_home=Mock(return_value=True),switch_squad_preset=Mock())
        task._run_one_arena_match=Mock(side_effect=AssertionError("rank only must not play"))
        task._do_boss_lady_quiz=Mock(side_effect=AssertionError("rank only must not quiz"))
        got=task.run_rank_reward_only()
        self.assertEqual(got.status,"ok")
        self.assertEqual(got.details,["已领排行榜奖励"])
        task._claim_rank_reward_from_lobby.assert_called_once_with("lobby")
        task.nav.return_home.assert_called_once()
        task.nav.switch_squad_preset.assert_not_called()
        task.rank_reward_window=lambda:False
        task._enter_arena_lobby.reset_mock()
        got=task.run_rank_reward_only()
        self.assertEqual(got.status,"skipped")
        task._enter_arena_lobby.assert_not_called()

    def test_rank_reward_disappearance_without_receipt_not_verified(self):
        task=ArenaDailyTask.__new__(ArenaDailyTask)
        task.rank_reward_window=lambda:True
        task.is_verified_arena_lobby=lambda *a:True
        task.is_pre_group_splash=lambda *a:False
        task.find_daily_rank_reward_bar=Mock(side_effect=[(510,400),None])
        task.nav=N(vision=N(read_text_concat=lambda *a,**kw:"",has_paid_currency=lambda *a,**kw:False,is_safe_non_jade_roi=lambda *a,**kw:True),tap=Mock(),capture=lambda **kw:"frame",dismiss_reward_popups=Mock())
        _frame,status,detail=task._claim_rank_reward_from_lobby("lobby")
        self.assertEqual(status,"partial")
        self.assertNotEqual(detail,"已领排行榜奖励")
        task.nav.tap.assert_called_once()

    def test_rank_reward_two_steps_requires_exact_free_prize_and_receipt(self):
        for paid in (False,True):
            for receipt in (False,True):
                task=ArenaDailyTask.__new__(ArenaDailyTask)
                task.rank_reward_window=lambda:True
                task.is_verified_arena_lobby=lambda frame,*a:frame=="lobby"
                task.is_pre_group_splash=lambda *a:False
                task.find_daily_rank_reward_bar=Mock(side_effect=[(793,445),None])
                def read(frame,roi=None):
                    if frame=="prize":
                        if roi==(350,0,950,220):
                            return "排名奖励 99名排名奖励！ x100"
                        if roi==(515,540,815,620):
                            return "领取 x100"
                    if frame=="receipt" and roi==(340,25,940,200):
                        return "恭喜获得" if receipt else ""
                    return ""
                v=N(read_text_concat=read,has_paid_currency=lambda frame,*a,**kw:paid and frame=="prize",is_safe_non_jade_roi=lambda *a,**kw:True)
                task.nav=N(vision=v,tap=Mock(),capture=Mock(side_effect=["prize","receipt","lobby"]),dismiss_reward_popups=Mock())
                _frame,status,_detail=task._claim_rank_reward_from_lobby("lobby")
                self.assertEqual(status,"claimed" if not paid and receipt else "partial")
                self.assertEqual(task.nav.tap.call_count,1 if paid else 2)
                if not paid:
                    self.assertEqual(task.nav.tap.call_args_list[1].args,(660,580))

    def test_3v3_reconnect_ignores_normal_wallet_words_but_rejects_payment(self):
        task=Mode3v3Task.__new__(Mode3v3Task)
        normal="网络异常 重新连接 赛季充值奖励 购买记录 勾玉 龙玉"
        state={"text":normal,"paid":False}
        v=N(read_text_concat=lambda *a,**kw:state["text"],find_all_text=lambda *a,**kw:[button("重新连接")],has_paid_currency=lambda *a,**kw:state["paid"],is_safe_non_jade_roi=lambda *a,**kw:True)
        task.nav=N(vision=v,tap=Mock())
        self.assertTrue(task._tap_queue_reconnect("frame"))
        task.nav.tap.assert_called_once()
        task.nav.tap.reset_mock()
        state["text"]="网络异常 重新连接 确认购买"
        self.assertFalse(task._tap_queue_reconnect("frame"))
        state["text"]=normal
        state["paid"]=True
        self.assertFalse(task._tap_queue_reconnect("frame"))
        task.nav.tap.assert_not_called()

    def test_event_recharge_recovery_claims_on_original_panel_not_wallet(self):
        task=JueshengXialuTask.__new__(JueshengXialuTask)
        state={"stage":"recharge_popup","claimed":False}
        def close(img):
            self.assertEqual(img,"recharge_popup")
            state["stage"]="event"
            return "event"
        def tap(*args,**kwargs):
            self.assertEqual(state["stage"],"event")
            state["claimed"]=True
        v=N(find_all_text=lambda *a,**kw:[] if state["claimed"] else [button()],read_text_concat=lambda img,roi=None:"决胜狭路 充值奖励 购买记录 勾玉 龙玉" if img=="event" else "龙玉充值",has_paid_currency=lambda *a,**kw:False,is_safe_non_jade_roi=lambda *a,**kw:True)
        task.nav=N(vision=v,check_control=Mock(),capture=lambda **kw:state["stage"],detect_page=lambda img:img,tap=tap,handle_global_popups=Mock(side_effect=close),dismiss_reward_popups=Mock(),tap_text=Mock())
        self.assertEqual(task._claim_free_rewards(),(1,False,0))
        task.nav.handle_global_popups.assert_called_once_with("recharge_popup")
        task.nav.tap_text.assert_not_called()

    def test_wudao_group_confirmation_with_normal_currency_labels(self):
        from nmd3.tasks.parrot_parity import WudaoDahuiTask
        self.assertTrue(WudaoDahuiTask.is_group_confirmation("所属甲组 确认分组 勾玉 龙玉 充值奖励"))
        self.assertFalse(WudaoDahuiTask.is_group_confirmation("所属甲组 确认分组 确认消耗勾玉"))
        self.assertFalse(WudaoDahuiTask.is_group_confirmation("所属甲组 确认分组 排位赛"))

    def test_reputation_tracks_game_day_across_midnight_and_year(self):
        rows="匹配赛 今天01:32 +0 +1 正常比赛结算 匹配赛 12-31 22:10 +0 +1 正常比赛结算 匹配赛 12-31 04:59 +0 +1 正常比赛结算"
        cn=timezone(timedelta(hours=8)); cls=Mode3v3Task
        rep=cls.parse_reputation(rows,"01-01",cn_now=datetime(2027,1,1,2,0,tzinfo=cn))
        self.assertEqual(rep["today_matches"],2)
        self.assertTrue(rep["has_older_date"])
        rep=cls.parse_reputation(rows,"01-01",cn_now=datetime(2027,1,1,6,0,tzinfo=cn))
        self.assertEqual(rep["today_matches"],0)

if __name__=="__main__":
    unittest.main()
