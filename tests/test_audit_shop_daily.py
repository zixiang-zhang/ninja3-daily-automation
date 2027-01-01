"""Independent regressions for positive daily/shop completion evidence."""
import unittest
from datetime import datetime, timedelta, timezone, date
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nmd3.core.vision import TextBox
from nmd3.tasks.basic_daily import DailySignInTask, BattlePassTask, LimitedEventTask, RankPrestigeTask, FriendRiceBallTask
from nmd3.tasks.shop_summon import MysteryShopTask, ShopAllInOneTask, SummonFreeTask, _unexpected_shop_payment


class AuditShopDailyTests(unittest.TestCase):
    def test_signin_unchanged_counter_not_proof(self):
        frame=np.zeros((720,1280,3),dtype=np.uint8)
        nav=Mock()
        nav.goto_home_entry.return_value=True
        nav.detect_page.return_value="activity"
        nav.capture.return_value=frame
        nav.tap_text.return_value=False
        nav.return_home.return_value=True
        nav.vision.read_text_concat.side_effect=lambda im,roi: "本月累计签到 15 次" if roi==(540,215,930,280) else ""
        nav.vision.find_text.side_effect=lambda im,kw,roi: TextBox("第16天",.99,320,520,390,560) if kw=="第16天" else None
        res=DailySignInTask(nav,{}).run()
        self.assertEqual(res.status,"partial")
        self.assertNotIn("今日已签到",res.summary)

    def test_signin_final_card_gold_check_required(self):
        frame=np.zeros((720,1280,3),dtype=np.uint8)
        v=Mock()
        v.find_text.return_value=TextBox("第25天",.99,1128,459,1182,482)
        self.assertFalse(DailySignInTask._has_claimed_day25_card(frame,v))
        cv2.circle(frame,(1232,650),15,(0,220,255),-1)
        cv2.line(frame,(1224,650),(1230,656),(0,0,0),4)
        cv2.line(frame,(1230,656),(1240,642),(0,0,0),4)
        self.assertTrue(DailySignInTask._has_claimed_day25_card(frame,v))
        v.find_text.return_value=TextBox("第24天",.99,1128,459,1182,482)
        self.assertFalse(DailySignInTask._has_claimed_day25_card(frame,v))

    def test_bp_claim_only_positive_evidence(self):
        v=Mock();box=TextBox("领取",.99,620,260,670,285)
        for s in ("","领取","未领取","不可领取","不可领取 已完成"):
            v.read_text_concat.return_value=s
            self.assertFalse(BattlePassTask._trial_claim_verified("frame",v,box,0),s)
        v.read_text_concat.return_value="已领取"
        self.assertTrue(BattlePassTask._trial_claim_verified("frame",v,box,0))
        v.read_text_concat.return_value=""
        self.assertTrue(BattlePassTask._trial_claim_verified("frame",v,box,1))

    def test_bp_daily_only_does_not_call_monthly(self):
        nav=Mock();nav.goto_home_entry.return_value=True;nav.capture.return_value="daily";nav.return_home.return_value=True
        nav.vision.read_text_zones.return_value="";nav.vision.read_text_concat.return_value=""
        nav.vision.find_all_text.return_value=[]
        task=BattlePassTask(nav,{"daily":{"battlepass_mode":"daily_only"}})
        with patch.object(task,"_open_daily_trial_tab",return_value=("unavailable","daily","")), patch.object(task,"_claim_monthly_trial_tab") as monthly, patch.object(task,"_tap_bp_top_tab") as levels:
            self.assertEqual(task.run().status,"ok");monthly.assert_not_called();levels.assert_not_called()

    def test_monthly_found_but_wrong_body_is_unverified(self):
        nav=Mock();nav.capture.return_value="wrong"
        task=BattlePassTask(nav,{})
        with patch.object(task,"_tap_bp_top_tab",return_value=True),patch.object(task,"_read_daily_trial_progress",return_value="今日试炼进度 50"):
            self.assertEqual(task._claim_monthly_trial_tab(),0)
            self.assertTrue(task._monthly_claim_unverified)
            nav.tap.assert_not_called()

    def test_monthly_real_body_and_claimed_rows_no_tap(self):
        nav=Mock();nav.capture.return_value="monthly"
        nav.vision.has_text.side_effect=lambda im,kw,roi:any(k in ("可获得试炼点数","已完成试炼") for k in kw)
        nav.vision.find_all_text.return_value=[TextBox("已领取",.99,800,430,865,450),TextBox("已领取",.99,1100,430,1165,450)]
        task=BattlePassTask(nav,{})
        with patch.object(task,"_tap_bp_top_tab",return_value=True),patch.object(task,"_read_daily_trial_progress",return_value=""):
            self.assertEqual(task._claim_monthly_trial_tab(),0)
            self.assertFalse(task._monthly_claim_unverified)
            nav.tap.assert_not_called()

    def test_bp_level_button_on_wrong_page_not_tapped(self):
        nav=Mock();nav.goto_home_entry.return_value=True;nav.capture.return_value="monthly";nav.return_home.return_value=True
        nav.vision.read_text_zones.return_value="";nav.vision.read_text_concat.return_value=""
        nav.vision.has_text.side_effect=lambda im,kw,roi:any(k in ("可获得试炼点数","一键领取") for k in kw)
        nav.vision.find_text.return_value=TextBox("一键领取",.99,620,640,680,675)
        nav.vision.has_red_dot.return_value=True
        task=BattlePassTask(nav,{})
        with patch.object(task,"_open_daily_trial_tab",return_value=("unavailable","daily","")),patch.object(task,"_claim_monthly_trial_tab",return_value=0),patch.object(task,"_tap_bp_top_tab",return_value=True),patch.object(task,"_read_daily_trial_progress",return_value=""):
            r=task.run()
            self.assertEqual(r.status,"partial")
            self.assertIn("试炼奖励页面未核验",r.summary)
            nav.tap.assert_not_called()

    def test_lore_blank_ocr_is_not_four_chapters(self):
        frame=np.zeros((720,1280,3),dtype=np.uint8);v=Mock();v.ocr.return_value=[]
        self.assertFalse(LimitedEventTask._weapon_lore_complete(frame,v))
        titles=["白雪隐寒芒","踏雪寻白狼","寒锋破长夜","孤刃行归途"]
        boxes=[]
        for i,t in enumerate(titles):
            y=300+60*i
            boxes.append(TextBox(t,.99,750,y,892,y+30))
            frame[y:y+30,905:960]=(15,20,220)
        v.ocr.return_value=boxes
        self.assertTrue(LimitedEventTask._weapon_lore_complete(frame,v))
        frame[420:450,905:960]=0
        self.assertFalse(LimitedEventTask._weapon_lore_complete(frame,v))

    def test_cum_recharge_unsafe_text_never_tapped_even_red_dot(self):
        for text in ("不可领取","已领取","购买 ¥6",""):
            nav=Mock();nav.vision.read_text_concat.side_effect=lambda im,roi: "累计充值" if roi==(250,90,1180,430) else text
            nav.vision.has_red_dot.return_value=True
            nav.vision.find_text.return_value=None
            res=LimitedEventTask(nav,{})._try_claim_cum_recharge_daily("frame")
            self.assertTrue(res[0]);nav.tap.assert_not_called()
            if text in ("购买 ¥6", ""):
                self.assertIn("未核验", res[1])

    def test_cum_recharge_intro_does_not_mask_exact_free_button(self):
        nav=Mock(); nav.capture.return_value="after"
        nav.vision.read_text_concat.side_effect=lambda frame,roi: (
            "活动期间，累计充值达到一定额度，专属福利！可领取 ￥100" if roi==(250,90,1180,430) else
            ("累计充值 专属福利 可领取" if frame=="before" else "已领取") if roi==(650,185,840,270) else ""
        )
        nav.vision.find_text.return_value=TextBox("可领取",.99,707,206,789,239)
        nav.vision.is_safe_non_jade_roi.return_value=True
        ok,msg=LimitedEventTask(nav,{})._try_claim_cum_recharge_daily("before")
        self.assertTrue(ok);self.assertIn("已领取累充每日免费奖励(已核验)",msg)
        nav.tap.assert_called_once_with(748,222,wait=1.3)

    def test_cum_recharge_click_without_receipt_does_not_repeat(self):
        nav=Mock(); nav.capture.return_value="after"
        nav.vision.read_text_concat.side_effect=lambda frame,roi: "累计充值 可领取" if roi==(250,90,1180,430) else "可领取" if roi==(650,185,840,270) else ""
        nav.vision.find_text.return_value=TextBox("可领取",.99,707,206,789,239)
        nav.vision.is_safe_non_jade_roi.return_value=True
        ok,msg=LimitedEventTask(nav,{})._try_claim_cum_recharge_daily("before")
        self.assertTrue(ok);self.assertIn("未核验",msg);nav.tap.assert_called_once()
        nav.reset_mock();nav.vision.is_safe_non_jade_roi.return_value=False
        ok,msg=LimitedEventTask(nav,{})._try_claim_cum_recharge_daily("before")
        self.assertTrue(ok);self.assertIn("未核验",msg);nav.tap.assert_not_called()

    def test_cum_event_description_is_not_payment_overlay(self):
        nav=Mock();nav.vision.read_text_concat.return_value="活动期间，累计充值达到一定额度，就可以获得包括最新皮肤在内的专属福利哦！立即充值"
        task=LimitedEventTask(nav,{})
        state,img=task._recover_top_payment_overlay("event")
        self.assertEqual((state,img),("clear","event"));nav.tap.assert_not_called()

    def test_cum_payment_overlay_cancels_then_verifies_event(self):
        nav=Mock();nav.capture.return_value="restored";nav.detect_page.return_value="limited_event"
        nav.vision.read_text_concat.side_effect=lambda frame,roi: "确认购买 需要龙玉 取消 确定" if frame=="payment" else "累计充值 免费福利"
        nav.vision.find_text.return_value=TextBox("取消",.99,415,500,485,535)
        state,img=LimitedEventTask(nav,{})._recover_top_payment_overlay("payment")
        self.assertEqual((state,img),("restored","restored"))
        nav.tap.assert_called_once_with(450,517,wait=.8,jitter=0,check_drift=False)
        nav._find_close_x.assert_not_called()

    def test_cum_payment_overlay_missing_verified_exit_does_not_guess(self):
        nav=Mock();nav.vision.read_text_concat.side_effect=lambda frame,roi: "龙玉充值" if roi==(245,35,1200,190) else "一小串龙玉 购买"
        nav.vision.find_text.return_value=None;nav._find_close_x.return_value=None
        state,img=LimitedEventTask(nav,{})._recover_top_payment_overlay("payment")
        self.assertEqual((state,img),("blocked","payment"));nav.tap.assert_not_called()

    def test_cum_claim_accidental_payment_cancels_without_false_receipt(self):
        nav=Mock();nav.capture.side_effect=["payment","event"]
        nav.detect_page.return_value="limited_event"
        def read(frame,roi):
            if frame=="payment":return "是否购买 龙玉 取消 确定"
            if roi==(250,90,1180,430):return "累计充值 可领取"
            if roi==(650,185,840,270):return "可领取"
            return ""
        nav.vision.read_text_concat.side_effect=read
        nav.vision.find_text.side_effect=[TextBox("可领取",.99,707,206,789,239),TextBox("取消",.99,415,500,485,535)]
        nav.vision.is_safe_non_jade_roi.return_value=True
        ok,msg=LimitedEventTask(nav,{})._try_claim_cum_recharge_daily("event")
        self.assertTrue(ok);self.assertIn("未核验",msg)
        self.assertEqual([call.args[:2] for call in nav.tap.call_args_list],[(748,222),(450,517)])
        nav.dismiss_reward_popups.assert_not_called()

    def test_cum_recharge_ambiguous_checkpoint_invalid(self):
        task=LimitedEventTask(None,{"daily":{"cum_recharge_daily":True,"limited_event_claim":False}})
        self.assertFalse(task._checkpoint_can_skip({"summary":"累充页今日无可领免费奖励"}))
        self.assertFalse(task._checkpoint_can_skip({"summary":"累充每日免费奖励点击后未核验"}))
        self.assertTrue(task._checkpoint_can_skip({"summary":"累充每日免费奖励今日已领取"}))
        self.assertTrue(task._checkpoint_can_skip({"summary":"已领取累充每日免费奖励(已核验)"}))
        self.assertTrue(task._checkpoint_can_skip({"summary":"累充每日免费奖励当前未达成(已核验)"}))

    def test_live_cum_recharge_vanished_button_verified_claimed_when_no_red_dot(self):
        from pathlib import Path
        import cv2
        from nmd3.core.vision import VisionEngine
        root = Path(__file__).resolve().parents[1]
        im = cv2.imread(str(root / "tests/fixtures/cum_recharge_claimed_live.png"))
        v = VisionEngine(root / "assets/templates")
        nav = SimpleNamespace(vision=v, tap=Mock(), capture=Mock(return_value=im), sleep=Mock(), detect_page=Mock(return_value="limited_event"))
        ok, msg = LimitedEventTask(nav, {})._try_claim_cum_recharge_daily(im, sidebar_red_dot=False)
        self.assertTrue(ok)
        self.assertEqual(msg, "累充每日免费奖励今日已领取")
        nav.tap.assert_not_called()
        # Still fail-closed if sidebar tab shows a red dot!
        ok2, msg2 = LimitedEventTask(nav, {})._try_claim_cum_recharge_daily(im, sidebar_red_dot=True)
        self.assertTrue(ok2)
        self.assertIn("未核验", msg2)

    def test_mystery_custom_fragment_and_refresh_only_switch(self):
        for extra in ({"custom_jade_fragments":["星穹小黑"]},{"jade_refresh_count":1}):
            cfg={"daily":{"mystery_shop":{"enabled":True,"buy_items":{},"jade_buy_items":{},"jade_ninja_fragments":{},**extra}}}
            self.assertTrue(MysteryShopTask(None,cfg).is_enabled())
            self.assertTrue(ShopAllInOneTask(None,{"daily":{"shenlong_contract":False,"limit_shop_free_claim":False,"limit_shop_ss_scroll_blood":False,**cfg["daily"]},"assembly":{"bounty":{"enabled":False}}}).is_enabled())
        self.assertFalse(MysteryShopTask(None,{"daily":{"mystery_shop":{"enabled":False,"jade_refresh_count":1}}}).is_enabled())

    def test_mystery_quantities_do_not_guess(self):
        for s,num in (("剩余次数：10/10",10),("剩余：1/",1),("已售罄",0),("剩余次数：0",0),("剩余次数：3/3",3),("不明确",None),("9/2",None)):
            self.assertEqual(MysteryShopTask.parse_slot_remaining(s),num,s)

    def test_wanted_slot_unknown_count_is_partial(self):
        nav=Mock();v=nav.vision;nav._last_img="shop";nav.detect_page.return_value="shop";nav.capture.return_value="shop"
        v.read_text_zones.return_value="";v.has_text.return_value=True;v.has_longyu_icon.return_value=False;v.has_jade_icon.return_value=False
        v.mean_brightness.return_value=200;v._has_rmb_price_text.return_value=False
        card,title,count,price=MysteryShopTask.SLOTS[0]
        def read(im,roi=None):
            if roi==title:return "金钥匙"
            if roi==price:return "10000"
            return ""
        v.read_text_concat.side_effect=read
        cfg={"daily":{"mystery_shop":{"buy_items":{"金钥匙":True}}}}
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab",return_value=(True,"shop")):
            r=MysteryShopTask(nav,cfg)._run_core(False)
        self.assertEqual(r.status,"partial");nav.tap.assert_not_called();self.assertIn("剩余次数未核验",r.summary)

    def _mock_mystery_shop(self,price_text="10000"):
        nav=Mock();v=nav.vision
        nav._last_img="shop";nav.detect_page.return_value="shop";nav.capture.return_value="shop"
        v.read_text_zones.return_value="";v.has_text.return_value=False
        v.has_longyu_icon.return_value=False;v.has_jade_icon.return_value=False
        v.has_paid_currency.return_value=False;v.has_rmb_symbol.return_value=False
        v.mean_brightness.return_value=200;v._has_rmb_price_text.return_value=False
        v.find_text.return_value=None;nav.tap_text.return_value=False
        nav.dismiss_reward_popups.return_value=0
        card,title,count,price=MysteryShopTask.SLOTS[0]
        def read(im,roi=None):
            if roi==title:return "金钥匙"
            if roi==price:return price_text
            if roi==count:return "剩余次数：1/1"
            return ""
        v.read_text_concat.side_effect=read
        return nav

    def test_jade_icon_missed_uses_price_but_requires_opt_in(self):
        nav=self._mock_mystery_shop("勾玉 20")
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab",return_value=(True,"shop")):
            r=MysteryShopTask(nav,{"daily":{"mystery_shop":{"jade_buy_items":{"金钥匙":True}}}})._run_core(False)
        nav.tap.assert_called_once()
        self.assertEqual(r.status,"partial")  # no real count change
        nav=self._mock_mystery_shop("勾玉 20")
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab",return_value=(True,"shop")):
            r=MysteryShopTask(nav,{"daily":{"mystery_shop":{"buy_items":{"金钥匙":True}}}})._run_core(False)
        nav.tap.assert_not_called()

    def test_mystery_max_rechecks_button_before_confirm(self):
        nav=self._mock_mystery_shop()
        nav.vision.find_text.side_effect=[TextBox("购买",.99,620,550,680,580),None]
        nav.tap_text.side_effect=lambda kw,**args: kw=="MAX"
        cfg={"daily":{"mystery_shop":{"buy_items":{"金钥匙":True},"max_buy_per_slot":0}}}
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab",return_value=(True,"shop")):
            r=MysteryShopTask(nav,cfg)._run_core(False)
        self.assertEqual(r.status,"partial")
        self.assertIn("MAX后购买按钮未核验",r.summary)
        nav.tap.assert_called_once()  # card only, never old buy coordinate

    def test_normal_currency_description_is_not_a_payment_request(self):
        for text in ("累计充值专属福利", "勾玉余额100 龙玉0", "本周勾玉炼化 不消耗勾玉", "恭喜获得30勾玉"):
            self.assertFalse(_unexpected_shop_payment(text),text)
        for text in ("忍币不足，是否消耗50勾玉继续召唤？", "确认支付订单", "龙玉充值 一小串龙玉", "是否购买", "消耗勾玉20"):
            self.assertTrue(_unexpected_shop_payment(text),text)

    def test_summon_result_normal_main_screen_with_recharge_words(self):
        nav=Mock();nav.capture.return_value="summon"
        nav.vision.read_text_concat.return_value="白银武库 召唤一次 累计充值赠礼 本周勾玉炼化"
        nav.vision.has_text.side_effect=lambda im,kw,roi:any(k in ("白银武库","召唤一次") for k in kw)
        self.assertTrue(SummonFreeTask(nav,{})._dismiss_summon_result())
        nav.tap.assert_not_called();nav.tap_text.assert_not_called()

    def test_configured_jade_confirmation_requires_item_price_and_no_longyu(self):
        nav=self._mock_mystery_shop();task=MysteryShopTask(nav,{})
        box=TextBox("购买",.99,714,521,775,556)
        nav.vision.read_text_concat.side_effect=None
        nav.vision.read_text_concat.return_value="20勾玉 购买"
        self.assertEqual(task._purchase_button_status("dialog",box,"金钥匙 累计充值福利", "金钥匙","20",1,True),"")
        self.assertTrue(task._purchase_button_status("dialog",box,"金钥匙 是否消耗30勾玉", "金钥匙","20",1,True))
        self.assertEqual(task._purchase_button_status("dialog",box,"金钥匙 是否消耗20勾玉", "金钥匙","20",1,True),"")
        self.assertTrue(task._purchase_button_status("dialog",box,"另一商品 是否消耗20勾玉", "金钥匙","20",1,True))
        self.assertTrue(task._purchase_button_status("dialog",box,"金钥匙 是否消耗20勾玉", "金钥匙","20",1,False))
        nav.vision.read_text_concat.return_value="20龙玉 购买"
        self.assertTrue(task._purchase_button_status("dialog",box,"金钥匙", "金钥匙","20",1,True))
        nav.vision.read_text_concat.return_value="30勾玉 购买"
        self.assertTrue(task._purchase_button_status("dialog",box,"金钥匙", "金钥匙","20",1,True))

    def test_mystery_merged_price_requires_matching_item_total_and_currency(self):
        nav = self._mock_mystery_shop()
        task = MysteryShopTask(nav, {})
        def check(text, quantity=3, title="风纹石"):
            box = TextBox(text, .99, 601, 518, 776, 556)
            return task._purchase_button_status("dialog", box, "风纹石 限购数量(3/3) MAX", title,
                                                "5000", quantity, False)
        self.assertEqual(check("5000购买", 1), "")
        self.assertEqual(check("15000 购买"), "")
        for text in ("1500购买", "15000购买一次", "¥15000购买", "15勾玉购买", "已购买"):
            self.assertTrue(check(text), text)
        self.assertTrue(check("15000购买", title="雷纹石"))
        nav.vision.has_paid_currency.return_value = True
        self.assertTrue(check("15000购买"))
        # A text-only box further right must still check the currency around x=570.
        self.assertTrue(task._purchase_button_status(
            "dialog", TextBox("购买", .99, 714, 521, 775, 556), "", "风纹石", "5000", 1, False))
        guard = nav.vision.has_paid_currency.call_args.args[1]
        self.assertLessEqual(guard[0], 550)
        self.assertGreaterEqual(guard[2], 795)

    def test_mystery_merged_price_max_rechecks_final_total_and_counts(self):
        nav = self._mock_mystery_shop("5000")
        v = nav.vision
        original_read = v.read_text_concat.side_effect
        count_roi = MysteryShopTask.SLOTS[0][2]
        def read(img, roi=None):
            if roi == count_roi:
                return "剩余次数：0/3" if img == "after" else "剩余次数：3/3"
            if roi == (220, 160, 1060, 580):
                return "金钥匙 限购数量(3/3) MAX" if img in ("one", "max") else ""
            return original_read(img, roi)
        v.read_text_concat.side_effect = read
        v.find_text.side_effect = [TextBox("5000购买", .99, 608, 518, 777, 557),
                                   TextBox("15000购买", .99, 601, 518, 776, 556)]
        nav.capture.side_effect = ["one", "max", "after"]
        nav.tap_text.side_effect = lambda label, **kwargs: label == "MAX"
        cfg = {"daily": {"mystery_shop": {"buy_items": {"金钥匙": True}}}}
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab", return_value=(True, "shop")):
            result = MysteryShopTask(nav, cfg)._run_core(False)
        self.assertEqual(result.status, "ok")
        self.assertIn("金钥匙×3", result.summary)
        self.assertEqual(nav.tap.call_count, 2)
        nav.tap.assert_called_with(688, 537, wait=1.0)

    def test_mystery_stuck_modal_stops_before_next_slot_and_refresh(self):
        nav = self._mock_mystery_shop()
        nav.capture.return_value = "modal"
        nav.vision.mean_brightness.side_effect = lambda img, roi: 124 if img == "modal" else 220
        nav.vision.has_text.return_value = True
        nav.vision.find_text.side_effect = [TextBox("购买", .99, 620, 550, 680, 580), None]
        nav.tap_text.side_effect = lambda label, **kwargs: label == "MAX"
        cfg = {"daily": {"mystery_shop": {"buy_items": {"金钥匙": True}, "jade_refresh_count": 1}}}
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab", return_value=(True, "shop")):
            result = MysteryShopTask(nav, cfg)._run_core(False)
        self.assertEqual(result.status, "partial")
        self.assertIn("停止后续购买和刷新", result.summary)
        self.assertEqual([c.args[:2] for c in nav.tap.call_args_list], [(131, 240), (450, 50)])

    def test_refresh_unchanged_counter_stops_immediately(self):
        nav=self._mock_mystery_shop()
        nav.vision.mean_brightness.return_value=100
        nav.vision.read_text_concat.side_effect=lambda im,roi=None: "20刷新 剩余10次" if roi and roi[0]>=1000 else "刷新"
        nav.adb.screencap.return_value="shop"
        nav.tap_text.return_value=True
        cfg={"daily":{"mystery_shop":{"jade_refresh_count":2}}}
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab",return_value=(True,"shop")):
            r=MysteryShopTask(nav,cfg)._run_core(False)
        self.assertEqual(r.status,"partial");self.assertIn("刷新后剩余次数未减少",r.summary)
        nav.tap.assert_called_once()

    def test_friend_send_count_requires_arrow_change(self):
        nav=Mock();nav.goto_home_entry.return_value=True;nav.detect_page.return_value="friends"
        nav.capture.return_value="friends"
        nav.vision.has_orange_send_arrow.side_effect=lambda im,r:r==(1140,195,1255,280)
        cfg={"daily":{"friend_rice_ball":False,"friend_list_extra_send":True}}
        result=FriendRiceBallTask(nav,cfg).run()
        self.assertEqual(result.status,"partial")
        self.assertIn("列表补送: 0人",result.summary)
        self.assertIn("未核验",result.summary)
        nav.tap.assert_called_once()
        nav.swipe.assert_not_called()

    def test_sunday_week_reset_cn_safe_buffer(self):
        cn=timezone(timedelta(hours=8));jp=timezone(timedelta(hours=9))
        before=datetime(2026,12,27,5,4,tzinfo=cn);after=datetime(2026,12,27,5,5,tzinfo=cn)
        self.assertNotEqual(ShopAllInOneTask._ss_scroll_week_key(before),ShopAllInOneTask._ss_scroll_week_key(after))
        self.assertEqual(ShopAllInOneTask._ss_scroll_week_key(after),ShopAllInOneTask._ss_scroll_week_key(after.astimezone(jp)))
        self.assertEqual(ShopAllInOneTask._ss_scroll_week_key(after),ShopAllInOneTask._ss_scroll_week_key(datetime(2026,12,28,5,5,tzinfo=cn)))
        task=RankPrestigeTask(None,{})
        with patch.object(task,"_game_day",return_value=date(2026,12,26)):
            old=task._rank_week_key()
        with patch.object(task,"_game_day",return_value=date(2026,12,27)):
            self.assertNotEqual(old,task._rank_week_key())
        with patch.object(task,"_game_day",return_value=date(2026,12,28)):
            self.assertEqual(task._rank_week_key(),date(2026,12,28))

    def test_live_shenlong_renewal_2days_prompt_skips_rmb_and_checks_milestone(self):
        from pathlib import Path
        import cv2
        from nmd3.core.vision import VisionEngine
        from nmd3.tasks.shop_summon import ShenlongContractTask

        img = cv2.imread(str(Path(__file__).parent / "fixtures" / "shenlong_renewal_2days_live.png"))
        self.assertIsNotNone(img)
        vis = VisionEngine(Path(__file__).resolve().parents[1] / "assets" / "templates")
        taps = []
        nav = SimpleNamespace(
            vision=vis,
            detect_page=lambda _i: "shop",
            set_expected_pages=lambda _p: None,
            capture=lambda **kw: img,
            tap=lambda x, y, **kw: taps.append((x, y)),
            swipe=lambda *a, **kw: None,
            dismiss_reward_popups=lambda *a, **kw: None,
            return_home=lambda **kw: True,
        )
        task = ShenlongContractTask(nav, {"daily": {"shenlong_contract": True}})
        task._find_shenlong_card = lambda _i: SimpleNamespace(cx=200, cy=250)
        with patch("nmd3.tasks.shop_summon._tap_shop_bottom_tab", return_value=(True, img)):
            res = task.run()
        self.assertEqual(res.status, "partial")
        self.assertNotIn("今日已领", res.summary)
        self.assertIn("续费提示态", res.summary)
        self.assertIn("神龙累计奖励进度", res.summary)
        # Only the initial card tap (200, 290); NEVER tapped the RMB renewal buttons on the right (x >= 1000)!
        self.assertTrue(all(x < 1000 for x, _ in taps), f"unexpected right-panel RMB tap: {taps}")
        self.assertFalse(task._checkpoint_can_skip({"summary": res.summary}))


if __name__=="__main__":
    unittest.main()
