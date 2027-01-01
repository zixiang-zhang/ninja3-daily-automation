"""Wudao tournament regressions from 2026-12-28 live TianShu group."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
import numpy as np
from nmd3.core.vision import VisionEngine
from nmd3.core.navigator import GameNavigator
from nmd3.tasks.base import CombatAdapter
from nmd3.tasks.parrot_parity import WudaoDahuiTask

ROOT=Path(__file__).resolve().parents[1]

class WudaoTests(unittest.TestCase):
    def test_actual_group_active_and_other_stages(self):
        s=WudaoDahuiTask.group_state
        self.assertEqual(s("正在进行积分赛 出战忍者"),"active")
        self.assertEqual(s("开放时间 12月30日－12月31日 出战忍者"),"future")
        self.assertEqual(s("1小时后开始入场"),"countdown")
        self.assertEqual(s("正在进行淘汰赛"),"knockout")
        self.assertEqual(s("已结束 冠军"),"settled")
        self.assertEqual(s("出战忍者"),"unknown")

    def test_confirm_only_explicit_assigned_group_prompt(self):
        f=WudaoDahuiTask.is_group_confirmation
        self.assertTrue(f("分组确认 甲组 乙组 确认"))
        self.assertTrue(f("所属组：乙组 确定"))
        self.assertFalse(f("赛事流程 积分赛规则 甲组 乙组 确认"))
        self.assertFalse(f("确认购买 乙组 消耗勾玉"))
        self.assertFalse(f("甲组 乙组"))
        self.assertFalse(f("请选择分组 甲组 乙组 确认"))
        self.assertFalse(f("确认退出战场"))

    def test_actual_tianxuan_character_confirmation(self):
        v=VisionEngine(ROOT/'assets/templates')
        nav=SimpleNamespace(vision=v,tap=Mock())
        task=WudaoDahuiTask(nav,{})
        frame=np.zeros((720,1280,3),np.uint8)
        frame[250:565,350:930]=cv2.imread(str(ROOT/'tests/fixtures/wudao_tianxuan_character_prompt.png'))
        body=v.read_text_concat(frame,roi=(350,260,930,420))
        self.assertEqual(GameNavigator.wudao_character_prompt_group(body),"天璇")
        self.assertFalse(task._confirm_event_character(frame,"天枢"))
        nav.tap.assert_not_called()
        self.assertTrue(task._confirm_event_character(frame,"天璇"))
        x,y=nav.tap.call_args.args[:2]
        self.assertTrue(700<x<920 and 485<y<565)
        self.assertFalse(GameNavigator.wudao_character_prompt_group("选择出战忍者 天璇组 确定"))
        self.assertFalse(GameNavigator.wudao_character_prompt_group("当前活动限定出场角色为：天璇组 是否将紫原设为出战忍者 消耗100勾玉 购买"))

    def test_prep_editor_countdown_is_not_ready_and_only_upper_bans_count(self):
        from nmd3.tasks.duel_arena import Mode3v3Task
        from nmd3.core.vision import TextBox
        def box(text,x,y):return TextBox(text,.99,x-20,y-9,x+20,y+9)
        top=[box("力量代价",180,303),box("拔刀术",350,303),box("刀客",830,303)]
        pool=[box("群体缴械",90,594),box("已禁用",270,520),box("群体令咒盾",270,594),box("群体驱散",450,594)]
        self.assertTrue(Mode3v3Task._prep_card_panel_open("决策时间 已收集117/117 战斗技能 被动技能"))
        self.assertFalse(Mode3v3Task._prep_card_panel_open("决策时间 战场信息 我的卡牌 完成"))
        banned,candidates=Mode3v3Task._prep_deck_choices(top+pool)
        self.assertEqual(banned,[])
        self.assertEqual([b.text for b in candidates],["群体缴械","群体驱散"])
        banned,candidates=Mode3v3Task._prep_deck_choices(top+pool+[box("已禁用",830,230)])
        self.assertEqual(len(banned),1)
        self.assertEqual(banned[0].cx,830)
        self.assertNotIn("群体令咒盾",[b.text for b in candidates])

    def test_no_upper_ban_closes_editor_before_ready(self):
        from nmd3.tasks.duel_arena import Mode3v3Task
        from nmd3.core.vision import TextBox
        overlay="决策时间 已收集117/117 战斗技能 筛选"
        nav=SimpleNamespace(vision=SimpleNamespace(read_text_concat=Mock(side_effect=lambda im,**kw:im),ocr=Mock(return_value=[TextBox("已禁用",.99,250,500,290,540)])),capture=Mock(side_effect=[overlay,overlay,"决策时间 战场信息 我的卡牌 完成"]),tap=Mock(),detect_page=Mock(return_value="unknown"))
        task=Mode3v3Task(nav,{})
        task._switch_card_group_on_cards_screen=Mock(return_value=(True,4))
        self.assertTrue(task._select_card_group_in_prep("决策时间 我的卡牌",4))
        self.assertEqual([c.args[:2] for c in nav.tap.call_args_list],[(1205,528),(56,46)])

    def test_points_countdown_is_actual_event_time(self):
        f=WudaoDahuiTask.parse_points_remaining
        self.assertEqual(f("1小时10分 后结束"),4200)
        self.assertEqual(f("0分 32秒 后结束"),32)
        self.assertEqual(f("0秒后结束"),0)
        self.assertIsNone(f("0分后结束"))
        self.assertIsNone(f("1小时10分后开始"))

    def test_character_modal_is_not_team_invite(self):
        nav=object.__new__(GameNavigator)
        nav.vision=SimpleNamespace(match_template=Mock(return_value=(470,530)),read_text_concat=Mock(return_value="当前活动限定出场角色为：天璇组 是否将紫原设为出战忍者"))
        nav.tap=Mock()
        frame=np.zeros((720,1280,3),np.uint8)
        handled,after=nav.handle_invite_overlay(frame,force_reject=True)
        self.assertFalse(handled);self.assertIs(after,frame);nav.tap.assert_not_called()

    def test_enter_group_accepts_both_distinct_confirmations(self):
        nav=SimpleNamespace(detect_page=Mock(return_value="wudao"),tap=Mock(),sleep=Mock())
        task=WudaoDahuiTask(nav,{})
        task._group_states=Mock(return_value=[("天枢","settled",""),("天璇","active",""),("天玑","future",""),("天权","future","")])
        task._capture_raw=Mock(side_effect=["overview","group","character","detail"])
        task._confirm_group=Mock(side_effect=lambda frame:frame=="group")
        task._confirm_event_character=Mock(side_effect=lambda frame, group:frame=="character" and group=="天璇")
        task._detail=Mock(side_effect=lambda frame:frame=="detail")
        task._bracket=Mock(return_value=False);task._knockout=Mock(return_value=False)
        self.assertEqual(task._enter_group(1),"detail")
        task._confirm_group.assert_called_once_with("group")
        task._confirm_event_character.assert_called_once_with("character","天璇")

    def test_replace_only_explicit_banned_slot_and_verify_new_equipped_card(self):
        from nmd3.tasks.duel_arena import Mode3v3Task
        from nmd3.core.vision import TextBox
        def box(text,x,y):return TextBox(text,.99,x-20,y-9,x+20,y+9)
        old=[box("刀客",830,303),box("已禁用",830,230),box("已禁用",270,520),box("群体令咒盾",270,594),box("群体驱散",450,594)]
        new=[box("群体驱散",830,303),box("已禁用",270,520),box("群体令咒盾",270,594)]
        nav=SimpleNamespace(vision=SimpleNamespace(ocr=Mock(side_effect=lambda frame:old if frame=="old" else new),read_text_concat=Mock(side_effect=lambda frame,roi=None:"99 决策时间" if roi else "决策时间 已收集117/117 战斗技能 群体驱散"),find_text=Mock(return_value=None)),capture=Mock(return_value="new"),check_control=Mock(),tap=Mock(),tap_text=Mock())
        task=Mode3v3Task(nav,{})
        task._replace_banned_prep_cards("old")
        self.assertEqual([c.args[:2] for c in nav.tap.call_args_list],[(450,594)])
        nav.tap_text.assert_not_called()

    def test_top_wudao_late_banner_arrival_is_not_clicked_again(self):
        from nmd3.tasks.basic_daily import LimitedEventTask
        from unittest.mock import patch
        home="home";hub="limited_event"
        nav=SimpleNamespace(clear_expected_pages=Mock(),return_home=Mock(return_value=True),capture=Mock(side_effect=[home]+[home]*9+[hub]),detect_page=Mock(side_effect=lambda im:im),vision=SimpleNamespace(find_text=Mock(return_value=SimpleNamespace(cx=526,cy=38))),tap=Mock(),sleep=Mock())
        with patch('nmd3.tasks.basic_daily.time.monotonic',side_effect=range(30)),patch.object(LimitedEventTask,'claim_wudao_top_in_hub',return_value=("ok","已核验",1)) as claim:
            self.assertEqual(LimitedEventTask.claim_wudao_top_from_home(nav),("ok","已核验",1))
        nav.tap.assert_called_once_with(526,38,wait=2.2,check_drift=False)
        claim.assert_called_once_with(nav,hub)

    def test_verified_gift_progress(self):
        f=WudaoDahuiTask.parse_gift_progress
        self.assertEqual(f("1V1挑战赛积分赛获胜1次0/1","获胜",1),(0,1))
        self.assertEqual(f("1V1挑战赛积分赛参加3场 1/3","参加",3),(1,3))
        self.assertIsNone(f("1V1挑战赛积分赛参加3场 1/3","获胜",1))
        self.assertIsNone(f("1V1挑战赛积分赛参加3场 4/3","参加",3))
        self.assertIsNone(f("1V1挑战赛积分赛参加3场 1/3","参加",1))

    def test_real_gift_slots_distinguish_claimed_ready_unclaimed(self):
        v=VisionEngine(ROOT/'assets/templates')
        task=WudaoDahuiTask(SimpleNamespace(vision=v),{})
        fixtures=cv2.imread(str(ROOT/'tests/fixtures/wudao_gift_states.png'))
        for i,expected in enumerate(("unclaimed","ready","claimed")):
            frame=np.zeros((720,1280,3),np.uint8)
            frame[617:719,545:879]=fixtures[i*102:(i+1)*102]
            self.assertEqual(task._gift_visual_state(frame,712),expected)
            self.assertEqual(task._gift_visual_state(frame,600),"unclaimed")
            self.assertEqual(task._gift_visual_state(frame,824),"unclaimed")

    def test_claimed_gifts_and_claim_toggle_never_click(self):
        nav=SimpleNamespace(tap=Mock(),check_control=Mock(),sleep=Mock())
        task=WudaoDahuiTask(nav,{})
        task._capture_raw=Mock(return_value="lobby")
        task._detail=Mock(return_value=True)
        task._gift_visual_state=Mock(side_effect=["unclaimed","claimed","ready"])
        self.assertEqual(task._read_gifts(False),[("获胜",1,None,False),("参加",1,1,True),("参加",3,3,False)])
        nav.tap.assert_not_called()

    def test_glow_independent_body_matches_ready_not_claimed(self):
        v=VisionEngine(ROOT/'assets/templates')
        task=WudaoDahuiTask(SimpleNamespace(vision=v),{})
        fixtures=cv2.imread(str(ROOT/'tests/fixtures/wudao_gift_states.png'))
        frame=np.zeros((720,1280,3),np.uint8)
        frame[617:719,545:879]=fixtures[102:204]
        roi=(657,617,767,719)
        self.assertIsNotNone(v.match_template(frame,"wudao_gift_body",roi=roi,threshold=.88))
        frame[617:719,545:879]=fixtures[204:306]
        self.assertIsNone(v.match_template(frame,"wudao_gift_body",roi=roi,threshold=.88))

    def test_live_rotating_ready_gift_palette_fallback(self):
        v=VisionEngine(ROOT/'assets/templates')
        task=WudaoDahuiTask(SimpleNamespace(vision=v),{})
        frame=np.zeros((720,1280,3),np.uint8)
        frame[617:719,769:879]=cv2.imread(str(ROOT/'tests/fixtures/wudao_gift_rotated_ready.png'))
        self.assertEqual(task._gift_visual_state(frame,824),"visible")

    def test_retry_unknown_and_merge_partial_evidence(self):
        task=WudaoDahuiTask(SimpleNamespace(check_control=Mock()),{})
        a=[("获胜",1,None,False),("参加",1,1,True),("参加",3,2,False)]
        b=[("获胜",1,0,False),("参加",1,None,False),("参加",3,2,False)]
        task._read_gifts=Mock(side_effect=[a,b])
        task._reopen_points_detail=Mock(return_value="lobby")
        self.assertEqual(task._read_gifts_with_recovery(0,True),
                         [("获胜",1,0,False),("参加",1,1,True),("参加",3,2,False)])
        task._reopen_points_detail.assert_called_once_with(0)

    def _points_task(self):
        task=WudaoDahuiTask(SimpleNamespace(check_control=Mock()),{"parrot":{"duel":{"wudao_points":True}}})
        task._capture_raw=Mock(return_value="lobby")
        task._detail=Mock(return_value=True)
        task._match_button=Mock(return_value=object())
        task._reopen_points_detail=Mock(return_value="lobby")
        return task

    def test_continue_after_three_participations_if_win_missing(self):
        task=self._points_task()
        incomplete=[("获胜",1,0,False),("参加",1,1,True),("参加",3,3,True)]
        complete=[("获胜",1,1,True),("参加",1,1,True),("参加",3,3,True)]
        task._read_gifts_with_recovery=Mock(side_effect=[incomplete,incomplete,incomplete,complete])
        # First loss still has verified settlement and same reward counters;
        # second match can be confirmed independently by points movement.
        task._play_points_match=Mock(side_effect=[True,False,True])
        task._points_score=Mock(side_effect=[453,453,453,406,406,461])
        task.note_progress=Mock()
        self.assertTrue(task._run_points_group(0,"天枢",True,[]))
        self.assertEqual(task._play_points_match.call_count,3)
        settlements=[c.args[1] for c in task.note_progress.call_args_list if "真实结算" in c.args[0]]
        self.assertEqual(settlements,[1,2,3])

    def test_unknown_after_score_confirmed_loss_retains_only_safe_evidence(self):
        before=[("获胜",1,0,False),("参加",1,1,True),("参加",3,3,True)]
        after=[("获胜",1,None,False),("参加",1,None,False),("参加",3,None,False)]
        task=WudaoDahuiTask
        self.assertEqual(task._retain_verified_after_match(before,after,True),before)
        won=task._retain_verified_after_match(before,after,False)
        self.assertIsNone(won[0][2])
        self.assertTrue(won[1][3] and won[2][3])

    def test_stop_on_actual_unverified_match_not_unchanged_gifts_alone(self):
        task=self._points_task()
        gifts=[("获胜",1,0,False),("参加",1,1,True),("参加",3,3,True)]
        task._read_gifts_with_recovery=Mock(return_value=gifts)
        task._play_points_match=Mock(return_value=False)
        task._points_score=Mock(return_value=453)
        task.note_progress=Mock()
        self.assertFalse(task._run_points_group(0,"天枢",True,[]))
        task._play_points_match.assert_called_once()
        task.note_progress.assert_not_called()

    def test_all_claimed_does_not_match(self):
        task=self._points_task()
        task._read_gifts_with_recovery=Mock(return_value=[("获胜",1,1,True),("参加",1,1,True),("参加",3,3,True)])
        task._play_points_match=Mock()
        self.assertTrue(task._run_points_group(0,"天枢",True,[]))
        task._play_points_match.assert_not_called()

    def test_real_top_wudao_five_rows(self):
        from nmd3.tasks.basic_daily import LimitedEventTask
        v=VisionEngine(ROOT/'assets/templates')
        nav=SimpleNamespace(vision=v)
        frame=np.zeros((720,1280,3),np.uint8)
        frame[130:660,265:1175]=cv2.imread(str(ROOT/'tests/fixtures/wudao_top_reward_rows.png'))
        self.assertTrue(LimitedEventTask.is_wudao_top_page(nav,frame))
        states=[LimitedEventTask._wudao_top_row(nav,frame,name,y)[0] for name,y in LimitedEventTask.WUDAO_TOP_ROWS]
        self.assertEqual(states,["ready","pending","pending","pending","pending"])

    def test_top_wudao_claim_verifies_exact_row_and_skips_pending(self):
        from nmd3.tasks.basic_daily import LimitedEventTask
        from unittest.mock import patch
        btn=SimpleNamespace(cx=1108,cy=263)
        nav=SimpleNamespace(capture=Mock(return_value="page"),tap=Mock(),check_control=Mock(),
                            dismiss_reward_popups=Mock(),sleep=Mock())
        row_states=[("ready",btn),("claimed",None)]+[("pending",None)]*4
        with patch.object(LimitedEventTask,"is_wudao_top_page",return_value=True),patch.object(LimitedEventTask,"_wudao_top_row",side_effect=row_states):
            status,summary,count=LimitedEventTask.claim_wudao_top_in_hub(nav,"page")
        self.assertEqual((status,count),("ok",1))
        self.assertIn("天枢已领取",summary)
        self.assertIn("天璇未完成",summary)
        nav.tap.assert_called_once_with(1108,263,wait=1.0,check_drift=False)

    def test_top_wudao_already_claimed_never_click(self):
        from nmd3.tasks.basic_daily import LimitedEventTask
        from unittest.mock import patch
        nav=SimpleNamespace(capture=Mock(return_value="page"),tap=Mock(),check_control=Mock())
        with patch.object(LimitedEventTask,"is_wudao_top_page",return_value=True),patch.object(LimitedEventTask,"_wudao_top_row",return_value=("claimed",None)):
            status,summary,count=LimitedEventTask.claim_wudao_top_in_hub(nav,"page")
        self.assertEqual((status,count),("ok",0))
        nav.tap.assert_not_called()

    def test_actual_wudao_prep_route_context_and_exact_route_preflight(self):
        from nmd3.tasks.duel_arena import Mode3v3Task
        v=VisionEngine(ROOT/'assets/templates')
        nav=SimpleNamespace(vision=v,adb=SimpleNamespace(prepare_background_route=Mock(side_effect=lambda r:r)))
        task=Mode3v3Task(nav,{})
        frame=np.zeros((720,1280,3),np.uint8)
        frame[135:307,570:1250]=cv2.imread(str(ROOT/'tests/fixtures/wudao_prep_route_context.png'))
        difficulty,name,context=task._read_pvp_prep_context(frame)
        self.assertEqual((difficulty,name),("困难","炎之窟"))
        self.assertIn("弱风",context)
        self.assertIn("强化",context)
        self.assertIn("唤潮",context)
        route=SimpleNamespace(name="verified route",clock_mode="absolute")
        task._resolve_route_for_segment=Mock(side_effect=[route,None])
        prepared=task._prepare_pvp_routes(difficulty,name,context)
        self.assertEqual(prepared,{"first":(route,None),"second":(None,None)})
        self.assertEqual([c.args[:3] for c in task._resolve_route_for_segment.call_args_list],
                         [("困难","炎之窟","first"),("困难","炎之窟","second")])
        self.assertTrue(all(c.kwargs["context_text"]==context for c in task._resolve_route_for_segment.call_args_list))
        nav.adb.prepare_background_route.assert_called_once_with(route)

    def test_wudao_master_points_rewards_and_disable_bans(self):
        from nmd3.tasks.duel_arena import Mode3v3Task
        nav=SimpleNamespace(tap=Mock(),check_control=Mock())
        cfg={"parrot":{"duel":{"wudao_dahui":True,"wudao_points":True,"wudao_claim_rewards":False}},
             "duel":{"mode_3v3":{"ban_cards":[]}}}
        task=WudaoDahuiTask(nav,cfg)
        self.assertTrue(task.is_enabled() and task.auto_combat)
        self.assertFalse(task._claim_allowed()[0])
        task._read_gifts_with_recovery=Mock(return_value=[("获胜",1,None,False),("参加",1,1,True),("参加",3,3,True)])
        task._play_points_match=Mock()
        self.assertFalse(task._run_points_group(0,"天枢",False,[]))
        task._play_points_match.assert_not_called()
        self.assertEqual(Mode3v3Task(nav,cfg)._ban_cards_in_prep("frame"),[])
        nav.tap.assert_not_called()

    def test_actual_three_banned_cards_verified_and_free_dialog_guard(self):
        from nmd3.tasks.duel_arena import Mode3v3Task
        v=VisionEngine(ROOT/'assets/templates')
        real=cv2.imread(str(ROOT/'tests/fixtures/wudao_ban_selected_cards.png'))
        names=v.read_text_concat(real) or ""
        for name in Mode3v3Task.DEFAULT_PVP_BANS:self.assertIn(name,names)
        name="群体诅咒盾"
        card=SimpleNamespace(cx=180,cy=525,text=name)
        ban=SimpleNamespace(cx=922,cy=570,x1=890,y1=550,x2=955,y2=590,text="禁用")
        def read(frame,roi):
            return {("before",(550,0,730,78)):"20 禁卡时间",
                    ("before",(0,80,510,290)):"未选择 未选择 未选择",
                    ("dialog",(510,145,790,240)):name,
                    ("after",(0,80,510,290)):name+" 未选择 未选择"}.get((frame,roi),"")
        vision=SimpleNamespace(read_text_concat=read,find_text=Mock(side_effect=[card,ban]),is_safe_non_jade_roi=Mock(return_value=True))
        nav=SimpleNamespace(vision=vision,capture=Mock(side_effect=["before","dialog","after"]),tap=Mock(),check_control=Mock())
        task=Mode3v3Task(nav,{})
        self.assertEqual(task._ban_cards_in_prep("before",[name]),[name])
        self.assertEqual([(c.args[0],c.args[1]) for c in nav.tap.call_args_list],[(180,525),(922,570)])
        vision.is_safe_non_jade_roi.assert_called_once()

    def test_confirmed_match_late_loading_enters_real_hud_after_100_seconds(self):
        from unittest.mock import patch
        clock=[0.]
        def sleep(_):clock[0]+=40.
        def read(frame,roi):
            if frame=="ban" and roi in ((0,0,1280,115),(575,0,710,78)):
                return "20 禁卡时间"
            return ""
        vision=SimpleNamespace(read_text_concat=read)
        nav=SimpleNamespace(tap=Mock(),clear_expected_pages=Mock(),check_control=Mock(),
                            sleep=sleep,vision=vision,adb=SimpleNamespace())
        task=WudaoDahuiTask(nav,{})
        task._match_button=Mock(return_value=SimpleNamespace(cx=1140,cy=670))
        task._capture_raw=Mock(side_effect=["ban","loading","loading","loading","loading","hud","lobby"])
        task._detail=Mock(side_effect=lambda frame:frame=="lobby")
        task.combat=SimpleNamespace(is_3v3_route_start_hud=Mock(side_effect=lambda f:f=="hud"),
                                    run_3v3_until_settled=Mock(return_value=True))
        with patch("nmd3.tasks.duel_arena.Mode3v3Task") as ctor,patch("nmd3.tasks.parrot_parity.time.monotonic",side_effect=lambda:clock[0]):
            ctor.return_value._ban_cards_in_prep.return_value=[]
            self.assertTrue(task._play_points_match("lobby"))
        self.assertGreaterEqual(clock[0],160)
        task.combat.run_3v3_until_settled.assert_called_once()
        nav.tap.assert_called_once()

    def test_explicit_network_failure_stops_confirmed_match(self):
        from unittest.mock import patch
        vision=SimpleNamespace(read_text_concat=Mock(side_effect=lambda f,roi:
            "20 禁卡时间" if f=="ban" and roi in ((0,0,1280,115),(575,0,710,78)) else
            "连接断开" if f=="error" and roi==(360,220,940,540) else ""))
        nav=SimpleNamespace(tap=Mock(),clear_expected_pages=Mock(),check_control=Mock(),
                            sleep=Mock(),vision=vision,adb=SimpleNamespace())
        task=WudaoDahuiTask(nav,{})
        task._match_button=Mock(return_value=SimpleNamespace(cx=1140,cy=670))
        task._capture_raw=Mock(side_effect=["ban","error"])
        task.combat=SimpleNamespace(is_3v3_route_start_hud=Mock(return_value=False),
                                    run_3v3_until_settled=Mock())
        with patch("nmd3.tasks.duel_arena.Mode3v3Task") as ctor:
            ctor.return_value._ban_cards_in_prep.return_value=[]
            self.assertFalse(task._play_points_match("lobby"))
        task.combat.run_3v3_until_settled.assert_not_called()
        nav.tap.assert_called_once()

    def test_wudao_detail_detected_and_settlement_stops(self):
        nav=object.__new__(GameNavigator)
        nav.vision=VisionEngine(ROOT/'assets/templates');nav.cfg={};nav.safety={}
        frame=np.zeros((720,1280,3),np.uint8)
        frame[12:103,108:406]=cv2.imread(str(ROOT/'assets/templates/wudao_detail_title.png'))
        self.assertEqual(nav.detect_page(frame),"wudao_detail")
        fake=SimpleNamespace(save_shot=Mock(),check_control=Mock(),
            detect_page=Mock(return_value="wudao_detail"),tap=Mock(),
            vision=SimpleNamespace(ocr=Mock(return_value=[SimpleNamespace(text="武道大会 乙组 赛事流程")])))
        self.assertTrue(CombatAdapter(fake)._clear_3v3_settlement("武道大会积分赛",frame,save_settlement=False))
        fake.tap.assert_not_called()

    def test_group_state_recognizes_live_in_progress_label(self):
        s = WudaoDahuiTask.group_state
        self.assertEqual(s("正在进行中出战忍者"), "active")
        self.assertEqual(s("正在进行中心出战忍者"), "active")

    def test_live_bracket_title_button_and_red_dot_fixtures(self):
        v = VisionEngine(ROOT / "assets/templates")
        nav = object.__new__(GameNavigator)
        nav.vision = v
        nav.cfg = {}
        nav.safety = {}
        task = WudaoDahuiTask(nav, {})

        open_frame = np.zeros((720, 1280, 3), np.uint8)
        open_frame[0:370, 0:900] = cv2.imread(str(ROOT / "tests/fixtures/wudao_bracket_open_crop.png"))
        self.assertEqual(nav.detect_page(open_frame), "wudao_bracket")
        self.assertTrue(task._bracket(open_frame))
        self.assertIsNotNone(task._champion_guess_button(open_frame))
        self.assertTrue(WudaoDahuiTask.guess_button_has_red_dot(open_frame))

        voted_frame = np.zeros((720, 1280, 3), np.uint8)
        voted_frame[0:370, 0:900] = cv2.imread(str(ROOT / "tests/fixtures/wudao_bracket_voted_crop.png"))
        self.assertEqual(nav.detect_page(voted_frame), "wudao_bracket")
        self.assertIsNotNone(task._champion_guess_button(voted_frame))
        self.assertFalse(WudaoDahuiTask.guess_button_has_red_dot(voted_frame))

    def test_live_guess_modal_row1_confirm_and_voted_fixtures(self):
        v = VisionEngine(ROOT / "assets/templates")
        nav = SimpleNamespace(vision=v, detect_page=Mock(return_value="wudao_bracket"))
        task = WudaoDahuiTask(nav, {})

        row1 = np.zeros((720, 1280, 3), np.uint8)
        row1[150:500, 225:1055] = cv2.imread(str(ROOT / "tests/fixtures/wudao_guess_row1_crop.png"))
        self.assertTrue(task._is_guess_modal(row1))
        cands, voted, claim = task._read_guess_modal_state(row1)
        self.assertIsNone(voted)
        self.assertIsNone(claim)
        self.assertEqual(len(cands), 4)
        # RapidOCR reads 秀一 as '秀' in the small 4-col grid -> preferred rank 0 must match!
        ranks = [WudaoDahuiTask._match_preferred_rank(n, task._guess_preferred_names()) for n, _ in cands]
        self.assertIn(0, ranks)

        conf = np.zeros((720, 1280, 3), np.uint8)
        conf[250:580, 360:940] = cv2.imread(str(ROOT / "tests/fixtures/wudao_guess_confirm_crop.png"))
        self.assertTrue(task._is_guess_confirm_modal(conf))

        voted_modal = np.zeros((720, 1280, 3), np.uint8)
        voted_modal[150:500, 225:1055] = cv2.imread(str(ROOT / "tests/fixtures/wudao_guess_voted_crop.png"))
        self.assertTrue(task._is_guess_modal(voted_modal))
        cands2, voted2, _ = task._read_guess_modal_state(voted_modal)
        self.assertEqual(cands2, [])
        self.assertIsNotNone(voted2)

    def test_run_bracket_group_votes_preferred_or_top_seed_and_respects_disable(self):
        from nmd3.core.vision import TextBox

        def _make_task(frames, cfg):
            idx = [0]
            def _cap(*a, **kw):
                return frames[min(idx[0], len(frames) - 1)]
            def _tap(*a, **kw):
                idx[0] += 1
            def _swipe(*a, **kw):
                pass
            nav = SimpleNamespace(
                vision=SimpleNamespace(
                    match_template=Mock(return_value=(640, 263, 0.99)),
                    screen_diff=Mock(return_value=0.0),
                    has_paid_currency=Mock(return_value=False),
                    is_safe_non_jade_roi=Mock(return_value=True),
                    find_text=Mock(side_effect=lambda im, kws, roi=None: (
                        TextBox("确认投票", 0.99, 596, 430, 714, 463) if im == "confirm" else None
                    )),
                    find_all_text=Mock(return_value=[]),
                    read_text_concat=Mock(side_effect=lambda im, roi=None: {
                        "bracket": "对阵图 16强赛",
                        "modal_pref": "选择你预测的冠军吧！",
                        "modal_other": "选择你预测的冠军吧！",
                        "confirm": "确认预测的冠军是 秀一 确认后不可更改预测 确认投票 取消" if roi == (340, 240, 960, 590) else "秀一",
                        "voted": "已选择 秀一",
                    }.get(im, "")),
                    ocr=Mock(side_effect=lambda im, roi=None: {
                        "modal_pref": [
                            TextBox("无敌小婷婷", 0.99, 323, 394, 420, 421),
                            TextBox("选择", 0.99, 346, 421, 398, 449),
                            TextBox("秀", 0.99, 846, 396, 868, 417),
                            TextBox("选择", 0.99, 843, 421, 889, 446),
                        ],
                        "modal_other": [
                            TextBox("头号种子甲", 0.99, 323, 394, 420, 421),
                            TextBox("选择", 0.99, 346, 421, 398, 449),
                            TextBox("二号选手乙", 0.99, 493, 395, 578, 420),
                            TextBox("选择", 0.99, 511, 419, 561, 449),
                        ],
                        "voted": [
                            TextBox("秀", 0.99, 847, 396, 869, 417),
                            TextBox("已选择", 0.99, 833, 419, 901, 448),
                        ],
                    }.get(im, [])),
                ),
                detect_page=Mock(return_value="wudao_bracket"),
                capture=Mock(side_effect=_cap),
                tap=Mock(side_effect=_tap),
                swipe=Mock(side_effect=_swipe),
                sleep=Mock(),
                check_control=Mock(),
                save_shot=Mock(),
            )
            t = WudaoDahuiTask(nav, cfg)
            t.note_progress = Mock()
            return t, nav

        # 1) Preferred player (秀一) present -> picks 秀一 (866, 433), confirms (655, 446), verifies 已选择, closes modal!
        details = []
        t1, nav1 = _make_task(["bracket", "modal_pref", "confirm", "voted", "bracket"], {"parrot": {"duel": {"wudao_guess": True}}})
        self.assertTrue(t1._run_bracket_group("天枢", True, details))
        taps1 = [(c.args[0], c.args[1]) for c in nav1.tap.call_args_list]
        self.assertIn((866, 433), taps1)
        self.assertIn((655, 446), taps1)
        self.assertTrue(any("已投票(秀一" in d for d in details))

        # 2) Future group (天璇) without preferred names -> falls back cleanly to #1 seed (372, 435)!
        details2 = []
        t2, nav2 = _make_task(["bracket", "modal_other", "confirm", "voted", "bracket"], {"parrot": {"duel": {"wudao_guess": True}}})
        self.assertTrue(t2._run_bracket_group("天璇", True, details2))
        taps2 = [(c.args[0], c.args[1]) for c in nav2.tap.call_args_list]
        self.assertIn((372, 435), taps2)
        self.assertIn((655, 446), taps2)

        # 3) Already voted -> opens modal, sees 已选择, closes modal, NEVER taps 选择 or 确认投票!
        details3 = []
        t3, nav3 = _make_task(["bracket", "voted", "bracket"], {"parrot": {"duel": {"wudao_guess": True}}})
        self.assertTrue(t3._run_bracket_group("天枢", True, details3))
        taps3 = [(c.args[0], c.args[1]) for c in nav3.tap.call_args_list]
        self.assertNotIn((866, 433), taps3)
        self.assertNotIn((655, 446), taps3)
        self.assertTrue(any("已投票" in d for d in details3))

        # 4) wudao_guess=False -> never votes!
        details4 = []
        t4, nav4 = _make_task(["bracket", "modal_pref", "bracket"], {"parrot": {"duel": {"wudao_guess": False}}})
        self.assertTrue(t4._run_bracket_group("天枢", True, details4))
        taps4 = [(c.args[0], c.args[1]) for c in nav4.tap.call_args_list]
        self.assertNotIn((866, 433), taps4)
        self.assertNotIn((655, 446), taps4)

    def test_live_knockout_page_rows_confirm_modal_and_gift_box_fixtures(self):
        v = VisionEngine(ROOT / "assets/templates")
        nav = object.__new__(GameNavigator)
        nav.vision = v
        nav.cfg = {}
        nav.safety = {}
        task = WudaoDahuiTask(nav, {})

        r4_unvoted = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r4_unvoted.png"))
        r4_voted = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r4_voted.png"))
        confirm_img = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_vote_confirm.png"))
        r8_inprog = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r8_inprogress.png"))
        r8_claim = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r8_claimable.png"))
        r8_done = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r8_all_claimed.png"))

        for im in (r4_unvoted, r4_voted, r8_inprog, r8_claim, r8_done):
            self.assertEqual(nav.detect_page(im), "wudao_knockout")
            self.assertTrue(task._knockout(im))

        # 4强赛 unvoted: Match 0 left=93.9% vs right=6.1%, Match 1 left=19.2% vs right=80.8%, both active red!
        row0 = task._inspect_knockout_row(r4_unvoted, 170)
        row1 = task._inspect_knockout_row(r4_unvoted, 288)
        self.assertTrue(row0["l_red"] and row0["r_red"])
        self.assertAlmostEqual(row0["l_pct"], 93.9, places=1)
        self.assertAlmostEqual(row0["r_pct"], 6.1, places=1)
        self.assertTrue(row1["l_red"] and row1["r_red"])
        self.assertAlmostEqual(row1["l_pct"], 19.2, places=1)
        self.assertAlmostEqual(row1["r_pct"], 80.8, places=1)

        # 4强赛 voted: Match 0 left=已投票(red) / right=gray; Match 1 left=gray / right=已投票(red)!
        vrow0 = task._inspect_knockout_row(r4_voted, 170)
        vrow1 = task._inspect_knockout_row(r4_voted, 288)
        self.assertTrue(vrow0["l_red"] and not vrow0["r_red"] and "已投票" in vrow0["l_txt"])
        self.assertTrue(not vrow1["l_red"] and vrow1["r_red"] and "已投票" in vrow1["r_txt"])

        # Vote confirmation dialog detected accurately (even though top header stays visible behind translucent modal!)
        self.assertTrue(task._is_knockout_vote_confirm(confirm_img))
        self.assertFalse(task._is_knockout_vote_confirm(r4_unvoted))

        # Glowing winning-vote gift box template matches claimable screen and NEVER matches claimed/unvoted/in-progress!
        gift = task._find_knockout_gift_slot(r8_claim, "8强赛")
        self.assertIsNotNone(gift)
        self.assertLess(abs(gift[0] - 119), 20)
        self.assertLess(abs(gift[1] - 178), 20)
        self.assertIsNone(task._find_knockout_gift_slot(r8_done, "8强赛"))
        self.assertIsNone(task._find_knockout_gift_slot(r4_unvoted, "4强赛"))
        self.assertIsNone(task._find_knockout_gift_slot(r8_inprog, "8强赛"))

        # Live 冠军赛 (full-screen blue-vs-red splash layout!) detection, bottom buttons, percentages & colors!
        final_voted = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_final_voted.png"))
        self.assertEqual(nav.detect_page(final_voted), "wudao_knockout")
        self.assertEqual(task._read_knockout_round_header(final_voted)[0], "冠军赛")
        self.assertTrue(WudaoDahuiTask._is_knockout_splash_round("冠军赛"))
        self.assertTrue(WudaoDahuiTask._is_knockout_splash_round("季军赛"))
        fp = task._inspect_knockout_pair(final_voted, WudaoDahuiTask.KNOCKOUT_SPLASH_LEFT_XY, WudaoDahuiTask.KNOCKOUT_SPLASH_RIGHT_XY)
        self.assertIn("已投票", fp["l_txt"])
        self.assertIn("投票", fp["r_txt"])
        self.assertTrue(fp["l_red"])      # active blue button!
        self.assertFalse(fp["r_red"])     # disabled gray button!
        self.assertAlmostEqual(fp["l_pct"], 45.5, places=1)
        self.assertAlmostEqual(fp["r_pct"], 54.5, places=1)
        self.assertEqual(task._knockout_has_open_vote(final_voted, "冠军赛"), (False, True))
        self.assertIsNone(task._find_knockout_gift_slot(final_voted, "冠军赛"))
        # Bo3 冠军赛 intermission (0 VS 1, 1分钟24秒后比赛开始) is NOT finished; only 「已结束」 marks finals finished!
        self.assertFalse(task._knockout_round_is_finished(final_voted, "1分钟24秒后比赛开始", "冠军赛"))
        self.assertTrue(task._knockout_round_is_finished(final_voted, "已结束", "冠军赛"))

    def test_vote_knockout_follows_higher_crowd_pct_and_skips_inprogress(self):
        v = VisionEngine(ROOT / "assets/templates")
        r4_unvoted = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r4_unvoted.png"))
        r4_voted = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r4_voted.png"))
        confirm_img = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_vote_confirm.png"))
        r8_inprog = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r8_inprogress.png"))

        # Simulate: Row 0 unvoted -> tap left (218,170) -> confirm popup -> tap 确定 -> Row 0 voted (and Row 1 still unvoted)
        r4_mid = r4_unvoted.copy()
        r4_mid[125:235, :] = r4_voted[125:235, :]
        # Step sequence of captures inside _vote_knockout_current_round:
        # 1) init cur=r4_unvoted, 2) page_idx=0 cur=r4_unvoted,
        # 3) after tap (218,170) -> confirm_img, 4) after tap 确定 -> r4_mid,
        # 5) after tap (1066,288) -> confirm_img, 6) after tap 确定 -> r4_voted
        seq = [r4_unvoted, r4_unvoted, confirm_img, r4_mid, confirm_img, r4_voted]
        idx = [0]
        def _cap(*a, **kw):
            im = seq[min(idx[0], len(seq) - 1)]
            idx[0] += 1
            return im
        nav = SimpleNamespace(
            vision=v,
            detect_page=Mock(return_value="wudao_knockout"),
            capture=Mock(side_effect=_cap),
            tap=Mock(),
            swipe=Mock(),
            sleep=Mock(),
            check_control=Mock(),
        )
        task = WudaoDahuiTask(nav, {"parrot": {"duel": {"wudao_guess": True}}})
        task.note_progress = Mock()
        details = []
        voted_now, already, rtitle = task._vote_knockout_current_round("天枢", details)
        self.assertEqual((voted_now, already, rtitle), (2, 0, "4强赛"))
        taps = [(c.args[0], c.args[1]) for c in nav.tap.call_args_list]
        # Match 0: 93.9% > 6.1% -> left (218, 170); Match 1: 80.8% > 19.2% -> right (1066, 288); plus 2 yellow 确定 clicks!
        self.assertEqual(taps[0], (218, 170))
        self.assertGreater(taps[1][0], 680)
        self.assertEqual(taps[2], (1066, 288))
        self.assertGreater(taps[3][0], 680)
        self.assertTrue(any("4强赛跟风投票:本次2场" in d for d in details))

        # In-progress screen (观战): NEVER taps anything!
        nav2 = SimpleNamespace(
            vision=v,
            detect_page=Mock(return_value="wudao_knockout"),
            capture=Mock(return_value=r8_inprog),
            tap=Mock(),
            swipe=Mock(),
            sleep=Mock(),
            check_control=Mock(),
        )
        t2 = WudaoDahuiTask(nav2, {"parrot": {"duel": {"wudao_guess": True}}})
        d2 = []
        self.assertEqual(t2._vote_knockout_current_round("天枢", d2)[:2], (0, 0))
        nav2.tap.assert_not_called()

    def test_claim_knockout_gift_box_verifies_disappearance_and_screenshots(self):
        v = VisionEngine(ROOT / "assets/templates")
        r8_claim = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r8_claimable.png"))
        r8_done = cv2.imread(str(ROOT / "tests/fixtures/wudao_ko_r8_all_claimed.png"))
        # Fake 恭喜获得 popup frame with clear text
        popup = np.zeros((720, 1280, 3), np.uint8)
        seq = [r8_claim, popup, r8_done, r8_done]
        idx = [0]
        def _cap(*a, **kw):
            im = seq[min(idx[0], len(seq) - 1)]
            idx[0] += 1
            return im
        nav = SimpleNamespace(
            vision=v,
            detect_page=Mock(return_value="wudao_knockout"),
            capture=Mock(side_effect=_cap),
            tap=Mock(),
            tap_text=Mock(return_value=True),
            dismiss_reward_popups=Mock(),
            save_shot=Mock(),
            check_control=Mock(),
        )
        # Stub read_text_concat only on the blank popup frame so 恭喜获得 branch runs
        orig_read = v.read_text_concat
        def _read(im, roi=None):
            if im is popup and roi == (460, 70, 820, 180):
                return "恭喜获得"
            return orig_read(im, roi=roi)
        nav.vision = SimpleNamespace(
            match_template=v.match_template,
            read_text_concat=_read,
            find_all_text=v.find_all_text,
            find_text=v.find_text,
            has_paid_currency=v.has_paid_currency,
            is_safe_non_jade_roi=v.is_safe_non_jade_roi,
        )
        task = WudaoDahuiTask(nav, {"parrot": {"duel": {"wudao_guess_screenshot": True}}})
        task.note_progress = Mock()
        self.assertEqual(task._claim_knockout_rewards_in_current_view("天枢", "8强赛"), 1)
        nav.tap.assert_called_once()
        tx, ty = nav.tap.call_args.args[:2]
        self.assertLess(abs(tx - 119), 20)
        self.assertLess(abs(ty - 178), 20)
        nav.save_shot.assert_called_once()

    def test_knockout_schedule_windows_and_runner_due_events(self):
        from datetime import datetime, timedelta, timezone
        from nmd3.core.runner import scheduled_game_event_ids

        cn = timezone(timedelta(hours=8))
        jp = timezone(timedelta(hours=9))
        win = WudaoDahuiTask.knockout_guess_window_id
        self.assertEqual(win(datetime(2026, 12, 29, 19, 35, tzinfo=cn)), "wudao_guess_champion")
        self.assertEqual(win(datetime(2026, 12, 29, 20, 2, tzinfo=cn)), "wudao_guess_r16")
        self.assertIsNone(win(datetime(2026, 12, 29, 20, 7, tzinfo=cn)))
        self.assertEqual(win(datetime(2026, 12, 29, 20, 17, tzinfo=cn)), "wudao_guess_r8")
        # JST 21:32 == Beijing 20:32 -> 4强赛 voting window!
        self.assertEqual(win(datetime(2026, 12, 29, 21, 32, tzinfo=jp)), "wudao_guess_r4")
        self.assertEqual(win(datetime(2026, 12, 29, 20, 47, tzinfo=cn)), "wudao_guess_third")
        self.assertEqual(win(datetime(2026, 12, 29, 21, 3, tzinfo=cn)), "wudao_guess_final")
        self.assertEqual(win(datetime(2026, 12, 29, 21, 46, tzinfo=cn)), "wudao_guess_settle")
        self.assertIsNone(win(datetime(2026, 12, 29, 22, 30, tzinfo=cn)))

        # Wait calculation: 20:26:00 Beijing -> 240s until 20:30:00 (4强赛);
        # once wudao_guess_r4 is done at 20:31:00, skips immediately to 20:45:00 (840s)!
        self.assertEqual(WudaoDahuiTask.seconds_until_next_guess_window(datetime(2026, 12, 29, 20, 26, tzinfo=cn)), 240.0)
        self.assertEqual(
            WudaoDahuiTask.seconds_until_next_guess_window(
                datetime(2026, 12, 29, 20, 31, tzinfo=cn),
                done_windows={"wudao_guess_r4"},
            ),
            840.0,
        )
        self.assertEqual(WudaoDahuiTask.seconds_until_next_guess_window(datetime(2026, 12, 29, 22, 0, tzinfo=cn)), 0.0)
        self.assertIsNone(
            WudaoDahuiTask.seconds_until_next_guess_window(
                datetime(2026, 12, 29, 22, 0, tzinfo=cn),
                done_windows={"wudao_guess_settle"},
            )
        )
        self.assertIsNone(WudaoDahuiTask.seconds_until_next_guess_window(datetime(2026, 12, 29, 22, 20, tzinfo=cn)))

        # Runner integration: only fires when wudao_dahui is enabled!
        cfg_on = {"duel": {"arena": {"enabled": False}}, "parrot": {"duel": {"wudao_dahui": True, "wudao_guess": True}}}
        cfg_off = {"duel": {"arena": {"enabled": False}}, "parrot": {"duel": {"wudao_dahui": False, "wudao_guess": True}}}
        self.assertEqual(scheduled_game_event_ids(cfg_on, datetime(2026, 12, 29, 21, 32, tzinfo=jp)), ["wudao_guess_r4"])
        self.assertEqual(scheduled_game_event_ids(cfg_off, datetime(2026, 12, 29, 21, 32, tzinfo=jp)), [])

        # Bounty/SS+ camping preemption: waits >=35s after window start, skips once checkpointed!
        from nmd3.tasks.assembly import BountyDailyTask
        bt = object.__new__(BountyDailyTask)
        bt.cfg = cfg_on
        bt.nav = SimpleNamespace(_timed_maintenance_fn=Mock())
        bt._game_day = lambda dt=None: "2026-12-29"
        done_map = {}
        bt._checkpoint_store = lambda: SimpleNamespace(get_record=lambda k, day=None: done_map.get((k, day)))
        self.assertIsNone(bt._should_interrupt_for_wudao_guess(datetime(2026, 12, 29, 20, 45, 20, tzinfo=cn)))
        self.assertEqual(bt._should_interrupt_for_wudao_guess(datetime(2026, 12, 29, 20, 45, 45, tzinfo=cn)), "wudao_guess_third")
        done_map[("_scheduled_wudao_guess_third", "2026-12-29")] = {"summary": "ok"}
        self.assertIsNone(bt._should_interrupt_for_wudao_guess(datetime(2026, 12, 29, 20, 46, 0, tzinfo=cn)))

    def test_wudao_knockout_preempt_due_and_camp_non_knockout_fast_exit(self):
        from datetime import datetime, timedelta, timezone
        from nmd3.core.navigator import ClanWarPreemptError, WudaoKnockoutPreemptError
        from nmd3.core.runner import DailyRunner

        cn = timezone(timedelta(hours=8))
        jp = timezone(timedelta(hours=9))
        cfg_on = {"parrot": {"duel": {"wudao_dahui": True, "wudao_guess": True, "wudao_claim_rewards": True}}}
        cfg_off = {"parrot": {"duel": {"wudao_dahui": False, "wudao_guess": True}}}

        # 1) Preemption time windows (Beijing time, JST auto-converted!)
        self.assertIsNone(DailyRunner.is_wudao_knockout_preempt_due(cfg_off, now_utc=datetime(2026, 12, 29, 20, 50, tzinfo=cn)))
        self.assertIsNone(DailyRunner.is_wudao_knockout_preempt_due(cfg_on, now_utc=datetime(2026, 12, 29, 19, 29, tzinfo=cn)))
        self.assertEqual(DailyRunner.is_wudao_knockout_preempt_due(cfg_on, now_utc=datetime(2026, 12, 29, 19, 35, tzinfo=cn))[0], "champion")
        self.assertIsNone(DailyRunner.is_wudao_knockout_preempt_due(cfg_on, champion_done_date="2026-12-29", now_utc=datetime(2026, 12, 29, 19, 35, tzinfo=cn)))
        self.assertIsNone(DailyRunner.is_wudao_knockout_preempt_due(cfg_on, now_utc=datetime(2026, 12, 29, 19, 56, tzinfo=cn)))
        # JST 21:50 == Beijing 20:50 -> knockout camp preemption!
        self.assertEqual(DailyRunner.is_wudao_knockout_preempt_due(cfg_on, now_utc=datetime(2026, 12, 29, 21, 50, tzinfo=jp))[0], "knockout")
        self.assertIsNone(DailyRunner.is_wudao_knockout_preempt_due(cfg_on, knockout_done_date="2026-12-29", now_utc=datetime(2026, 12, 29, 21, 50, tzinfo=jp)))
        self.assertIsNone(DailyRunner.is_wudao_knockout_preempt_due(cfg_on, now_utc=datetime(2026, 12, 29, 21, 56, tzinfo=cn)))

        # 2) Subclass check: WudaoKnockoutPreemptError is a ClanWarPreemptError so every task guard propagates it!
        self.assertTrue(issubclass(WudaoKnockoutPreemptError, ClanWarPreemptError))

        # 3) Non-knockout day fast exit: run_knockout_camp sees no group in knockout -> returns ok immediately!
        nav = SimpleNamespace(
            detect_page=Mock(return_value="wudao"),
            capture=Mock(return_value="overview"),
            return_home=Mock(return_value=True),
            check_control=Mock(),
        )
        t = WudaoDahuiTask(nav, cfg_on)
        t._capture_raw = Mock(return_value="overview")
        t._knockout = Mock(return_value=False)
        t._bracket = Mock(return_value=False)
        t._group_states = Mock(return_value=[("天枢", "settled", "已结束"), ("天璇", "active", "正在进行积分赛"), ("天玑", "future", "开放时间"), ("天权", "future", "开放时间")])
        res = t.run_knockout_camp(phase="knockout")
        self.assertEqual(res.status, "ok")
        self.assertIn("无进行中的武道大会淘汰赛", res.summary)
        nav.return_home.assert_called_once()

    def test_live_settled_wudao_overview_detects_champion_badge_and_skips(self):
        v = VisionEngine(ROOT / "assets/templates")
        ov = cv2.imread(str(ROOT / "tests/fixtures/wudao_settled_overview.png"))
        nav = SimpleNamespace(
            vision=v,
            detect_page=Mock(return_value="wudao"),
            tap=Mock(),
            check_control=Mock(),
            clear_expected_pages=Mock(),
            exit_to_hub_or_home=Mock(),
            return_home=Mock(return_value=True),
        )
        task = WudaoDahuiTask(nav, {"parrot": {"duel": {"wudao_dahui": True}}})
        states = task._group_states(ov)
        # 天枢 shows 武道会冠军 badge at y=361..441 -> must classify as settled (NOT unknown!)
        self.assertEqual([s for _, s, _ in states], ["settled", "countdown", "future", "future"])
        self.assertIn("冠军", states[0][2])
        # run() skips settled/countdown/future cleanly without tapping the read-only podium or returning partial!
        task._enter_event = Mock(return_value=("entered", []))
        task._capture_raw = Mock(return_value=ov)
        # 这张总览是淘汰赛结束后、下一组倒计时，与执行测试的真实日期无关。
        task.calendar_phase = Mock(return_value="knockout")
        res = task.run()
        self.assertEqual(res.status, "skipped")
        nav.tap.assert_not_called()

        task.calendar_phase = Mock(return_value="off")
        nav._wudao_top_this_run = (task._game_day(), "顶部武道大会:天枢已领取")
        res = task.run()
        self.assertEqual(res.status, "ok")
        self.assertIn("复用本轮", res.summary)
        nav.tap.assert_not_called()

if __name__=="__main__":unittest.main()
