"""Offline unit tests for config, vision safety guards, template matching, and quiz DB."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from nmd3.core.config import DEFAULT_CONFIG, deep_merge
from nmd3.core.vision import VisionEngine, imread_unicode
from nmd3.tasks.duel_arena import ArenaDailyTask
from nmd3.tasks.shop_summon import MysteryShopTask


def _optional_fixture_dir(env_var: str) -> Optional[Path]:
    """Optional external screenshot directory for local visual regression checks (skipped cleanly on fresh clones)."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.exists() else None


SCRATCH_DIR = _optional_fixture_dir("NMD3_TEST_SCRATCH")
UPLOADS_DIR = _optional_fixture_dir("NMD3_TEST_UPLOADS")


def test_config_merge():
    merged = deep_merge(DEFAULT_CONFIG, {"daily": {"beast_patrol": {"location": "忍之谷"}}})
    assert merged["daily"]["beast_patrol"]["location"] == "忍之谷"
    assert merged["daily"]["beast_patrol"]["enabled"] is True
    assert merged["safety"]["strict_no_rmb"] is True
    assert merged["safety"]["speed_profile"] == "normal"
    assert merged["safety"]["action_delay_ms"] == 120
    assert "strict_no_jade" not in merged["safety"]
    # config.example.yaml 与 DEFAULT_CONFIG 同步(叶子键/值全等，新增 parrot.* 细项不漏)
    import yaml as _yaml

    _ex = _yaml.safe_load((BASE_DIR / "config.example.yaml").read_text(encoding="utf-8"))

    def _leaves(d, prefix=""):
        if isinstance(d, dict):
            for k, v in d.items():
                yield from _leaves(v, f"{prefix}.{k}")
        else:
            yield prefix, d

    assert dict(_leaves(_ex)) == dict(_leaves(DEFAULT_CONFIG))


def test_mystery_shop_matcher():
    buy_cfg = DEFAULT_CONFIG["daily"]["mystery_shop"]["buy_items"]
    t = MysteryShopTask(None, DEFAULT_CONFIG)
    assert t._should_buy_title("水纹石", buy_cfg) is True
    assert t._should_buy_title("C级悬赏奖册", buy_cfg) is True
    assert t._should_buy_title("金钥匙", buy_cfg) is True
    assert t._should_buy_title("复活人偶", buy_cfg) is True
    assert t._should_buy_title("经验点", buy_cfg) is False
    assert t._should_buy_title("牛奶", buy_cfg) is False


def test_quiz_db_matching():
    import tempfile

    t = ArenaDailyTask(None, DEFAULT_CONFIG)
    assert len(t._quiz_entries) >= 180, f"Expected >= 180 quiz entries, got {len(t._quiz_entries)}"
    assert t._pick_quiz_answer("火属性克制什么属性？", ["水属性", "风属性", "雷属性", "无"]) == 1
    assert t._pick_quiz_answer("小黑的元素属性是什么？", ["雷", "水", "火", "风"]) == 2
    assert t._pick_quiz_answer("家族深渊挑战每周几开启？", ["周三", "周五20:00", "周六", "周日"]) == 1
    # Verify real OCR-noisy Boss Lady Quiz questions from live gameplay!
    assert t._pick_quiz_answer("第2/10问:隼白和其追随者在哪里集结，正式向武士宣战?", ["A.大名府", "B.忍村禁地", "C.忍神山"]) == 2
    assert t._pick_quiz_answer("第3/10厑绫羽来自什么家族？", ["A.玉狐一族", "B.鹤之一族", "C.荆棘鸟家族"]) == 2
    assert t._pick_quiz_answer("第5/10厑恶达摩可以和下列哪个宝物组成套装。", ["A.善·达摩", "B.仁王笼手", "C.寒冰卷轴"]) == 0
    assert t._pick_quiz_answer("第6/10厑忍者在水面上奔跑的忍术，又被称为", ["A.忍法·水上漂", "B.瞬步", "C.踏空术"]) == 0
    assert t._pick_quiz_answer("第7/10同：下列武器不属千“和之国四大神弓”的", ["A.祝融", "B.风宿·苍龙", "C.雷宿·麒麟"]) == 2
    assert t._pick_quiz_answer("第8/10厑达成什么忍阶后，可以申讠青加入家族", ["A.中忍", "B.下忍", "C.上忍"]) == 0
    assert t._pick_quiz_answer("第9/10厑青面鬼和赤面鬼是什么关系？", ["A.兄妹", "B.夫妻", "C.师徒"]) == 1
    assert t._pick_quiz_answer("第10/10厑每日最多可以进行家族祈福多少次？", ["A.1次", "B.3次", "C.5次"]) == 2

    # Verify Self-Learning Engine (wrong-answer elimination + green ✓ persistence + A/B/C shuffle resilience)
    with tempfile.TemporaryDirectory() as td:
        t._quiz_learned_path = Path(td) / "quiz_learned.json"
        t._learned_entries = []
        q_new = "第1/10问:测试自学习冷门新题这是哪座山？"
        idx0, tag0 = t._pick_quiz_answer_ex(q_new, ["A.甲山", "B.乙山", "C.丙山"])
        assert (idx0, tag0) == (0, "新题探索")
        # Simulate A.甲山 turning RED ✗ -> record wrong option
        assert t._record_quiz_learning(q_new, wrong_opt="A.甲山") is True
        idx1, tag1 = t._pick_quiz_answer_ex(q_new, ["A.甲山", "B.乙山", "C.丙山"])
        assert (idx1, tag1) == (1, "错题排除")
        # Simulate C.丙山 turning GREEN ✓ -> lock in right answer permanently
        assert t._record_quiz_learning(q_new, correct_opt="C.丙山", wrong_opt="B.乙山") is True
        # Reload from disk and test with SHUFFLED option order!
        t._learned_entries = t._load_learned_db()
        idx2, tag2 = t._pick_quiz_answer_ex("第9/10向：测试自学习冷门新题这是哪座山", ["A.丙山", "B.甲山", "C.乙山"])
        assert (idx2, tag2) == (0, "自学习命中")

    # Verify green/red feedback color detector on real captured quiz feedback screenshot (optional fixture)
    if SCRATCH_DIR:
        fb_path = SCRATCH_DIR / "dbg_quiz_after1.png"
        if fb_path.exists():
            fb_img = imread_unicode(fb_path)
            assert ArenaDailyTask._detect_feedback_colors(fb_img, 3) == (2, None)


def test_templates_exist():
    tpl_dir = BASE_DIR / "assets" / "templates"
    required = ["home_shop.png", "home_summon.png", "home_mail.png", "home_maotai.png", "vt_ninbi.png", "vt_stone.png", "vt_hammer.png", "btn_reject.png", "btn_confirm_yellow.png"]
    for name in required:
        img = imread_unicode(tpl_dir / name)
        assert img is not None, f"Missing template: {name}"


def test_win_ocr_accuracy():
    v = VisionEngine(BASE_DIR / "assets" / "templates")
    v2 = VisionEngine(BASE_DIR / "assets" / "templates")
    # Process-wide OCR singleton reuse: two VisionEngine instances share the exact same backend!
    assert v._get_ocr_backend() is v2._get_ocr_backend(), "Expected shared OCR backend singleton reuse!"
    assert v.active_ocr_name in ("rapidocr", "winrt")

    img = imread_unicode(BASE_DIR / "assets" / "templates" / "btn_reject.png")
    assert img is not None
    txt = v.read_text_concat(img)
    assert "拒绝" in txt, f"Expected 拒绝 in {txt!r} (backend={v.active_ocr_name})"

    # Verify multi-ROI helper returns exact concatenated text without full-screen scan
    h, w = img.shape[:2]
    z_txt = v.read_text_zones(img, [(0, 0, w, h)])
    assert "拒绝" in z_txt

    # Verify fail-closed OCR guard: when backend marks last_failed=True, has_paid_currency -> True & not cached!
    class _FailBackend:
        backend_name = "mock_fail"
        last_failed = True

        def recognize(self, bgr_img):
            return []

    v_fail = VisionEngine(BASE_DIR / "assets" / "templates")
    v_fail._ocr_backend = _FailBackend()
    assert v_fail.has_paid_currency(img, (0, 0, w, h), is_price_strip=False) is True
    assert v_fail.is_safe_non_jade_roi(img, (0, 0, w, h)) is False
    assert len(v_fail._ocr_cache) == 0, "Failed OCR must NEVER be cached!"

    # Also verify explicit WinRT fallback mode on Windows
    if sys.platform == "win32":
        v_win = VisionEngine(BASE_DIR / "assets" / "templates", ocr_backend="winrt")
        assert v_win.active_ocr_name == "winrt"
        txt_win = v_win.read_text_concat(img)
        assert "拒绝" in txt_win, f"WinRT fallback failed: {txt_win!r}"


def test_all_tasks_instantiable():
    from nmd3.core.runner import TASK_CLASSES, get_task_registry

    assert len(TASK_CLASSES) == 29  # +拟态特训(2026-12-31)
    reg = get_task_registry()
    assert "shop_all" in reg
    assert "shenlong_contract" in reg
    assert "mystery_shop" in reg
    assert "bounty_shop_books" in reg
    assert "call_bounty_camp" in reg
    assert "maotai_daily_gift" in reg
    assert "mimic_training" in reg
    assert "weekend_event" in reg
    seen_ids = set()
    for cls in TASK_CLASSES:
        assert cls.task_id not in seen_ids, f"Duplicate task_id: {cls.task_id}"
        seen_ids.add(cls.task_id)
        inst = cls(None, DEFAULT_CONFIG)
        assert isinstance(inst.is_enabled(), bool)


def test_ocr_normalization_and_page_classifier():
    from nmd3.core.vision import normalize_game_text
    from nmd3.core.navigator import GameNavigator

    assert normalize_game_text("第13夭 今夭 由阝件 契绚 剌余") == "第13天 今天 邮件 契约 剩余"
    assert normalize_game_text("铁睡 乘霄·咸时碎片") == "铁锤 乘霄·戌时碎片"
    assert normalize_game_text("机A级宝物") == "随机A级宝物"
    assert normalize_game_text("9折水纹石") == "水纹石"
    assert normalize_game_text("9折机D级宝物") == "随机D级宝物"

    v = VisionEngine(BASE_DIR / "assets" / "templates")
    nav = GameNavigator(adb=None, vision=v, cfg=DEFAULT_CONFIG)
    if SCRATCH_DIR:
        checks = [
            ("s05_home.png", "home"),
            ("e01_mail.png", "mail"),
            ("e06_activity.png", "activity"),
            ("e03_friends.png", "friends"),
            ("e04_cabin.png", "cabin"),
            ("e07c_shop_mystery.png", "shop"),
            ("e08c_summon_silver.png", "summon"),
            ("e09e_clan_wheel.png", "clan_pray"),
            ("s01_bounty.png", "bounty"),
            ("x09_village_floor.png", "village_trial"),
            ("e11b_arena_inner.png", "arena"),
            ("x10_quiz_real.png", "arena_quiz"),
            ("e11c_arena_shop.png", "arena_shop"),
            ("e04d_yard.png", "backpack"),
            ("x11_settings.png", "settings"),
        ]
        for fname, expected in checks:
            p = SCRATCH_DIR / fname
            if p.exists():
                actual = nav.detect_page(imread_unicode(p))
                assert actual == expected, f"{fname}: expected {expected}, got {actual}"


def test_longyu_and_paid_currency_guards():
    import cv2
    from nmd3.core.navigator import GameNavigator

    v = VisionEngine(BASE_DIR / "assets" / "templates")
    nav = GameNavigator(adb=None, vision=v, cfg=DEFAULT_CONFIG)

    # 1. Verify 龙玉 templates exist
    assert imread_unicode(BASE_DIR / "assets" / "templates" / "icon_longyu.png") is not None
    assert imread_unicode(BASE_DIR / "assets" / "templates" / "icon_longyu_small.png") is not None

    # 2. Verify 龙玉充值 screenshot is detected as recharge_popup & blocked by has_paid_currency
    if UPLOADS_DIR:
        ly_path = UPLOADS_DIR / "media_1797209782634_f7748597.jpg"
        if ly_path.exists():
            raw = imread_unicode(ly_path)
            game = cv2.resize(raw[36:, :], (1280, 720))
            assert nav.detect_page(game) == "recharge_popup"
            assert v.has_longyu_icon(game, (620, 400, 750, 480), check_gold_pixels=True) is True
            assert v.has_paid_currency(game, (620, 400, 750, 480), is_price_strip=True) is True

    # 3. Verify 0 false positives on 6 忍币 slots in Mystery Shop & True on 2 勾玉 slots
    if SCRATCH_DIR:
        ms_path = SCRATCH_DIR / "e07c_shop_mystery.png"
        if ms_path.exists():
            ms = imread_unicode(ms_path)
            flags = [v.has_paid_currency(ms, s[3], is_price_strip=True) for s in MysteryShopTask.SLOTS]
            assert flags == [True, False, False, False, False, False, False, True], f"Unexpected flags: {flags}"

        # 4. Verify white-ringed red-dot detector (zero false positives on red 活动 icon!)
        rd_path = SCRATCH_DIR / "check_reddots_home.png"
        if rd_path.exists():
            rd_img = imread_unicode(rd_path)
            assert v.has_red_dot_badge(rd_img, (1140, 10, 1188, 54), threshold=0.60) is True   # mail
            assert v.has_red_dot_badge(rd_img, (58, 236, 112, 284), threshold=0.60) is False  # red activity icon (no dot)


def test_call_bounty_plus_and_jade_ocr():
    import cv2
    from nmd3.tasks.assembly import BountyDailyTask

    v = VisionEngine(BASE_DIR / "assets" / "templates")

    # 1. Verify golden diamond '+' detector hits S card and returns 0 on empty scroll
    if UPLOADS_DIR:
        s_card = UPLOADS_DIR / "media_1797222835968_e625c059.jpg"
        if s_card.exists():
            raw = imread_unicode(s_card)
            game = cv2.resize(raw[28:604, :], (1280, 720), interpolation=cv2.INTER_CUBIC)
            pts = BountyDailyTask._find_bounty_join_plus_buttons(game)
            assert len(pts) == 1, f"Expected 1 gold '+' button, got {pts}"
            assert 375 <= pts[0][0] <= 420 and 285 <= pts[0][1] <= 335, f"Unexpected '+' pos: {pts[0]}"
            assert BountyDailyTask._is_call_grade_checked(game, 878, 172) is True
            assert BountyDailyTask._is_call_grade_checked(game, 980, 172) is True
            assert BountyDailyTask._find_green_ready_button(game) is None
            # '01秒' must NOT trigger call_refresh_ready template
            assert v.match_template(game, "call_refresh_ready", roi=(1095, 145, 1230, 205), threshold=0.85) is None
            assert v.match_template(game, "call_my_btn", roi=(960, 610, 1270, 718), threshold=0.80) is not None

    if SCRATCH_DIR:
        live_s0 = SCRATCH_DIR / "live_call_s0.png"
        if live_s0.exists():
            ls0 = imread_unicode(live_s0)
            assert v.match_template(ls0, "call_refresh_ready", roi=(1095, 145, 1230, 205), threshold=0.85) is not None
            assert v.match_template(ls0, "call_my_btn", roi=(960, 610, 1270, 718), threshold=0.80) is not None

        empty_call = SCRATCH_DIR / "exp_bounty_call_unrolled.png"
        if empty_call.exists():
            ec = imread_unicode(empty_call)
            assert BountyDailyTask._find_bounty_join_plus_buttons(ec) == []
            assert BountyDailyTask._is_call_grade_checked(ec, 878, 172) is False
            assert BountyDailyTask._is_call_grade_checked(ec, 980, 172) is True

        # 2. Verify Home screen 勾玉 white-mask OCR accuracy (no clipping of 6544 -> 65)
        stuck_home = SCRATCH_DIR / "dbg_stuck_now.png"
        if stuck_home.exists():
            res = v.read_home_resources(imread_unicode(stuck_home))
            assert res.get("勾玉") == "6544", f"Expected 勾玉=6544, got {res}"

    # 3. Verify RMB text guard does NOT false-block '随机元素锤' while catching '¥6'/'30元'/'充值'/'龙玉'
    assert v._has_rmb_price_text("随机元素锤") is False
    assert v._has_rmb_price_text("火元素纹石") is False
    assert v._has_rmb_price_text("6元礼包") is True
    assert v._has_rmb_price_text("¥30") is True
    assert v._has_rmb_price_text("龙玉充值") is True

    # 4. Verify HistoryStore tracks 'partial' count and renders △ icon cleanly
    import tempfile
    from datetime import datetime
    from nmd3.core.history import HistoryStore
    from nmd3.tasks.base import TaskResult

    with tempfile.TemporaryDirectory() as td:
        hs = HistoryStore(td)
        now = datetime.now()
        rec = hs.append_run(
            mode="单测",
            started_at=now,
            finished_at=now,
            results=[TaskResult("T1", "ok", "完成"), TaskResult("T2", "partial", "部分完成")],
        )
        assert rec["stats"] == {"ok": 1, "partial": 1, "skipped": 0, "error": 0}
        detail_txt = hs.format_record_detail(rec)
        assert "部分 1 项" in detail_txt and "△ T2" in detail_txt

    # 5. Verify SS+ 1~6 star config parser & limited_event vs maotai page classifier
    assert BountyDailyTask._get_allowed_ss_stars({"ss_plus_min_star": 1, "ss_plus_max_star": 4}) == {1, 2, 3, 4}
    assert BountyDailyTask._get_allowed_ss_stars({"ss_plus_min_star": 5, "ss_plus_max_star": 4}) == set()
    assert BountyDailyTask._get_allowed_ss_stars({"ss_plus_min_star": 2, "ss_plus_max_star": 6}) == {2, 3, 4, 5, 6}
    from nmd3.core.navigator import GameNavigator

    nav = GameNavigator(adb=None, vision=v, cfg=DEFAULT_CONFIG)
    if SCRATCH_DIR:
        ev_shot = SCRATCH_DIR / "probe_limited_ev.png"
        if ev_shot.exists():
            assert nav.detect_page(imread_unicode(ev_shot)) == "limited_event"
        mt_shot = SCRATCH_DIR / "exp_gap2_maotai.png"
        if mt_shot.exists():
            assert nav.detect_page(imread_unicode(mt_shot)) == "maotai"
        sq_shot = SCRATCH_DIR / "exp_m_squad.png"
        if sq_shot.exists():
            assert nav.detect_page(imread_unicode(sq_shot)) == "squad"

    # 6. Verify 26-ninja fragment matcher & config preset CRUD
    assert MysteryShopTask._matches_jade_ninja_fragment("极刃·血影碎片", {"极刃血影": True, "神炎小椒": False}) is True
    assert MysteryShopTask._matches_jade_ninja_fragment("雷纹石", {"极刃血影": True}) is False
    from nmd3.core.config import delete_preset, list_presets, load_preset, rename_preset, save_preset

    with tempfile.TemporaryDirectory() as pd:
        save_preset(DEFAULT_CONFIG, pd, "专蹲SS+")
        assert list_presets(pd) == ["专蹲SS+"]
        assert rename_preset(pd, "专蹲SS+", "大号全日常") == "大号全日常"
        assert list_presets(pd) == ["大号全日常"]
        loaded = load_preset(pd, "大号全日常")
        assert loaded["assembly"]["bounty"]["camp_ss_plus_after_daily"] is True
        assert "summon_free_gold" not in loaded["daily"]
        assert delete_preset(pd, "大号全日常") is True
        assert list_presets(pd) == []


def test_gift_code_fetcher_and_ledger():
    import tempfile
    from nmd3.core.gift_codes import (
        GiftCodeLedger,
        classify_redeem_toast,
        parse_bwiki_ask_json,
        parse_bwiki_usable_html,
        parse_custom_codes_payload,
    )

    # 1. BWIKI Semantic MediaWiki JSON parser (preserves lowercase ASCII from `兑换码` printout!)
    sample_ask = {
        "query": {
            "results": {
                "Ut26nbww": {
                    "printouts": {
                        "标签": ["长期"],
                        "兑换码": ["ut26nbww"],
                        "时间": ["20210101"],
                        "过期时间戳": [],
                    }
                },
                "刃间飘雪联动版本1210上线": {
                    "printouts": {
                        "标签": ["每周"],
                        "兑换码": ["刃间飘雪联动版本1210上线"],
                        "时间": ["20261207"],
                        "过期时间戳": ["1797206400"],
                    }
                },
            }
        }
    }
    parsed = parse_bwiki_ask_json(sample_ask)
    assert [e.code for e in parsed] == ["ut26nbww", "刃间飘雪联动版本1210上线"]
    assert parsed[1].tag == "每周" and parsed[1].expire_ts == 1797206400

    # 2. BWIKI HTML fallback parser reads ONLY 2nd resp-tab-content ('可用')
    sample_html = (
        '<div class="resp-tab-content"><span>每周</span><font class="BOX-zt">旧过期码</font></div>'
        '<div class="resp-tab-content">'
        '<span>长期</span><a class="clickCopy"></a><font class="BOX-zt">忍3B站高能常伴</font>'
        '<span>每周</span><a class="clickCopy"></a><font class="BOX-zt">本周新码</font>'
        "</div>"
        '<div class="resp-tab-content"><span>活动</span><font class="BOX-zt">历史码</font></div>'
    )
    html_parsed = parse_bwiki_usable_html(sample_html)
    assert [e.code for e in html_parsed] == ["忍3B站高能常伴", "本周新码"]

    # 3. Custom URL payload parser (JSON list, JSON object, plain-text with comments)
    assert [e.code for e in parse_custom_codes_payload('["码A", {"code": "码B"}]')] == ["码A", "码B"]
    assert [e.code for e in parse_custom_codes_payload('{"codes": ["abc123", "中文码"]}')] == ["abc123", "中文码"]
    txt_parsed = parse_custom_codes_payload("# 注释\n忍3测试码，码2\n// skip\n码3 # inline")
    assert [e.code for e in txt_parsed] == ["忍3测试码", "码2", "码3"]

    # 4. Toast classifier
    assert classify_redeem_toast("兑换成功，奖励已发放至邮箱")[0] == "ok"
    assert classify_redeem_toast("该礼包码已领取")[0] == "used"
    assert classify_redeem_toast("相同类型的礼包码不可重复使用")[0] == "used"
    assert classify_redeem_toast("礼包码已过期")[0] == "expired"
    assert classify_redeem_toast("无效的礼包码")[0] == "invalid"
    assert classify_redeem_toast("")[0] == "unknown"

    # 5. Persistent GiftCodeLedger
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "redeemed_codes.json"
        ledger = GiftCodeLedger(lp)
        assert ledger.is_handled("ut26nbww") is False
        ledger.record("ut26nbww", "ok", "兑换成功", "bwiki", "长期")
        ledger.record("未知码", "unknown", "", "manual", "手动")
        # Reload from disk
        ledger2 = GiftCodeLedger(lp)
        assert ledger2.is_handled("ut26nbww") is True
        assert ledger2.is_handled("未知码") is False  # unknown is retried next time
        assert ledger2.summary_counts()["ok"] == 1
        assert ledger2.clear() == 2
        assert ledger2.is_handled("ut26nbww") is False


def test_region_hangup_classifier_and_filter():
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import VisionEngine, imread_unicode
    from nmd3.tasks.region_hangup import RegionHangupTask, match_region_card, parse_boss_level

    rcfg = DEFAULT_CONFIG["region"]

    # 1. Boss level parser
    assert parse_boss_level("精英首领 Lv.110 点击加入") == 110
    assert parse_boss_level("首领讨伐 95级 助战") == 95
    assert parse_boss_level("地区首领 130 立即加入") == 130
    assert parse_boss_level("随便聊聊天") is None

    # 2. Positive matches
    assert match_region_card("家族首领 困难 点击加入 1/5", rcfg) == ("clan_boss", "家族BOSS")
    assert match_region_card("师徒BOSS 邀请你一起挑战 点击加入", rcfg) == ("mentor_boss", "师徒BOSS")
    assert match_region_card("精英首领 Lv.110 前往助战", rcfg) == ("story_boss", "首领BOSS(Lv.110)")
    assert match_region_card("讨伐鬼族 组队 点击加入", rcfg) == ("weekend_ghost_hunt", "讨伐鬼族")

    # 3. Level out-of-range & hard rejections (expired / 3V3 / clan invite / plain chat)
    assert match_region_card("精英首领 Lv.60 前往助战", rcfg) is None
    assert match_region_card("精英首领 Lv.150 前往助战", rcfg) is None
    assert match_region_card("家族首领 超时失效", rcfg) is None
    assert match_region_card("家族邀请 奇诺家族欢迎 人数:20/80", rcfg) is None
    assert match_region_card("3V3 排位组队 点击加入", rcfg) is None
    assert match_region_card("一身烟味的我，怎么敢靠近一身奶味的你", rcfg) is None

    # 4. Opt-in seasonal event toggle
    assert match_region_card("异鬼入侵 组队 点击加入", rcfg) is None
    rcfg_ev = {**rcfg, "seasonal_events": {**rcfg["seasonal_events"], "异鬼活动": True}, "seasonal_configs": {k:v for k,v in rcfg.get("seasonal_configs",{}).items() if k!="异鬼活动"}}
    assert match_region_card("异鬼入侵 组队 点击加入", rcfg_ev) == ("event:异鬼活动", "异鬼活动")

    # 5. Pixel-calibrated 筛选 radio detector & Chat page classifier on real screenshots
    if SCRATCH_DIR:
        v = VisionEngine(BASE_DIR / "assets" / "templates")
        nav = GameNavigator(adb=None, vision=v, cfg=DEFAULT_CONFIG)
        f1 = SCRATCH_DIR / "exp_chat_f1_after_tap_3v3.png"
        f2 = SCRATCH_DIR / "exp_chat_f2_after_tap_act.png"
        if f1.exists():
            img1 = imread_unicode(f1)
            assert nav.detect_page(img1) == "chat"
            assert RegionHangupTask._is_radio_checked(img1, *RegionHangupTask.RADIO_3V3) is False
            assert RegionHangupTask._is_radio_checked(img1, *RegionHangupTask.RADIO_ACTIVITY) is True
        if f2.exists():
            img2 = imread_unicode(f2)
            assert RegionHangupTask._is_radio_checked(img2, *RegionHangupTask.RADIO_3V3) is False
            assert RegionHangupTask._is_radio_checked(img2, *RegionHangupTask.RADIO_ACTIVITY) is False


def test_all_toggles_on_off_isolation():
    """Verify EVERY master switch and sub-toggle strictly obeys: OFF -> never executes, ON -> executes."""
    import copy
    from nmd3.core.runner import TASK_CLASSES
    from nmd3.tasks.assembly import BountyDailyTask, CallBountyCampTask, SnowRealmEventTask, WorkshopDailyTask
    from nmd3.tasks.basic_daily import (
        BattlePassTask,
        DailySignInTask,
        FriendRiceBallTask,
        LimitedEventTask,
        MailClaimTask,
        RankPrestigeTask,
        RedDotSweepTask,
        RedeemCodeTask,
    )
    from nmd3.tasks.cabin_patrol import BeastPatrolTask, NinjaCabinTrainingTask
    from nmd3.tasks.clan import ClanDailyTask
    from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
    from nmd3.tasks.region_hangup import RegionHangupTask
    from nmd3.tasks.shop_summon import (
        BountyShopBooksTask,
        MaotaiGiftTask,
        MysteryShopTask,
        ShenlongContractTask,
        SummonFreeTask,
    )
    from nmd3.tasks.village_trial import VillageTrialTask
    from nmd3.tasks.weekend_events import WeekendEventTask

    class _FailIfCalledNav:
        def __getattr__(self, name):
            raise AssertionError(f"Disabled task unexpectedly touched nav.{name}!")

    nav = _FailIfCalledNav()

    # 1. Build an ALL-OFF config and verify EVERY SINGLE ONE of the 24 tasks skips with zero nav calls!
    off_cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k in (
        "mail_claim",
        "daily_signin",
        "friend_rice_ball",
        "friend_list_extra_send",
        "rank_prestige_claim",
        "rank_auto_do_daily_quests",
        "battlepass_claim",
        "limited_event_claim",
        "cum_recharge_daily",
        "red_dot_sweep",
        "redeem_auto_fetch",
        "shenlong_contract",
        "limit_shop_free_claim",
        "limit_shop_ss_scroll_blood",
        "maotai_daily_gift",
        "summon_free_silver",
        "summon_free_shrine",
        "summon_free_seal_refine",
        "summon_10day_signin",
        "ninja_cabin_training",
    ):
        off_cfg["daily"][k] = False
    off_cfg["daily"]["redeem_codes"] = []
    off_cfg["daily"]["redeem_custom_url"] = ""
    off_cfg["daily"]["mystery_shop"]["enabled"] = False
    off_cfg["daily"]["beast_patrol"]["enabled"] = False
    off_cfg["daily"]["village_trial"]["enabled"] = False
    off_cfg["assembly"]["bounty"]["enabled"] = False
    off_cfg["assembly"]["weekend_events"]["enabled"] = False
    off_cfg["assembly"]["workshop_daily"]["enabled"] = False
    off_cfg["assembly"]["snow_realm_event"]["enabled"] = False
    off_cfg["duel"]["arena"]["enabled"] = False
    off_cfg["duel"]["mode_3v3"]["enabled"] = False
    off_cfg["clan"]["enabled"] = False
    off_cfg["region"]["enabled"] = False

    for cls in TASK_CLASSES:
        t = cls(nav, off_cfg)
        assert t.is_enabled() is False, f"{cls.__name__} stayed enabled when turned OFF!"
        res = t.execute()
        assert res.status == "skipped", f"{cls.__name__} did not skip when OFF: {res}"

    # 2. Verify Bounty master OFF overrides sub-toggles, and master ON + all sub OFF -> False, each sub ON -> True!
    b_off = copy.deepcopy(DEFAULT_CONFIG)
    b_off["assembly"]["bounty"]["enabled"] = False
    assert BountyDailyTask(nav, b_off).is_enabled() is False
    assert BountyShopBooksTask(nav, b_off).is_enabled() is False
    assert CallBountyCampTask(nav, b_off).is_enabled() is False

    b_empty = copy.deepcopy(DEFAULT_CONFIG)
    for k in (
        "buy_cd_books_ninbi",
        "claim_free_reward_count",
        "claim_daily_200_blood",
        "auto_join_daily",
        "join_call_bounty",
        "clear_own_s_bounty",
    ):
        b_empty["assembly"]["bounty"][k] = False
    b_empty["assembly"]["bounty"]["helper_enabled"] = False
    b_empty["assembly"]["bounty"]["helper_mode"] = "A"
    assert BountyDailyTask(nav, b_empty).is_enabled() is False
    for k, val in (
        ("buy_cd_books_ninbi", True),
        ("claim_free_reward_count", True),
        ("claim_daily_200_blood", True),
        ("auto_join_daily", True),
        ("join_call_bounty", True),
        ("clear_own_s_bounty", True),
    ):
        c_one = copy.deepcopy(b_empty)
        c_one["assembly"]["bounty"][k] = val
        assert BountyDailyTask(nav, c_one).is_enabled() is True, f"Bounty failed to enable for {k}={val}"
    # Helper toolman (无限帮打 A/ABCD/ABCDS) runs at tail-stage CallBountyCampTask, NOT early BountyDailyTask!
    c_help_only = copy.deepcopy(b_empty)
    c_help_only["assembly"]["bounty"]["camp_ss_plus_after_daily"] = False
    assert CallBountyCampTask(nav, c_help_only).is_enabled() is False
    c_help_only["assembly"]["bounty"]["helper_enabled"] = True
    c_help_only["assembly"]["bounty"]["helper_mode"] = "ABCDS"
    assert BountyDailyTask(nav, c_help_only).is_enabled() is False
    assert CallBountyCampTask(nav, c_help_only).is_enabled() is True

    # 3. Verify Clan master ON + all sub OFF -> False; each sub ON -> True
    cl_empty = copy.deepcopy(DEFAULT_CONFIG)
    for k in ("pray_free", "boss_claim_and_run", "prep_dungeon", "clan_war", "abyss_enabled"):
        cl_empty["clan"][k] = False
    cl_empty["clan"]["pray_jade_count"] = 0
    assert ClanDailyTask(nav, cl_empty).is_enabled() is False
    for k, val in (
        ("pray_free", True),
        ("pray_jade_count", 2),
        ("boss_claim_and_run", True),
        ("prep_dungeon", True),
        ("clan_war", True),
        ("abyss_enabled", True),
    ):
        c_one = copy.deepcopy(cl_empty)
        c_one["clan"][k] = val
        assert ClanDailyTask(nav, c_one).is_enabled() is (k!="pray_jade_count"), f"Clan switch mismatch for {k}={val}"

    # 4. Verify Arena master ON + all sub OFF -> False; each sub ON -> True
    ar_empty = copy.deepcopy(DEFAULT_CONFIG)
    for k in (
        "claim_daily_rank_reward",
        "claim_weekly_challenge",
        "boss_lady_quiz",
        "cat_lottery_enabled",
        "cat_lottery_claim_chests",
        "first_group_entry",
        "run_until_weekly_done",
    ):
        ar_empty["duel"]["arena"][k] = False
    assert ArenaDailyTask(nav, ar_empty).is_enabled() is False
    for k in (
        "claim_daily_rank_reward",
        "claim_weekly_challenge",
        "boss_lady_quiz",
        "cat_lottery_enabled",
        "first_group_entry",
        "run_until_weekly_done",
    ):
        c_one = copy.deepcopy(ar_empty)
        c_one["duel"]["arena"][k] = True
        assert ArenaDailyTask(nav, c_one).is_enabled() is True, f"Arena failed to enable for {k}"

    # 5. Verify Mode3v3 is controlled by duel.mode_3v3.enabled
    m3_cfg = copy.deepcopy(DEFAULT_CONFIG)
    m3_cfg["duel"]["mode_3v3"]["enabled"] = False
    assert Mode3v3Task(nav, m3_cfg).is_enabled() is False
    m3_cfg["duel"]["mode_3v3"]["enabled"] = True
    m3_cfg["duel"]["mode_3v3"]["claim_rewards_only"] = False
    assert Mode3v3Task(nav, m3_cfg).is_enabled() is True
    m3_cfg["duel"]["mode_3v3"]["claim_rewards_only"] = True
    assert Mode3v3Task(nav, m3_cfg).is_enabled() is True

    # 6. Verify SummonFreeTask ignores legacy daily_silver_key & disabled 缘结神宫 when all 3 summon switches are OFF
    su_empty = copy.deepcopy(DEFAULT_CONFIG)
    for k in ("summon_free_silver", "summon_free_seal_refine", "summon_10day_signin"):
        su_empty["daily"][k] = False
    su_empty["daily"]["daily_silver_key"] = True  # legacy key must NOT leak!
    su_empty["daily"]["summon_free_shrine"] = True  # retired 缘结神宫 must NOT activate Summon!
    assert SummonFreeTask(nav, su_empty).is_enabled() is False
    for k in ("summon_free_silver", "summon_free_seal_refine", "summon_10day_signin"):
        c_one = copy.deepcopy(su_empty)
        c_one["daily"][k] = True
        assert SummonFreeTask(nav, c_one).is_enabled() is True, f"Summon failed to enable for {k}"

    # 7. Verify MysteryShop requires at least 1 buy item, jade_buy_item, or ninja fragment when enabled
    ms_empty = copy.deepcopy(DEFAULT_CONFIG)
    for k in ms_empty["daily"]["mystery_shop"]["buy_items"]:
        ms_empty["daily"]["mystery_shop"]["buy_items"][k] = False
    for k in ms_empty["daily"]["mystery_shop"]["jade_buy_items"]:
        ms_empty["daily"]["mystery_shop"]["jade_buy_items"][k] = False
    for k in ms_empty["daily"]["mystery_shop"]["jade_ninja_fragments"]:
        ms_empty["daily"]["mystery_shop"]["jade_ninja_fragments"][k] = False
    assert MysteryShopTask(nav, ms_empty).is_enabled() is False
    ms_jade_key = copy.deepcopy(ms_empty)
    ms_jade_key["daily"]["mystery_shop"]["jade_buy_items"]["金钥匙"] = True
    assert MysteryShopTask(nav, ms_jade_key).is_enabled() is True
    ms_frag = copy.deepcopy(ms_empty)
    ms_frag["daily"]["mystery_shop"]["jade_ninja_fragments"]["极刃血影"] = True
    assert MysteryShopTask(nav, ms_frag).is_enabled() is True

    # 8. Verify LimitedEvent + CumRecharge isolation
    le_off = copy.deepcopy(DEFAULT_CONFIG)
    le_off["daily"]["limited_event_claim"] = False
    le_off["daily"]["cum_recharge_daily"] = False
    assert LimitedEventTask(nav, le_off).is_enabled() is False
    le_cum = copy.deepcopy(le_off)
    le_cum["daily"]["cum_recharge_daily"] = True
    assert LimitedEventTask(nav, le_cum).is_enabled() is True

    # 9. Verify FriendRiceBall + ExtraSend isolation
    fr_off = copy.deepcopy(DEFAULT_CONFIG)
    fr_off["daily"]["friend_rice_ball"] = False
    fr_off["daily"]["friend_list_extra_send"] = False
    assert FriendRiceBallTask(nav, fr_off).is_enabled() is False
    fr_send = copy.deepcopy(fr_off)
    fr_send["daily"]["friend_list_extra_send"] = True
    assert FriendRiceBallTask(nav, fr_send).is_enabled() is True

    # 10. Verify RegionHangup master + all sub-targets + seasonal toggles isolation
    rg_empty = copy.deepcopy(DEFAULT_CONFIG)
    for k in ("clan_boss", "mentor_boss", "story_boss", "weekend_ghost_hunt", "auto_shout_enabled"):
        rg_empty["region"][k] = False
    for k in rg_empty["region"]["seasonal_events"]:
        rg_empty["region"]["seasonal_events"][k] = False
    assert RegionHangupTask(nav, rg_empty).is_enabled() is False
    rg_ev = copy.deepcopy(rg_empty)
    rg_ev["region"]["seasonal_events"]["镜界百器"] = True
    assert RegionHangupTask(nav, rg_ev).is_enabled() is False
    rg_ev["region"]["seasonal_configs"]["镜界百器"]["enabled"] = True
    assert RegionHangupTask(nav, rg_ev).is_enabled() is True


    # 11. Verify Private Chat golden coin-pouch & continuous-Y unread badge detectors on real screenshots
    p_before = (SCRATCH_DIR / "exp_rd_chat_private.png") if SCRATCH_DIR else None
    p_after = (SCRATCH_DIR / "exp_pouch_after2.png") if SCRATCH_DIR else None
    if p_before and p_before.exists():
        img_before = imread_unicode(p_before)
        pouches = RedDotSweepTask.find_golden_pouches(img_before)
        assert len(pouches) == 1 and 500 <= pouches[0][1] <= 580, f"Unexpected pouches: {pouches}"
        badges = RedDotSweepTask.find_unread_friend_badges(img_before)
        # Must detect exact 3 unread number badges (常春藤歌/破镜/slot5) and 0 false positives on Sakura's red border!
        assert len(badges) == 3, f"Expected 3 unread badges, got {badges}"
        assert 315 <= badges[0][0] <= 328 and 363 <= badges[0][1] <= 376, f"Bad badge 0: {badges[0]}"
        assert 438 <= badges[1][0] <= 452 and 486 <= badges[1][1] <= 500, f"Bad badge 1: {badges[1]}"
        assert 562 <= badges[2][0] <= 576 and 610 <= badges[2][1] <= 624, f"Bad badge 2: {badges[2]}"
    if p_after and p_after.exists():
        img_after = imread_unicode(p_after)
        pouches2 = RedDotSweepTask.find_golden_pouches(img_after)
        assert len(pouches2) == 0, f"Claimed screenshot should have 0 golden pouches, got {pouches2}"

    # 12. Verify multi-page chat scroll-up pouch claiming ("一整页全是钱袋，往上翻还有钱袋")
    if p_before and p_before.exists() and p_after and p_after.exists():
        import numpy as np

        img_pouch = imread_unicode(p_before)
        img_empty = imread_unicode(p_after)
        # Create a visually distinct page-1 image (shifted chat area slightly so screen_diff >= 1.8)
        img_pouch_p1 = img_pouch.copy()
        img_pouch_p1[120:460, 100:460] = 255 - img_pouch_p1[120:460, 100:460]

        class _FakeAdb:
            def screencap(self):
                return img_empty

        class _FakeNav:
            def __init__(self):
                self.vision = VisionEngine(BASE_DIR / "assets" / "templates")
                self.adb = _FakeAdb()
                self.pages = [img_pouch.copy(), img_pouch_p1.copy(), img_empty.copy()]
                self.page_idx = 0
                self.claimed_on_page = {0: False, 1: False}
                self.swipes = []

            def capture(self, check_drift=False):
                if self.page_idx in self.claimed_on_page and self.claimed_on_page[self.page_idx]:
                    out = img_empty.copy()
                    if self.page_idx == 1:
                        out[120:460, 100:460] = 255 - out[120:460, 100:460]
                    return out
                return self.pages[self.page_idx]

            def detect_page(self, img):
                return "chat"

            def tap(self, x, y, wait=0.0, jitter=0):
                if 485 <= x <= 605:
                    self.claimed_on_page[self.page_idx] = True

            def dismiss_reward_popups(self, n=2):
                pass

            def swipe(self, x1, y1, x2, y2, ms=700, wait=0.0, humanize=True):
                self.swipes.append((x1, y1, x2, y2, ms, humanize))
                if y2 > y1 and self.page_idx + 1 < len(self.pages):
                    self.page_idx += 1

        fnav = _FakeNav()
        task_rd = RedDotSweepTask(fnav, DEFAULT_CONFIG)
        claimed_cnt, hit_cap, had_fail = task_rd._claim_pouches_in_current_chat()
        assert claimed_cnt == 2, f"Expected 2 pouches claimed across 2 scrolled-up pages, got {claimed_cnt}"
        assert hit_cap is False and had_fail is False
        assert len(fnav.swipes) == 2 and fnav.swipes[0][:4] == (330, 195, 330, 565) and fnav.swipes[0][5] is False

    # 13. Verify Clan Chat red-envelope detector & opportunistic S/SS+/BOSS card parser (zero camping, zero false positives)
    from nmd3.tasks.region_hangup import (
        find_clan_red_envelopes,
        is_card_visually_expired_gray,
        is_team_full_or_expired,
        match_clan_opportunistic_card,
        parse_red_envelope_result_modal,
        segment_chat_cards,
    )

    v_clan = VisionEngine(BASE_DIR / "assets" / "templates")
    assert is_team_full_or_expired("s级赏令 般若 队伍人数：2/5 超时尖效") is True
    assert is_team_full_or_expired("S级悬赏令 队伍人数：5/5") is True
    assert is_team_full_or_expired("S级悬赏令 队伍人数：2/5 点击加入") is False

    # Active not-full Clan S / SS+ / BOSS accepted; full / expired / 3V3 / disallowed stars rejected
    assert match_clan_opportunistic_card("S级悬赏令 般若 忍阶限制 上忍 队伍人数：2/5", DEFAULT_CONFIG) == (
        "clan_bounty_s",
        "家族S悬赏",
    )
    assert match_clan_opportunistic_card("SS+级悬赏令 3星 队伍人数：1/5", DEFAULT_CONFIG) == (
        "clan_bounty_ss_plus",
        "家族SS+(3星)悬赏",
    )
    assert match_clan_opportunistic_card("S级悬赏令 般若 队伍人数：5/5", DEFAULT_CONFIG) is None
    assert match_clan_opportunistic_card("s级赏令 般若 队伍人数：2/5 超时尖效", DEFAULT_CONFIG) is None
    assert match_clan_opportunistic_card("3V3 排位组队 1/3 点击加入", DEFAULT_CONFIG) is None
    assert match_clan_opportunistic_card("家族首领 困难 队伍人数：2/5 点击加入", DEFAULT_CONFIG) == (
        "clan_boss",
        "家族BOSS",
    )
    cfg_star = copy.deepcopy(DEFAULT_CONFIG)
    cfg_star["assembly"]["bounty"]["ss_plus_max_star"] = 4
    assert match_clan_opportunistic_card("SS+级悬赏令 5星 队伍人数：1/5", cfg_star) is None

    # Real Clan Chat screenshots: exact 2-card segmentation + 0 false-positive red envelopes + gray expired guard
    if SCRATCH_DIR:
        clan0 = SCRATCH_DIR / "chk_after_2506_home.png"
        if clan0.exists():
            c0_img = imread_unicode(clan0)
            bands = segment_chat_cards(c0_img)
            assert len(bands) == 2, f"Expected 2 bounty card bands, got {bands}"
            assert all(is_card_visually_expired_gray(c0_img, y1, y2) for y1, y2 in bands)
            cards0 = RegionHangupTask.extract_chat_cards(c0_img, v_clan)
            assert len(cards0) == 2
            assert all(match_clan_opportunistic_card(c.text, DEFAULT_CONFIG) is None for c in cards0)
            assert find_clan_red_envelopes(c0_img, v_clan) == []

        clan1 = SCRATCH_DIR / "exp_clan_chat_1.png"
        rp_modal = SCRATCH_DIR / "exp_clan_redpacket_modal.png"
        if clan1.exists() and rp_modal.exists():
            c1_img = imread_unicode(clan1)
            assert find_clan_red_envelopes(c1_img, v_clan) == []
            # Composite official crimson red-envelope patch onto Clan Chat & verify exact detection
            rp_img = imread_unicode(rp_modal)
            synth = c1_img.copy()
            patch = rp_img[175:285, 130:355]  # 225x110 official NMD3 crimson red envelope body
            synth[320:430, 180:405] = patch
            envs = find_clan_red_envelopes(synth, v_clan)
            assert len(envs) == 1, f"Expected 1 red envelope on synthetic Clan Chat, got {envs}"
            assert 180 <= envs[0][0] <= 405 and 320 <= envs[0][1] <= 430, f"Unexpected env center: {envs[0]}"

        # 14. Verify REAL live Clan red-envelope lifecycle screenshots (unclaimed -> opened x660 modal -> claimed 已拆开)
        rp_live_0 = SCRATCH_DIR / "exp_real_rp_0_chat.png"
        rp_live_1 = SCRATCH_DIR / "exp_real_rp_1_opened.png"
        rp_live_2 = SCRATCH_DIR / "exp_real_rp_2_after.png"
        if rp_live_0.exists():
            e0 = find_clan_red_envelopes(imread_unicode(rp_live_0), v_clan)
            assert len(e0) == 1 and 520 <= e0[0][0] <= 590 and 470 <= e0[0][1] <= 540, f"Unexpected real envelope: {e0}"
        if rp_live_1.exists():
            parsed_rp = parse_red_envelope_result_modal(imread_unicode(rp_live_1), v_clan)
            assert parsed_rp == (True, "忍币红包 x660"), f"Unexpected modal parse: {parsed_rp}"
        if rp_live_2.exists():
            e2 = find_clan_red_envelopes(imread_unicode(rp_live_2), v_clan)
            assert e2 == [], f"Claimed '已拆开' red envelope must return [], got {e2}"

    # 15. Verify Cabin 3x white-mask timer OCR & Clan Hall/Right-Room typo-resilient detectors
    from nmd3.core.navigator import GameNavigator
    from nmd3.tasks.cabin_patrol import NinjaCabinTrainingTask
    from nmd3.tasks.clan import ClanDailyTask

    nav_clan = GameNavigator(adb=None, vision=v_clan, cfg=DEFAULT_CONFIG)
    clan_task = ClanDailyTask(nav_clan, DEFAULT_CONFIG)
    if SCRATCH_DIR:
        cab_run = SCRATCH_DIR / "e04_cabin.png"
        cab_idle = SCRATCH_DIR / "dbg_cabin_now.png"
        if cab_run.exists():
            running, dot, ttxt = NinjaCabinTrainingTask.read_cabin_training_status(imread_unicode(cab_run), v_clan)
            assert running is True and dot is False and ttxt == "19小时28分", f"Bad cabin active status: {(running, dot, ttxt)}"
        cab_run2 = SCRATCH_DIR / "dbg_cabin_stuck_now.png"
        if cab_run2.exists():
            r2, d2, t2 = NinjaCabinTrainingTask.read_cabin_training_status(imread_unicode(cab_run2), v_clan)
            assert r2 is True and d2 is False and t2 == "22小时59分", f"Bad cabin 22h status: {(r2, d2, t2)}"
        if cab_idle.exists():
            img_cab_idle = imread_unicode(cab_idle)
            running2, dot2, ttxt2 = NinjaCabinTrainingTask.read_cabin_training_status(img_cab_idle, v_clan)
            assert running2 is False and dot2 is True, f"Bad cabin idle status: {(running2, dot2, ttxt2)}"
            cab_mod = SCRATCH_DIR / "dbg_cabin_modal.png"
            if cab_mod.exists():
                img_cab_mod = imread_unicode(cab_mod)
                assert NinjaCabinTrainingTask.is_dispatch_modal_open(img_cab_mod, v_clan) is True
                portrait = NinjaCabinTrainingTask.extract_icon_portrait(img_cab_idle)
                m_slot = NinjaCabinTrainingTask.match_ninja_in_select_bar(img_cab_mod, portrait)
                assert m_slot is not None and 70 <= m_slot[0] <= 145 and m_slot[2] >= 0.80, f"Bad ninja match: {m_slot}"

        cl_left = SCRATCH_DIR / "dbg_clan_enter.png"
        cl_right = SCRATCH_DIR / "dbg_clan_after_arrow.png"
        if cl_left.exists():
            img_l = imread_unicode(cl_left)
            assert nav_clan.detect_page(img_l) == "clan"
            assert clan_task._is_clan_hall(img_l) is True
            assert clan_task._is_clan_right_room(img_l) is False
        if cl_right.exists():
            img_r = imread_unicode(cl_right)
            assert nav_clan.detect_page(img_r) == "clan"
            assert clan_task._is_clan_hall(img_r) is True
            assert clan_task._is_clan_right_room(img_r) is True
        cl_boss = SCRATCH_DIR / "dbg_cl_s3.png"
        if cl_boss.exists():
            img_b = imread_unicode(cl_boss)
            assert nav_clan.detect_page(img_b) == "clan_boss"
            assert clan_task._is_clan_hall(img_b) is False
            assert clan_task._is_clan_right_room(img_b) is False
        cl_after_boss = SCRATCH_DIR / "dbg_clan_after_boss.png"
        if cl_after_boss.exists():
            img_ab = imread_unicode(cl_after_boss)
            assert clan_task._is_clan_hall(img_ab) is True
            assert clan_task._is_clan_right_room(img_ab) is True

    # 16. Verify 武器 screen is NEVER misclassified as 'summon' & Pre-Tap Drift Guard aborts BEFORE touching Home!
    import cv2
    from nmd3.core.navigator import PageDriftError

    if UPLOADS_DIR:
        for w_fn in ("media_1797248733246_afb731bd.jpg", "media_1797248740650_27956294.jpg"):
            wp = UPLOADS_DIR / w_fn
            if wp.exists():
                raw = imread_unicode(wp)
                # Crop LDPlayer top title bar (~32px) and resize to canonical 1280x720
                game_w = cv2.resize(raw[32:, :], (1280, 720))
                assert nav_clan.detect_page(game_w) == "ninja_gear", f"{w_fn} misclassified as {nav_clan.detect_page(game_w)}"

    if SCRATCH_DIR:
        home_shot = SCRATCH_DIR / "s05_home.png"
        if home_shot.exists():
            home_img = imread_unicode(home_shot)

            class _MockDriftAdb:
                def __init__(self):
                    self.taps = []
                    self.action_delay_ms = 0

                def screencap_fast(self):
                    return home_img

                def screencap(self):
                    return home_img

                def tap(self, x, y, jitter=0, delay_after=0.0):
                    self.taps.append((x, y))

            mock_adb = _MockDriftAdb()
            drift_nav = GameNavigator(adb=mock_adb, vision=v_clan, cfg=DEFAULT_CONFIG)
            drift_nav.set_expected_pages({"summon"})
            drift_nav._last_capture_ts = 0.0  # Simulate post-wait gap when user manually backed out to Home!
            raised = False
            try:
                drift_nav.tap(130, 565, wait=0.1)
            except PageDriftError as pe:
                raised = (pe.actual == "home" and "summon" in pe.expected)
            assert raised is True, "Pre-tap drift guard failed to intercept Home drift!"
            assert mock_adb.taps == [], f"Pre-tap guard MUST block blind tap on Home! Got taps={mock_adb.taps}"

    # 17. Verify Chat screen is detected cleanly & Pre-Tap Drift Guard blocks tapping 发送 when user switches to Chat!
    if UPLOADS_DIR:
        chat_up = UPLOADS_DIR / "media_1797250155597_b13ebdd8.jpg"
        if chat_up.exists():
            raw_c = imread_unicode(chat_up)
            game_c = cv2.resize(raw_c[32:, :], (1280, 720))
            assert nav_clan.detect_page(game_c) == "chat"
            assert nav_clan.is_home(game_c) is False

            class _MockChatAdb:
                def __init__(self):
                    self.taps = []
                    self.action_delay_ms = 0

                def screencap_fast(self):
                    return game_c

                def screencap(self):
                    return game_c

                def tap(self, x, y, jitter=0, delay_after=0.0):
                    self.taps.append((x, y))

            c_adb = _MockChatAdb()
            c_nav = GameNavigator(adb=c_adb, vision=v_clan, cfg=DEFAULT_CONFIG)
            c_nav.set_expected_pages({"summon"})
            c_nav._last_capture_ts = 0.0
            raised_chat = False
            try:
                c_nav.tap(678, 650, wait=0.1)
            except PageDriftError as pe:
                raised_chat = (pe.actual == "chat")
            assert raised_chat is True, "Pre-tap drift guard failed to intercept Chat drift!"
            assert c_adb.taps == [], f"Must NEVER click Chat 发送 button! Got taps={c_adb.taps}"

    # 18. Verify Summon 10-day popup (with background '武器回收') stays 'summon' AND BaseTask self-heals unknown exceptions!
    if SCRATCH_DIR:
        s10_shot = SCRATCH_DIR / "dbg_end_2913.png"
        if s10_shot.exists():
            assert nav_clan.detect_page(imread_unicode(s10_shot)) == "summon", "Summon 10-day popup misclassified!"

    from nmd3.tasks.base import BaseTask, TaskResult

    class _DummyNav:
        def __init__(self):
            self.adb = None
            self.safety = {}
            self.home_calls = 0

        def clear_expected_pages(self):
            pass

        def return_home(self, max_steps=14):
            self.home_calls += 1
            return True

    class _FlakyTask(BaseTask):
        task_id = "_flaky"
        display_name = "偶发异常自愈测试"

        def __init__(self, nav, cfg, fail_times=1):
            super().__init__(nav, cfg)
            self.fail_times = fail_times
            self.calls = 0

        def is_enabled(self):
            return True

        def run(self):
            self.calls += 1
            if self.calls <= self.fail_times:
                raise RuntimeError("模拟未知意外崩溃")
            return TaskResult(self.display_name, "ok", "恢复成功", write_checkpoint=False)

    dn1 = _DummyNav()
    r_heal = _FlakyTask(dn1, DEFAULT_CONFIG, fail_times=1).execute(force=True)
    assert r_heal.status == "ok" and "1次异常自愈" in r_heal.summary and dn1.home_calls == 1

    dn2 = _DummyNav()
    r_escape = _FlakyTask(dn2, DEFAULT_CONFIG, fail_times=99).execute(force=True)
    assert r_escape.status == "error" and "已安全跳出" in r_escape.summary and dn2.home_calls == 3


def test_subcontrols_daemon_and_gui_roundtrip_ablation():
    """Verify every newly wired sub-control, daemon red-dot helper, shop handoff, and live GUI save/load round-trip."""
    import copy
    import tempfile
    import numpy as np
    from nmd3.tasks.assembly import BountyDailyTask, CallBountyCampTask, WorkshopDailyTask
    from nmd3.tasks.basic_daily import RedDotSweepTask
    from nmd3.tasks.cabin_patrol import BeastPatrolTask
    from nmd3.tasks.region_hangup import match_clan_opportunistic_card
    from nmd3.tasks.shop_summon import ShenlongContractTask

    class _FailNav:
        def __getattr__(self, name):
            raise AssertionError(f"Should NOT touch nav.{name} when sub-option is disabled!")

    # 1. Bounty team_mode='call_only', empty daily grades, and empty SS+ stars ablation
    fnav = _FailNav()
    b_task = BountyDailyTask(fnav, DEFAULT_CONFIG)
    assert b_task._run_daily_bounties({"team_mode": "call_only", "target_grades": ["A", "S"]}) == (0, None)
    assert b_task._run_daily_bounties({"team_mode": "quick_join", "target_grades": ["S", "SS+"]}) == (0, None)
    assert b_task._try_snatch_call_bounty({"target_grades": ["A"]}) == (True, "")
    assert b_task._try_snatch_call_bounty({"target_grades": ["SS+"], "ss_plus_min_star": 5, "ss_plus_max_star": 4}) == (True, "")

    c_nostar = copy.deepcopy(DEFAULT_CONFIG)
    c_nostar["assembly"]["bounty"]["ss_plus_min_star"] = 5
    c_nostar["assembly"]["bounty"]["ss_plus_max_star"] = 4
    assert CallBountyCampTask(fnav, c_nostar).is_enabled() is False
    c_noss = copy.deepcopy(DEFAULT_CONFIG)
    c_noss["assembly"]["bounty"]["target_grades"] = ["A", "S"]
    assert CallBountyCampTask(fnav, c_noss).is_enabled() is False
    c_nocamp = copy.deepcopy(DEFAULT_CONFIG)
    c_nocamp["assembly"]["bounty"]["camp_ss_plus_after_daily"] = False
    assert CallBountyCampTask(fnav, c_nocamp).is_enabled() is False

    # 2. Clan opportunistic matcher strictly honors bounty & boss switches
    c_nob = copy.deepcopy(DEFAULT_CONFIG)
    c_nob["assembly"]["bounty"]["enabled"] = False
    assert match_clan_opportunistic_card("S级悬赏令 般若 队伍人数：2/5", c_nob) is None
    assert match_clan_opportunistic_card("SS+级悬赏令 3星 队伍人数：1/5", c_nob) is None

    c_nocall = copy.deepcopy(DEFAULT_CONFIG)
    c_nocall["assembly"]["bounty"]["join_call_bounty"] = False
    assert match_clan_opportunistic_card("S级悬赏令 般若 队伍人数：2/5", c_nocall) is None

    c_only_s = copy.deepcopy(DEFAULT_CONFIG)
    c_only_s["assembly"]["bounty"]["target_grades"] = ["S"]
    assert match_clan_opportunistic_card("S级悬赏令 般若 队伍人数：2/5", c_only_s) == ("clan_bounty_s", "家族S悬赏")
    assert match_clan_opportunistic_card("SS+级悬赏令 3星 队伍人数：1/5", c_only_s) is None
    assert match_clan_opportunistic_card("SS+级悬赏令 3星 队伍人数：1/5", c_nostar) is None

    c_noboss = copy.deepcopy(DEFAULT_CONFIG)
    c_noboss["region"]["clan_boss"] = False
    c_noboss["clan"]["boss_claim_and_run"] = False
    assert match_clan_opportunistic_card("家族首领 困难 队伍人数：2/5 点击加入", c_noboss) is None

    # 3. Daemon home red-dot detector exists & returns clean dict without raising
    v = VisionEngine(BASE_DIR / "assets" / "templates")

    class _DummyVisionNav:
        def __init__(self, vision):
            self.vision = vision

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    rd_dots = RedDotSweepTask(_DummyVisionNav(v), DEFAULT_CONFIG).detect_home_red_dots(blank)
    assert isinstance(rd_dots, list) and rd_dots == [], f"Blank image should have no red dots, got {rd_dots}"
    from nmd3.core.runner import get_task_registry

    reg = get_task_registry()
    for tid in ("mail_claim", "red_dot_sweep", "beast_patrol", "ninja_cabin_training"):
        assert tid in reg, f"Daemon target task {tid} missing from registry!"

    # 4. WorkshopDailyTask ON/OFF & bounty_challenge_minutes wiring
    c_ws_off = copy.deepcopy(DEFAULT_CONFIG)
    c_ws_off["assembly"]["workshop_daily"]["enabled"] = False
    c_ws_off["assembly"]["workshop_daily"]["bounty_challenge_minutes"] = 15
    assert WorkshopDailyTask(fnav, c_ws_off).is_enabled() is False
    c_ws_on = copy.deepcopy(c_ws_off)
    c_ws_on["assembly"]["workshop_daily"]["enabled"] = True
    assert WorkshopDailyTask(fnav, c_ws_on).is_enabled() is True

    # 5. BeastPatrolTask respects duration_hours & extra_food toggles (verified via mock nav)
    assert BeastPatrolTask(fnav, DEFAULT_CONFIG).is_enabled() is True
    c_pat_off = copy.deepcopy(DEFAULT_CONFIG)
    c_pat_off["daily"]["beast_patrol"]["enabled"] = False
    assert BeastPatrolTask(fnav, c_pat_off).is_enabled() is False

    # 6. ShenlongContractTask stay_in_shop handoff avoids redundant return_home()
    class _MockShopNav:
        def __init__(self):
            self.vision = v
            self.return_home_calls = 0

        def detect_page(self, img):
            return "shop"

        def set_expected_pages(self, pages):
            pass

        def goto_home_entry(self, entry, wait=1.5, expected_pages=None):
            return True

        def capture(self, check_drift=True):
            return blank

        def tap(self, x, y, wait=0.0, jitter=0):
            pass

        def swipe(self, *args, **kwargs):
            pass

        def tap_text(self, *args, **kwargs):
            return False

        def dismiss_reward_popups(self, n=2):
            pass

        def set_expected_pages(self, pages):
            pass

        def return_home(self):
            self.return_home_calls += 1
            return True

    sn1 = _MockShopNav()
    t_sh1 = ShenlongContractTask(sn1, DEFAULT_CONFIG)
    t_sh1.stay_in_shop = True
    t_sh1.run()
    assert sn1.return_home_calls == 0, "stay_in_shop=True must keep Shop open for MysteryShopTask!"
    sn2 = _MockShopNav()
    t_sh2 = ShenlongContractTask(sn2, DEFAULT_CONFIG)
    t_sh2.stay_in_shop = False
    t_sh2.run()
    assert sn2.return_home_calls == 1, "stay_in_shop=False must return Home!"

    # 7. Headless GUI instantiation + 3-theme switch + full widget -> YAML round-trip ablation!
    import run_gui
    from nmd3.core.config import load_config, save_config

    with tempfile.TemporaryDirectory() as td:
        tmp_cfg_path = Path(td) / "config.yaml"
        tmp_cfg = copy.deepcopy(DEFAULT_CONFIG)
        tmp_cfg["logging"]["log_dir"] = td
        save_config(tmp_cfg, tmp_cfg_path)
        orig_cfg_path = run_gui.CONFIG_PATH
        try:
            run_gui.CONFIG_PATH = tmp_cfg_path
            app = run_gui.Nmd3AssistantGUI()
            app.withdraw()
            try:
                assert len(app._pages) == 8, f"Expected 8 Desktop Studio GUI pages, got {list(app._pages.keys())}"
                assert set(app._pages.keys()) == {"dashboard", "daily", "shop_summon", "combat_hubs", "region", "history", "settings", "module_test"}
                # 鹦鹉控件已按功能域分发进各页(无独立鹦鹉页): TODO 项默认关/下拉默认值一致, 保存往返不丢
                # 旧预留卡密输入框已由独立的授权面板替代，不将邀请码写入日常配置。
                assert "parrot.verify.card_key" not in app.vars
                assert app._lic_status_label.winfo_exists() and app._btn_check_update.winfo_exists()
                # 6 个扩展玩法的勾选框、位置下拉都已并入引擎的 13 行小队设置。
                assert len([k for k in app.vars if k.startswith("parrot.")]) == 164
                assert "squad.enabled" not in app.vars
                assert len([k for k in app.vars if k.startswith("squad.active.")]) == 13
                assert app.vars["squad.mode_3v3_slot"].get() == 3
                assert not app.vars["squad.active.mode_3v3_slot"].get()
                app.vars["squad.active.mode_3v3_slot"].set(True)
                app.vars["squad.mode_3v3_slot"].set(8)
                assert app._effective_test_cfg()["squad"]["mode_3v3_slot"] == 8
                assert app._effective_test_cfg()["squad"]["active"]["mode_3v3_slot"] is True
                # 去重/精简删除的控件不再出现：定时/单次总开关、雪落多人/单人重复开关、
                # 工坊赏金重复下拉、混团本参战箱子重复开关、老板娘答题策略
                for _gone in ("parrot.daily.timed_enabled", "parrot.daily.single_enabled",
                              "parrot.snow_detail.multi_enabled", "parrot.snow_detail.single_enabled",
                              "parity.snow_realm_daily.enabled", "parity.snow_realm_daily.auto_combat",
                              "parity.snow_realm_daily.max_matches_per_mode", "parity.snow_realm_daily.max_total_minutes",
                              "parrot.workshop.bounty_limit", "parrot.clan.team_chest",
                              "parrot.daily.jiren_xueying_signin", "parrot.duel.quiz_mode"):
                    assert _gone not in app.vars, _gone
                assert not any(k.startswith(("parrot.region_shout.", "parity.daily_yulingfu.", "parity.ninshu_qiwen.")) for k in app.vars)
                # 勾选展开细项默认值与鹦鹉一致
                assert app.vars["assembly.bounty.ss_plus_min_star_label"].get() == "1星"
                assert app.vars["assembly.bounty.ss_plus_max_star_label"].get() == "5星"
                assert app.vars["parrot.rotating_detail.乐斗超级忍.daily_limit"].get() == "限时90分钟"
                assert app.vars["parrot.seasonal_detail.藏宝图.matrix_神品_神炎国"].get() is True
                assert app.vars["parrot.seasonal_detail.深渊军团.card_swipe"].get() == "卡牌列表往右滑动4次"
                assert app.vars["parrot.clan.prep_sss_task"].get() == "拯救神木[三段跳忍者]"
                assert app.vars["parrot.clan.prep_sss_limit_minutes"].get() == 240
                assert app.vars["region.auto_shout_interval_sec"].get() == 120
                assert len([k for k in app.vars if k.startswith("parity.")]) == 9
                assert app.vars["parrot.assembly_rotating.桌球忍者"].get() is False
                assert app.vars["parrot.weekend_detail.luandou_goal"].get() == "获取3个普通积分箱子后结束任务"
                assert app.vars["parrot.clan.card_pct_time"].get() == "20:35后"
                assert app.vars["parrot.settings.pause_key"].get() == "音量-键"
                assert app.vars["parity.juesheng_xialu.enabled"].get() is False
                app.vars["parrot.assembly_rotating.桌球忍者"].set(True)
                app.vars["parrot.rotating_detail.须弥幻境.daily_mode"].set("做除大千伤害外任务（无1勾忍宗小号）")
                app.vars["parrot.seasonal_detail.藏宝图.matrix_凡品_云之国"].set(False)
                app.vars["region.auto_shout_text"].set("测试喊话")
                app.vars["parrot.duel.wudao_guess_screenshot"].set(True)
                app.vars["parrot.duel.relay_second"].set("位置2")
                app.vars["clan.boss_recruit_attempts"].set(4)
                app.vars["assembly.snow_realm_event.enabled"].set(True)
                app.vars["parity.snow_realm_daily.mode_single"].set(True)
                app.vars["parity.snow_realm_daily.mode_multi"].set(True)
                app.vars["parrot.snow_detail.multi_limit"].set("限时60分钟")
                app.vars["parity.abyss_card_timing.timing_label"].set("延迟后")
                assert app._save_ui_to_config(silent=True) is True
                reloaded = load_config(tmp_cfg_path)
                assert reloaded["parrot"]["assembly_rotating"]["桌球忍者"] is True
                assert reloaded["parrot"]["rotating_detail"]["须弥幻境"]["daily_mode"] == "做除大千伤害外任务（无1勾忍宗小号）"
                assert reloaded["parrot"]["seasonal_detail"]["藏宝图"]["matrix_凡品_云之国"] is False
                assert reloaded["region"]["auto_shout_text"] == "测试喊话"
                assert reloaded["parrot"]["duel"]["wudao_guess_screenshot"] is True
                assert reloaded["parrot"]["duel"]["relay_second"] == "位置2"
                assert "quiz_mode" not in reloaded["parrot"]["duel"]
                assert reloaded["clan"]["boss_recruit_attempts"] == 4
                assert reloaded["parity"]["snow_realm_daily"]["modes"] == ["single", "multi"]
                assert reloaded["parity"]["snow_realm_daily"]["enabled"] is True
                assert reloaded["parity"]["snow_realm_daily"]["auto_combat"] is True
                assert reloaded["parity"]["snow_realm_daily"]["max_matches_per_mode"] == 10
                assert reloaded["parity"]["snow_realm_daily"]["max_total_minutes"] == 60
                assert reloaded["parity"]["abyss_card_timing"]["timing"] == "delay"
                app.vars["parrot.assembly_rotating.桌球忍者"].set(False)
                assert len(app._quick_buttons) == 12, f"Expected 12 quick single-run buttons, got {len(app._quick_buttons)}"
                assert len(app._quick_button_map) == 12
                assert app._activity_bar is not None and len(app._seasonal_frames) == 6
                # Verify closed Combobox & unfocused Spinbox class mousewheel bindings are unbound
                # so scrolling the page NEVER accidentally mutates dropdown/number settings!
                assert not app.bind_class("TCombobox", "<MouseWheel>")
                assert not app.bind_class("TSpinbox", "<MouseWheel>")
                # Verify left SidebarNav switching & interactive 6-activity ActivityPillBar switching + arrows
                app.sidebar.select("region")
                assert app._active_tab_key == "region"
                app._activity_bar.select("镜界百器")
                assert app._active_seasonal_ev == "镜界百器"
                app._activity_bar.scroll_right()
                app._activity_bar.select("海音长鸣")
                assert app._active_seasonal_ev == "海音长鸣"
                app._activity_bar.scroll_left()
                app.sidebar.select("dashboard")
                assert app._active_tab_key == "dashboard"
                # Verify inline completion banner + non-blocking toast + button badge work cleanly across themes!
                from nmd3.tasks.base import TaskResult as _TR
                app._on_worker_finished(
                    [_TR("竞技场一站式", "ok", "今日问答已核验全部答完；竞技场周常挑战已全完成(3/3)，无需跑图", duration_sec=8.5)],
                    ["arena_daily"],
                )
                assert "已完成" in app.quick_banner_title.cget("text")
                assert app._toast_frame is not None
                app._dismiss_toast()
                assert app._toast_frame is None
                # Test switching all 3 themes without Tk/PIL errors
                for th in ("绯樱暮雪", "幽夜水墨", "雪月青岚"):
                    app._theme_var.set(th)
                    app._on_theme_change()
                    assert app.theme_name == th
                    assert len(app._quick_buttons) == 12
                    assert "已完成" in app.quick_banner_title.cget("text")

                # Ablate critical multi-value & mapped widgets -> save -> reload YAML -> verify exact values!
                for g in ("D", "C", "B", "A", "S", "SS+"):
                    app.vars[f"assembly.bounty.grade_{g}"].set(False)
                app.vars["assembly.bounty.ss_plus_min_star_label"].set("2星")
                app.vars["assembly.bounty.ss_plus_max_star_label"].set("5星")
                app.vars["daily.beast_patrol.location_label"].set("竹叶寨 (8h夜间21-2点·兽粮x8·忍币)")
                app.vars["daily.beast_patrol.extra_food"].set(True)
                app.vars["assembly.bounty.team_mode_label"].set("自己创建队伍邀请族员好友")
                app.vars["assembly.bounty.helper_enabled"].set(True)
                app._helper_dropdown.open_popup()
                assert app._helper_dropdown._popup is not None
                for hg in ("D", "C", "B"):
                    app.vars[f"assembly.bounty.helper_grade_{hg}"].set(False)
                for hg in ("A", "S", "SS+"):
                    app.vars[f"assembly.bounty.helper_grade_{hg}"].set(True)
                assert app._helper_dropdown._val_lbl.cget("text") == "A/S/SS+"
                app._helper_dropdown.close_popup()
                assert app._helper_dropdown._popup is None
                app.vars["assembly.workshop_daily.bounty_challenge_minutes"].set(20)
                app.vars["daily.battlepass_mode_label"].set("仅每日试炼")
                app.vars["daily.daily_silver_key_policy_label"].set("仅免费")
                app.vars["daily.mystery_shop.max_buy_per_slot_label"].set("最多2个")
                app.vars["daily.mystery_shop.buy_items.金钥匙"].set(True)
                app.vars["daily.mystery_shop.jade_buy_items.金钥匙"].set(True)
                app.vars["daily.mystery_shop.buy_items.属性石"].set(True)
                app.vars["daily.mystery_shop.jade_buy_items.属性石"].set(False)
                app.vars["daily.limit_shop_free_claim"].set(False)
                app.vars["daily.limit_shop_ss_scroll_blood"].set(True)
                app.vars["daily.limit_shop_ss_scroll_count_label"].set("仅换1次")
                app.vars["duel.arena.first_group_entry"].set(False)
                app.vars["duel.arena.run_until_weekly_done"].set(False)
                app.vars["safety.speed_profile_label"].set("极速(高配电脑)")
                app.vars["safety.ocr_backend_label"].set("RapidOCR(高精度)")
                app.vars["daily.mail_claim"].set(False)
                # Ablate all 6 rich seasonal rotating activity panels & verify round-trip save/reload!
                app.vars["region.seasonal_configs.镜界百器.enabled"].set(True)
                app.vars["region.seasonal_configs.镜界百器.diff_简单"].set(True)
                app.vars["region.seasonal_configs.镜界百器.diff_炼狱"].set(True)
                app.vars["region.seasonal_configs.镜界百器.rank_limit"].set("极忍及以上")
                app.vars["region.seasonal_configs.镜界百器.solo_mode_enabled"].set(True)
                app.vars["region.seasonal_configs.异鬼活动.enabled"].set(True)
                app.vars["region.seasonal_configs.异鬼活动.min_level"].set(90)
                app.vars["region.seasonal_configs.异鬼活动.max_level"].set(115)
                app.vars["region.seasonal_configs.异鬼活动.use_cards_enabled"].set(True)
                app.vars["region.seasonal_configs.拟态特训.difficulty"].set("标准")
                app.vars["region.seasonal_configs.天权演武.claim_free_supply"].set(False)
                app.vars["region.seasonal_configs.幽狱永镇.deck"].set("攻")
                app.vars["region.seasonal_configs.海音长鸣.card_throw_timing"].set("忍术开完后再扔")
                app.vars["region.seasonal_configs.海音长鸣.tower_daily"].set(True)
                app.vars["region.seasonal_configs.海音长鸣.tower_target_floor"].set("打第15层")
                app.vars["region.seasonal_configs.海音长鸣.relay_slot"].set(2)
                app._save_ui_to_config(silent=True)

                reloaded = load_config(tmp_cfg_path)
                sc_r = reloaded["region"]["seasonal_configs"]
                assert sc_r["镜界百器"]["enabled"] is True and reloaded["region"]["seasonal_events"]["镜界百器"] is True
                assert sc_r["镜界百器"]["difficulties"] == ["简单", "炼狱"]
                assert sc_r["镜界百器"]["rank_limit"] == "极忍及以上"
                assert sc_r["镜界百器"]["solo_mode_enabled"] is True
                assert sc_r["异鬼活动"]["min_level"] == 90 and sc_r["异鬼活动"]["max_level"] == 115
                assert sc_r["异鬼活动"]["use_cards_enabled"] is True
                assert sc_r["拟态特训"]["difficulty"] == "标准"
                assert sc_r["天权演武"]["claim_free_supply"] is False
                assert sc_r["幽狱永镇"]["deck"] == "攻"
                assert sc_r["海音长鸣"]["card_throw_timing"] == "忍术开完后再扔"
                assert sc_r["海音长鸣"]["tower_daily"] is True and sc_r["海音长鸣"]["tower_target_floor"] == "打第15层"
                assert sc_r["海音长鸣"]["relay_slot"] == 2
                assert reloaded["assembly"]["bounty"]["target_grades"] == []
                assert reloaded["assembly"]["bounty"]["ss_plus_min_star"] == 2
                assert reloaded["assembly"]["bounty"]["ss_plus_max_star"] == 5
                assert reloaded["daily"]["beast_patrol"]["location"] == "竹叶寨"
                assert "duration_hours" not in reloaded["daily"]["beast_patrol"]
                assert reloaded["daily"]["beast_patrol"]["extra_food"] is True
                assert reloaded["assembly"]["bounty"]["team_mode"] == "create_room"
                assert reloaded["assembly"]["bounty"]["helper_enabled"] is True
                assert reloaded["assembly"]["bounty"]["helper_grades"] == ["A", "S", "SS+"]
                assert reloaded["assembly"]["bounty"]["camp_ss_plus_minutes"] == 0
                assert reloaded["assembly"]["bounty"]["call_bounty_timeout_sec"] == 0
                assert reloaded["assembly"]["bounty"]["max_daily_runs"] == 0
                assert reloaded["assembly"]["workshop_daily"]["bounty_challenge_minutes"] == 20
                assert reloaded["daily"]["battlepass_mode"] == "daily_only"
                assert reloaded["daily"]["daily_silver_key_policy"] == "free_only"
                assert reloaded["daily"]["mystery_shop"]["max_buy_per_slot"] == 2
                assert reloaded["daily"]["mystery_shop"]["buy_items"]["金钥匙"] is True
                assert reloaded["daily"]["mystery_shop"]["jade_buy_items"]["金钥匙"] is True
                assert reloaded["daily"]["mystery_shop"]["buy_items"]["属性石"] is True
                assert reloaded["daily"]["mystery_shop"]["jade_buy_items"]["属性石"] is False
                assert reloaded["daily"]["limit_shop_free_claim"] is False
                assert reloaded["daily"]["limit_shop_ss_scroll_blood"] is True
                assert reloaded["daily"]["limit_shop_ss_scroll_count"] == 1
                assert reloaded["duel"]["arena"]["first_group_entry"] is False
                assert reloaded["duel"]["arena"]["run_until_weekly_done"] is False
                assert "max_weekly_runs" not in reloaded["duel"]["arena"]
                assert "extra_runs" not in reloaded["duel"]["arena"]
                assert "safety.strict_no_rmb" not in app.vars
                assert reloaded["safety"]["speed_profile"] == "fast"
                assert reloaded["safety"]["ocr_backend"] == "rapidocr"
                assert reloaded["daily"]["mail_claim"] is False
                assert reloaded["region"]["max_runs"] == 0
                assert reloaded["ui"]["theme"] == "雪月青岚"
            finally:
                app.destroy()
                import logging

                for h in list(logging.getLogger().handlers):
                    logging.getLogger().removeHandler(h)
                    try:
                        h.close()
                    except Exception:
                        pass
        finally:
            run_gui.CONFIG_PATH = orig_cfg_path

    # 8. Direct opt-in Jade/Longyu policy tests (NO redundant global lock required!)
    from nmd3.core.navigator import GameNavigator
    from nmd3.tasks.shop_summon import MaotaiGiftTask

    # (a) Per-item Ninbi/Jade fine-grained policy:
    #     金钥匙=Ninbi+Jade, 属性石=Ninbi-only, 悬赏令=Jade-only, 复活人偶=Neither, 极刃血影=Jade fragment!
    cfg_fine = copy.deepcopy(DEFAULT_CONFIG)
    ms_fine = cfg_fine["daily"]["mystery_shop"]
    ms_fine["buy_items"]["金钥匙"] = True
    ms_fine["jade_buy_items"]["金钥匙"] = True
    ms_fine["buy_items"]["属性石"] = True
    ms_fine["jade_buy_items"]["属性石"] = False
    ms_fine["buy_items"]["悬赏令"] = False
    ms_fine["jade_buy_items"]["悬赏令"] = True
    ms_fine["buy_items"]["复活人偶"] = False
    ms_fine["jade_buy_items"]["复活人偶"] = False
    ms_fine["jade_ninja_fragments"]["极刃血影"] = True
    ms_task = MysteryShopTask(None, cfg_fine)

    assert ms_task.should_buy_slot("金钥匙", has_jade=False, ms_cfg=ms_fine) is True
    assert ms_task.should_buy_slot("金钥匙", has_jade=True, ms_cfg=ms_fine) is True
    assert ms_task.should_buy_slot("雷纹石", has_jade=False, ms_cfg=ms_fine) is True
    assert ms_task.should_buy_slot("雷纹石", has_jade=True, ms_cfg=ms_fine) is False
    assert ms_task.should_buy_slot("S级悬赏令", has_jade=False, ms_cfg=ms_fine) is False
    assert ms_task.should_buy_slot("S级悬赏令", has_jade=True, ms_cfg=ms_fine) is True
    assert ms_task.should_buy_slot("复活人偶", has_jade=False, ms_cfg=ms_fine) is False
    assert ms_task.should_buy_slot("复活人偶", has_jade=True, ms_cfg=ms_fine) is False
    assert ms_task.should_buy_slot("极刃·血影碎片", has_jade=True, ms_cfg=ms_fine) is True
    assert ms_task.should_buy_slot("神炎·小椒碎片", has_jade=True, ms_cfg=ms_fine) is False
    # Custom future ninja fragments work dynamically without hardcoding ninja count
    ms_fine["custom_jade_fragments"] = ["星穹小黑"]
    assert ms_task.should_buy_slot("星穹·小黑碎片", has_jade=True, ms_cfg=ms_fine) is True
    assert ms_task.should_buy_slot("星穹·小黑碎片", has_jade=False, ms_cfg=ms_fine) is False
    assert "碎片" not in ms_fine["buy_items"] and "碎片" not in ms_fine["jade_buy_items"]

    # (b) Current opt-in only claims the TOP limited-event weekly reward; never purchases.
    test_maotai_weekly_top_hub_regression()

    # (c) Non-opt-in navigator safety guard ALWAYS stays strict_no_jade=True!
    nav_guard = GameNavigator(adb=None, vision=v, cfg=DEFAULT_CONFIG)
    assert nav_guard.strict_no_jade is True and nav_guard.strict_no_rmb is True

    # 9. Unified Hub tests: ShopAllInOneTask ablation + real-screenshot calibrated detectors!
    from nmd3.tasks.shop_summon import ShopAllInOneTask

    sh_off = copy.deepcopy(DEFAULT_CONFIG)
    sh_off["daily"]["shenlong_contract"] = False
    sh_off["daily"]["limit_shop_free_claim"] = False
    sh_off["daily"]["limit_shop_ss_scroll_blood"] = False
    sh_off["daily"]["mystery_shop"]["enabled"] = False
    sh_off["assembly"]["bounty"]["buy_cd_books_ninbi"] = False
    assert ShopAllInOneTask(fnav, sh_off).is_enabled() is False

    for toggle_patch in (
        lambda c: c["daily"].__setitem__("shenlong_contract", True),
        lambda c: c["daily"].__setitem__("limit_shop_free_claim", True),
        lambda c: c["daily"].__setitem__("limit_shop_ss_scroll_blood", True),
        lambda c: c["assembly"]["bounty"].__setitem__("buy_cd_books_ninbi", True),
        lambda c: c["daily"]["mystery_shop"].__setitem__("enabled", True),
    ):
        c_one = copy.deepcopy(sh_off)
        toggle_patch(c_one)
        assert ShopAllInOneTask(fnav, c_one).is_enabled() is True

    if SCRATCH_DIR:
        tr_p = SCRATCH_DIR / "exp_hub2_lim_treasure_p1.png"
        if tr_p.exists():
            tr_img = imread_unicode(tr_p)
            assert ShopAllInOneTask.parse_dragon_blood_balance(tr_img, v) == 1518
            assert ShopAllInOneTask.inspect_limit_ss_scroll_card(tr_img, v)[0] == "sold_out"
        wk_p = SCRATCH_DIR / "exp_hub_02_shop_tab2_限购商店_swipeR.png"
        if wk_p.exists():
            assert ShopAllInOneTask.inspect_weekly_free_card(imread_unicode(wk_p), v)[0] == "sold_out"
        ar_p = SCRATCH_DIR / "exp_hub2_arena_inner.png"
        if ar_p.exists():
            done_c, claim_ys, inc = ArenaDailyTask.inspect_weekly_challenges(imread_unicode(ar_p), v)
            assert done_c == 3 and claim_ys == [] and inc == [], f"Bad arena weekly inspect: {(done_c, claim_ys, inc)}"
        bh_p = SCRATCH_DIR / "s01_bounty.png"
        if bh_p.exists():
            assert BountyDailyTask.read_hall_remaining_counts(imread_unicode(bh_p), v) == (0, 0, 1)
        lbs_p = SCRATCH_DIR / "exp_hub2_lim_bounty_shop_p2.png"
        if lbs_p.exists():
            from nmd3.tasks.shop_summon import BountyShopBooksTask

            lbs_img = imread_unicode(lbs_p)
            bs_t = BountyShopBooksTask(_DummyVisionNav(v), DEFAULT_CONFIG)
            for bname in ("D级悬赏奖册", "C级悬赏奖册"):
                bx = bs_t._find_book_card(lbs_img, bname, x_min=20, x_max=1085, title_y=(120, 210))
                assert bx is not None, f"Failed to find {bname} in Limit Shop!"
                assert bs_t._check_card_state(lbs_img, bx.cx, x_min=20, x_max=1085, rem_y=(520, 588), price_y=(575, 648)) == ("sold_out", 0)

    # 10. Speed engine tests: throttled is_game_foreground, post-tap drift guard invalidation, LRU OCR cache, speed_profile scaling!
    class _SpeedMockAdb:
        def __init__(self):
            self.fg_calls = 0
            self.cap_calls = 0
            self.taps = []
            self.action_delay_ms = 120

        def is_game_foreground(self):
            self.fg_calls += 1
            return True

        def screencap(self):
            self.cap_calls += 1
            return blank

        def screencap_fast(self):
            self.cap_calls += 1
            return blank

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))

    sp_adb = _SpeedMockAdb()
    sp_nav = GameNavigator(adb=sp_adb, vision=v, cfg=DEFAULT_CONFIG)
    sp_nav.set_expected_pages({"shop"})
    # Unrecognized ('unknown') frame must NOT stamp drift-verified freshness: next tap MUST re-check!
    sp_nav.capture(handle_interrupts=False, check_drift=True)
    caps_unk = sp_adb.cap_calls
    sp_nav.tap(500, 400, wait=0.0)
    assert sp_adb.cap_calls == caps_unk + 1, "Unverified 'unknown' frame must NOT skip pre-action drift guard!"
    # Positively verified expected page ('shop') stamps freshness: immediate tap skips redundant screencap!
    sp_nav.detect_page = lambda _im: "shop"
    sp_nav.capture(handle_interrupts=False, check_drift=True)
    sp_nav.capture(handle_interrupts=False, check_drift=True)
    # Rapid captures -> is_game_foreground() must only be called ONCE (10s throttle!)
    assert sp_adb.fg_calls == 1, f"Expected throttled fg_calls=1, got {sp_adb.fg_calls}"
    caps_before = sp_adb.cap_calls
    sp_nav.tap(500, 400, wait=0.0)
    assert sp_adb.cap_calls == caps_before, "Immediate post-capture tap on verified page should skip redundant drift screencap!"
    # Consecutive blind tap (without capture in between) MUST invalidate freshness and run drift guard!
    sp_nav.tap(510, 410, wait=0.0)
    assert sp_adb.cap_calls == caps_before + 1, "Consecutive blind tap MUST re-run pre-action drift guard!"

    # Speed profile wait scaling ordering: fast < normal < safe
    w_fast = GameNavigator(adb=sp_adb, vision=v, cfg=deep_merge(DEFAULT_CONFIG, {"safety": {"speed_profile": "fast"}}))._scale_wait(1.0)
    w_norm = GameNavigator(adb=sp_adb, vision=v, cfg=deep_merge(DEFAULT_CONFIG, {"safety": {"speed_profile": "normal"}}))._scale_wait(1.0)
    w_safe = GameNavigator(adb=sp_adb, vision=v, cfg=deep_merge(DEFAULT_CONFIG, {"safety": {"speed_profile": "safe"}}))._scale_wait(1.0)
    assert w_fast < w_norm < w_safe, f"Bad speed profile ordering: {w_fast:.3f}, {w_norm:.3f}, {w_safe:.3f}"

    # VisionEngine 12-entry LRU OCR cache keeps full-screen result even after ROI queries on the same frame!
    v_lru = VisionEngine(BASE_DIR / "assets" / "templates")
    img_btn = imread_unicode(BASE_DIR / "assets" / "templates" / "btn_reject.png")
    v_lru.ocr(img_btn, roi=None)
    v_lru.ocr(img_btn, roi=(0, 0, 50, 30))
    assert len(v_lru._ocr_cache) == 2, f"Expected 2 cached OCR entries in LRU, got {len(v_lru._ocr_cache)}"

    # 11. Fresh-day regression tests:
    # (a) Team-room ready classifier MUST ignore OTHER teammates' '已准备' badges and only trust OUR bottom-right '取消准备'!
    class _MockReadyVision:
        def __init__(self, right_txt: str, right_box=None):
            self.right_txt = right_txt
            self.right_box = right_box

        def read_text_concat(self, img, roi=None):
            # Full screen has other teammates' '已准备'; bottom-right ROI has OUR button text!
            if roi is not None and roi[0] >= 800:
                return self.right_txt
            return "队长 已准备 队员2 已准备 离开队伍 准备"

        def find_text(self, img, kws, roi=None, exact=False):
            return self.right_box

    class _Box:
        def __init__(self, text, cx, cy):
            self.text, self.cx, self.cy = text, cx, cy

    class _MockReadyNav:
        def __init__(self, vis):
            self.vision = vis

    bt_need = BountyDailyTask(_MockReadyNav(_MockReadyVision("准备", _Box("准备", 1120, 645))), DEFAULT_CONFIG)
    assert bt_need._ready_button_state(blank) == ("ready_needed", (1120, 645))
    bt_done = BountyDailyTask(_MockReadyNav(_MockReadyVision("取消准备", _Box("取消准备", 1120, 645))), DEFAULT_CONFIG)
    assert bt_done._ready_button_state(blank)[0] == "already_ready"

    # (b) return_home anti-rank-bounce: 'unknown' fade frame right after top-left back tap must WAIT, NOT double-tap (60,52)!
    class _FadeBounceAdb:
        def __init__(self):
            self.taps = []
            self.action_delay_ms = 0

        def is_game_foreground(self):
            return True

        def screencap(self):
            return blank

        def screencap_fast(self):
            return blank

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))

    fb_adb = _FadeBounceAdb()
    fb_nav = GameNavigator(adb=fb_adb, vision=v, cfg=DEFAULT_CONFIG)
    seq_pages = iter(["rank", "unknown", "home"])
    fb_nav.detect_page = lambda _img: next(seq_pages, "home")
    fb_nav.handle_global_popups = lambda im: im
    fb_nav.sleep = lambda _s: None
    assert fb_nav.return_home(max_steps=6) is True
    # MUST tap (60, 52) ONLY ONCE (for 'rank'), then wait on 'unknown' fade frame instead of bouncing back into 'rank'!
    assert fb_adb.taps == [(60, 52)], f"Anti-rank-bounce failed! Expected 1 tap, got {fb_adb.taps}"

    # (c) CombatAdapter boss HP bar & outer-annulus weapon/skill readiness calibration on real live battle frames!
    from nmd3.tasks.base import CombatAdapter

    if SCRATCH_DIR:
        h1 = SCRATCH_DIR / "exp_hud_live1.png"
        h2 = SCRATCH_DIR / "exp_hud_live2.png"
        h3 = SCRATCH_DIR / "exp_hud_live3.png"
        if h1.exists() and h2.exists() and h3.exists():
            im1, im2, im3 = imread_unicode(h1), imread_unicode(h2), imread_unicode(h3)
            assert CombatAdapter.has_boss_hp_bar(im1) is True
            assert CombatAdapter.has_boss_hp_bar(im2) is True
            assert CombatAdapter.has_boss_hp_bar(im3) is False
            # Main weapon ready in all 3; Secondary weapon (900, 622) on cooldown 68/63/55 -> False in all 3!
            assert CombatAdapter.is_skill_slot_ready(im1, 380, 622) is True
            assert CombatAdapter.is_skill_slot_ready(im1, 900, 622) is False
            assert CombatAdapter.is_skill_slot_ready(im2, 900, 622) is False
            assert CombatAdapter.is_skill_slot_ready(im3, 900, 622) is False
            # Active skill (636, 622): CD 4 in live1 -> False; ready in live2 & live3 -> True!
            assert CombatAdapter.is_skill_slot_ready(im1, 636, 622) is False
            assert CombatAdapter.is_skill_slot_ready(im2, 636, 622) is True
            # Beast orb (745, 622): ready in live1/2 -> True; gone in live3 -> False!
            assert CombatAdapter.is_skill_slot_ready(im1, 745, 622) is True
            assert CombatAdapter.is_skill_slot_ready(im3, 745, 622) is False

        # (d) BattlePass dark-outline checkmark chest detector (immune to yellow panel background!)
        bp_d = SCRATCH_DIR / "e02c_bp_daily.png"
        if bp_d.exists():
            from nmd3.tasks.basic_daily import BattlePassTask

            bp_img = imread_unicode(bp_d)
            for cx, _ in BattlePassTask.DAILY_CHESTS:
                assert BattlePassTask._is_bp_chest_claimed(bp_img, cx) is True, f"Claimed chest {cx} missed!"

    # (e) Contiguous single-entry hub grouping & seamless handoff verification!
    from nmd3.core.runner import TASK_CLASSES

    ids = [c.task_id for c in TASK_CLASSES]
    # All 6 Assembly hub tasks MUST be contiguous so DailyRunner enters 集会所 ONCE!
    asm_idxs = [ids.index(t) for t in ("bounty_daily", "village_trial", "workshop_daily", "snow_realm_event", "weekend_event", "mimic_training")]
    assert asm_idxs == list(range(asm_idxs[0], asm_idxs[0] + 6)), f"Assembly tasks not contiguous: {asm_idxs}"
    # Both Duel hub tasks MUST be contiguous so DailyRunner enters 决斗场 ONCE!
    assert ids.index("mode_3v3") == ids.index("arena_daily") + 1
    # Both Chat hub tasks MUST be contiguous so DailyRunner opens 聊天 ONCE!
    assert ids.index("region_hangup") == ids.index("red_dot_sweep") + 1

    # Verify enter_or_reuse_hub skips goto_home_entry when already inside the shared hub!
    reuse_nav = GameNavigator(adb=fb_adb, vision=v, cfg=DEFAULT_CONFIG)
    reuse_nav._last_img = blank
    reuse_nav._last_capture_ts = 9999999999.0
    reuse_nav.detect_page = lambda _im: "assembly"
    reuse_nav.goto_home_entry = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must reuse open hub!"))
    assert reuse_nav.enter_or_reuse_hub("assembly", expected_pages={"assembly", "village_trial"}) is True

    # (f) Arena live-frame calibration: Dragon Ride, 8-octant skill ring on bright/orange/sky maps,
    #     100% vs 90% Ult ring, multi-stage sub-orbs (白虎/朱雀), Prep checkmark, and 1-digit rice ball OCR!
    if SCRATCH_DIR is not None:
        dr30 = SCRATCH_DIR / "arena_exp_10_run_30s.png"
        dr65 = SCRATCH_DIR / "arena_exp_10_run_65s.png"
        ult90 = SCRATCH_DIR / "arena_exp_10_run_90s.png"
        rdy150 = SCRATCH_DIR / "arena_exp_25_home_after.png"
        prep2 = SCRATCH_DIR / "arena_exp_02_prep.png"
        home4 = SCRATCH_DIR / "freshday_final_home.png"
        if dr30.exists() and dr65.exists():
            im30, im65 = imread_unicode(dr30), imread_unicode(dr65)
            assert CombatAdapter.is_dragon_ride(im30) is True
            assert CombatAdapter.is_dragon_ride(im65) is True
            assert CombatAdapter.has_danger_ahead(im30) is False
            assert CombatAdapter.has_danger_ahead(im65) is True  # Dense red shuriken wall ahead!
            for cx in (380, 520, 636, 745, 900):
                assert CombatAdapter.is_skill_slot_ready(im30, cx, 622) is False
                assert CombatAdapter.is_skill_slot_ready(im65, cx, 622) is False
        if ult90.exists():
            im90 = imread_unicode(ult90)
            assert CombatAdapter.is_dragon_ride(im90) is False
            assert CombatAdapter.has_danger_ahead(im90) is False
            assert len(CombatAdapter.detect_ult_sub_orbs(im90)) == 2, "Must detect both 白虎/朱雀 Ult sub-orbs!"
            for cx in (380, 520, 636, 745, 900):
                assert CombatAdapter.is_skill_slot_ready(im90, cx, 622) is False
        if rdy150.exists():
            im150 = imread_unicode(rdy150)
            assert CombatAdapter.is_dragon_ride(im150) is False
            assert CombatAdapter.has_danger_ahead(im150) is False
            assert CombatAdapter._has_bottom_run_controls(im150) is True
            assert CombatAdapter.is_ultimate_ready(im150) is True
            assert CombatAdapter.is_skill_slot_ready(im150, 380, 622) is True
            assert CombatAdapter.is_skill_slot_ready(im150, 520, 622) is False
            assert CombatAdapter.is_skill_slot_ready(im150, 900, 622) is False

            # Conservation check: during active Ult window in Arena, MUST NOT dump ready weapon (380, 622)!
            import time as _time

            tapped_xy = []
            class _MockTapAdb:
                def tap(self, x, y, jitter=0, delay_after=0.0):
                    tapped_xy.append((x, y))
            class _MockTapNav:
                adb = _MockTapAdb()
            ca_mock = CombatAdapter(_MockTapNav())
            ca_mock._perform_auto_combat_tick(
                im150, tick=1, label="保守测试", boss_exposed=True, hud_elapsed=30.0,
                ult_burst_until=_time.time() + 5.0, last_slot_tap={}, is_arena=True,
                priority_ult=False, ult_ready_since=_time.time() - 1.0, last_any_weapon_ts=0.0,
            )
            assert not any(x == 380 and y == 622 for x, y in tapped_xy), f"Dumped weapon during active Ult: {tapped_xy}"
            # Also verify baton pacing: 2s after a weapon just fired on Boss, MUST NOT dump a second weapon OR Ult!
            tapped_xy.clear()
            ca_mock._perform_auto_combat_tick(
                im150, tick=2, label="接力间隔测试", boss_exposed=True, hud_elapsed=35.0,
                ult_burst_until=0.0, last_slot_tap={}, is_arena=True,
                priority_ult=False, ult_ready_since=_time.time() - 1.0, last_any_weapon_ts=_time.time() - 2.0,
            )
            assert not any(x in (76, 380) for x, _ in tapped_xy), f"Dumped second skill too soon: {tapped_xy}"
        if prep2.exists():
            im_prep = imread_unicode(prep2)
            assert ArenaDailyTask._is_prep_item_checked(im_prep, 220, 315) is True   # 开场冲刺 checked
            assert ArenaDailyTask._is_prep_item_checked(im_prep, 320, 415) is True   # 替身卷轴 checked
            assert ArenaDailyTask._is_prep_item_checked(im_prep, 420, 520) is False  # 通灵宝珠 unchecked
            assert v.read_rice_balls(im_prep, on_prep_screen=True) == 5
        if home4.exists():
            im_h4 = imread_unicode(home4)
            assert v.read_rice_balls(im_h4, on_prep_screen=False) == 4
            assert v.read_home_resources(im_h4).get("饭团") == "4"

    if UPLOADS_DIR is not None:
        import cv2

        u_boss = UPLOADS_DIR / "media_1797300272007_374d9d91.jpg"
        if u_boss.exists():
            im_ub = cv2.resize(imread_unicode(u_boss), (1280, 720))
            assert CombatAdapter.is_dragon_ride(im_ub) is False
            assert CombatAdapter._has_bottom_run_controls(im_ub) is True
            # 90%-charged yellow Ult ring MUST NOT trigger 100%-ready white ring detector!
            assert CombatAdapter.is_ultimate_ready(im_ub) is False
            assert CombatAdapter.has_danger_ahead(im_ub) is True  # Boss red fireball barrage ahead!
            # Only slot 520 (charge skill '24 [1]') is ready; orange wall & CD slots 380/636/745/900 MUST be False!
            assert CombatAdapter.is_skill_slot_ready(im_ub, 520, 622) is True
            for cx in (380, 636, 745, 900):
                assert CombatAdapter.is_skill_slot_ready(im_ub, cx, 622) is False

    # (g) Rice-ball ordering (earners -> Duel -> Assembly) & DailyRunner automatic rice-ball defer-and-retry test!
    assert ids.index("friend_rice_ball") < ids.index("arena_daily") < ids.index("village_trial")

    from nmd3.core import runner as runner_mod
    from nmd3.tasks.base import BaseTask, TaskResult

    call_log = []
    rb_state = {"val": 0}

    class _MockArenaShort(BaseTask):
        task_id = "mock_arena"
        display_name = "模拟竞技场"

        def is_enabled(self) -> bool:
            return True

        def run(self) -> TaskResult:
            call_log.append(("arena", rb_state["val"]))
            if rb_state["val"] <= 0:
                return TaskResult(self.display_name, "partial", "饭团不足暂退", needs_rice_ball_retry=True)
            return TaskResult(self.display_name, "ok", "周常3/3全完成", needs_rice_ball_retry=False)

    class _MockOtherEarner(BaseTask):
        task_id = "mock_other"
        display_name = "模拟其他任务"

        def is_enabled(self) -> bool:
            return True

        def run(self) -> TaskResult:
            call_log.append(("other", rb_state["val"]))
            rb_state["val"] = 5  # Other tasks earned/recovered rice balls!
            return TaskResult(self.display_name, "ok", "补充5饭团")

    orig_classes = list(runner_mod.TASK_CLASSES)
    try:
        runner_mod.TASK_CLASSES[:] = [_MockArenaShort, _MockOtherEarner]
        with tempfile.TemporaryDirectory() as td_r:
            r_cfg = copy.deepcopy(DEFAULT_CONFIG)
            r_cfg["logging"]["log_dir"] = td
            r_cfg["clan"]["clan_war"] = False  # Isolate Rank return-claim test from real Sat/Sun 20:00 clock!_r
            r_cfg["clan"]["clan_war"] = False  # Isolate rice-ball defer/retry test from real Sat/Sun 20:00 clock!
            dr = runner_mod.DailyRunner(r_cfg, Path(td_r))
            dr.prepare = lambda: None
            dr.adb.close_shell = lambda: None
            dr.nav.return_home = lambda max_steps=6: True
            dr.nav.capture = lambda **kw: blank
            dr.nav.is_home = lambda _im: True
            dr.vision.read_home_resources = lambda _im: {"饭团": str(rb_state["val"])}
            dr.vision.read_rice_balls = lambda _im, on_prep_screen=False: rb_state["val"]
            res_list = dr.run_once(mode_label="饭团不足暂退续跑测试")
            assert call_log == [("arena", 0), ("other", 0), ("arena", 5)], f"Bad defer/retry sequence: {call_log}"
            assert res_list[0].status == "ok" and "饭团恢复续跑" in res_list[0].summary
            assert res_list[0].needs_rice_ball_retry is False
    finally:
        runner_mod.TASK_CLASSES[:] = orig_classes

    # (h) Rich 6-activity seasonal card filtering (镜界百器/异鬼活动/拟态特训/天权演武/幽狱永镇/海音长鸣)
    from nmd3.tasks.region_hangup import match_region_card

    rc_s = copy.deepcopy(DEFAULT_CONFIG["region"])
    rc_s["clan_boss"] = False
    rc_s["mentor_boss"] = False
    rc_s["story_boss"] = False
    rc_s["weekend_ghost_hunt"] = False
    # 1. 镜界百器: 炼狱 + 不打枯竭 + 影忍及以上 + fallback
    rc_s["seasonal_configs"]["镜界百器"]["enabled"] = True
    assert match_region_card("镜界百器 炼狱 枯竭 影忍 点击加入", rc_s) is None, "Must skip 枯竭!"
    assert match_region_card("镜界百器 普通 点击加入", rc_s) is None, "Must reject non-selected difficulty!"
    assert match_region_card("镜界百器 普通 点击加入", rc_s, allow_fallback=True) is not None, "Fallback should allow 普通!"
    assert match_region_card("镜界百器 炼狱 上忍 点击加入", rc_s) is None, "Must reject rank below 影忍!"
    assert match_region_card("镜界百器 炼狱 影忍 点击加入", rc_s) == ("event:镜界百器", "镜界百器(炼狱)")
    # 2. 异鬼活动: level 20..135 & 特殊BOSS
    rc_s["seasonal_configs"]["异鬼活动"]["enabled"] = True
    rc_s["seasonal_configs"]["异鬼活动"]["min_level"] = 90
    rc_s["seasonal_configs"]["异鬼活动"]["max_level"] = 135
    assert match_region_card("异鬼BOSS Lv.50 点击加入", rc_s) is None
    assert match_region_card("特殊异鬼 Lv.130 点击加入", rc_s) == ("event:异鬼活动", "异鬼活动(特殊Lv.130)")
    # 3. 拟态特训 (精英) & 幽狱永镇 (困难 + 上忍及以上) & 天权演武 (炼狱 + 不打枯竭) & 海音长鸣 (简单/普通)
    rc_s["seasonal_configs"]["拟态特训"]["enabled"] = True
    assert match_region_card("拟态特训 入门 点击加入", rc_s) is None
    assert match_region_card("拟态特训 精英 点击加入", rc_s) == ("event:拟态特训", "拟态特训(精英)")
    rc_s["seasonal_configs"]["幽狱永镇"]["enabled"] = True
    assert match_region_card("幽狱永镇 简单 点击加入", rc_s) is None
    assert match_region_card("幽狱永镇 困难 中忍 点击加入", rc_s) is None
    assert match_region_card("幽狱永镇 困难 影忍 点击加入", rc_s) == ("event:幽狱永镇", "幽狱永镇(困难)")
    rc_s["seasonal_configs"]["天权演武"]["enabled"] = True
    assert match_region_card("天权演武 炼狱 枯竭 点击加入", rc_s) is None
    assert match_region_card("天权演武 炼狱 超忍 点击加入", rc_s) == ("event:天权演武", "天权演武(炼狱)")
    rc_s["seasonal_configs"]["海音长鸣"]["enabled"] = True
    assert match_region_card("海音长鸣 噩梦 点击加入", rc_s) is None
    assert match_region_card("落铃谷 普通 点击加入", rc_s) == ("event:海音长鸣", "海音长鸣(普通)")

    # (i) Per-category Region exhaustion collector: every enabled BOSS/event tracked independently!
    from nmd3.tasks.region_hangup import RegionHangupTask

    rc_cats = copy.deepcopy(DEFAULT_CONFIG["region"])
    rc_cats["seasonal_configs"]["镜界百器"]["enabled"] = True
    rc_cats["seasonal_configs"]["海音长鸣"]["enabled"] = True
    cats = RegionHangupTask._collect_enabled_categories(rc_cats)
    assert cats == {"clan_boss", "mentor_boss", "story_boss", "weekend_ghost_hunt", "event:镜界百器", "event:海音长鸣"}, f"Bad cats: {cats}"
    assert DEFAULT_CONFIG["region"]["max_runs"] == 0 and DEFAULT_CONFIG["region"]["duration_minutes"] == 10

    # (j) Anti-interference regression: capture(check_drift=False) MUST NEVER poison _pre_action_drift_guard()!
    from nmd3.core.navigator import PageDriftError

    tap_log_guard = []

    class _MockDriftAdb:
        action_delay_ms = 50

        def __init__(self, frame):
            self.frame = frame

        def is_game_foreground(self):
            return True

        def screencap(self):
            return self.frame

        def screencap_fast(self):
            return self.frame

        def tap(self, x, y, jitter=0, delay_after=0.0):
            tap_log_guard.append((x, y))

    fake_home_img = np.full((720, 1280, 3), 240, dtype=np.uint8)
    nav_drift = GameNavigator(adb=_MockDriftAdb(fake_home_img), vision=v, cfg=DEFAULT_CONFIG)
    nav_drift.detect_page = lambda _im: "home"
    nav_drift.handle_global_popups = lambda im: im
    nav_drift.set_expected_pages({"clan", "clan_pray", "clan_boss", "clan_prep", "profile"})
    # Even right after capture(check_drift=False), the very next tap() MUST still detect drift to 'home' BEFORE tapping!
    nav_drift.capture(handle_interrupts=False, check_drift=False)
    caught_drift = False
    try:
        nav_drift.tap(412, 480, wait=0.0)
    except PageDriftError as pe:
        caught_drift = (pe.actual == "home")
    assert caught_drift, "tap() failed to catch Home drift right after capture(check_drift=False)!"
    assert tap_log_guard == [], f"Blind tap leaked onto Home screen before drift guard fired: {tap_log_guard}"

    # (k) Regression: cross-page keyword collision tests across ALL tricky real screens!
    if SCRATCH_DIR is not None:
        nav_cls = GameNavigator(adb=None, vision=v, cfg=DEFAULT_CONFIG)
        for fname, expected_pg in (
            ("exp_gap_my_call.png", "bounty"),           # mentions 神秘商店/竞技场/创意工坊/训练所
            ("exp_arena_prep.png", "arena"),             # mentions 攻击力/得分加成 (must NOT be ninja_gear!)
            ("exp_3v3_casual_real.png", "mode_3v3"),     # mentions 创建队伍 + 单人匹配 (must NOT be bounty!)
            ("exp_d3_workshop_map.png", "workshop"),     # truncated 创意工 + 地图作品/工坊赏金
            ("e11_duel.png", "duel"),                    # brush-font 决斗场 + 当前排名第32名/赛事
            ("exp_hub2_lim_bounty_shop_p1.png", "shop"), # 限购商店→悬赏商店 stays shop
            ("exp_hub2_lim_bounty_shop_p2.png", "shop"),
        ):
            fp = SCRATCH_DIR / fname
            if fp.exists():
                got_pg = nav_cls.detect_page(imread_unicode(fp))
                assert got_pg == expected_pg, f"{fname}: expected {expected_pg!r}, got {got_pg!r}"

    # Synthetic cross-page text-only regressions (work cleanly on ANY machine without local scratch screenshots!)
    for sample_txt, expected_pg in (
        ("@召令悬赏。 训练所 当前还未获得悬赏令 召令悬赏获取途径：竞技场抽奖，神秘商店，悬赏令商店，创意工坊商店 寻找队伍", "bounty"),
        ("攻击力 5072 生命值 828 得分加成 1228% 备战遒具 随机祝福 本次免费 开始游戏", "arena"),
        ("好友 最近 创建队伍成功 单人匹配 宗师 炼狱 聊天", "mode_3v3"),
        ("私聊 家族 竞技场 发送 玩家A: 记得去每日签到领兑换码和神秘商店买碎片", "chat"),
        ("每日试炼 进阶战令 完成每日签到 在好友列表收取饭团 试炼奖励", "battlepass"),
        ("忍阶宝箱 当前忍阶 每日任务 完成每日签到 收取饭团", "rank"),
        ("商店 召唤 故事 家族 集会所 决斗场 猫太酬宾礼", "home"),
    ):
        class _SynthVis:
            def __init__(self, t):
                self._t = t
            def match_template(self, *a, **kw):
                return None
            def read_text_concat(self, *a, **kw):
                return self._t
        got_s = GameNavigator(adb=None, vision=_SynthVis(sample_txt), cfg=DEFAULT_CONFIG).detect_page(blank)
        assert got_s == expected_pg, f"Synthetic detect_page failed: expected {expected_pg!r}, got {got_s!r} for {sample_txt[:40]}"

    # (l) Unlimited SS+ camping, multi-select Helper grades (D/C/B/A/S/SS+), & periodic timed-task interleaving!
    assert BountyDailyTask.parse_helper_grades({"helper_enabled": False, "helper_grades": ["A", "S", "SS+"]}) == []
    assert BountyDailyTask.parse_helper_grades({"helper_enabled": True, "helper_grades": []}) == []
    assert BountyDailyTask.parse_helper_grades({"helper_enabled": True, "helper_grades": ["SS+", "A", "S"]}) == ["A", "S", "SS+"]
    assert BountyDailyTask.parse_helper_grades({"helper_enabled": True, "helper_grades": ["D", "C", "B", "A", "S", "SS+"]}) == ["D", "C", "B", "A", "S", "SS+"]
    assert BountyDailyTask.parse_helper_grades({"helper_enabled": True, "helper_mode": "A"}) == ["A"]
    assert BountyDailyTask.parse_helper_grades({"helper_enabled": True, "helper_mode": "ABCD"}) == ["D", "C", "B", "A"]
    assert BountyDailyTask.parse_helper_grades({"helper_enabled": True, "helper_mode": "ABCDS"}) == ["D", "C", "B", "A", "S"]
    assert BountyDailyTask.parse_helper_grades({"helper_mode": "off"}) == []
    assert BountyDailyTask.parse_helper_grades({"helper_mode": "ABCD"}) == ["D", "C", "B", "A"]
    assert DEFAULT_CONFIG["assembly"]["bounty"]["call_bounty_timeout_sec"] == 0
    assert DEFAULT_CONFIG["assembly"]["bounty"]["camp_ss_plus_minutes"] == 0
    assert DEFAULT_CONFIG["assembly"]["bounty"]["max_daily_runs"] == 0

    from nmd3.core import runner as runner_mod
    from nmd3.core.runner import DailyRunner
    from nmd3.tasks.base import TaskResult as _MaintTR

    class _MockMaintNav:
        def __init__(self):
            self.home_calls = 0

        def clear_expected_pages(self):
            pass

        def check_control(self):
            pass

        def return_home(self, max_steps=8):
            self.home_calls += 1
            return True

    ran_ids: list[str] = []

    def _make_fake_cls(tid: str, enabled: bool):
        class _FakeMaintTask:
            task_id = tid
            display_name = tid

            def __init__(self, nav, cfg):
                self.nav = nav
                self.cfg = cfg

            def is_enabled(self):
                return enabled

            def execute(self, force=False):
                ran_ids.append(self.task_id)
                return _MaintTR(self.display_name, "ok", "ok")

        return _FakeMaintTask

    fake_reg = {
        "beast_patrol": _make_fake_cls("beast_patrol", True),
        "ninja_cabin_training": _make_fake_cls("ninja_cabin_training", False),
        "mail_claim": _make_fake_cls("mail_claim", True),
        "bounty_daily": _make_fake_cls("bounty_daily", True),        # NOT in TIMED_MAINTENANCE_IDS!
        "call_bounty_camp": _make_fake_cls("call_bounty_camp", True), # NOT in TIMED_MAINTENANCE_IDS!
    }
    runner_m = DailyRunner.__new__(DailyRunner)
    runner_m.nav = _MockMaintNav()
    runner_m.cfg = copy.deepcopy(DEFAULT_CONFIG)
    runner_m._run_due_scheduled_game_events=lambda *args,**kw:0
    runner_m._on_task_update = None
    orig_get_reg = runner_mod.get_task_registry
    try:
        runner_mod.get_task_registry = lambda: fake_reg
        ran_cnt = runner_m.run_timed_maintenance_pass("单元测试定时穿插")
    finally:
        runner_mod.get_task_registry = orig_get_reg
    assert ran_ids == ["beast_patrol", "mail_claim"], f"Unexpected maintenance tasks ran: {ran_ids}"
    assert ran_cnt == 2 and runner_m.nav.home_calls == 2


def test_shop_limit_dragon_blood_and_maotai():
    """Verify live-calibrated fixes for 商店一站式 (神龙/每周特惠/宝物养成2000龙血SS图卷) & 猫太酬宾礼."""
    import copy
    import numpy as np
    from nmd3.core.vision import TextBox, normalize_game_text
    from nmd3.tasks.shop_summon import MaotaiGiftTask, ShenlongContractTask, ShopAllInOneTask

    # 1. OCR normalization handles 已颌取 -> 已领取 (seen on live 神龙契约 modal)
    assert normalize_game_text("已颌取17次 今日已颌取") == "已领取17次 今日已领取"

    # 2. Dragon blood balance parser must NOT return 0 when icon artifact precedes real digits ('0 2541')
    assert ShopAllInOneTask._parse_balance_text("0 2541") == 2541
    assert ShopAllInOneTask._parse_balance_text("2541") == 2541
    assert ShopAllInOneTask._parse_balance_text("1.2万") == 12000
    assert ShopAllInOneTask._parse_balance_text("0") == 0
    assert ShopAllInOneTask._parse_balance_text("") is None

    # 3. Dynamic 4-slot SS scroll detector finds unbought SS scroll in Slot 1/2/3 AND ignores gold dragon-blood pixels!
    class _FakeTreasureVision:
        def __init__(self, slot_titles, slot_bottoms, bright=210.0, jade=False, longyu_tpl=False, rmb=False):
            self.slot_titles = slot_titles
            self.slot_bottoms = slot_bottoms
            self.bright = bright
            self.jade = jade
            self.longyu_tpl = longyu_tpl
            self.rmb = rmb
            self.longyu_gold_flags = []

        def read_text_concat(self, img, roi=None):
            x1, y1, x2, y2 = roi
            cx = (x1 + x2) // 2
            idx = min(3, max(0, (cx - 28) // 256))
            return self.slot_titles[idx] if y1 < 300 else self.slot_bottoms[idx]

        def mean_brightness(self, img, roi=None):
            return self.bright

        def has_jade_icon(self, img, roi=None, min_pixels=55):
            return self.jade

        def has_rmb_symbol(self, img, roi=None):
            return self.rmb

        def has_longyu_icon(self, img, roi=None, check_gold_pixels=False):
            self.longyu_gold_flags.append(check_gold_pixels)
            # Simulate real dragon blood bamboo icon having >=120 gold pixels when check_gold_pixels=True!
            return self.longyu_tpl or check_gold_pixels

    blank = np.full((720, 1280, 3), 220, dtype=np.uint8)
    # Unbought SS scroll sitting in Slot 0 (far left), NOT Slot 3!
    fv_slot0 = _FakeTreasureVision(
        ["SS级未鉴定图卷", "A级~S级随机宝物", "S级未鉴定图卷", "龙血礼包"],
        ["剩余次数:2 2000", "300", "200", "500"],
        bright=210.0,
    )
    st, info, xy = ShopAllInOneTask.find_limit_ss_scroll_card(blank, fv_slot0)
    assert st == "buyable" and xy == (151, 390), f"Expected buyable at slot 0, got {(st, info, xy)}"
    assert fv_slot0.longyu_gold_flags == [False], "check_gold_pixels MUST be False to avoid dragon-blood icon false block!"

    # Sold-out SS scroll shifted to Slot 3 (and explicit '剩余次数:0 2000' must still be sold_out!)
    fv_sold = _FakeTreasureVision(
        ["A级~S级随机宝物", "S级未鉴定图卷", "龙血礼包", "SS级未鉴定图卷"],
        ["300", "200", "500", "已购买"],
        bright=88.0,
    )
    st_s, _, xy_s = ShopAllInOneTask.find_limit_ss_scroll_card(blank, fv_sold)
    assert st_s == "sold_out" and xy_s == (919, 390)
    fv_rem0 = _FakeTreasureVision(["SS级未鉴定图卷", "", "", ""], ["剩余次数:0 2000", "", "", ""], bright=210.0)
    assert ShopAllInOneTask.find_limit_ss_scroll_card(blank, fv_rem0)[0] == "sold_out"

    # Jade or real Longyu template still strictly blocked
    fv_jade = _FakeTreasureVision(["SS级未鉴定图卷", "", "", ""], ["2000", "", "", ""], jade=True)
    assert ShopAllInOneTask.find_limit_ss_scroll_card(blank, fv_jade)[0] == "paid_blocked"
    fv_ly = _FakeTreasureVision(["SS级未鉴定图卷", "", "", ""], ["2000", "", "", ""], longyu_tpl=True)
    assert ShopAllInOneTask.find_limit_ss_scroll_card(blank, fv_ly)[0] == "paid_blocked"

    # 4. Weekly Free card: yellow '免费' text allowed (no gold-pixel false block), while numeric price '30' without '免费' blocked!
    class _FakeWeeklyVision:
        def __init__(self, bot_txt: str, bright: float = 210.0):
            self.bot_txt = bot_txt
            self.bright = bright

        def find_text(self, img, kws, roi=None, exact=False):
            return TextBox("每周免费福利", 0.95, 34, 135, 178, 160)

        def mean_brightness(self, img, roi=None):
            return self.bright

        def read_text_concat(self, img, roi=None):
            return self.bot_txt

        def has_jade_icon(self, img, roi=None, min_pixels=55):
            return False

        def has_longyu_icon(self, img, roi=None, check_gold_pixels=False):
            return check_gold_pixels

        def _has_rmb_price_text(self, txt: str):
            return "¥" in txt or "￥" in txt

    assert ShopAllInOneTask.inspect_weekly_free_card(blank, _FakeWeeklyVision("免费"))[0] == "claimable"
    assert ShopAllInOneTask.inspect_weekly_free_card(blank, _FakeWeeklyVision("已购买", bright=76.0))[0] == "sold_out"
    assert ShopAllInOneTask.inspect_weekly_free_card(blank, _FakeWeeklyVision("30"))[0] == "not_found"

    # 5. Left Home paid-only 猫太 popup must never be treated as the top limited-event hub.
    from types import SimpleNamespace
    paid_nav = SimpleNamespace(detect_page=lambda _img: "maotai")
    status, summary = MaotaiGiftTask.claim_weekly_in_hub(paid_nav, blank)
    assert status == "partial" and "页面未核验" in summary

    # 6. ShenlongContractTask modal detection works without brush-font title AND never false-matches underlying 超值特惠 card!
    class _FakeShenlongVision:
        def __init__(self, txt):
            self._t = txt

        def read_text_concat(self, img, roi=None):
            return self._t

    class _FakeShenlongNav:
        def __init__(self, txt):
            self.vision = _FakeShenlongVision(txt)

    assert ShenlongContractTask(_FakeShenlongNav("每日领取30 总计可领取1200 专属头框 今日已领取"), DEFAULT_CONFIG)._is_contract_modal_open(blank) is True
    assert ShenlongContractTask(_FakeShenlongNav("7日金钥匙礼包 68 神龙契约 查看详情 已售罄"), DEFAULT_CONFIG)._is_contract_modal_open(blank) is False

    # 7. Configurable weekly SS scroll exchange count (1x vs 2x/all) + cross-run & manual-buy Shenlong guards!
    import tempfile

    class _FakeSSBuyAdb:
        def screencap(self):
            return blank

    class _FakeSSBuyVision:
        def __init__(self, state_ref):
            self.st = state_ref

        def has_text(self, img, kws, roi=None):
            return True

        def read_text_concat(self, img, roi=None):
            x1, y1, x2, y2 = roi
            if y1 < 100:
                return str(self.st["blood"])
            if 220 <= y1 <= 300 and x1 == 300:
                return "恭喜获得"
            cx = (x1 + x2) // 2
            idx = min(3, max(0, (cx - 28) // 256))
            if idx != 0:
                return ""
            if y1 < 300:
                return "SS级未鉴定图卷"
            return "已购买" if self.st["rem"] <= 0 else f"剩余次数:{self.st['rem']} 2000"

        def find_text(self, img, kws, roi=None, exact=False):
            return TextBox("购买", 0.95, 580, 560, 700, 620)

        def mean_brightness(self, img, roi=None):
            return 85.0 if self.st["rem"] <= 0 else 210.0

        def has_jade_icon(self, img, roi=None, min_pixels=55):
            return False

        def has_rmb_symbol(self, img, roi=None):
            return False

        def has_longyu_icon(self, img, roi=None, check_gold_pixels=False):
            return False

    class _FakeSSBuyNav:
        def __init__(self, state_ref, log_dir):
            self.st = state_ref
            self.vision = _FakeSSBuyVision(state_ref)
            self.adb = _FakeSSBuyAdb()
            self.log_dir = log_dir
            self.buys = 0

        def capture(self, check_drift=True):
            return blank

        def tap(self, x, y, wait=0.0):
            if 580 <= x <= 700 and 560 <= y <= 620:
                self.st["rem"] = max(0, self.st["rem"] - 1)
                self.st["blood"] = max(0, self.st["blood"] - 2000)
                self.buys += 1

        def swipe(self, *a, **kw):
            pass

        def dismiss_reward_popups(self, n=3):
            pass

    with tempfile.TemporaryDirectory() as td:
        # Case A: Has Shenlong (rem=2), configured limit_shop_ss_scroll_count=1 -> buys ONLY 1 on Run 1, skips on Run 2!
        st_a = {"rem": 2, "blood": 6000}
        nav_a = _FakeSSBuyNav(st_a, Path(td) / "case_a")
        cfg_a = copy.deepcopy(DEFAULT_CONFIG)
        cfg_a["daily"]["limit_shop_ss_scroll_blood"] = True
        cfg_a["daily"]["limit_shop_ss_scroll_count"] = 1
        msg_a1 = ShopAllInOneTask(nav_a, cfg_a)._buy_limit_ss_scroll_with_blood(has_shenlong=True)
        assert nav_a.buys == 1 and st_a["rem"] == 1 and "×1" in msg_a1 and "保留剩余1次" in msg_a1, (nav_a.buys, st_a, msg_a1)
        # Run 2 in the SAME week: must NOT buy the 2nd one!
        msg_a2 = ShopAllInOneTask(nav_a, cfg_a)._buy_limit_ss_scroll_with_blood(has_shenlong=True)
        assert nav_a.buys == 1 and st_a["rem"] == 1 and "跳过" in msg_a2, (nav_a.buys, st_a, msg_a2)

        # Case B: Has Shenlong (has_shenlong=True), user MANUALLY bought 1 earlier (rem=1, empty ledger), count=1 -> must skip!
        st_b = {"rem": 1, "blood": 6000}
        nav_b = _FakeSSBuyNav(st_b, Path(td) / "case_b")
        msg_b = ShopAllInOneTask(nav_b, cfg_a)._buy_limit_ss_scroll_with_blood(has_shenlong=True)
        assert nav_b.buys == 0 and st_b["rem"] == 1 and "已达设定上限1/1" in msg_b, (nav_b.buys, st_b, msg_b)

        # Case C: No Shenlong (rem=1, has_shenlong=False), count=2 (all) -> buys 1 & stops cleanly at sold_out!
        st_c = {"rem": 1, "blood": 6000}
        nav_c = _FakeSSBuyNav(st_c, Path(td) / "case_c")
        cfg_c = copy.deepcopy(DEFAULT_CONFIG)
        cfg_c["daily"]["limit_shop_ss_scroll_blood"] = True
        cfg_c["daily"]["limit_shop_ss_scroll_count"] = 2
        msg_c = ShopAllInOneTask(nav_c, cfg_c)._buy_limit_ss_scroll_with_blood(has_shenlong=False)
        assert nav_c.buys == 1 and st_c["rem"] == 0 and "买满(1张" in msg_c, (nav_c.buys, st_c, msg_c)

        # Case D: Has Shenlong (rem=2, has_shenlong=True), count=2 (all) -> buys BOTH 2 & stops cleanly at sold_out!
        st_d = {"rem": 2, "blood": 6000}
        nav_d = _FakeSSBuyNav(st_d, Path(td) / "case_d")
        msg_d = ShopAllInOneTask(nav_d, cfg_c)._buy_limit_ss_scroll_with_blood(has_shenlong=True)
        assert nav_d.buys == 2 and st_d["rem"] == 0 and "买满(2张" in msg_d, (nav_d.buys, st_d, msg_d)


def test_safety_regressions():
    """Regressions for the 2026-12-15 safety review (fail-open guards etc.)."""
    import tempfile

    from nmd3.core.adb_client import AdbClient
    from nmd3.core.config import delete_preset, load_config, rename_preset, save_preset
    from nmd3.core.gift_codes import collect_candidate_codes, is_valid_gift_code
    from nmd3.core.instance_lock import AlreadyRunningError, InstanceLock
    from nmd3.core.navigator import GameNavigator
    from nmd3.tasks.assembly import BountyDailyTask

    # S must not steal SS+'s remaining count, in either order
    assert BountyDailyTask.parse_call_counts("SS+悬赏：1 S悬赏：0") == (0, 1)
    assert BountyDailyTask.parse_call_counts("S悬赏: 1 / SS+悬赏: 1") == (1, 1)
    assert BountyDailyTask.parse_call_counts("剩余奖励次数 S悬赏：2") == (2, None)

    # Purchase-dialog wording blocks the yellow-确定 reward dismissal
    assert GameNavigator.looks_like_purchase_dialog("饭团不足，是否消耗勾玉购买饭团？")
    assert GameNavigator.looks_like_purchase_dialog("补签需要消耗勾玉")
    assert not GameNavigator.looks_like_purchase_dialog("恭喜获得 忍币x1000")

    # Home coords: no duplicate/stale entries, bottom entries present
    coords = GameNavigator.HOME_COORDS
    assert len(set(coords.values())) == len(coords)
    for k in ("backpack", "ninja", "weapon", "treasure", "scroll"):
        assert k in coords
    assert "clan_war" not in coords and "notice" not in coords

    # Gift codes: shell metachars rejected before adb shell
    assert is_valid_gift_code("忍3B站高能常伴") and is_valid_gift_code("ut26nbww")
    assert not is_valid_gift_code("$(reboot)") and not is_valid_gift_code("a b")
    codes, _ = collect_candidate_codes(["$(id)", "正常码123"], auto_fetch=False, include_permanent=False)
    assert [c.code for c in codes] == ["正常码123"]
    assert AdbClient._quote_input_text("a b") == "'a%sb'"
    assert "$(reboot)" in AdbClient._quote_input_text("$(reboot)")  # quoted, not executed

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # Hand-edited YAML types coerced ("false" must not become True)
        cfg_path = td / "c.yaml"
        cfg_path.write_text(
            'safety:\n  strict_no_rmb: "false"\n  action_delay_ms: "abc"\n'
            'schedule:\n  daemon_poll_minutes: "20"\n',
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        assert cfg["safety"]["strict_no_rmb"] is False
        assert cfg["schedule"]["daemon_poll_minutes"] == 20
        assert isinstance(cfg["safety"]["action_delay_ms"], int)
        # Preset names cannot escape the presets dir; rename never overwrites
        presets = td / "presets"
        save_preset(cfg, presets, "x")
        save_preset(cfg, presets, "y")
        assert rename_preset(presets, "x", "y") is None
        assert (presets / "x.yaml").exists() and (presets / "y.yaml").exists()
        assert delete_preset(presets, "../c") is False and cfg_path.exists()
        # Single-instance lock
        lock = InstanceLock(td).acquire()
        try:
            try:
                InstanceLock(td).acquire()
                raise AssertionError("second lock should have failed")
            except AlreadyRunningError:
                pass
        finally:
            lock.release()
        InstanceLock(td).acquire().release()

    # Arena weekly: 未完成 / 完成0/3 are not completed
    import numpy as np

    class _V:
        def __init__(self, txt):
            self._t = txt

        def read_text_concat(self, img, roi=None):
            return self._t

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    done, claimable, incomplete = ArenaDailyTask.inspect_weekly_challenges(blank, _V("未完成"))
    assert done == 0 and len(incomplete) == 3
    done, claimable, incomplete = ArenaDailyTask.inspect_weekly_challenges(blank, _V("已领取"))
    assert done == 3


def test_gui_stop_completion_state():
    from run_gui import Nmd3AssistantGUI

    class _FakeControl:
        def __init__(self):
            self.values = {}

        def set_state(self, value):
            self.values["state"] = value

        def set_text(self, value):
            self.values["text"] = value

        def configure(self, **kwargs):
            self.values.update(kwargs)

    gui = Nmd3AssistantGUI.__new__(Nmd3AssistantGUI)
    gui._run_lock = None
    gui.btn_start_once = _FakeControl()
    gui.btn_start_daemon = _FakeControl()
    gui.btn_pause = _FakeControl()
    gui.btn_stop = _FakeControl()
    gui._quick_buttons = []
    gui.theme = {"warn": "orange"}
    gui.lbl_conn_badge = _FakeControl()
    banners = []
    toasts = []
    gui._apply_quick_banner = lambda *args: banners.append(args)
    gui._show_completion_toast = lambda *args: toasts.append(args)

    gui._on_worker_finished(run_cancelled=True)

    assert gui.lbl_conn_badge.values["text"] == "⏹ 已停止"
    assert banners[0][0:2] == ("partial", "⏹ 本轮日常已停止")
    assert toasts[0][0:2] == ("partial", "⏹ 本轮日常已停止")


def test_route_verify_navigation_and_replay_actions():
    from types import SimpleNamespace

    from nmd3.core.route import (
        Route,
        RouteAction,
        RoutePlayer,
        RouteRecorder,
        RouteVideoRecorder,
        RouteTouchFrame,
        import_route_file,
        route_output_path,
    )
    from nmd3.core.host_input import (
        HOST_KEY_EVENT,
        HostKeyboardRecorder,
        is_host_keyboard_event,
    )
    from nmd3.core.adb_client import AdbClient
    from nmd3.core.route_verify import (
        _find_single_training_label,
        _find_text_box,
        _enter_duel_from_home,
        _ensure_game_foreground,
        _perform_route_action,
        _return_home_for_route,
    )
    from nmd3.core.touch_input import (
        TouchDevice,
        normalize_touch_event,
        parse_getevent_line,
        parse_touch_devices,
        scale_touch_event,
    )

    class _SpyAdb:
        def __init__(self):
            self.actions = []

        def tap(self, x, y, **kwargs):
            self.actions.append(("tap", x, y, kwargs))

        def swipe(self, x, y, x2, y2, **kwargs):
            self.actions.append(("swipe", x, y, x2, y2, kwargs))

    adb = _SpyAdb()
    tap = RouteAction(t=1.0, kind="tap", x=1140, y=594)
    _perform_route_action(adb, tap)
    assert adb.actions[-1] == ("tap", 1140, 594, {"jitter": 0, "delay_after": 0})

    swipe = RouteAction(t=2.0, kind="swipe", x=100, y=200, x2=300, y2=400, dur_ms=250)
    _perform_route_action(adb, swipe)
    assert adb.actions[-1] == (
        "swipe", 100, 200, 300, 400,
        {"duration_ms": 250, "delay_after": 0, "humanize": False},
    )

    title = SimpleNamespace(text="训练场", cx=230, cy=86)
    training_card = SimpleNamespace(text="训练场", cx=1190, cy=405)
    assert _find_text_box([title], "训练场", x_range=(700, 1260), y_range=(150, 560)) is None
    assert _find_text_box([training_card], "训练场", x_range=(700, 1260), y_range=(150, 560)) is training_card
    single_training = SimpleNamespace(text="单人练习模式", cx=1134, cy=636)
    assert _find_single_training_label([single_training]) == "单人练习模式"
    single_training_card = SimpleNamespace(text="单人训练", cx=1140, cy=405)
    assert _find_single_training_label([single_training_card]) == "单人训练"
    import numpy as np

    fuzzy_card_label = SimpleNamespace(text="创练", cx=1192, cy=415)
    gold_card = np.zeros((720, 1280, 3), dtype=np.uint8)
    gold_card[:, :] = (0, 255, 255)
    assert _find_single_training_label([fuzzy_card_label], gold_card) == "创练"
    assert _find_single_training_label([], gold_card) == "右侧金色卡片(1.00)"
    assert _find_single_training_label([fuzzy_card_label], np.zeros_like(gold_card)) is None

    touch_devices = parse_touch_devices(
        "add device 1: /dev/input/event2\n"
        "  name: \"touchscreen\"\n"
        "    ABS_MT_POSITION_X : value 0, min 0, max 1279\n"
        "    ABS_MT_POSITION_Y : value 0, min 0, max 719\n"
    )
    assert len(touch_devices) == 1
    touch_device = touch_devices[0]
    assert (touch_device.path, touch_device.multitouch) == ("/dev/input/event2", True)
    assert parse_getevent_line(
        "[ 123.000] /dev/input/event2: EV_ABS ABS_MT_TRACKING_ID ffffffff"
    ) == ("/dev/input/event2", 3, 57, -1)
    assert parse_getevent_line(
        "[ 123.000] /dev/input/event2: 0001 0011 00000001"
    ) == ("/dev/input/event2", 1, 17, 1)
    assert parse_getevent_line(
        "[ 123.000] /dev/input/event2: EV_KEY KEY_W 00000001"
    ) == ("/dev/input/event2", 1, 17, 1)
    assert parse_getevent_line(
        "[ 123.000] /dev/input/event2: 0001 0074 00000001"
    ) is None
    assert normalize_touch_event((3, 53, 1279), touch_device) == (3, 53, 1279)
    assert scale_touch_event((3, 54, 719), touch_device) == (3, 54, 719)

    recorder = RouteRecorder("unused-adb", "unused-serial")
    recorder.touch_device = touch_device
    recorder.mark_start()
    aligned_recorder = RouteRecorder("unused-adb", "unused-serial")
    aligned_recorder.touch_device = touch_device
    aligned_recorder.mark_start(123.5)
    assert aligned_recorder._t0 == 123.5
    from unittest.mock import patch
    with patch("nmd3.core.route.time.perf_counter", return_value=123.75):
        aligned_recorder._consume_getevent_line(
            "[ 123.000] /dev/input/event2: EV_ABS ABS_MT_TRACKING_ID 00000001"
        )
        aligned_recorder._consume_getevent_line(
            "[ 123.000] /dev/input/event2: EV_SYN SYN_REPORT 00000000"
        )
    assert aligned_recorder.touch_frames[0].t == 0.25

    failed_recorder = RouteRecorder("unused-adb", "unused-serial")
    failed_proc = subprocess.Popen(
        [sys.executable, "-c", "raise SystemExit(7)"], stdout=subprocess.PIPE,
    )
    failed_proc.wait(timeout=5)
    failed_recorder._proc = failed_proc
    try:
        failed_recorder.check_running()
    except RuntimeError as exc:
        assert "退出码 7" in str(exc)
    else:
        raise AssertionError("an exited touch stream must be reported")
    if failed_proc.stdout is not None:
        failed_proc.stdout.close()
    guest_key_recorder = RouteRecorder("unused-adb", "unused-serial")
    guest_key_recorder.touch_device = touch_device
    guest_key_recorder.mark_start()
    guest_key_recorder._consume_getevent_line(
        "[ 123.000] /dev/input/event2: 0001 0011 00000001"
    )
    guest_key_recorder._consume_getevent_line(
        "[ 123.000] /dev/input/event2: 0000 0000 00000000"
    )
    assert guest_key_recorder.touch_frames == []

    states = {0x57: False}
    focused = [True]
    clock = [10.0]
    host_recorder = HostKeyboardRecorder(
        key_states=lambda: dict(states),
        is_focused=lambda: focused[0],
        clock=lambda: clock[0],
    )
    host_recorder.mark_start(10.0)
    states[0x57] = True
    clock[0] = 10.25
    host_recorder._poll_once()
    states[0x57] = False
    clock[0] = 10.5
    host_recorder._poll_once()
    host_key_events = host_recorder.stop()
    assert host_key_events == [(0.25, 0x57, 1), (0.5, 0x57, 0)]
    host_route_frames = [
        RouteTouchFrame(t, [(HOST_KEY_EVENT, key, value)])
        for t, key, value in host_key_events
    ]
    assert is_host_keyboard_event(*host_route_frames[0].events[0][:2])
    assert Route(name="keyboard", touch_frames=host_route_frames).action_count == 1

    held_states = {0x20: False}
    held_clock = [20.0]
    held_recorder = HostKeyboardRecorder(
        key_states=lambda: dict(held_states),
        is_focused=lambda: True,
        clock=lambda: held_clock[0],
    )
    held_recorder.mark_start(20.0)
    held_states[0x20] = True
    held_clock[0] = 20.05
    held_recorder._poll_once()
    assert held_recorder.stop()[-1] == (0.05, 0x20, 0)

    def _event(kind, code, value):
        recorder._consume_getevent_line(
            f"[ 123.000] /dev/input/event2: {kind} {code} {value}"
        )

    _event("EV_ABS", "ABS_MT_SLOT", "00000000")
    _event("EV_ABS", "ABS_MT_TRACKING_ID", "00000001")
    _event("EV_ABS", "ABS_MT_POSITION_X", "00000280")
    _event("EV_ABS", "ABS_MT_POSITION_Y", "00000168")
    _event("EV_SYN", "SYN_REPORT", "00000000")
    _event("EV_ABS", "ABS_MT_SLOT", "00000001")
    _event("EV_ABS", "ABS_MT_TRACKING_ID", "00000002")
    _event("EV_ABS", "ABS_MT_POSITION_X", "000003e8")
    _event("EV_ABS", "ABS_MT_POSITION_Y", "000001f4")
    _event("EV_SYN", "SYN_REPORT", "00000000")
    _event("EV_ABS", "ABS_MT_SLOT", "00000000")
    _event("EV_ABS", "ABS_MT_POSITION_X", "000002bc")
    _event("EV_SYN", "SYN_REPORT", "00000000")
    _event("EV_ABS", "ABS_MT_SLOT", "00000001")
    _event("EV_ABS", "ABS_MT_TRACKING_ID", "ffffffff")
    _event("EV_SYN", "SYN_REPORT", "00000000")
    _event("EV_ABS", "ABS_MT_SLOT", "00000000")
    _event("EV_ABS", "ABS_MT_TRACKING_ID", "ffffffff")
    _event("EV_SYN", "SYN_REPORT", "00000000")
    assert len(recorder.touch_frames) == 5
    assert recorder.touch_frames[0].events == [
        (3, 47, 0), (3, 57, 1), (3, 53, 640), (3, 54, 360), (0, 0, 0)
    ]
    assert recorder.touch_frames[1].events[0:2] == [(3, 47, 1), (3, 57, 2)]
    assert recorder.touch_frames[3].events[1] == (3, 57, -1)
    assert not recorder._active_slots
    no_contact_recorder = RouteRecorder("unused-adb", "unused-serial")
    no_contact_recorder.touch_device = touch_device
    no_contact_recorder.mark_start()
    no_contact_recorder._consume_getevent_line(
        "[ 123.000] /dev/input/event2: EV_ABS ABS_MT_SLOT 00000000"
    )
    no_contact_recorder._consume_getevent_line(
        "[ 123.000] /dev/input/event2: EV_SYN SYN_REPORT 00000000"
    )
    assert no_contact_recorder.touch_frames == []
    unfinished_contact = RouteRecorder("unused-adb", "unused-serial")
    unfinished_contact.mark_start()
    unfinished_contact._active_slots.add(2)
    final_frames = unfinished_contact.stop()
    assert final_frames[-1].events == [(3, 47, 2), (3, 57, -1), (0, 0, 0)]

    recorded_route = Route(
        name="touch",
        touch_frames=[
            RouteTouchFrame(0.0, [(3, 47, 0), (3, 57, 1), (0, 0, 0)]),
            RouteTouchFrame(0.1, [(3, 47, 0), (3, 57, -1), (0, 0, 0)]),
        ],
        recording_video="routes/recordings/touch.mp4",
        video_alignment_offset=0.25,
    )
    assert recorded_route.action_count == 1
    assert recorded_route.duration == 0.1
    video_recorder = RouteVideoRecorder("unused-adb", "unused-serial")
    video_recorder.started_at = 10.5
    video_recorder.mark_alignment(10.0)
    assert video_recorder.alignment_offset == 0.5
    try:
        RouteVideoRecorder("unused-adb", "unused-serial").mark_alignment(10.0)
    except RuntimeError as exc:
        assert "尚未启动" in str(exc)
    else:
        raise AssertionError("alignment without a started video must fail")
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        route_path = Path(td) / "touch.json"
        recorded_route.save(route_path)
        loaded_route = Route.load(route_path)
        assert loaded_route.touch_frames == recorded_route.touch_frames
        assert loaded_route.recording_video == "routes/recordings/touch.mp4"
        assert loaded_route.video_alignment_offset == 0.25
        (Path(td) / "routes").mkdir()
        first_path, first_name = route_output_path("mine", "3v3", Path(td), "危险", "鸦之巢")
        assert first_name == "mine"
        first_path.write_text("existing", encoding="utf-8")
        second_path, second_name = route_output_path("mine", "3v3", Path(td), "危险", "鸦之巢")
        assert second_name == "mine (2)" and second_path != first_path
        imported = import_route_file(
            route_path, "imported", "危险", "鸦之巢", "custom", root=Path(td),
        )
        assert imported.action_count == recorded_route.action_count
        assert imported.touch_frames == recorded_route.touch_frames
        legacy_route = Route(
            name="legacy", version=1,
            actions=[RouteAction(t=2.0, kind="tap", x=1, y=2)],
        )
        legacy_path = Path(td) / "legacy.json"
        legacy_route.save(legacy_path)
        assert Route.load(legacy_path).actions == legacy_route.actions

    touch_adb = AdbClient.__new__(AdbClient)
    touch_adb._touch_device = touch_device
    touch_adb._active_touch_slots = set()
    touch_adb._active_route_keys = set()
    touch_adb._active_host_keys = set()
    touch_adb._current_touch_slot = 0
    touch_adb._legacy_touch_active = False
    sent_commands = []
    touch_adb._exec_shell_fast = lambda command, timeout: sent_commands.append(command) or "__NMD3_TOUCH_RC:0"
    touch_adb.inject_touch_frame(
        RouteTouchFrame(
            0.0,
            [(3, 47, 0), (3, 57, 9), (3, 53, 640), (3, 54, 360), (0, 0, 0)],
        )
    )
    assert "sendevent /dev/input/event2 3 53 640" in sent_commands[-1]
    assert touch_adb._active_touch_slots == {0}
    touch_adb.release_route_touches()
    assert touch_adb._active_touch_slots == set()
    touch_adb.inject_touch_frame(
        RouteTouchFrame(0.0, [(1, 17, 1), (0, 0, 0)])
    )
    assert touch_adb._active_route_keys == {17}
    assert "sendevent /dev/input/event2 1 17 1" in sent_commands[-1]
    touch_adb.release_route_touches()
    assert touch_adb._active_route_keys == set()
    assert "sendevent /dev/input/event2 1 17 0" in sent_commands[-1]
    host_sent = []
    with patch("nmd3.core.adb_client.send_host_key_events",side_effect=lambda events:host_sent.extend(events)):
        try:touch_adb.inject_touch_frame(RouteTouchFrame(0.0,[(HOST_KEY_EVENT,0x57,1)]))
        except RuntimeError:pass
        else:raise AssertionError("未转换的主机键盘事件不应发送")
        touch_adb.release_route_touches()
    assert not touch_adb._active_host_keys
    assert host_sent == []

    sent_frames = []
    released = []
    touch_player = RoutePlayer(
        recorded_route,
        tap=lambda *_: None,
        swipe=lambda *_: None,
        touch_frame=sent_frames.append,
        release_touches=lambda: released.append(True),
        poll_sec=0.001,
    )
    import time
    assert touch_player.play(t0=time.perf_counter() - 1) == "finished"
    assert sent_frames == recorded_route.touch_frames
    assert released == [True]

    class _FakeNav:
        def __init__(self):
            self.pages = ["home"]
            self.return_home_args = []

        def detect_page(self, img):
            return img

        def return_home(self, max_steps):
            self.return_home_args.append(max_steps)
            return True

        def capture(self, **kwargs):
            assert kwargs == {"handle_interrupts": True, "check_drift": False}
            return self.pages.pop(0)

    nav = _FakeNav()
    assert _return_home_for_route(nav, None, lambda _: None) == "home"
    assert nav.return_home_args == [14]

    class _FakeForegroundAdb:
        def __init__(self):
            self.foreground = iter([False, False, True])
            self.launch_count = 0

        def is_game_foreground(self):
            return next(self.foreground)

        def launch_game(self):
            self.launch_count += 1

    fg_adb = _FakeForegroundAdb()
    fg_waits = []
    assert _ensure_game_foreground(fg_adb, None, fg_waits.append, lambda _: None)
    assert fg_adb.launch_count == 1
    assert fg_waits == [1.0, 1.0, 3.0]

    class _FakeDuelNav:
        HOME_COORDS = {"duel": (1115, 610)}

        def capture(self, **kwargs):
            assert kwargs == {"handle_interrupts": True, "check_drift": False}
            return "duel_frame"

        def detect_page(self, img):
            assert img == "duel_frame"
            return "duel"

    duel_adb = _SpyAdb()
    duel_waits = []
    duel_logs = []
    assert _enter_duel_from_home(
        _FakeDuelNav(),
        duel_adb,
        duel_waits.append,
        duel_logs.append,
    )
    assert duel_adb.actions == [("tap", 1115, 610, {"jitter": 0, "delay_after": 0})]
    assert duel_waits == [1.5]


def test_route_verify_cancel_button():
    from threading import Event

    from run_gui import Nmd3AssistantGUI

    class _FakeButton:
        def __init__(self):
            self.values = {}

        def config(self, **kwargs):
            self.values.update(kwargs)

    gui = Nmd3AssistantGUI.__new__(Nmd3AssistantGUI)
    gui._route_verify_stop_event = Event()
    gui._route_verify_stop_btn = _FakeButton()
    gui._route_log = lambda message: setattr(gui, "logged_message", message)

    gui._route_verify_cancel()

    assert gui._route_verify_stop_event.is_set()
    assert gui._route_verify_stop_btn.values == {"state": "disabled", "text": "正在停止..."}
    assert gui.logged_message == "已发送停止验证信号。"


def test_bounty_combat_settlement_200blood_refresh_cap_and_log_fixes():
    """Regression suite for real-log + screenshot bug fixes:
    1. Bounty opening teal sky must NOT trigger has_boss_hp_bar, and ninja holds flat (0 jumps) until Boss appears.
    2. Top-left (63,67) Ult orb detected & fired immediately on Boss exposure in Bounty (never 0 damage!).
    3. Bounty settlement ('分享和收藏' + centered '确定' at 648,678) clicks center '确定' instead of Arena right (1065,658).
    4. 200 Dragon Blood modal skips Row 1 '己领取/已领取' and claims Row 2 '领取奖励' via find_all_text!
    5. Mystery Shop Jade refresh obeys daily cap 10 ('剩余 10 次'): target=2 with manual 1 refresh (剩余9次) refreshes ONLY ONCE -> 剩余8次!
    6. RankPrestigeTask runs BEFORE VillageTrialTask & OCR normalizes 竞忮场酷1次 -> 竞技场跑酷1次!
    7. Summon seal-refine reward modal never triggers false ninja_gear drift!
    """
    import copy
    import cv2
    import numpy as np
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.runner import TASK_CLASSES
    from nmd3.core.vision import TextBox, normalize_game_text
    from nmd3.tasks.assembly import BountyDailyTask
    from nmd3.tasks.base import CombatAdapter
    from nmd3.tasks.shop_summon import MysteryShopTask

    # 1. OCR normalizations from live logs & screenshots
    assert normalize_game_text("己领取 己完成 竞忮场酷1次 迸阶黄金战令 大奖顶鉴") == "已领取 已完成 竞技场跑酷1次 进阶黄金战令 大奖预览"

    # 2. Task execution order: RankPrestigeTask MUST run before VillageTrialTask drains rice balls to 0!
    ids = [cls.task_id for cls in TASK_CLASSES]
    assert ids.index("arena_daily") < ids.index("rank_prestige_claim") < ids.index("village_trial")

    # 3. has_boss_hp_bar: rejects teal/cyan sky (H=93) AND uniform sky, accepts crisp red/orange/green/purple Boss HP bar!
    teal_sky = np.full((720, 1280, 3), (170, 175, 25), dtype=np.uint8)  # BGR teal ~H=90, S=218, V=175
    assert CombatAdapter.has_boss_hp_bar(teal_sky) is False

    boss_frame = teal_sky.copy()
    boss_frame[55:90, 440:830] = (15, 15, 15)     # Dark HP bar casing
    boss_frame[63:83, 450:820] = (20, 30, 235)    # Bright red Boss HP strip
    assert CombatAdapter.has_boss_hp_bar(boss_frame) is True

    # 4. Bounty opening runway: ZERO jumps/flips before boss_exposed (< 18s), then immediate top-left Ult tap when Boss appears!
    class _SpyAdb:
        def __init__(self):
            self.taps = []

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))

    class _SpyNav:
        def __init__(self):
            self.adb = _SpyAdb()

    # Build frame with a top-left Ult orb (dark circle + bright fire center at (63,67)) and NO mid-left orb
    bounty_hud = teal_sky.copy()
    cv2.circle(bounty_hud, (63, 67), 56, (10, 10, 10), -1)
    cv2.circle(bounty_hud, (63, 67), 42, (20, 140, 250), -1)
    spy_nav = _SpyNav()
    ca = CombatAdapter(spy_nav)

    # Before Boss appears (hud_elapsed=7.0s, boss_exposed=False): MUST NOT jump or tap anything!
    ca._perform_auto_combat_tick(
        bounty_hud, tick=0, label="悬赏开局", boss_exposed=False, hud_elapsed=7.0,
        ult_burst_until=0.0, last_slot_tap={}, is_arena=False,
    )
    assert spy_nav.adb.taps == []

    # The instant Boss appears (boss_exposed=True): MUST tap top-left Ultimate orb (63, 67)!
    slots_map = {}
    ca._perform_auto_combat_tick(
        bounty_hud, tick=0, label="S悬赏", boss_exposed=True, hud_elapsed=8.0,
        ult_burst_until=0.0, last_slot_tap=slots_map, is_arena=False,
    )
    assert CombatAdapter.ULTIMATE_TOP_XY in spy_nav.adb.taps, f"Expected top-left Ult tap (63,67), got {spy_nav.adb.taps}"

    # 5. Bounty settlement exit: clicks centered '确定' (648, 678), NEVER Arena bottom-right (1065, 658)!
    class _SettleVision:
        def __init__(self, nav_ref):
            self.nav_ref = nav_ref

        def read_text_concat(self, img, roi=None):
            return "每日悬赏 快捷加入" if self.nav_ref.step >= 1 else "A级每日悬赏 分享和收藏 300000 确定"

        def match_template(self, img, name, roi=None, threshold=0.75):
            return None

    class _SettleAdb:
        def screencap(self):
            return teal_sky

    class _SettleNav:
        def __init__(self):
            self.step = 0
            self.vision = _SettleVision(self)
            self.adb = _SettleAdb()
            self._expected_pages = {"assembly", "bounty"}
            self.taps = []

        def save_shot(self, img, prefix):
            pass

        def clear_expected_pages(self):
            self._expected_pages = None

        def set_expected_pages(self, p):
            self._expected_pages = set(p)

        def sleep(self, s):
            pass

        def detect_page(self, img):
            return "bounty" if self.step >= 1 else "combat_settle"

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
            if roi and roi[0] <= 648 <= roi[2]:
                self.taps.append((648, 678))
                self.step += 1
                return True
            return False

        def tap(self, x, y, wait=0.0, check_drift=True):
            self.taps.append((x, y))
            self.step += 1

    s_nav = _SettleNav()
    assert CombatAdapter(s_nav)._clear_settlement_screens("每日悬赏(A)", teal_sky, save_settlement=False) is True
    assert s_nav.taps == [(648, 678)], f"Expected single center tap (648,678), got {s_nav.taps}"

    # 6. 200 Dragon Blood modal: Row 1 '己领取' MUST NOT block Row 2 '领取奖励'!
    class _Blood200Vision:
        def __init__(self):
            self.row2_claimed = False

        def has_text(self, img, kws, roi=None):
            return True

        def find_all_text(self, img, kws, roi=None):
            if self.row2_claimed:
                return [TextBox("已领取", 0.95, 845, 260, 910, 290), TextBox("已领取", 0.95, 845, 370, 910, 400)]
            return [TextBox("己领取", 0.95, 845, 260, 910, 290), TextBox("领取奖励", 0.95, 860, 368, 955, 400)]

        def read_text_concat(self, img, roi=None):
            return "已领取 已领取" if self.row2_claimed else "己领取 领取奖励"

        def has_paid_currency(self, img, roi=None, is_price_strip=False):
            return False

    class _Blood200Nav:
        def __init__(self):
            self.vision = _Blood200Vision()
            self.taps = []

        def tap(self, x, y, wait=0.0):
            self.taps.append((x, y))
            if 850 <= x <= 960 and 360 <= y <= 410:
                self.vision.row2_claimed = True

        def capture(self):
            return teal_sky

        def dismiss_reward_popups(self, n=2):
            pass

    b200_nav = _Blood200Nav()
    ok200, msg200 = BountyDailyTask(b200_nav, DEFAULT_CONFIG)._claim_200_dragon_blood((150, 668))
    assert ok200 is True and "已全领(2/2" in msg200 and "领取1项已核验" in msg200, f"Row 2 200-blood claim failed: {(ok200, msg200)}"

    # 7. Mystery Shop Jade refresh cap: target=2 means stop at 剩余 8 次!
    assert MysteryShopTask.parse_refresh_remaining("20刷新 剩余10次") == 10
    assert MysteryShopTask.parse_refresh_remaining("20 刷新 剩余 9 次") == 9
    assert MysteryShopTask.parse_refresh_remaining("距离自动刷新") is None

    class _MSRefreshVision:
        def __init__(self, start_rem: int):
            self.rem = start_rem

        def has_text(self, img, kws, roi=None):
            return True

        def has_longyu_icon(self, img, roi=None, check_gold_pixels=False):
            return False

        def has_rmb_symbol(self, img, roi=None):
            return False

        def has_jade_icon(self, img, roi=None, min_pixels=60):
            return roi is not None and roi[0] >= 1000

        def mean_brightness(self, img, roi=None):
            return 100.0

        def read_text_concat(self, img, roi=None):
            if roi and roi[0] >= 1000:
                return f"20刷新 剩余{self.rem}次"
            return "神秘商店 距离自动刷新"

    class _MSRefreshNav:
        def __init__(self, start_rem: int):
            self.vision = _MSRefreshVision(start_rem)
            self._last_img = teal_sky
            self.refresh_clicks = 0

        def detect_page(self, img):
            return "shop"

        def set_expected_pages(self, p):
            pass

        def capture(self, check_drift=True):
            return teal_sky

        def tap(self, x, y, wait=0.0, check_drift=True):
            if x == 1135 and y == 540:
                self.refresh_clicks += 1
                self.vision.rem -= 1

        def tap_text(self, kws, roi=None, wait=0.0, img=None):
            return True

        def return_home(self):
            return True

    ms_cfg = copy.deepcopy(DEFAULT_CONFIG)
    ms_cfg["daily"]["mystery_shop"]["jade_refresh_count"] = 2
    nav_rem9 = _MSRefreshNav(start_rem=9)
    MysteryShopTask(nav_rem9, ms_cfg)._run_core(return_home_at_end=False)
    assert nav_rem9.refresh_clicks == 1 and nav_rem9.vision.rem == 8, f"Expected 1 refresh (9->8), got clicks={nav_rem9.refresh_clicks}, rem={nav_rem9.vision.rem}"

    nav_rem8 = _MSRefreshNav(start_rem=8)
    MysteryShopTask(nav_rem8, ms_cfg)._run_core(return_home_at_end=False)
    assert nav_rem8.refresh_clicks == 0 and nav_rem8.vision.rem == 8, f"Expected 0 refreshes when already at 8, got {nav_rem8.refresh_clicks}"

    # 8. Summon seal-refine reward popup (contains '恭喜获得' + '确定' + '攻击力') MUST be reward_modal, NOT ninja_gear!
    class _SealPopVision:
        def match_template(self, img, name, roi=None, threshold=0.8):
            return None

        def ocr(self, img, roi=None):
            return [TextBox("恭喜获得 咒印 攻击力+35 确定 再炼化", 0.95, 300, 300, 900, 650)]

        def read_text_concat(self, img, roi=None):
            return "恭喜获得 咒印 攻击力+35 确定 再炼化"

    assert GameNavigator(adb=None, vision=_SealPopVision(), cfg=DEFAULT_CONFIG).detect_page(teal_sky) == "reward_modal"


def test_silver_key_drain_arena_rank_bar_quiz_chests_and_no_free_refresh():
    """Verify:
    1) Mystery Shop no longer exposes non-existent free_refresh toggle & tolerates legacy config.yaml with free_refresh.
    2) White Silver Armory drains held silver keys (10-pull when >=10, 1-pull when 1..9) before 4000/8000 Ninbi draws,
       while free_only leaves silver keys untouched and non-silver banners (金钥宝库) are fail-closed blocked!
    3) Arena daily rank reward bright orange bar ('当前排名奖励 现在点击领取!') is detected at ANY row even when OCR
       garbles '现在点击领取!' and rejects countdown/claimed bars.
    4) Boss Lady Quiz detects ONLY glowing weekly cumulative chests (halo_px) and claims them even when answered==0!
    """
    import copy
    import tempfile
    import numpy as np
    import yaml
    from nmd3.core.config import DEFAULT_CONFIG, load_config
    from nmd3.tasks.shop_summon import SummonFreeTask
    from nmd3.tasks.duel_arena import ArenaDailyTask

    # 1. Mystery Shop free_refresh removed from defaults, yet legacy YAML with free_refresh still loads cleanly
    assert "free_refresh" not in DEFAULT_CONFIG["daily"]["mystery_shop"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "legacy.yaml"
        p.write_text(yaml.safe_dump({"daily": {"mystery_shop": {"free_refresh": True, "jade_refresh_count": 2}}}), encoding="utf-8")
        loaded = load_config(p)
        assert loaded["daily"]["mystery_shop"]["jade_refresh_count"] == 2

    # 2. Silver Armory silver-key draining + 10-pull + 4000/8000 Ninbi + free_only & gold-banner fail-closed guards
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _SilverVision:
        def __init__(self, banner_txt: str, start_free: bool, start_keys: int, start_ninbi_stage: int = 0):
            self.banner_txt = banner_txt
            self.has_free = start_free
            self.keys = start_keys
            self.ninbi_stage = start_ninbi_stage  # 0->4000, 1->8000, 2->16000

        def has_paid_currency(self, img, roi=None, is_price_strip=False):
            return False

        def has_text(self, img, kws, roi=None):
            # Used by _dismiss_summon_result to verify back on summon screen
            return True

        def read_text_concat(self, img, roi=None):
            if roi == (520, 60, 1275, 580):
                return self.banner_txt
            if roi == (605, 610, 945, 702):
                if self.has_free:
                    return "每日首次免费 召唤一次"
                if self.keys > 0:
                    return f"乎{self.keys}/1召唤一次"
                prices = ["4000 召唤一次", "8000 召唤一次", "16000 召唤一次"]
                return prices[min(self.ninbi_stage, len(prices) - 1)]
            if roi == (955, 610, 1265, 702):
                if self.keys >= 10:
                    return f"{self.keys}/10召唤十次"
                return "40000 召唤十次"
            return ""

    class _SilverNav:
        def __init__(self, vision: _SilverVision):
            self.vision = vision
            self.taps = []

        def capture(self, check_drift=True):
            return blank

        def tap(self, x, y, wait=0.0, check_drift=True):
            self.taps.append((x, y))
            v = self.vision
            if x == 1110 and y == 655 and v.keys >= 10:
                v.keys -= 10
            elif x == 775 and y == 655:
                if v.has_free:
                    v.has_free = False
                elif v.keys > 0:
                    v.keys -= 1
                else:
                    v.ninbi_stage += 1

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
            return False

    # Case 2a: free_4000_8000 with 12 silver keys -> free, 10-pull(12->2), 1-pull(2->1), 1-pull(1->0), 4000, 8000, stops at 16000!
    cfg_full = copy.deepcopy(DEFAULT_CONFIG)
    cfg_full["daily"]["daily_silver_key_policy"] = "free_4000_8000"
    v_full = _SilverVision("白银武库 每次召唤必得 送铁锤", start_free=True, start_keys=12)
    nav_full = _SilverNav(v_full)
    done_full = SummonFreeTask(nav_full, cfg_full)._try_silver_daily_draws(initial_img=blank)
    assert done_full == ["白银免费抽", "清银钥匙×12", "白银4000忍币抽", "白银8000忍币抽"], f"Unexpected silver draws: {done_full}"
    assert v_full.keys == 0 and v_full.ninbi_stage == 2
    assert (1110, 655) in nav_full.taps, "Expected 10-pull tap when holding >=10 silver keys!"

    # Case 2b: free_only MUST draw free ONLY and NEVER spend silver keys!
    cfg_free = copy.deepcopy(DEFAULT_CONFIG)
    cfg_free["daily"]["daily_silver_key_policy"] = "free_only"
    v_free = _SilverVision("白银武库 送铁锤", start_free=True, start_keys=3)
    done_free = SummonFreeTask(_SilverNav(v_free), cfg_free)._try_silver_daily_draws(initial_img=blank)
    assert done_free == ["白银免费抽"] and v_free.keys == 3, f"free_only touched keys: {done_free}, keys={v_free.keys}"

    # Case 2c: Fail-closed banner guard: NEVER touch keys if accidentally on 金钥宝库!
    v_gold = _SilverVision("金钥宝库 咒印炼化 送水锤", start_free=False, start_keys=5)
    done_gold = SummonFreeTask(_SilverNav(v_gold), cfg_full)._try_silver_daily_draws(initial_img=blank)
    assert done_gold == [] and v_gold.keys == 5, f"Fail-closed gold-key guard failed: {done_gold}, keys={v_gold.keys}"

    # 3. Arena daily rank reward orange bar detection (any row, OCR-garble-proof, rejects countdown/claimed)
    class _BarVision:
        def __init__(self, band_txt: str):
            self.band_txt = band_txt

        def read_text_concat(self, img, roi=None):
            return self.band_txt

        def find_all_text(self, img, kws, roi=None):
            return []

    # Paint bright orange bar at TOP row (y=230..282, x=145..875) — outside old y=390..480!
    arena_img = np.full((720, 1280, 3), (120, 100, 80), dtype=np.uint8)
    arena_img[230:282, 145:875] = (30, 168, 245)  # BGR orange-gold (HSV H≈19, S≈224, V≈245)
    xy_top = ArenaDailyTask.find_daily_rank_reward_bar(arena_img, _BarVision("当前排名奖励 以生点击葫脚"))
    assert xy_top is not None and 240 <= xy_top[1] <= 270, f"Failed to detect top orange bar: {xy_top}"
    # Countdown / claimed text MUST reject
    assert ArenaDailyTask.find_daily_rank_reward_bar(arena_img, _BarVision("当前排名奖励 距离领取还有 5小时10分")) is None
    assert ArenaDailyTask.find_daily_rank_reward_bar(arena_img, _BarVision("当前排名奖励 已领取")) is None
    # Non-orange screen MUST return None
    plain_arena = np.full((720, 1280, 3), (130, 110, 90), dtype=np.uint8)
    assert ArenaDailyTask.find_daily_rank_reward_bar(plain_arena, _BarVision("当前排名奖励")) is None

    # 4. Boss Lady Quiz glowing chest detection & claiming even when answered==0
    quiz_img = np.full((720, 1280, 3), (60, 75, 95), dtype=np.uint8)
    # Paint bright golden-white aura on Chest #2 ONLY (x=945..1075, y=555..655)
    quiz_img[555:655, 945:1075] = (140, 235, 255)  # BGR warm golden glow (HSV H≈26, S≈115, V≈255)
    glowing = ArenaDailyTask.find_glowing_quiz_chests(quiz_img)
    assert len(glowing) == 1 and glowing[0][0] == 2, f"Expected only chest #2 glowing, got {glowing}"

    class _QuizChestVision:
        def has_text(self, img, kws, roi=None):
            return True

        def read_text_concat(self, img, roi=None):
            return "今天的问题已经全部答完了，记得明天再来哦！"

        def find_text(self, img, kws, roi=None, exact=False):
            return None

    class _QuizChestNav:
        def __init__(self, img_glow, img_clear):
            self.vision = _QuizChestVision()
            self.img_glow = img_glow
            self.img_clear = img_clear
            self.claimed = False
            self.taps = []

        def tap(self, x, y, wait=0.0, check_drift=True):
            self.taps.append((x, y))
            if 950 <= x <= 1070 and 590 <= y <= 670:
                self.claimed = True

        def capture(self, check_drift=True):
            return self.img_clear if self.claimed else self.img_glow

        def dismiss_reward_popups(self, n=2):
            pass

        def detect_page(self, img):
            return "arena"

        def wait_stable(self, timeout=2.0, interval=0.3):
            return self.img_clear

    clear_quiz_img = np.full((720, 1280, 3), (60, 75, 95), dtype=np.uint8)
    q_nav = _QuizChestNav(quiz_img, clear_quiz_img)
    q_msg, q_ok = ArenaDailyTask(q_nav, DEFAULT_CONFIG)._do_boss_lady_quiz()
    assert q_ok is True and q_nav.claimed is True and "领累计宝箱x1" in q_msg, f"Quiz chest claim failed: {(q_msg, q_ok, q_nav.taps)}"
    # Verify it NEVER tapped already-opened Chest #1 (x≈839) or locked Chest #3 (x≈1187)!
    assert not any(800 <= tx <= 880 and 600 <= ty <= 670 for tx, ty in q_nav.taps), f"Should NOT tap non-glowing chest #1: {q_nav.taps}"


def test_combat_escape_rank_offpage_and_repeat_signin_fixes():
    """Regressions from 2026-12-16 15:01-15:16 live run log:
    1) return_home() escapes active 60fps combat (HUD buttons + scrolling frames where screen_diff >= 1.5!)
       by tapping Pause (1242,34) -> combat_pause -> combat_confirm_exit -> Home, never getting trapped!
    2) RankPrestigeTask NEVER reads daily quests off-page (fixes '剩余未完每日任务: 9513') when re-entering Rank fails.
    3) DailySignInTask ignores tooltip 'x3' when reading cumulative sign-in count, dismisses tooltip on tomorrow's card,
       and cleanly reports '今日已签到' instead of false PARTIAL (15->3).
    """
    import numpy as np
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import TextBox
    from nmd3.tasks.basic_daily import DailySignInTask, RankPrestigeTask

    # 1. Active combat HUD escape during return_home() (even with changing frames every step!)
    def _make_combat_frame(seed_val: int):
        img = np.full((720, 1280, 3), (seed_val % 180, 90, 60), dtype=np.uint8)
        # Paint white Jump & Flip buttons at bottom-left & bottom-right
        img[610:660, 160:210] = (250, 250, 250)
        img[610:660, 1070:1120] = (250, 250, 250)
        return img

    plain_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)

    class _CombatEscapeAdb:
        def __init__(self):
            self.state = "combat"
            self.frame_seq = 0
            self.taps = []
            self.keys = []
            self.action_delay_ms = 0

        def is_game_foreground(self):
            return True

        def screencap(self):
            self.frame_seq += 1
            if self.state == "combat":
                return _make_combat_frame(self.frame_seq * 47)
            return plain_frame

        def screencap_fast(self):
            return self.screencap()

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))
            if self.state == "combat" and x == 1242 and y == 34:
                self.state = "pause"
            elif self.state == "pause" and x < 450:
                self.state = "confirm"
            elif self.state == "confirm" and x > 500:
                self.state = "home"

        def keyevent(self, code):
            self.keys.append(code)
            if self.state == "combat" and code == 4:
                self.state = "pause"

    class _CombatEscapeVision:
        def __init__(self, adb):
            self.adb = adb

        def match_template(self, img, name, roi=None, threshold=0.8):
            if self.adb.state == "home" and name in ("home_shop", "home_summon", "home_mail"):
                return (600, 650, 0.95)
            return None

        def mean_brightness(self, img, roi=None):
            return 120.0

        def screen_diff(self, a, b, roi=None):
            return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())

        def ocr(self, img, roi=None, min_score=0.45):
            st = self.adb.state
            if st == "pause":
                return [TextBox("回到游戏 主界面 重新开始", 0.95, 220, 100, 900, 360)]
            if st == "confirm":
                return [TextBox("确定返回主界面 取消 确定", 0.95, 360, 260, 900, 560)]
            return []

        def ocr_multi_roi(self, img, rois, min_score=0.45):
            return self.ocr(img)

        def read_text_concat(self, img, roi=None):
            return " ".join(b.text for b in self.ocr(img))

        def read_text_zones(self, img, rois, min_score=0.45):
            return self.read_text_concat(img)

        def find_text(self, img, kws, roi=None, exact=False, min_score=0.45):
            st = self.adb.state
            if st == "pause" and any(k in ("主界面", "退出") for k in kws):
                return TextBox("主界面", 0.95, 220, 90, 320, 130)
            if st == "confirm" and "确定" in kws:
                return TextBox("确定", 0.95, 760, 500, 860, 560)
            return None

    esc_adb = _CombatEscapeAdb()
    esc_nav = GameNavigator(adb=esc_adb, vision=_CombatEscapeVision(esc_adb), cfg=DEFAULT_CONFIG)
    esc_nav.sleep = lambda s: None
    assert esc_nav.return_home(max_steps=8) is True, f"Failed to escape active combat! state={esc_adb.state}, taps={esc_adb.taps}"
    assert (1242, 34) in esc_adb.taps, f"Expected Pause tap (1242,34), got {esc_adb.taps}"

    # 2. RankPrestigeTask MUST NOT read stray numbers ('9513') off-page when _open_next_rank_page() fails
    class _RankOffPageVision:
        def __init__(self):
            self.on_rank = True

        def read_text_concat(self, img, roi=None):
            if self.on_rank:
                return "竞技场跑酷1次 前往"
            return "9513"

        def find_text(self, img, kws, roi=None, exact=False):
            return TextBox("主线任务", 0.95, 620, 460, 720, 490) if self.on_rank else None

        def find_all_text(self, img, kws, roi=None):
            return []

        def has_red_dot(self, img, roi=None):
            return False

    class _RankOffPageNav:
        def __init__(self):
            self.vision = _RankOffPageVision()
            self.returned_home = False

        def capture(self, check_drift=True):
            return plain_frame

        def return_home(self):
            self.returned_home = True
            return True

    r_nav = _RankOffPageNav()
    r_task = RankPrestigeTask(r_nav, DEFAULT_CONFIG)
    open_calls = {"n": 0}

    def _fake_open_rank():
        open_calls["n"] += 1
        if open_calls["n"] == 1:
            return True
        r_nav.vision.on_rank = False
        return False

    r_task._open_next_rank_page = _fake_open_rank
    r_task._do_arena_run_from_rank = lambda xy, q: "timeout"
    r_res = r_task.run()
    assert r_res.status == "partial"
    assert "9513" not in r_res.summary, f"Hallucinated off-page text in summary: {r_res.summary}"
    assert "未能返回忍阶页复核每日任务" in r_res.summary and r_nav.returned_home is True

    # 3. DailySignInTask ignores tooltip 'x3' and cleanly confirms already-signed-today after dismissing tooltip
    class _SignInVision:
        def __init__(self):
            self.tooltip_open = False

        def read_text_concat(self, img, roi=None):
            if roi == (540, 215, 930, 280):
                return "属性石 x3" if self.tooltip_open else "本月累计签到 15 次"
            return ""

        def find_text(self, img, kws, roi=None, exact=False):
            if "第16天" in (kws if isinstance(kws, list) else [kws]):
                return TextBox("第16天", 0.95, 320, 520, 390, 560)
            return None

    class _SignInNav:
        def __init__(self):
            self.vision = _SignInVision()

        def goto_home_entry(self, entry, wait=1.0, expected_pages=None):
            return True

        def capture(self, handle_interrupts=True, check_drift=True):
            return plain_frame

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
            return False

        def tap(self, x, y, wait=0.0, check_drift=True):
            if 300 <= x <= 420 and y >= 500:
                self.vision.tooltip_open = True  # Tomorrow's card pops item preview tooltip over header!
            elif x == 120 and y == 420:
                self.vision.tooltip_open = False  # Dismisses tooltip!

        def dismiss_reward_popups(self, n=3):
            pass

        def clear_expected_pages(self):
            pass

        def return_home(self, max_steps=10):
            return True

        def detect_page(self, img):
            return "activity"

    s_nav = _SignInNav()
    s_task = DailySignInTask(s_nav, DEFAULT_CONFIG)
    # Unit check: '属性石 x3' MUST NOT parse as 3 days!
    s_nav.vision.tooltip_open = True
    assert s_task._read_signin_count(plain_frame) == -1
    s_nav.vision.tooltip_open = False
    assert s_task._read_signin_count(plain_frame) == 15
    s_res = s_task.run()
    assert s_res.status == "partial" and "未核验" in s_res.summary, f"Unexpected sign-in result: {s_res}"

    # 4. Arena run_until_settled(max_seconds=0): NEVER times out or taps Pause (1242,34); finishes ONLY on death/settlement!
    from nmd3.tasks.base import CombatAdapter

    class _EndlessArenaAdb:
        def __init__(self):
            self.step = 0
            self.taps = []

        def screencap_fast(self):
            self.step += 1
            return _make_combat_frame(self.step * 31) if self.step <= 3 else plain_frame

        def screencap(self):
            return plain_frame

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))

    class _EndlessArenaVision:
        def __init__(self, adb):
            self.adb = adb

        def read_text_concat(self, img, roi=None):
            return "本局获得宝箱 确定" if 3 < self.adb.step < 6 else ""  # 确认后结算层消失

        def read_text_zones(self, img, rois):
            return self.read_text_concat(img)

        def match_template(self, img, name, roi=None, threshold=0.75):
            return None

    class _EndlessArenaNav:
        def __init__(self):
            self.adb = _EndlessArenaAdb()
            self.vision = _EndlessArenaVision(self.adb)
            self._expected_pages = {"arena"}
            self.taps = []

        def check_control(self):
            pass

        def sleep(self, s):
            pass

        def clear_expected_pages(self):
            pass

        def set_expected_pages(self, p):
            pass

        def save_shot(self, img, name):
            pass

        def detect_page(self, img):
            return "arena" if self.adb.step >= 6 else "unknown"

        def tap(self, x, y, wait=0.0, check_drift=True):
            self.taps.append((x, y))
            self.adb.step += 1

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
            self.adb.step += 1
            return True

    ea_nav = _EndlessArenaNav()
    assert CombatAdapter(ea_nav).run_until_settled(mode="auto", max_seconds=0, is_arena=True, label="测试竞技场") is True
    assert (1242, 34) not in ea_nav.taps and (1242, 34) not in ea_nav.adb.taps, "Unlimited Arena MUST NEVER pause-quit!"


def test_bp_exit_rank_green_return_claim_and_home_gate():
    """Regressions from 2026-12-16 16:17-16:24 live run log:
    1) return_home() exits Battle Pass 试炼奖励 (containing permanent bottom-left '大奖预览') via (55, 52)
       in 1 tap and NEVER loops (180, 670); stagnation breaker overrides stuck page handlers and stops
       probing as soon as Home is reached (never bouncing onto Home Settings at (1235, 45)).
    2) BattlePassTask NEVER clicks dimmed '一键领取' when red_badge=False, and DOES click when a red badge exists.
    3) RankPrestigeTask.find_green_completed_quest_rows() ignores yellow cards + left green progress bars,
       detects bright-green completed cards in the right column even when OCR misses text, and claims them
       immediately on first entry without leaving/re-entering Rank.
    4) RankPrestigeTask records non-Arena daily quests (e.g. '完成1次悬赏令') into nav._pending_rank_quests,
       and DailyRunner automatically runs claim_only_return_pass() after Bounty finishes to claim & upgrade status.
    5) BaseTask.execute() post-module Home gate catches off-Home exit and downgrades [ok] -> [partial];
       DailyRunner cascade circuit breaker stops remaining modules cleanly when stuck off-Home.
    """
    import copy
    import tempfile
    from pathlib import Path
    import numpy as np
    import nmd3.core.runner as runner_mod
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import TextBox
    from nmd3.tasks.base import BaseTask, TaskResult
    from nmd3.tasks.basic_daily import BattlePassTask, RankPrestigeTask

    plain = np.full((720, 1280, 3), 40, dtype=np.uint8)

    # 1. Battle Pass return_home() MUST exit via (55, 52) even with '大奖预览' on screen
    class _BpExitAdb:
        def __init__(self, trap_mode: bool = False):
            self.state = "battlepass"
            self.trap_mode = trap_mode
            self.taps = []
            self.action_delay_ms = 0

        def is_game_foreground(self):
            return True

        def screencap(self):
            return plain

        def screencap_fast(self):
            return plain

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))
            if not self.trap_mode and x == 55 and y == 52:
                self.state = "home"
            elif self.trap_mode and x == 60 and y == 52:
                self.state = "home"

        def keyevent(self, code):
            pass

    class _BpExitVision:
        def __init__(self, adb, text="试炼奖励 大奖预览 一键领取 进阶战令"):
            self.adb = adb
            self.text = text

        def match_template(self, img, name, roi=None, threshold=0.8):
            if self.adb.state == "home" and name in ("home_shop", "home_summon", "home_mail"):
                return (600, 650, 0.95)
            return None

        def mean_brightness(self, img, roi=None):
            return 120.0

        def screen_diff(self, a, b, roi=None):
            return 0.0

        def ocr(self, img, roi=None, min_score=0.45):
            if self.adb.state == "battlepass":
                return [TextBox(self.text, 0.95, 100, 80, 900, 640)]
            return []

        def read_text_concat(self, img, roi=None):
            return self.text if self.adb.state == "battlepass" else ""

        def read_text_zones(self, img, rois, min_score=0.45):
            return self.read_text_concat(img)

        def find_text(self, img, kws, roi=None, exact=False, min_score=0.45):
            return None

    bp_adb = _BpExitAdb(trap_mode=False)
    bp_nav = GameNavigator(adb=bp_adb, vision=_BpExitVision(bp_adb), cfg=DEFAULT_CONFIG)
    bp_nav.sleep = lambda s: None
    assert bp_nav.return_home(max_steps=6) is True
    assert bp_adb.taps == [(55, 52)], f"Battle Pass must exit in 1 tap at (55,52), got {bp_adb.taps}"

    # 1b. Stagnation breaker overrides a stuck per-page handler (e.g. persistent promo modal) AND stops once Home!
    stuck_adb = _BpExitAdb(trap_mode=True)
    stuck_nav = GameNavigator(
        adb=stuck_adb,
        vision=_BpExitVision(stuck_adb, text="试炼奖励 进阶黄金战令 ¥45 购买"),
        cfg=DEFAULT_CONFIG,
    )
    stuck_nav.sleep = lambda s: None
    assert stuck_nav.return_home(max_steps=6) is True
    assert (60, 52) in stuck_adb.taps, f"Stagnation breaker must fire (60,52), got {stuck_adb.taps}"
    assert (1235, 45) not in stuck_adb.taps, f"Must NOT tap Home Settings (1235,45) after reaching Home: {stuck_adb.taps}"

    # 2. BattlePassTask MUST NOT tap dimmed '一键领取' when has_red_dot is False; MUST tap when red badge exists
    class _BpTaskVision:
        def __init__(self, has_dot: bool):
            self.has_dot = has_dot
            self.page = "daily"

        def read_text_concat(self, img, roi=None):
            if roi == (520,45,1265,135) or roi == (1040,45,1265,135):
                return "试炼奖励 月度试炼 每日试炼"
            if self.page=="daily" and roi in ((330,580,520,695),(315,575,585,705)):
                return "今日试炼进度 65"
            if roi==(260,20,1040,205):return ""
            if self.page=="monthly":return "可获得试炼点数 已完成试炼"
            if self.page=="reward":return "试炼奖励 大奖预览 一键领取 进阶战令"
            return "每日试炼"

        def read_text_zones(self, img, rois):
            return self.read_text_concat(img)

        def has_text(self, img, kws, roi=None):
            t=self.read_text_concat(img,roi)
            return any(k in t for k in kws)

        def find_all_text(self, img, kws, roi=None):
            return []

        def find_text(self, img, kws, roi=None, exact=False):
            for title,x in (("试炼奖励",695),("月度试炼",925),("每日试炼",1150)):
                if title in kws:return TextBox(title,.99,x-40,70,x+40,110)
            if "一键领取" in kws and self.page=="reward":
                return TextBox("一键领取", 0.99, 595, 640, 690, 674)
            return None

        def has_red_dot(self, img, roi=None, min_pixels=25):
            return self.has_dot and self.page=="reward"

    class _BpTaskNav:
        def __init__(self, has_dot: bool):
            self.vision = _BpTaskVision(has_dot)
            self.taps = []

        def goto_home_entry(self, entry, wait=1.0, expected_pages=None):
            return True

        def capture(self, handle_interrupts=True, check_drift=True):
            return plain

        def tap(self, x, y, wait=0.0, check_drift=True):
            self.taps.append((x, y))
            if y<130:
                self.vision.page="reward" if x<800 else "monthly" if x<1040 else "daily"

        def dismiss_reward_popups(self, n=2):
            pass

        def return_home(self):
            return True

    # 2a. Dimmed 一键领取 (no red badge) -> skip cleanly
    bp_nav_no_dot = _BpTaskNav(has_dot=False)
    bp_task_no_dot = BattlePassTask(bp_nav_no_dot, DEFAULT_CONFIG)
    bp_task_no_dot._is_bp_chest_claimed = lambda img, cx: True
    bp_res_no = bp_task_no_dot.run()
    assert bp_res_no.status == "ok"
    assert "已一键领取试炼奖励" not in bp_res_no.summary, f"False claim logged: {bp_res_no.summary}"
    assert "今日试炼进度: 今日试炼进度" not in bp_res_no.summary, f"Duplicate prefix: {bp_res_no.summary}"
    assert not any(590 <= x <= 700 and 635 <= y <= 680 for x, y in bp_nav_no_dot.taps), f"Tapped dimmed button: {bp_nav_no_dot.taps}"

    # 2b. Red badge present -> tap; persistent badge is NOT a verified claim.
    bp_nav_dot = _BpTaskNav(has_dot=True)
    bp_task_dot = BattlePassTask(bp_nav_dot, DEFAULT_CONFIG)
    bp_task_dot._is_bp_chest_claimed = lambda img, cx: True
    bp_res_yes = bp_task_dot.run()
    assert bp_res_yes.status == "partial" and "未核验" in bp_res_yes.summary
    assert any(590 <= x <= 700 and 635 <= y <= 680 for x, y in bp_nav_dot.taps)
    # A real post-click badge disappearance verifies the one-click reward.
    bp_nav_verified = _BpTaskNav(has_dot=True)
    oldtap=bp_nav_verified.tap
    def verified_tap(x,y,**kwargs):
        oldtap(x,y,**kwargs)
        if 590<=x<=700 and 635<=y<=680:bp_nav_verified.vision.has_dot=False
    bp_nav_verified.tap=verified_tap
    bp_task_verified=BattlePassTask(bp_nav_verified,DEFAULT_CONFIG)
    bp_task_verified._is_bp_chest_claimed=lambda img,cx:True
    verified_res=bp_task_verified.run()
    assert verified_res.status=="ok" and "已一键领取试炼奖励" in verified_res.summary

    # 3. RankPrestigeTask.find_green_completed_quest_rows() + immediate first-entry claim (zero re-entry!)
    rank_img = np.full((720, 1280, 3), (60, 40, 25), dtype=np.uint8)
    # Uncompleted yellow main card (BGR yellow = (110, 220, 250)) + green progress bar ONLY on left x=630..1000
    rank_img[360:435, 620:1225] = (110, 220, 250)
    rank_img[415:428, 630:980] = (50, 230, 120)
    # Uncompleted blue daily card (BGR blue = (230, 160, 70))
    rank_img[444:518, 620:1225] = (230, 160, 70)
    assert RankPrestigeTask.find_green_completed_quest_rows(rank_img) == [], "Yellow/blue cards must NOT trigger green detector!"

    # Paint a bright-green completed quest card at y=276..352 (BGR green = (70, 225, 110)) with dark text line across middle
    rank_img[276:352, 620:1225] = (70, 225, 110)
    rank_img[308:316, 1080:1215] = (25, 45, 25)  # simulated text line inside card
    green_ys = RankPrestigeTask.find_green_completed_quest_rows(rank_img)
    assert len(green_ys) == 1 and 305 <= green_ys[0] <= 322, f"Expected 1 green card near y=314, got {green_ys}"

    class _GreenFirstEntryVision:
        def __init__(self):
            self.claimed_green = False

        def find_all_text(self, img, kws, roi=None):
            # Simulate RapidOCR dropping low-contrast text on the green card!
            return []

        def read_text_concat(self, img, roi=None):
            if roi == (1050, 185, 1245, 232):
                return "1435/1450"
            if roi == (600, 215, 1245, 560):
                return "每日任务已完成" if self.claimed_green else "每日任务"
            return ""

        def has_red_dot(self, img, roi=None):
            return False

        def find_text(self, img, kws, roi=None, exact=False):
            return None

    class _GreenFirstEntryNav:
        def __init__(self):
            self.vision = _GreenFirstEntryVision()
            self.taps = []
            self.open_count = 0

        def capture(self, check_drift=True):
            return plain if self.vision.claimed_green else rank_img

        def tap(self, x, y, wait=0.0, check_drift=True):
            self.taps.append((x, y))
            if 1070 <= x <= 1230 and 276 <= y <= 352:
                self.vision.claimed_green = True

        def dismiss_reward_popups(self, n=2):
            pass

        def return_home(self):
            return True

    g_nav = _GreenFirstEntryNav()
    g_task = RankPrestigeTask(g_nav, DEFAULT_CONFIG)
    def _count_open():
        g_nav.open_count += 1
        return True
    g_task._open_next_rank_page = _count_open
    g_task._rank_weekly_ok=True
    g_task._rank_weekly_summary="忍阶每周道具本周已核验领取"
    g_res = g_task.run()
    assert g_res.status == "ok" and "领取忍阶声望/宝箱 1 项" in g_res.summary, f"Expected green card claimed on 1st entry: {g_res}"
    assert g_nav.open_count == 1, f"Must NOT exit & re-enter Rank when claiming in-place! open_count={g_nav.open_count}"

    # 4. DailyRunner automatic return-to-Rank claim pass + BaseTask.execute() Home gate + cascade circuit breaker
    state = {"bounty_done": False, "return_claim_called": False}

    class _MockRankRecordTask(RankPrestigeTask):
        def is_enabled(self) -> bool:
            return True

        def run(self) -> TaskResult:
            setattr(self.nav, "_pending_rank_quests", ["完成1次悬赏令"])
            return TaskResult(self.display_name, "partial", "剩余未完每日任务(已登记后续回领): 完成1次悬赏令")

    class _MockBountyCompleter(BaseTask):
        task_id = "bounty_daily"
        display_name = "模拟悬赏"

        def is_enabled(self) -> bool:
            return True

        def run(self) -> TaskResult:
            state["bounty_done"] = True
            return TaskResult(self.display_name, "ok", "悬赏完成")

    orig_classes = list(runner_mod.TASK_CLASSES)
    orig_return_pass = RankPrestigeTask.claim_only_return_pass
    try:
        def _mock_return_pass(self):
            assert state["bounty_done"] is True, "Return-claim must run AFTER Bounty!"
            state["return_claim_called"] = True
            setattr(self.nav, "_pending_rank_quests", [])
            return 1, []

        RankPrestigeTask.claim_only_return_pass = _mock_return_pass
        runner_mod.TASK_CLASSES[:] = [_MockRankRecordTask, _MockBountyCompleter]
        with tempfile.TemporaryDirectory() as td:
            r_cfg = copy.deepcopy(DEFAULT_CONFIG)
            r_cfg["logging"]["log_dir"] = td
            r_cfg["clan"]["clan_war"] = False  # Isolate Rank return-claim test from real Sat/Sun 20:00 clock!
            dr = runner_mod.DailyRunner(r_cfg, Path(td))
            dr.prepare = lambda: None
            dr.adb.close_shell = lambda: None
            dr.nav.return_home = lambda max_steps=10: True
            dr.nav.capture = lambda **kw: plain
            dr.nav.is_home = lambda _im=None: True
            dr.vision.read_home_resources = lambda _im: {}
            res_list = dr.run_once(mode_label="忍阶回领测试")
            assert state["return_claim_called"] is True, "DailyRunner must auto-run Rank return-claim pass!"
            assert res_list[0].status == "ok" and "后续回领忍阶声望/宝箱 1 项" in res_list[0].summary, f"Rank result not upgraded: {res_list[0]}"

        # 5. BaseTask.execute() post-module Home gate + DailyRunner cascade circuit breaker
        ran_after_stuck = []

        class _MockStuckTask(BaseTask):
            task_id = "mock_stuck"
            display_name = "模拟卡死模块"

            def is_enabled(self) -> bool:
                return True

            def run(self) -> TaskResult:
                # Falsely claims 'ok' while still trapped off-Home!
                return TaskResult(self.display_name, "ok", "已点击领取")

        class _MockNextTask(BaseTask):
            task_id = "mock_next"
            display_name = "模拟后续模块"

            def is_enabled(self) -> bool:
                return True

            def run(self) -> TaskResult:
                ran_after_stuck.append(True)
                return TaskResult(self.display_name, "ok", "不应执行")

        runner_mod.TASK_CLASSES[:] = [_MockStuckTask, _MockNextTask]
        with tempfile.TemporaryDirectory() as td2:
            r_cfg2 = copy.deepcopy(DEFAULT_CONFIG)
            r_cfg2["logging"]["log_dir"] = td2
            r_cfg2["clan"]["clan_war"] = False  # Isolate circuit-breaker test from real Sat/Sun 20:00 clock!
            dr2 = runner_mod.DailyRunner(r_cfg2, Path(td2))
            dr2.prepare = lambda: None
            dr2.adb.close_shell = lambda: None
            dr2.adb.ensure_connected = lambda: None
            dr2.adb.is_game_foreground = lambda: True
            dr2.nav.return_home = lambda max_steps=10: False  # Trapped off-Home!
            dr2.nav.capture = lambda **kw: plain
            dr2.nav.is_home = lambda _im=None: False
            dr2.vision.read_home_resources = lambda _im: {}
            res_list2 = dr2.run_once(mode_label="卡死熔断测试")
            assert len(res_list2) == 1, f"Circuit breaker must stop before launching next module! got {res_list2}"
            assert res_list2[0].status == "partial", f"Post-module gate must downgrade stuck [ok] -> [partial]: {res_list2[0]}"
            assert "收尾未能返回主界面" in res_list2[0].summary
            assert ran_after_stuck == [], "Subsequent module MUST NOT run when previous module failed to exit back to Home!"
    finally:
        runner_mod.TASK_CLASSES[:] = orig_classes
        RankPrestigeTask.claim_only_return_pass = orig_return_pass


def test_pouch_no_clickthrough_to_send_and_cabin_no_rank_bounce():
    """Regressions from 2026-12-16 17:02-17:06 live run:
    1) RedDotSweepTask._claim_visible_pouches_once() MUST pass check_drift=False when closing '恭喜获得'
       so _pre_action_drift_guard() -> handle_global_popups() NEVER closes '恭喜获得' first and leaks the tap
       straight through onto Private Chat's '发送' button (x=606..668, y=667..701)!
       Also plain '确定' in friend chat text MUST NOT trigger any tap near '发送'.
    2) GameNavigator.return_home() exiting 'cabin' uses unscaled 2.5s wait AND a <4ms pre-tap _is_home_fast()
       check right before any top-left back tap so slow-unloading Cabin NEVER double-taps Home's 绝忍/忍阶 icon (55,65)!
    """
    import numpy as np
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import TextBox
    from nmd3.tasks.basic_daily import RedDotSweepTask

    plain = np.full((720, 1280, 3), 40, dtype=np.uint8)
    # Chat frame with 1 golden pouch painted at x=510..575, y=500..555 (HSV H~20, S~200, V~220 -> BGR (40, 160, 220))
    chat_with_pouch = plain.copy()
    chat_with_pouch[500:555, 510:575] = (40, 160, 220)

    # 1. Private Chat pouch claim MUST NOT click through onto Chat '发送'
    class _PouchAdb:
        def __init__(self):
            self.state = "chat_pouch"  # chat_pouch -> reward_popup -> chat_empty
            self.taps = []
            self.action_delay_ms = 0

        def is_game_foreground(self):
            return True

        def screencap(self):
            return chat_with_pouch if self.state == "chat_pouch" else plain

        def screencap_fast(self):
            return self.screencap()

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((self.state, x, y))
            if self.state == "chat_pouch" and 485 <= x <= 605 and 480 <= y <= 575:
                self.state = "reward_popup"
            elif self.state == "reward_popup" and 580 <= x <= 700 and 600 <= y <= 690:
                self.state = "chat_empty"

    class _PouchVision:
        def __init__(self, adb):
            self.adb = adb

        def match_template(self, img, name, roi=None, threshold=0.75):
            if name == "btn_confirm_yellow" and self.adb.state == "reward_popup":
                return (640, 646, 0.96)
            return None

        def mean_brightness(self, img, roi=None):
            return 120.0

        def screen_diff(self, a, b, roi=None):
            return 25.0  # force _pre_action_drift_guard to run handle_global_popups if check_drift=True!

        def ocr(self, img, roi=None, min_score=0.45):
            if self.adb.state == "reward_popup":
                return [TextBox("恭喜获得 确定", 0.96, 540, 100, 740, 660)]
            return [TextBox("私聊 发送 家族", 0.96, 60, 20, 660, 700)]

        def read_text_concat(self, img, roi=None):
            if self.adb.state == "reward_popup":
                return "恭喜获得 确定"
            return "私聊 发送 确定好了"  # friend chat contains '确定' — must NOT false-trigger!

        def read_text_zones(self, img, rois, min_score=0.45):
            return self.read_text_concat(img)

        def find_text(self, img, kws, roi=None, exact=False, min_score=0.45):
            return None

    p_adb = _PouchAdb()
    p_nav = GameNavigator(adb=p_adb, vision=_PouchVision(p_adb), cfg=DEFAULT_CONFIG)
    p_nav.sleep = lambda s: None
    p_nav.set_expected_pages({"chat"})
    rd_task = RedDotSweepTask(p_nav, DEFAULT_CONFIG)
    claimed, hit_cap, had_fail = rd_task._claim_visible_pouches_once()
    assert claimed == 1 and not hit_cap and not had_fail, f"Unexpected pouch claim result: {(claimed, hit_cap, had_fail)}"
    # Verify ZERO taps landed while state == 'chat_empty' (would have hit Chat '发送' button!)
    chat_empty_taps = [(x, y) for st, x, y in p_adb.taps if st == "chat_empty"]
    assert chat_empty_taps == [], f"Clicked through onto Private Chat after closing reward popup! taps={p_adb.taps}"

    # 2. Cabin exit MUST NOT double-tap (66, 52) onto Home's 绝忍/忍阶 icon when Cabin finishes unloading during OCR!
    class _CabinBounceAdb:
        def __init__(self):
            self.state = "cabin"
            self.taps = []
            self.fast_caps_after_tap = 0
            self.action_delay_ms = 0

        def is_game_foreground(self):
            return True

        def screencap(self):
            return plain

        def screencap_fast(self):
            if len(self.taps) >= 1:
                self.fast_caps_after_tap += 1
                # Simulate Cabin finishing unload to Home right as step 2 prepares to tap (66, 52) again!
                if self.fast_caps_after_tap >= 1:
                    self.state = "home"
            return plain

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((self.state, x, y))
            if self.state == "home" and x <= 100 and y <= 100:
                self.state = "rank"  # Bug would open 忍阶!

    class _CabinBounceVision:
        def __init__(self, adb):
            self.adb = adb
            self.ocr_calls = 0

        def match_template(self, img, name, roi=None, threshold=0.8):
            if self.adb.state == "home" and name in ("home_shop", "home_summon", "home_mail"):
                return (600, 650, 0.96)
            return None

        def mean_brightness(self, img, roi=None):
            return 120.0

        def screen_diff(self, a, b, roi=None):
            return 0.0

        def ocr(self, img, roi=None, min_score=0.45):
            self.ocr_calls += 1
            if self.adb.state == "cabin":
                return [TextBox("小屋商店 管理家具", 0.95, 100, 600, 600, 680)]
            if self.adb.state == "rank":
                return [TextBox("忍阶宝箱 当前忍阶", 0.95, 600, 120, 1100, 260)]
            return []

        def read_text_concat(self, img, roi=None):
            return " ".join(b.text for b in self.ocr(img))

        def read_text_zones(self, img, rois, min_score=0.45):
            return self.read_text_concat(img)

    c_adb = _CabinBounceAdb()
    c_nav = GameNavigator(adb=c_adb, vision=_CabinBounceVision(c_adb), cfg=DEFAULT_CONFIG)
    c_nav.sleep = lambda s: None
    assert c_nav.return_home(max_steps=6) is True
    assert c_adb.taps == [("cabin", 66, 52)], f"Cabin exit must tap (66,52) ONCE and NEVER bounce into Rank! taps={c_adb.taps}"
    assert c_adb.state == "home"


def test_2026_12_17_log_regressions():
    """Regressions from the 2026-12-17 full-daily log + screenshots."""
    from nmd3.tasks.basic_daily import LimitedEventTask
    from nmd3.tasks.duel_arena import ArenaDailyTask
    from nmd3.core.config import DEFAULT_CONFIG
    import copy as _copy

    # 1) Cum-recharge page detection is space-insensitive (修罗之剑 page:
    #    entered, claimed nothing, reported 领取 0 项).
    assert LimitedEventTask._is_cum_recharge_page("活动期间 累计 充值 达到一定额度 可领取 累计充值:6 立即充值")
    assert LimitedEventTask._is_cum_recharge_page("修罗之剑 可领取 立即充值 ¥6 ¥30")
    assert not LimitedEventTask._is_cum_recharge_page("雪临特惠 限时礼包 立即购买")

    # 2) Quiz: same-template questions about a different character must NOT
    #    inherit the bank answer (雷兽·阿力专属 != 苍牙专属=天狗之牙;
    #    SSR武器咒印 != 宝物4个). With no learned record they must fall
    #    through to exploration/elimination, never 题库命中 on the wrong entry.
    t = ArenaDailyTask(None, _copy.deepcopy(DEFAULT_CONFIG))
    t._learned_entries = []
    idx, tag = t._pick_quiz_answer_ex(
        "以下哪个宝物的套装效果是雷兽·阿力专属的？", ["A.苍之神铃", "B.玉狐折扇", "C.天狗之牙"])
    assert not (tag == "题库命中" and idx == 2), (idx, tag)
    idx, tag = t._pick_quiz_answer_ex(
        "一把SSR武器最多装备几个咒印?", ["A.3个", "B.4个", "C.5个"])
    assert not (tag == "题库命中" and idx == 1), (idx, tag)
    # The genuine bank entries still hit.
    idx, tag = t._pick_quiz_answer_ex(
        "以下哪个宝物的套装效果是苍牙专属的？", ["A.苍之神铃", "B.玉狐折扇", "C.天狗之牙"])
    assert (idx, tag) == (2, "题库命中"), (idx, tag)

    # 3) Gift codes: BWIKI transient network failure has ONE shared retry, then defer.
    from nmd3.core import gift_codes as _gc
    calls = {"n": 0}
    def _boom(url, timeout=6.0):
        calls["n"] += 1
        raise _gc.urllib.error.URLError("handshake timed out")
    orig = _gc._http_get_text
    _gc._http_get_text = _boom
    try:
        assert _gc.fetch_bwiki_gift_codes(timeout=6.0) == []
    finally:
        _gc._http_get_text = orig
    assert calls["n"] == 2, calls

    # 4) Quiz feedback (real layout, 2026-12-17 screenshot): wrong pick =
    #    orange-red filled bar + red X; correct option stays beige with only
    #    a green CHECKMARK icon at its left end. That icon alone must be
    #    detected so the correct answer is learned, not just the elimination.
    import numpy as _np
    img = _np.full((720, 1280, 3), (220, 235, 240), dtype=_np.uint8)  # beige bars (BGR)
    img[418:482, 640:1180] = (30, 110, 240)   # option B orange-red fill
    # option C green checkmark: thick diagonal strokes in left icon zone
    for i in range(28):
        img[528 + i:532 + i, 688 + i:692 + i] = (40, 200, 40)
        img[556 - i:560 - i, 716 + i:720 + i] = (40, 200, 40)
    g_idx, r_idx = ArenaDailyTask._detect_feedback_colors(img, num_opts=3)
    assert (g_idx, r_idx) == (2, 1), (g_idx, r_idx, ArenaDailyTask._feedback_color_counts(img, 3))

    # 5) Clan prep-dungeon reward status: complete only when EVERY tier row
    #    is 已领取 (2026-12-17 screenshots: 200/200 + 400/400 both 已领取).
    from nmd3.tasks.clan import ClanDailyTask
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 200/200 已领取 400/400 已领取") == (2, 2, True)
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 200/200 已领取 200/400") == (2, 1, False)
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 0/200 0/400") == (2, 0, False)
    assert ClanDailyTask._parse_prep_reward_status("") == (0, 0, False)
    # 6) Village-trial rice vote: truncated 13->1 must not win.
    from nmd3.tasks.village_trial import VillageTrialTask
    assert VillageTrialTask._vote_rice([1, 13, 13]) == 13
    assert VillageTrialTask._vote_rice([1, 13]) == 13
    assert VillageTrialTask._vote_rice([5, 5, 5]) == 5
    assert VillageTrialTask._vote_rice([]) is None
    # 7) Own-scroll safety: only ordinary S级悬赏令 may be cleared.
    from nmd3.tasks.assembly import BountyDailyTask
    assert BountyDailyTask._is_ordinary_s_card_text("S级悬赏令") is True
    assert BountyDailyTask._is_ordinary_s_card_text("SS级悬赏令") is False
    assert BountyDailyTask._is_ordinary_s_card_text("SS+级悬赏令") is False
    assert BountyDailyTask._is_ordinary_s_card_text("A级悬赏令") is False
    # 8) Route system: templates, roundtrip, replay handoff on boss.
    from nmd3.core.route import Route, RoutePlayer, make_template
    for style in ("no_damage", "speed", "coins"):
        tpl = make_template(style)
        assert tpl.is_template and tpl.actions and tpl.duration > 0
    import tempfile, pathlib as _pl
    with tempfile.TemporaryDirectory() as td:
        fp = _pl.Path(td) / "r.json"
        make_template("speed").save(fp)
        assert Route.load(fp).style == "speed"
    fired = []
    route = make_template("speed")
    player = RoutePlayer(route, tap=lambda x, y: fired.append((x, y)),
                         swipe=lambda *a: None, should_stop=lambda: "boss")
    assert player.play() == "boss" and fired == []
    from nmd3.core.route import detect_map_name, resolve_route
    assert detect_map_name("选择战场 鸦之巢 赤焰地") == "鸦之巢"
    with tempfile.TemporaryDirectory() as td:
        rd = _pl.Path(td) / "routes"; rd.mkdir()
        dflt = make_template("speed"); dflt.is_template = False
        dflt.map_name = "鸦之巢"; dflt.owner = "default"; dflt.difficulty = "危险"
        dflt.save(rd / "3v3_鸦之巢_一速_默认.json")
        mine = make_template("speed"); mine.is_template = False
        mine.map_name = "鸦之巢"; mine.owner = "custom"; mine.difficulty = "危险"
        mine.save(rd / "3v3_鸦之巢_一速_我的.json")
        assert resolve_route("3v3", "鸦之巢", "speed", _pl.Path(td), difficulty="危险").name.endswith("我的.json")
        assert resolve_route("3v3", "赤焰地", "speed", _pl.Path(td)) is None


def test_clan_war_countdown_and_classification():
    from nmd3.tasks.clan import ClanDailyTask

    parse = ClanDailyTask._parse_clan_war_countdown
    assert parse("剩余时间 9分钟38秒") == 578
    assert parse("领取倒计时 2小时40分") == 9600
    assert parse("准备阶段 3分43秒 后结束") == 223
    assert parse("距离下场比赛开始还有 0秒") == 0
    assert parse("查看战报") is None
    assert parse("") is None

    classify = ClanDailyTask._classify_clan_war_text
    f = classify("主将战1 噩梦 石之穴 准备阶段 8秒 后结束 进入战场")
    assert {"list", "preparing"} <= f and "finished" not in f
    f = classify("王牌对战2 正在进行中 进入战场 下方有战场正在进行")
    assert {"list", "running"} <= f
    f = classify("团队战 提交成绩阶段 16秒 后结束")
    assert "settling" in f
    f = classify("终极头目战 敌方胜利 +5 剩余时间 5分钟14秒")
    assert {"list", "finished", "chest_banner"} <= f
    f = classify("云岫听澜 10 本场积分 家族战奖励 领取倒计时 2小时40分")
    assert {"list", "summary"} <= f and "summary_claimed" not in f
    f = classify("本场积分 奖励已领取")
    assert {"summary", "summary_claimed"} <= f
    assert "reward_popup" in classify("胜利奖励 风锤 x1 确定")
    assert "reward_popup" in classify("参与奖励 家族币 x150 确定")
    assert "list" not in classify("家族大厅 在线成员 家族商店")
    # 2026-12-20 实测：主界面进家族战先落大厅页（含本场积分+进入战场），
    # 必须识别为 hall 而非 list+summary，否则巡逻直接退出领不到宝箱
    f = classify(
        "赛季积分 943 胜率 40% 最近对战 10场 家族战大厅 江门市 广东省 "
        "南部赛区 全服 失败 对战已经结束，查看结果 2小时3分 10 本场积分 "
        "39 本场积分 进入战场 奖励预览 详细规则"
    )
    assert f == {"hall"}
    assert ClanDailyTask._clan_war_round_done(f, 0) is False

    done = ClanDailyTask._clan_war_round_done
    assert done({"list", "finished", "summary", "summary_claimed"}, 0) is True
    # 本轮刚领过宝箱要再巡一轮确认没漏（如终极单场宝箱）
    assert done({"list", "finished", "summary"}, 1) is False
    # 还有战斗未结束 / 总结区未出现都不能退出
    assert done({"list", "running", "summary"}, 0) is False
    assert done({"list", "finished"}, 0) is False
    assert done({"list", "not_started"}, 0) is False


def test_clan_war_chest_template_matching():
    """三类宝箱模板（红/深棕/银灰总结）半分辨率灰度匹配真/负例。

    合成图保证 fresh clone 也能测；今晚实拍截图在 fixture 目录存在时
    额外验证（NMD3_FAMILY_WAR_FIXTURES 或 ~/workspace/adb-bridge/family-war）。
    """
    import numpy as np

    from nmd3.tasks.clan import ClanDailyTask

    task = ClanDailyTask.__new__(ClanDailyTask)

    class _Vision:
        templates_dir = BASE_DIR / "assets" / "templates"

    class _Nav:
        vision = _Vision()

    task.nav = _Nav()
    templates = task._clan_war_templates_gray_half()
    assert set(templates) == set(ClanDailyTask.CLAN_WAR_CHEST_TEMPLATES)

    # 合成正例：把红色宝箱模板原图贴回空白帧，应检出且坐标接近
    red = imread_unicode(BASE_DIR / "assets" / "templates" / "clan_war_chest_red.png")
    if red is None:
        import base64

        import cv2 as _cv2

        raw = base64.b64decode(
            (BASE_DIR / "assets" / "templates" / "clan_war_chest_red.png.b64").read_text()
        )
        red = _cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), _cv2.IMREAD_COLOR)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[380:380 + red.shape[0], 160:160 + red.shape[1]] = red
    found = task._find_clan_war_chests(frame)
    assert found and found[0][2] >= 0.80, found
    assert abs(found[0][0] - (160 + red.shape[1] // 2)) <= 6
    # 合成负例：空白帧无宝箱
    assert task._find_clan_war_chests(np.zeros((720, 1280, 3), dtype=np.uint8)) == []

    fixture_dir = _optional_fixture_dir("NMD3_FAMILY_WAR_FIXTURES") or (
        Path.home() / "workspace" / "adb-bridge" / "family-war"
    )
    if not fixture_dir.exists():
        return
    positives = {
        # 文件名: 期望宝箱中心近似坐标（2026-12-20 实测）
        "20261220-203801.png": (217, 418),          # 主将战1 红色宝箱
        "20261220-2055-team-chest.png": (215, 425),  # 团队战 深棕宝箱
        "20261220-2119-final-chest.png": (557, 465),  # 总结区 银灰宝箱
        "20261220-2121-ultimate-chest.png": (215, 580),  # 终极头目战
        "20261220-205405-r5v2.png": None,             # 王牌对战2 先结束出箱
        "20261220-211751-r12v8.png": None,            # 总结宝箱（巡逻视图）
    }
    for fname, expect_xy in positives.items():
        img = imread_unicode(fixture_dir / fname)
        if img is None:
            continue
        found = task._find_clan_war_chests(img)
        assert found, f"{fname} 应检出宝箱"
        assert found[0][2] >= ClanDailyTask.CLAN_WAR_CHEST_THRESHOLD
        if expect_xy is not None:
            assert any(
                abs(c[0] - expect_xy[0]) <= 25 and abs(c[1] - expect_xy[1]) <= 25
                for c in found
            ), f"{fname} 宝箱坐标偏离 {expect_xy}: {found}"
    # 负例：领取后验证图 + 奖励弹窗图都不应检出宝箱
    for pattern in ("*verify*.png", "*reward*.png"):
        for path in sorted(fixture_dir.glob(pattern)):
            img = imread_unicode(path)
            if img is None or img.shape[:2] != (720, 1280):
                continue
            assert task._find_clan_war_chests(img) == [], f"{path.name} 不应检出宝箱"


def test_clan_war_schedule_and_team_join_logic():
    """中国时区周六/日20:00时段判定 + 团队战可进入判定 + 只打一场。"""
    from datetime import datetime, timezone

    from nmd3.tasks.clan import ClanDailyTask

    sched = ClanDailyTask._clan_war_schedule_state
    # 2026-12-19 周六 / 12-20 周日 / 12-21 周一（Asia/Shanghai = UTC+8）
    assert sched(datetime(2026, 12, 19, 11, 59, tzinfo=timezone.utc)) == ("before_start", 1)
    assert sched(datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)) == ("active", 0)
    assert sched(datetime(2026, 12, 20, 12, 30, tzinfo=timezone.utc)) == ("active", 0)  # 周日20:30晚启动
    assert sched(datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc))[0] == "off_day"
    # 本机时区无关：带其他时区的同一时刻结果一致
    from zoneinfo import ZoneInfo
    assert sched(datetime(2026, 12, 20, 21, 0, tzinfo=ZoneInfo("Asia/Tokyo")))[0] == "active"

    class B:
        def __init__(self, text, cx, cy):
            self.text, self.cx, self.cy = text, cx, cy

    find = ClanDailyTask._find_joinable_team_battle
    # 团队战参战阶段 + 对齐的进入战场按钮 -> 可进
    boxes = [B("团队战", 640, 180), B("参战阶段 3分钟 后结束", 640, 260),
             B("全员参战", 640, 320), B("进入战场", 640, 385)]
    assert find(boxes) == (640, 385, 180)
    # 准备阶段也可进（团体战写法兼容）
    boxes = [B("团体战", 640, 180), B("准备阶段 2分钟 后结束", 640, 260),
             B("进入战场", 640, 385)]
    assert find(boxes) is not None
    # 其他场次准备中绝不进
    boxes = [B("主将战1", 640, 180), B("准备阶段 8秒 后结束", 640, 260),
             B("进入战场", 640, 385)]
    assert find(boxes) is None
    # 团队战提交成绩/已结束不可进
    boxes = [B("团队战", 640, 180), B("提交成绩阶段 16秒 后结束", 640, 260),
             B("进入战场", 640, 385)]
    assert find(boxes) is None
    boxes = [B("团队战", 640, 180), B("敌方胜利", 1100, 300), B("查看战报", 640, 385)]
    assert find(boxes) is None
    # 按钮与标题不对齐（属于下一张卡）不点
    boxes = [B("团队战", 640, 100), B("参战阶段 3分钟 后结束", 640, 170),
             B("主将战1", 640, 300), B("进入战场", 640, 500)]
    assert find(boxes) is None
    # 晚启动：第一场团队战已结束、第二场准备中 -> 选第二场
    boxes = [B("团队战", 640, 90), B("我方胜利", 1100, 200), B("查看战报", 640, 285),
             B("团队战", 640, 430), B("准备阶段 1分钟 后结束", 640, 510),
             B("进入战场", 640, 635)]
    assert find(boxes) == (640, 635, 430)
    # 晚启动：第一场已结束、第二场未开始（灰按钮）-> 本轮不可进，等巡逻后续轮次
    boxes = [B("团队战", 640, 90), B("查看战报", 640, 285),
             B("团队战", 640, 430), B("20:46开始", 640, 635)]
    assert find(boxes) is None

    should = ClanDailyTask._clan_war_should_join
    assert should(True, False, 0) is True
    assert should(True, True, 0) is False   # 只打一场
    assert should(True, False, 2) is False  # 失败重试上限
    assert should(False, False, 0) is False  # 配置关闭绝不进战场

    classify = ClanDailyTask._classify_clan_war_text
    f = classify("团队战 参战阶段 16秒 后结束 全员参战 进入战场")
    assert {"list", "preparing", "team_card"} <= f
    f = classify("参与家族战即可领取 家族战奖励")
    assert "not_participated_hint" in f
    # 晚启动 20:30：第一场结束出箱 + 第二场未开始 -> 未全部结束，继续巡逻等待
    f = classify("团队战 我方胜利 剩余时间 8分钟 查看战报 距离下场比赛开始还有 10分钟")
    assert {"finished", "chest_banner", "not_started"} <= f
    assert ClanDailyTask._clan_war_round_done(f, 0) is False


def test_clan_war_reasoning_fixes():
    """2026-12-20 代码+实机干跑推演发现的逻辑修复回归测试。"""
    import numpy as np

    from nmd3.tasks.clan import ClanDailyTask

    classify = ClanDailyTask._classify_clan_war_text
    # 仅战斗名（战斗HUD/聊天弹幕）不能判定在列表页，巡逻不得误滑动
    assert "list" not in classify("团队战")
    assert "list" not in classify("王牌对战")
    # 未开始卡片（标题+开始时间）是列表页
    assert "list" in classify("终极头目战 无双 21:06开始 距离下场比赛开始还有5分钟")

    # detect_page：家族战大厅/列表注册为 clan_war；首领页创建队伍不误判 bounty
    from nmd3.core.navigator import GameNavigator

    class _Vis:
        def __init__(self, txt):
            self._txt = txt

        def match_template(self, *a, **k):
            return None

        def read_text_concat(self, img, roi=None):
            return self._txt

        def ocr(self, img, roi=None):
            return []

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    for txt, expected in (
        ("赛季积分943 胜率40% 家族战大厅 失败 本场积分 进入战场 奖励预览 详细规则", "clan_war"),
        ("失败 本场积分 奖励已领取 领取倒计时1小时31分 团队战", "clan_war"),
        ("先锋战3 3V3 胜者获得1积分 敌方胜利 查看战报", "clan_war"),
        ("家族首领 青面鬼 已召唤青面鬼(普通) 切换 创建队伍", "clan_boss"),
    ):
        nav = GameNavigator(adb=None, vision=_Vis(txt), cfg=DEFAULT_CONFIG)
        nav._is_home_fast = lambda img: False
        assert nav.detect_page(blank) == expected, txt

    # scan_view：未知弹窗后立即停，不再点后续宝箱坐标
    task = ClanDailyTask.__new__(ClanDailyTask)
    claims = []

    class _Nav2:
        class vision:
            pass

        def capture(self, **k):
            return blank

        def swipe(self, *a, **k):
            raise AssertionError("unknown popup must not swipe")

    task.nav = _Nav2()
    task._read_clan_war_flags = lambda img: {"list", "finished"}
    task._find_clan_war_chests = lambda img: [
        (215, 400, 0.9, "red"), (215, 600, 0.85, "brown")]

    def fake_claim(img, chest):
        claims.append(chest)
        return "unknown_popup"

    task._claim_clan_war_chest = fake_claim
    claimed, _flags, unverified = task._clan_war_scan_view(blank)
    assert claimed == 0 and unverified == 1 and len(claims) == 1

    # run()：家族战时段先家族战；大厅进不去不连带跳过家族战
    order = []
    task2 = ClanDailyTask.__new__(ClanDailyTask)
    task2.cfg = {"clan": {"clan_war": True}, "squad": {}}

    class _Nav3:
        def goto_home_entry(self, *a, **k):
            return False

        def capture(self, **k):
            return blank

        def detect_page(self, img):
            return "unknown"

        def save_shot(self, *a, **k):
            pass

        def return_home(self):
            return True

        def switch_squad_preset(self, slot):
            pass

    task2.nav = _Nav3()
    task2._is_clan_hall = lambda img: False
    task2._do_clan_war = lambda: order.append("war") or "家族战领箱完成"
    orig_sched = ClanDailyTask._clan_war_schedule_state
    ClanDailyTask._clan_war_schedule_state = staticmethod(lambda now=None: ("active", 0))
    try:
        res = task2.run()
    finally:
        ClanDailyTask._clan_war_schedule_state = orig_sched
    assert order == ["war"]
    assert "家族战领箱完成" in res.summary
    assert res.status == "partial"  # 大厅未核验如实标注



# ---------- 抗干扰架构：checkpoint / 看门狗 / 页面恢复 ----------

def _resilience_cfg(td, **safety_overrides):
    import copy

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["logging"]["log_dir"] = str(td)
    cfg["safety"]["checkpoint_path"] = str(Path(td) / "checkpoint.json")
    cfg["safety"].update(safety_overrides)
    return cfg


class _ResilienceNav:
    """Minimal nav mock recording call order for BaseTask resilience tests."""

    def __init__(self, page="home"):
        self.adb = object()
        self.safety = {}
        self.page = page
        self.order = []
        self._hub_handoff_key = ""
        self._last_task_ended_home = True

    def clear_expected_pages(self):
        pass

    def ensure_known_page(self):
        self.order.append("ensure_known_page")
        return self.page

    def return_home(self, max_steps=14):
        self.order.append("return_home")
        self.page = "home"
        return True

    def set_task_deadline(self, timeout_sec, label=""):
        self.order.append(("set_deadline", timeout_sec))

    def clear_task_deadline(self):
        self.order.append("clear_deadline")


def _make_resilience_task(nav, cfg, task_id="mock_resilience", status="ok", hub_key=""):
    from nmd3.tasks.base import BaseTask, TaskResult

    class _Task(BaseTask):
        display_name = "抗干扰测试模块"

        def is_enabled(self):
            return True

        def run(self):
            nav.order.append("run")
            return TaskResult(self.display_name, status, "完成")

    _Task.task_id = task_id
    _Task.hub_key = hub_key
    return _Task(nav, cfg)


def test_resilience_checkpoint_skip_completed_force_and_partial():
    """checkpoint：今日 ok 后重跑跳过；force / 关闭开关强制重跑；partial 不写不跳过。"""
    import tempfile

    assert DEFAULT_CONFIG["safety"]["resume_skip_completed"] is True
    assert DEFAULT_CONFIG["safety"]["checkpoint_path"] == "logs/checkpoint.json"
    assert DEFAULT_CONFIG["safety"]["task_timeout_sec"] == 1800

    with tempfile.TemporaryDirectory() as td:
        cfg = _resilience_cfg(td)
        nav = _ResilienceNav()
        r1 = _make_resilience_task(nav, cfg).execute()
        assert r1.status == "ok" and nav.order.count("run") == 1

        # 人为干扰后重跑：今日已完成 -> 整模块跳过，run 不再执行
        r2 = _make_resilience_task(nav, cfg).execute()
        assert r2.status == "skipped" and "checkpoint" in r2.summary
        assert nav.order.count("run") == 1

        # force 单模块调试绕过 checkpoint
        r3 = _make_resilience_task(nav, cfg).execute(force=True)
        assert r3.status == "ok" and nav.order.count("run") == 2

        # 关闭 resume_skip_completed 后照常重跑
        cfg_off = _resilience_cfg(td, resume_skip_completed=False)
        r4 = _make_resilience_task(nav, cfg_off).execute()
        assert r4.status == "ok" and nav.order.count("run") == 3

        # partial 不写 checkpoint：下次续做不跳过
        nav2 = _ResilienceNav()
        rp1 = _make_resilience_task(nav2, cfg, task_id="mock_partial", status="partial").execute()
        rp2 = _make_resilience_task(nav2, cfg, task_id="mock_partial", status="partial").execute()
        assert rp1.status == rp2.status == "partial"
        assert nav2.order.count("run") == 2

        # 巡检类任务豁免 checkpoint 跳过：daemon 红点/定时巡检需当日重跑
        nav3 = _ResilienceNav()
        for _ in range(2):
            assert _make_resilience_task(nav3, cfg, task_id="mail_claim").execute().status == "ok"
        assert nav3.order.count("run") == 2


def test_checkpoint_cross_day_not_skipped_and_corrupt_rebuild():
    """checkpoint 跨天（游戏日键）自动失效；文件损坏备份后重建且不阻断任务。"""
    import json
    import tempfile
    from datetime import date, timedelta

    from nmd3.core.resilience import CheckpointStore

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "checkpoint.json"
        yesterday = date.today() - timedelta(days=1)
        store = CheckpointStore(path, today_fn=lambda: yesterday)
        assert store.mark_completed("mail_claim", summary="昨日完成") is True
        assert store.is_completed("mail_claim") is True
        # 跨天：同一文件、今天查询 -> 未完成（daemon 跨天自动失效）
        assert CheckpointStore(path).is_completed("mail_claim") is False
        assert store.is_completed("mail_claim", day=date.today()) is False
        # 原子写不留 tmp 残留
        assert list(Path(td).glob("*.tmp")) == []

        # execute 层：只有昨日（游戏日）记录时今日不跳过
        cfg = _resilience_cfg(td)
        nav = _ResilienceNav()
        task = _make_resilience_task(nav, cfg, task_id="mock_cross_day")
        CheckpointStore(path).mark_completed(
            "mock_cross_day", day=task._game_day() - timedelta(days=1)
        )
        assert task.execute().status == "ok"
        assert nav.order.count("run") == 1
        # 今日完成后再次执行才跳过
        assert _make_resilience_task(nav, cfg, task_id="mock_cross_day").execute().status == "skipped"
        assert nav.order.count("run") == 1

    with tempfile.TemporaryDirectory() as td:
        cfg = _resilience_cfg(td)
        path = Path(cfg["safety"]["checkpoint_path"])
        path.write_text("{损坏的 json!!!", encoding="utf-8")
        nav = _ResilienceNav()
        task_corrupt = _make_resilience_task(nav, cfg, task_id="mock_corrupt")
        res = task_corrupt.execute()
        assert res.status == "ok" and nav.order.count("run") == 1, "损坏 checkpoint 不得阻断任务"
        backups = list(Path(td).glob("checkpoint.json.corrupt-*"))
        assert len(backups) == 1 and "损坏" in backups[0].read_text(encoding="utf-8")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert any("mock_corrupt" in bucket for bucket in data["days"].values())
        assert CheckpointStore(path).is_completed("mock_corrupt", day=task_corrupt._game_day()) is True


def test_watchdog_timeout_partial_and_exempt_campers():
    """全局看门狗：超时打断 -> return_home 恢复 -> partial 且不写 checkpoint；
    长蹲守 task_id（region_hangup 等）豁免不设 deadline。"""
    import tempfile

    from nmd3.core.navigator import GameNavigator
    from nmd3.core.resilience import CheckpointStore
    from nmd3.tasks.base import BaseTask, TaskResult

    with tempfile.TemporaryDirectory() as td:
        cfg = _resilience_cfg(td, task_timeout_sec=0.2)
        nav = GameNavigator(adb=object(), vision=object(), cfg=cfg)
        order = []
        nav.ensure_known_page = lambda: "home"
        nav.return_home = lambda max_steps=10: order.append("return_home") or True
        nav.capture = lambda **kw: object()
        nav.is_home = lambda img=None: True

        class _StuckTask(BaseTask):
            task_id = "mock_stuck_watchdog"
            display_name = "卡死模块"

            def is_enabled(self):
                return True

            def run(self):
                while True:  # 模拟卡死/无限循环，靠 check_control 看门狗打断
                    self.nav.sleep(0.05)

        res = _StuckTask(nav, cfg).execute()
        assert res.status == "partial", res
        assert "超时" in res.summary and "看门狗" in res.summary and "断点续做" in res.summary
        assert order == ["return_home"]
        assert nav._task_deadline is None, "超时恢复后 deadline 必须清除"
        assert CheckpointStore(cfg["safety"]["checkpoint_path"]).is_completed(
            "mock_stuck_watchdog"
        ) is False, "超时未完成不得写 checkpoint"

        # 豁免名单：即使配置超时极小也不设 deadline
        for exempt_id in ("region_hangup", "call_bounty_camp", "clan_daily"):
            seen = {}

            class _CampTask(BaseTask):
                display_name = "蹲守模块"

                def is_enabled(self):
                    return True

                def run(self):
                    seen["deadline"] = self.nav._task_deadline
                    return TaskResult(self.display_name, "ok", "蹲守结束")

            _CampTask.task_id = exempt_id
            cfg_tiny = _resilience_cfg(td, task_timeout_sec=0.01)
            assert _CampTask(nav, cfg_tiny).execute().status == "ok"
            assert seen["deadline"] is None, f"{exempt_id} 应豁免看门狗"

        # task_timeout_sec=0 关闭看门狗
        seen2 = {}

        class _NormalTask(BaseTask):
            task_id = "mock_no_watchdog"
            display_name = "普通模块"

            def is_enabled(self):
                return True

            def run(self):
                seen2["deadline"] = self.nav._task_deadline
                return TaskResult(self.display_name, "ok", "完成")

        assert _NormalTask(nav, _resilience_cfg(td, task_timeout_sec=0)).execute().status == "ok"
        assert seen2["deadline"] is None


def test_ensure_known_page_recover_unknown_and_popup():
    """ensure_known_page：未知/弹窗先清弹窗再识别，仍未知 return_home 恢复。"""
    from nmd3.core.navigator import GameNavigator

    def _nav(pages, home_ok=True):
        nav = GameNavigator(adb=object(), vision=object(), cfg=DEFAULT_CONFIG)
        it = iter(pages)
        calls = {"popup": 0, "home": 0}
        nav.capture = lambda **kw: object()
        nav.detect_page = lambda img: next(it)

        def _popups(img):
            calls["popup"] += 1
            return img

        def _home(max_steps=12):
            calls["home"] += 1
            return home_ok

        nav.handle_global_popups = _popups
        nav.return_home = _home
        return nav, calls

    # 已知页直接返回，不清弹窗不归位
    nav, calls = _nav(["home"])
    assert nav.ensure_known_page() == "home" and calls == {"popup": 0, "home": 0}

    # 未知 -> 清弹窗 -> 识别为已知页 shop
    nav, calls = _nav(["unknown", "shop"])
    assert nav.ensure_known_page() == "shop" and calls == {"popup": 1, "home": 0}

    # 奖励弹窗 -> 清弹窗仍未知 -> return_home 恢复到 home
    nav, calls = _nav(["reward_modal", "unknown"], home_ok=True)
    assert nav.ensure_known_page() == "home" and calls == {"popup": 1, "home": 1}
    assert nav._last_task_ended_home is True

    # 恢复失败如实返回 unknown（调用方顺现状继续）
    nav, calls = _nav(["unknown", "unknown"], home_ok=False)
    assert nav.ensure_known_page() == "unknown" and calls == {"popup": 1, "home": 1}
    assert nav._last_task_ended_home is False


def test_recover_before_run_after_manual_page_switch_and_hub_handoff():
    """被手动切页后 execute 先恢复到主界面再跑；stay_in_hub 衔接跳过强制归位。"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        cfg = _resilience_cfg(td)
        # 手动切到商店页：ensure -> 非 home -> return_home -> 才 run
        nav = _ResilienceNav(page="shop")
        res = _make_resilience_task(nav, cfg, task_id="mock_switched").execute()
        assert res.status == "ok"
        steps = [s for s in nav.order if isinstance(s, str)]
        assert steps[:3] == ["ensure_known_page", "return_home", "run"], nav.order

        # 已在主界面：ensure 后直接 run，不多余 return_home
        nav_home = _ResilienceNav(page="home")
        assert _make_resilience_task(nav_home, cfg, task_id="mock_at_home").execute().status == "ok"
        assert "return_home" not in nav_home.order

        # hub 无缝衔接：上一模块 stay_in_hub 留在 assembly，
        # 下一同 hub 模块跳过 ensure/强制归位直接跑
        nav_hub = _ResilienceNav(page="assembly")
        first = _make_resilience_task(nav_hub, cfg, task_id="mock_hub_a", hub_key="assembly")
        first.stay_in_hub = True
        assert first.execute().status == "ok"
        assert nav_hub._hub_handoff_key == "assembly"
        assert nav_hub._last_task_ended_home is False

        nav_hub.order.clear()

        def _boom():
            raise AssertionError("hub 衔接时不得强制页面恢复")

        nav_hub.ensure_known_page = _boom
        second = _make_resilience_task(nav_hub, cfg, task_id="mock_hub_b", hub_key="assembly")
        assert second.execute().status == "ok"
        assert nav_hub.order.count("run") == 1 and "return_home" not in nav_hub.order


def test_no_inflated_success_reporting():
    """回报虚高回归：找不到入口/点击无变化不得报 ok 或计数；有证据保持成功。"""
    from types import SimpleNamespace as NS

    from nmd3.tasks.parrot_parity import JueshengXialuTask
    from nmd3.tasks.weekend_events import WeekendEventTask

    box = NS(text="领取", cx=640, cy=400, x1=600, y1=380, x2=680, y2=420)

    def _parity_task(after_boxes, after_txt="决胜狭路"):
        task = JueshengXialuTask.__new__(JueshengXialuTask)
        task.cfg = {"parity": {"juesheng_xialu": {"enabled": True}}}
        state = {"tapped": False}
        vision = NS(
            find_all_text=lambda img, words, roi=None: (after_boxes if state["tapped"] else [box]),
            read_text_concat=lambda img, roi=None: after_txt,
            has_paid_currency=lambda *a, **k: False,
            is_safe_non_jade_roi=lambda *a, **k: True,
        )
        task.nav = NS(
            vision=vision, check_control=lambda: None,
            capture=lambda **k: object(),
            tap=lambda *a, **k: state.__setitem__("tapped", True),
            dismiss_reward_popups=lambda *a, **k: None,
        )
        return task

    # 点击后按钮原样还在：不计数、记未核验
    claimed, paid, unverified = _parity_task([box])._claim_free_rewards()
    assert (claimed, paid, unverified) == (0, False, 1)
    # 点击后按钮消失：已核验计数
    claimed, paid, unverified = _parity_task([])._claim_free_rewards()
    assert (claimed, paid, unverified) == (1, False, 0)

    # 找不到入口：partial 未核验（不写 checkpoint），不报 ok
    task = JueshengXialuTask.__new__(JueshengXialuTask)
    task.cfg = {"parity": {"juesheng_xialu": {"enabled": True}}}
    task._enter_event = lambda: ("absent", ["activity内未找到入口"])
    task._finish = lambda status, details: NS(status=status, details=details)
    res = task.run()
    assert res.status == "partial" and any("未核验" in d for d in res.details)

    # 周末领奖同理：按钮还在不计数
    wk = WeekendEventTask.__new__(WeekendEventTask)
    state = {"tapped": False}
    wk.nav = NS(
        strict_no_jade=True,
        vision=NS(
            find_all_text=lambda img, words, roi=None: [box],
            read_text_concat=lambda img, roi=None: "",
            has_paid_currency=lambda *a, **k: False,
            is_safe_non_jade_roi=lambda *a, **k: True,
        ),
        capture=lambda **k: object(),
        tap=lambda *a, **k: state.__setitem__("tapped", True),
        dismiss_reward_popups=lambda *a, **k: None,
    )
    assert wk._claim_visible_free_rewards() == (0, 1)


def test_bounty_and_shop_unverified_not_success():
    """悬赏免费/200龙血未领满、商店未找到卡片：返回未核验而非成功。"""
    from types import SimpleNamespace as NS

    from nmd3.tasks.assembly import BountyDailyTask
    from nmd3.tasks.shop_summon import ShopAllInOneTask

    # 200龙血：弹窗已开但 0/2 且无可领按钮 -> False 未领满
    task = BountyDailyTask.__new__(BountyDailyTask)
    task.nav = NS(
        tap=lambda *a, **k: None,
        capture=lambda **k: object(),
        vision=NS(
            has_text=lambda img, words, roi=None: True,
            find_all_text=lambda img, words, roi=None: [],
            read_text_concat=lambda img, roi=None: "",
            has_paid_currency=lambda *a, **k: False,
        ),
    )
    ok, msg = task._claim_200_dragon_blood((275, 672))
    assert ok is False and "未领满" in msg

    # 商店免费福利：全程未找到卡 -> 未核验措辞（上层据此降 partial）
    shop = ShopAllInOneTask.__new__(ShopAllInOneTask)
    shop.nav = NS(
        tap=lambda *a, **k: None, swipe=lambda *a, **k: None,
        capture=lambda **k: object(),
        vision=NS(screen_diff=lambda *a, **k: 99.0),
    )
    shop.inspect_weekly_free_card = lambda img, vision: ("not_found", None)
    assert "未核验" in shop._claim_limit_shop_free_gifts()


def test_abyss_card_decision_logic():
    """深渊卡牌判定层：时钟门槛/血条阈值/扔卡时机/15分钟护栏/装备方式。"""
    from nmd3.tasks.parrot_parity import (
        abyss_card_decision, parse_boss_hp_threshold, parse_clock_after)

    assert parse_clock_after("20:35后", 0) == 20 * 60 + 35
    assert parse_clock_after("乱码", 123) == 123
    assert parse_boss_hp_threshold("满血才装备") == 1.0
    assert parse_boss_hp_threshold(">=70%血条才装备") == 0.7

    cfg = {"parrot": {"clan": {
        "card_pct_enabled": True, "card_pct_time": "20:35后",
        "card_normal_enabled": True, "card_normal_time": "20:15后",
        "boss_hp_timing": ">=70%血条才装备", "throw_timing": "忍术开完后再扔",
        "equip_method": "一键装配(请提前把废弃的卡牌上锁)"}}}
    # 20:10 未到任何门槛
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 10)
    assert not plan["equip_normal"] and not plan["equip_pct"]
    # 20:20 只装普通；20:40 两张都装，一键方式
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 20)
    assert plan["equip_normal"] and not plan["equip_pct"]
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 40, minutes_until_abyss_end=20)
    assert plan["equip_normal"] and plan["equip_pct"] and plan["equip_method"] == "one_click"
    # 距结束<=15分钟不装百分比卡
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 50, minutes_until_abyss_end=10)
    assert plan["equip_normal"] and not plan["equip_pct"]
    # 战斗内：血量未知/低于阈值不扔；忍术未开完不扔；都满足才扔未扔过的
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 40, phase="battle",
                               boss_hp_ratio=None, equipped=("normal", "pct"))
    assert plan["throw_cards"] == []
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 40, phase="battle",
                               boss_hp_ratio=0.5, ninja_skill_done=True,
                               equipped=("normal", "pct"))
    assert plan["throw_cards"] == []
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 40, phase="battle",
                               boss_hp_ratio=0.9, ninja_skill_done=False,
                               equipped=("normal", "pct"))
    assert plan["throw_cards"] == []
    plan = abyss_card_decision(cfg, now_minutes=20 * 60 + 40, phase="battle",
                               boss_hp_ratio=0.9, ninja_skill_done=True,
                               equipped=("normal", "pct"), thrown=("normal",))
    assert plan["throw_cards"] == ["pct"]


def test_custom_execution_order():
    """自定义执行顺序：中文名/task_id混写、未列出排后面、关闭时内置序。"""
    from nmd3.core.runner import TASK_CLASSES, order_task_classes

    base = [c.task_id for c in TASK_CLASSES]
    assert [c.task_id for c in order_task_classes(TASK_CLASSES, {})] == base
    cfg = {"parrot": {"settings": {"execution_order_enabled": True,
                                   "execution_order": ["地区挂机", "mode_3v3", "不存在的", "地区挂机"]}}}
    ordered = [c.task_id for c in order_task_classes(TASK_CLASSES, cfg)]
    assert ordered[:2] == ["region_hangup", "mode_3v3"]
    assert sorted(ordered) == sorted(base) and len(ordered) == len(base)
    cfg["parrot"]["settings"]["execution_order"] = "竞技场,新版悬赏"
    ordered = [c.task_id for c in order_task_classes(TASK_CLASSES, cfg)]
    assert ordered[:2] == ["arena_daily", "bounty_daily"]


def test_3v3_dropdown_wiring_parsers():
    """3V3四下拉解析：任务数量/限时/卡组/目标条数。"""
    from nmd3.tasks.duel_arena import Mode3v3Task

    assert Mode3v3Task.parse_task_count("5") == 5
    assert Mode3v3Task.parse_task_count("完成3个") == 3
    assert Mode3v3Task.parse_task_count("") == 5
    assert Mode3v3Task.parse_time_limit_minutes("90分钟") == 90
    assert Mode3v3Task.parse_time_limit_minutes("不限时") == 0
    assert Mode3v3Task.parse_card_group("卡组4") == 4
    assert Mode3v3Task.parse_card_group("卡组9") == 7
    progress = {"参加3场": (3, 3), "击杀": (4, 4), "金鱼币": (100, 3000)}
    assert Mode3v3Task.daily_target_met(progress, 2)
    assert not Mode3v3Task.daily_target_met(progress, 3)
    assert not Mode3v3Task.daily_target_met({}, 1)


def test_seasonal_accept_invite_and_solo_mode():
    """镜界百器接受邀请判定 + 明镜单人卡片匹配/目标局数。"""
    from types import SimpleNamespace as NS

    from nmd3.core.navigator import GameNavigator
    from nmd3.tasks.region_hangup import match_region_card, parse_solo_mode_target

    nav = GameNavigator.__new__(GameNavigator)
    nav.cfg = {"region": {"seasonal_configs": {"镜界百器": {"enabled": True, "accept_invite": True}}}}
    assert nav._seasonal_accept_invite_event("好友邀请你参加镜界百器炼狱") == "镜界百器"
    assert nav._seasonal_accept_invite_event("好友邀请你参加悬赏") == ""
    nav.cfg["region"]["seasonal_configs"]["镜界百器"]["accept_invite"] = False
    assert nav._seasonal_accept_invite_event("邀请你参加明镜") == ""

    assert parse_solo_mode_target("完成1局每日任务") == 1
    assert parse_solo_mode_target("打30局") == 30
    rcfg = {"seasonal_configs": {"镜界百器": {
        "enabled": True, "difficulties": ["炼狱"], "solo_mode_enabled": True,
        "solo_mode_policy": "完成1局每日任务"}}}
    hit = match_region_card("明镜单人模式点击加入", rcfg)
    assert hit == ("event:镜界百器单人", "明镜单人模式")
    rcfg["seasonal_configs"]["镜界百器"]["solo_mode_enabled"] = False
    hit = match_region_card("镜界百器炼狱点击加入人数3/4", rcfg)
    assert hit is not None and hit[0] == "event:镜界百器"


def test_parity_new_tasks_enable_switches():
    """武道/家族联赛巡检开关复用鹦鹉复现配置，默认关。"""
    from nmd3.tasks.parrot_parity import (
        ClanLeagueTask, WudaoDahuiTask)

    for cls, cfg in (
        (WudaoDahuiTask, {"parrot": {"duel": {"wudao_dahui": True}}}),
        (ClanLeagueTask, {"parrot": {"clan": {"clan_league": True}}}),
    ):
        task = cls.__new__(cls)
        task.cfg = cfg
        assert task.is_enabled()
        task.cfg = {}
        assert not task.is_enabled()


def test_bounty_hall_markers():
    """大厅核验三路证据任一对成立；单侧证据（卷轴内部）不得误判大厅。

    2026-12-21 实机单跑：正确点进大厅，但书法体标题 OCR 两次失败中止。
    """
    from types import SimpleNamespace

    from nmd3.tasks.assembly import BountyDailyTask

    def make_task(texts, templates=()):
        class _Vision:
            def has_text(self, img, keywords, roi=None):
                return any(k in texts for k in keywords)

            def match_template(self, img, name, roi=None, threshold=0.8):
                return (0, 0, 0.9) if name in templates else None

        task = BountyDailyTask.__new__(BountyDailyTask)
        task.nav = SimpleNamespace(vision=_Vision())
        task.cfg = {}
        return task

    # 普通字体次数标签左右齐全 -> 大厅（标题 OCR 全挂也认）
    assert make_task({"今日奖励剩余次数", "剩余奖励次数"})._is_bounty_hall(None)
    # 书法标题 OCR 齐全 -> 大厅
    assert make_task({"每日悬赏", "召令悬赏"})._is_bounty_hall(None)
    # 标题模板齐全 -> 大厅
    assert make_task(set(), {"bounty_hall_daily_title",
                             "bounty_hall_call_title"})._is_bounty_hall(None)
    # 单侧证据不算大厅：每日卷轴内部 / 召令卷轴内部 / 集会所页
    assert not make_task({"今日奖励剩余次数", "每日悬赏"})._is_bounty_hall(None)
    assert not make_task({"剩余奖励次数", "召令悬赏"})._is_bounty_hall(None)
    assert not make_task({"集会所", "悬赏令"})._is_bounty_hall(None)
    assert not make_task(set())._is_bounty_hall(None)


def test_template_b64_fallback(tmp_path):
    """模板只有 .png.b64（base64 文本）时 _load_template 也能解码加载。

    仓库经 snapshot 推送只能传 UTF-8 文本，悬赏大厅标题/家族战宝箱
    模板因此以 .png.b64 存放；PNG 存在时仍优先读 PNG。
    """
    import base64

    import cv2
    import numpy as np

    from nmd3.core.vision import VisionEngine

    img = np.zeros((12, 20, 3), dtype=np.uint8)
    img[:, :] = (10, 120, 200)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    (tmp_path / "demo_tpl.png.b64").write_text(
        base64.encodebytes(buf.tobytes()).decode(), encoding="utf-8")

    v = VisionEngine(tmp_path)
    tpl = v._load_template("demo_tpl")
    assert tpl is not None and tpl.shape == img.shape
    assert (tpl == img).all()
    # 缓存命中返回同一对象；不存在的模板仍返回 None 不抛异常
    assert v._load_template("demo_tpl") is tpl
    assert v._load_template("no_such_tpl") is None
    # 仓库自带的悬赏大厅标题模板（.png.b64）能真实加载
    v_repo = VisionEngine(BASE_DIR / "assets" / "templates")
    for name in ("bounty_hall_daily_title", "bounty_hall_call_title"):
        tpl = v_repo._load_template(name)
        assert tpl is not None and tpl.size > 0, name


def test_2026_12_22_full_repo_audit_regressions(tmp_path):
    """Comprehensive regressions for the 2026-12-22 full-repo audit fixes."""
    import copy
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import numpy as np

    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.runner import DailyRunner
    from nmd3.tasks.assembly import BountyDailyTask
    from nmd3.tasks.base import CombatAdapter, BaseTask
    from nmd3.tasks.clan import ClanDailyTask
    from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
    from nmd3.tasks.region_hangup import RegionHangupTask, match_region_card

    # 1. Purchase dialog detection & OCR fail-closed in handle_global_popups / dismiss_reward_popups
    assert GameNavigator.looks_like_purchase_dialog("是否花费100勾玉购买奖励次数？")
    assert GameNavigator.looks_like_purchase_dialog("确认消费68元购买礼包？")
    assert GameNavigator.looks_like_purchase_dialog("是否取消修炼当前忍者？")
    assert not GameNavigator.looks_like_purchase_dialog("恭喜获得 忍币x5000")

    class _FailOcrVision:
        last_ocr_failed = True
        def read_text_concat(self, img, roi=None): return ""
        def find_text(self, img, kws, roi=None, exact=False): return None
        def match_template(self, img, name, roi=None, threshold=0.8):
            return (640, 520, 0.95) if name == "btn_confirm_yellow" else None
        def has_paid_currency(self, img, roi=None, is_price_strip=False): return False
        def has_text(self, img, kws, roi=None): return False

    taps = []
    fake_adb = SimpleNamespace(
        screencap=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
        screencap_fast=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
        tap=lambda x, y, **kw: taps.append((x, y)),
    )
    cfg_fail = copy.deepcopy(DEFAULT_CONFIG)
    cfg_fail["logging"]["log_dir"] = str(tmp_path)
    nav_fail = GameNavigator(fake_adb, _FailOcrVision(), cfg_fail)
    nav_fail.sleep = lambda _s: None
    nav_fail.handle_global_popups(np.zeros((720, 1280, 3), dtype=np.uint8))
    nav_fail.dismiss_reward_popups(max_clicks=2)
    assert (640, 520) not in taps, f"OCR failure must fail closed and NEVER click confirm button: {taps}"

    # 2. CombatAdapter.run_until_settled must NOT return True when stuck on lobby without ever seeing combat HUD
    class _LobbyNav:
        def __init__(self):
            self.expected_pages = {"bounty"}
            self.vision = SimpleNamespace(
                has_text=lambda img, kws, roi=None: False,
                read_text_concat=lambda img, roi=None: "",
                find_text=lambda img, kws, roi=None: None,
            )
            self.adb = SimpleNamespace(
                screencap=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
                screencap_fast=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
                tap=lambda x, y, **kw: None,
            )
            self.strict_no_jade = True
        def check_control(self): pass
        def clear_expected_pages(self): self.expected_pages = None
        def set_expected_pages(self, p): self.expected_pages = set(p)
        def detect_page(self, img): return "bounty"
        def sleep(self, _s): pass
        def capture(self, **kw): return np.zeros((720, 1280, 3), dtype=np.uint8)
        def save_shot(self, *a, **kw): pass

    ca = CombatAdapter(_LobbyNav())
    assert ca.run_until_settled(mode="auto", max_seconds=30, label="test") is False

    # 3. Clan schedule uses fixed UTC+8 (no tzdata/ZoneInfo crash on Windows) & scan_view stops on unknown_popup
    st_sat_before, mins_before = ClanDailyTask._clan_war_schedule_state(datetime(2026, 12, 19, 11, 30, tzinfo=timezone.utc))
    assert st_sat_before == "before_start" and mins_before == 30
    st_sat_active, mins_active = ClanDailyTask._clan_war_schedule_state(datetime(2026, 12, 19, 12, 5, tzinfo=timezone.utc))
    assert st_sat_active == "active" and mins_active == 0

    clan_t = ClanDailyTask.__new__(ClanDailyTask)
    clan_t.cfg = copy.deepcopy(DEFAULT_CONFIG)
    swipes = []
    clan_t.nav = SimpleNamespace(
        capture=lambda **kw: np.zeros((720, 1280, 3), dtype=np.uint8),
        swipe=lambda *a, **kw: swipes.append(a),
        vision=SimpleNamespace(screen_diff=lambda a, b, roi=None: 10.0),
    )
    clan_t._enter_clan_war_list = lambda: True
    clan_t._clan_war_scan_view = lambda img: (0, {"list", "unknown_popup"}, 1)
    c_cl, f_cl, u_cl, saw_l = clan_t._clan_war_patrol_round()
    assert swipes == [], f"Patrol must NOT swipe over an unknown_popup! swipes={swipes}"
    assert "unknown_popup" in f_cl and u_cl == 1

    # 4. Region hangup: non-exhausted "今日奖励次数：3/5" must NOT trigger cap_reached, and min_lv > 90 rejects unnumbered boss
    rcfg = copy.deepcopy(DEFAULT_CONFIG["region"])
    rcfg["story_boss"] = True
    rcfg["story_boss_min_level"] = 100
    rcfg["story_boss_max_level"] = 130
    assert match_region_card("地区首领讨伐 快来协助", rcfg) is None
    rcfg["story_boss_min_level"] = 90
    assert match_region_card("地区首领讨伐 快来协助", rcfg) is None

    reg_t = RegionHangupTask.__new__(RegionHangupTask)
    reg_t.cfg = copy.deepcopy(DEFAULT_CONFIG)
    reg_t.nav = SimpleNamespace(
        sleep=lambda _s: None,
        check_control=lambda: None,
        clear_expected_pages=lambda: None,
        adb=SimpleNamespace(screencap_fast=lambda: np.zeros((720, 1280, 3), dtype=np.uint8)),
        vision=SimpleNamespace(
            read_text_concat=lambda img, roi=None: "今日奖励次数：3/5",
            find_text=lambda *a, **kw: None,
            has_text=lambda *a, **kw: False,
        ),
        detect_page=lambda img: "chat",
        return_home=lambda: True,
    )
    outcome_ok, _ = reg_t._ready_and_fight_room("测试首领", rcfg)
    assert outcome_ok != "cap_reached", "Non-exhausted '今日奖励次数：3/5' must not mark category exhausted!"

    # 5. Daemon run_once(force=False) must NOT force-run a single user-disabled task
    cfg_d = copy.deepcopy(DEFAULT_CONFIG)
    cfg_d["daily"]["ninja_cabin_training"] = False
    dr = DailyRunner.__new__(DailyRunner)
    dr.cfg = cfg_d
    dr.base_dir = tmp_path
    dr.log_dir = tmp_path
    dr.stop_check = lambda: False
    dr.pause_check = lambda: False
    dr._on_task_update = None
    dr._on_screenshot = None
    dr._on_history_saved = None
    dr._timed_maint_running = False
    dr.prepare = lambda: None
    dr.adb = SimpleNamespace(close_shell=lambda: None)
    dr.vision = SimpleNamespace(read_home_resources=lambda _im: {})
    dr.nav = SimpleNamespace(
        _cd_books_verified_in_run=False,
        _hub_handoff_key=None,
        _timed_maintenance_fn=None,
        check_control=lambda: None,
        clear_expected_pages=lambda: None,
        return_home=lambda max_steps=10: True,
        capture=lambda **kw: np.zeros((720, 1280, 3), dtype=np.uint8),
        is_home=lambda _im=None: True,
        read_resources=lambda: {},
        adb=dr.adb,
        vision=dr.vision,
    )
    dr.history = SimpleNamespace(append_run=lambda *a, **kw: {})
    ran_res = dr.run_once(only_task_ids=["ninja_cabin_training"], mode_label="定时轮询", force=False)
    assert len(ran_res) == 1 and ran_res[0].status == "skipped", f"Daemon force=False must skip disabled task: {ran_res}"

    # 6. BaseTask checkpoint isolation when safety._disable_checkpoint_write is True
    cfg_nc = copy.deepcopy(DEFAULT_CONFIG)
    cfg_nc["safety"]["_disable_checkpoint_write"] = True
    class _DummyTask(BaseTask):
        task_id = "dummy_ckpt_test"
        display_name = "Dummy"
        def is_enabled(self) -> bool:
            return True
        def run(self):
            from nmd3.tasks.base import TaskResult
            return TaskResult(self.display_name, "ok", "已核验完成")

    dt = _DummyTask(SimpleNamespace(log_dir=tmp_path, clear_expected_pages=lambda: None, return_home=lambda max_steps=10: True,
                                    check_control=lambda: None, ensure_known_page=lambda: "home", is_home=lambda _im=None: True,
                                    _hub_handoff_key=None, exit_to_hub_or_home=lambda *a, **kw: True,
                                    detect_page=lambda _i: "home", capture=lambda **kw: None), cfg_nc)
    dt.execute()
    assert not (tmp_path / "checkpoint.json").exists(), "Testbench live mode must not pollute checkpoint.json!"

    # 7. Mode3v3Task & ArenaDailyTask are non-idempotent + BountyDailyTask parse_call_counts handles SS+ before S
    assert Mode3v3Task.idempotent is False and ArenaDailyTask.idempotent is False
    assert BountyDailyTask.parse_call_counts("SS+悬赏：1  S悬赏：0") == (0, 1)

    from nmd3.tasks.parrot_parity import SnowRealmDailyTask
    assert SnowRealmDailyTask.parse_multi_damage_progress("今日对何罗神 造成伤害 518万", "100万 150万 200万 300万 400万") == (518.0, 400.0)
    assert SnowRealmDailyTask.parse_multi_damage_progress("今日对何罗神 造成伤害 587万", "3 100 200 100万 150万 200万 300万 400万") == (587.0, 400.0)
    assert SnowRealmDailyTask.parse_multi_damage_progress("今日造成伤害 0", "100万 400万") == (0.0, 400.0)

    # 8. GUI SS+ star dropdown sync + batch selection sync + entry committer flush
    import run_gui
    from nmd3.core.config import load_config, save_config
    tmp_cfg_path = tmp_path / "gui_audit_cfg.yaml"
    tmp_cfg = copy.deepcopy(DEFAULT_CONFIG)
    tmp_cfg["logging"]["log_dir"] = str(tmp_path)
    tmp_cfg["assembly"]["bounty"]["ss_plus_allowed_stars"] = [1, 2, 3, 4, 5]
    save_config(tmp_cfg, tmp_cfg_path)
    orig_cfg_path = run_gui.CONFIG_PATH
    try:
        run_gui.CONFIG_PATH = tmp_cfg_path
        app = run_gui.Nmd3AssistantGUI()
        app.withdraw()
        try:
            app.vars["assembly.bounty.ss_plus_min_star_label"].set("2星")
            app.vars["assembly.bounty.ss_plus_max_star_label"].set("4星")
            assert app._save_ui_to_config(silent=True) is True
            reloaded = load_config(tmp_cfg_path)
            assert reloaded["assembly"]["bounty"]["ss_plus_min_star"] == 2
            assert reloaded["assembly"]["bounty"]["ss_plus_max_star"] == 4
            assert reloaded["assembly"]["bounty"]["ss_plus_allowed_stars"] == [2, 3, 4]
            # Verify all 8 GUI pages fit comfortably within center pane (<= 670px)
            app.update_idletasks()
            for pg_key, pg in app._pages.items():
                rw = getattr(pg, "inner", pg).winfo_reqwidth()
                assert rw <= 670, f"GUI page '{pg_key}' overflows width: {rw}px > 670px"
            # Verify batch test report syncs when selecting another module in listbox
            app._test_batch = {"kind": "batch", "reports": [
                {"task_id": "mail_claim", "verdict": "pass"},
                {"task_id": "daily_signin", "verdict": "partial"},
            ]}
            idx_sign = app._test_list_ids.index("daily_signin")
            app._test_listbox.selection_clear(0, "end")
            app._test_listbox.selection_set(idx_sign)
            app._on_module_test_select()
            assert app._test_report is not None and app._test_report["task_id"] == "daily_signin"

            # Verify ALL 31 modules render cleanly in module_test with front-page controls & width <= 670px
            app.sidebar.select("module_test")
            mt_page = app._pages["module_test"]
            for m_idx, m_tid in enumerate(app._test_list_ids):
                app._test_listbox.selection_clear(0, "end")
                app._test_listbox.selection_set(m_idx)
                app._on_module_test_select()
                if m_tid in ("shop_all", "mystery_shop", "region_hangup"):
                    app._test_subpanel_expanded[m_tid] = True
                    app._test_options_rendered_for = ""
                    app._render_module_test_options()
                app.update_idletasks()
                rw_m = getattr(mt_page, "inner", mt_page).winfo_reqwidth()
                assert rw_m <= 670, f"module_test '{m_tid}' overflows width: {rw_m}px > 670px"
            # Verify temporary overrides in module_test don't pollute daily cfg + goto front page works
            idx_shop = app._test_list_ids.index("shop_all")
            app._test_listbox.selection_clear(0, "end")
            app._test_listbox.selection_set(idx_shop)
            app._on_module_test_select()
            assert app._set_module_test_override("daily.mystery_shop.jade_buy_items.金钥匙", True, rerender=False) is True
            assert app.cfg["daily"]["mystery_shop"]["jade_buy_items"]["金钥匙"] is False
            assert "金钥匙(勾玉)" in app._test_options_label.cget("text")
            app._clear_module_test_overrides()
            assert "shop_all" not in app._test_overrides
            app._goto_module_front_page()
            assert app._active_tab_key == "shop_summon"

            # Verify ActivityPillBar with 14 activities stays compact (<= 670px) and scrolls with arrows
            from nmd3.gui_widgets import ActivityPillBar
            import tkinter as _tk
            many_host = _tk.Frame(app, width=520, height=60)
            many_items = [(f"活动{i:02d}", _tk.BooleanVar(value=(i % 2 == 0))) for i in range(14)]
            picked_many = []
            many_bar = ActivityPillBar(many_host, many_items, app.theme, on_select=picked_many.append)
            many_bar.pack(fill="x")
            app.update_idletasks()
            assert many_bar.winfo_reqwidth() <= 670, f"ActivityPillBar(14) reqwidth overflow: {many_bar.winfo_reqwidth()}"
            many_bar.select("活动13")
            assert picked_many[-1] == "活动13"
            many_host.destroy()
        finally:
            app.destroy()
            import logging as _logging
            _root_lg = _logging.getLogger()
            for _h in list(_root_lg.handlers):
                _root_lg.removeHandler(_h)
                try:
                    _h.close()
                except Exception:
                    pass
    finally:
        run_gui.CONFIG_PATH = orig_cfg_path


def test_cabin_confirm_and_beast_patrol_8h_extra_food():
    """Verify NinjaCabin 5-riceball confirmation modal detection + BeastPatrol 8h/4h/2h & extra-food inventory guard."""
    from types import SimpleNamespace
    from nmd3.tasks.cabin_patrol import BeastPatrolTask, NinjaCabinTrainingTask

    # 1. BeastPatrol fixed per-location duration mapping & timer parsing
    assert BeastPatrolTask.resolve_target_location("忍村") == ("忍村", 2)
    assert BeastPatrolTask.resolve_target_location("雾之湖") == ("雾之湖", 2)
    assert BeastPatrolTask.resolve_target_location("忍之谷") == ("忍之谷", 4)
    assert BeastPatrolTask.resolve_target_location("雷王山") == ("雷王山", 4)
    assert BeastPatrolTask.resolve_target_location("竹叶寨") == ("竹叶寨", 8)
    assert BeastPatrolTask.resolve_target_location("云之国") == ("云之国", 8)
    assert BeastPatrolTask.resolve_target_location("竹叶寨 (8h夜间21-2点·兽粮x8·忍币)") == ("竹叶寨", 8)
    assert BeastPatrolTask.resolve_target_location("雷王山 (4h·兽粮x4·锤子·需雷龙)") == ("雷王山", 4)
    assert BeastPatrolTask.resolve_target_location("雾之湖 (2h·兽粮x2·经验值)") == ("雾之湖", 2)
    assert BeastPatrolTask.LOCATION_FALLBACK["竹叶寨"] == "忍之谷"
    assert BeastPatrolTask.LOCATION_FALLBACK["雷王山"] == "忍之谷"
    assert BeastPatrolTask.LOCATION_FALLBACK["云之国"] == "雾之湖"

    assert BeastPatrolTask.parse_patrol_remaining_minutes("7小时59分后巡逻结束") == 479
    assert BeastPatrolTask.parse_patrol_remaining_minutes("1小时59分后巡逻结束") == 119
    assert BeastPatrolTask.parse_patrol_remaining_minutes("3小时59分") == 239
    assert BeastPatrolTask.parse_patrol_remaining_minutes("45分后巡逻结束") == 45

    # 2. NinjaCabin safe 5-riceball modal matcher strictly accepts rice-ball confirm and rejects paid/cancel prompts
    assert NinjaCabinTrainingTask.is_continue_training_rice_modal("提示 是否消耗5饭团继续进行修炼？ 取消 确定") is True
    assert NinjaCabinTrainingTask.is_continue_training_rice_modal("是否消耗5饭团开始修炼") is True
    assert NinjaCabinTrainingTask.is_continue_training_rice_modal("饭团不足，是否消耗30勾玉购买饭团？") is False
    assert NinjaCabinTrainingTask.is_continue_training_rice_modal("确认要取消修炼吗？") is False

    # 3. Verify against real captured screenshots when available in scratch
    if SCRATCH_DIR:
        v = VisionEngine(BASE_DIR / "assets" / "templates")
        cab_stuck = SCRATCH_DIR / "cabin_stuck.png"
        if cab_stuck.exists():
            cs_img = imread_unicode(cab_stuck)
            assert NinjaCabinTrainingTask.is_dispatch_modal_open(cs_img, v) is False, (
                "Confirm dialog over '修炼完成' icon must NOT be misclassified as open dispatch bar!"
            )
            assert NinjaCabinTrainingTask.should_update_trained_portrait(cs_img, v, False, True) is False, (
                "Dimmed confirm popup must NOT overwrite saved ninja portrait!"
            )
            cx, cy = NinjaCabinTrainingTask.find_confirm_button_xy(cs_img, v)
            assert 760 <= cx <= 860 and 500 <= cy <= 560, f"Unexpected confirm xy on cabin_stuck: {(cx, cy)}"

        cab_idle_now = SCRATCH_DIR / "dbg_cabin_now.png"
        cab_active_now = SCRATCH_DIR / "cabin_check_now.png"
        if cab_idle_now.exists():
            # CRITICAL: Idle '忍者修炼' + red dot shows Slot #1's default portrait, NOT the previously trained ninja!
            idle_img = imread_unicode(cab_idle_now)
            assert NinjaCabinTrainingTask.should_update_trained_portrait(idle_img, v, False, True) is False, (
                "Idle '忍者修炼' red-dot icon MUST NOT overwrite remembered ninja memory!"
            )
        if cab_active_now.exists():
            act_img = imread_unicode(cab_active_now)
            assert NinjaCabinTrainingTask.should_update_trained_portrait(act_img, v, True, False) is True
            p_act = NinjaCabinTrainingTask.extract_icon_portrait(act_img)
            assert NinjaCabinTrainingTask.portraits_match(p_act, p_act) is True
            if cab_idle_now.exists():
                p_idle = NinjaCabinTrainingTask.extract_icon_portrait(imread_unicode(cab_idle_now))
                assert NinjaCabinTrainingTask.portraits_match(p_act, p_idle) is False, (
                    "Different ninjas (风铭·戌时 vs 极刃·血影) must NOT match as same portrait!"
                )
            # Simulate idle cabin ('忍者修炼') with saved 風銘·戌時 portrait vs a select bar that does NOT contain them:
            # task MUST refuse to blindly train Slot #1 and return partial!
            cab_mod = SCRATCH_DIR / "dbg_cabin_modal.png"
            if cab_idle_now.exists() and cab_mod.exists():
                import tempfile
                idle_img = imread_unicode(cab_idle_now)
                mod_img = imread_unicode(cab_mod)  # Contains 极刃·血影..小椒, NOT 风铭·戌时
                with tempfile.TemporaryDirectory() as td_cab:
                    td_path = Path(td_cab)

                    class _MockCabinNav:
                        def __init__(self):
                            self.vision = v
                            self.strict_no_jade = True
                            self.taps = []
                            self._step = 0
                        def goto_home_entry(self, *a, **kw):
                            return True
                        def capture(self, **kw):
                            self._step += 1
                            return idle_img if self._step == 1 else mod_img
                        def tap(self, x, y, **kw):
                            self.taps.append((x, y))
                        def swipe(self, *a, **kw):
                            pass
                        def dismiss_reward_popups(self, *a, **kw):
                            pass
                        def sleep(self, *a, **kw):
                            pass
                        def return_home(self):
                            return True

                    nav_c = _MockCabinNav()
                    ctask = NinjaCabinTrainingTask(nav_c, DEFAULT_CONFIG)
                    ctask._memory_paths = lambda: (td_path / "last.png", td_path / "last.json")
                    ctask._save_trained_ninja_memory(portrait=p_act, fragment_name="风铭·戌时碎片")
                    res_c = ctask.run()
                    assert res_c.status == "partial" and "避免误练其他忍者" in res_c.summary, f"Unexpected mismatch result: {res_c}"
                    # Verify saved portrait was NOT overwritten by idle Slot #1 icon!
                    kept_p, kept_f = ctask._load_trained_ninja_memory()
                    assert kept_f == "风铭·戌时碎片" and NinjaCabinTrainingTask.portraits_match(kept_p, p_act), (
                        "Idle cabin run MUST preserve saved 风铭·戌时 portrait!"
                    )
                    # Verify 开始修炼 (x > 980, y > 620) was NEVER tapped!
                    assert not any(x > 980 and y > 620 for x, y in nav_c.taps), f"Must NOT tap 开始修炼 on wrong ninja! taps={nav_c.taps}"


def test_pure_jade_reward_modal_and_arena_goal_logic(tmp_path):
    """Verify free jade '恭喜获得 ×10 勾玉' is NOT falsely blocked + Arena goal-driven config/group detection."""
    import copy
    import numpy as np
    from nmd3.core.config import load_config
    from nmd3.core.navigator import GameNavigator
    from nmd3.tasks.duel_arena import ArenaDailyTask

    from nmd3.tasks.cabin_patrol import BeastPatrolTask

    # 1. Pure reward popup granting free jade must be accepted; purchase/cancel dialogs MUST remain blocked!
    assert GameNavigator.is_pure_reward_modal("恭喜获得", "恭喜获得 ×10 勾玉 确定") is True
    assert GameNavigator.is_pure_reward_modal("获得奖励", "×50 勾玉 ×10000 忍币 确定") is True
    assert GameNavigator.is_pure_reward_modal("签到成功", "×20 勾玉") is True
    assert GameNavigator.is_pure_reward_modal("提示", "是否消耗60勾玉购买？ 取消 确定") is False
    assert GameNavigator.is_pure_reward_modal("恭喜获得", "是否消耗30勾玉购买 取消") is False
    assert GameNavigator.is_pure_reward_modal("提示", "龙玉充值 一个龙玉 ¥6") is False
    assert GameNavigator.is_pure_reward_modal("", "×10 勾玉") is False

    # 2. Legacy duel.arena.run_arena_enabled / run_count / max_weekly_runs / extra_runs config migration
    p1 = tmp_path / "legacy_off.yaml"
    p1.write_text(
        "daily:\n  beast_patrol:\n    location: 忍村\n    duration_hours: 8\n"
        "duel:\n  arena:\n    run_arena_enabled: false\n    max_weekly_runs: 15\n    extra_runs: 2\n",
        encoding="utf-8",
    )
    c1 = load_config(p1)
    assert c1["daily"]["beast_patrol"]["location"] == "竹叶寨"
    assert "duration_hours" not in c1["daily"]["beast_patrol"]
    assert c1["duel"]["arena"]["first_group_entry"] is False
    assert c1["duel"]["arena"]["run_until_weekly_done"] is False
    for gone_k in ("run_arena_enabled", "run_count", "max_weekly_runs", "extra_runs", "rank_prestige_arena"):
        assert gone_k not in c1["duel"]["arena"], gone_k

    # 3. Verify timed maintenance pass automatically resumes pending rice-ball tasks once rice balls recover!
    from types import SimpleNamespace
    from nmd3.core.runner import DailyRunner
    from nmd3.tasks.base import TaskResult

    resumed_calls = []

    class _FakeResumeArena:
        task_id = "arena_daily"
        display_name = "模拟竞技场续跑"

        def __init__(self, nav, cfg):
            self.nav = nav
            self.cfg = cfg

        def is_enabled(self):
            return True

        def execute(self, force=False):
            resumed_calls.append(len(resumed_calls) + 1)
            # First resume still runs out of rice balls -> stays pending; second resume finishes 3/3 -> clears pending!
            still_short = len(resumed_calls) == 1
            return TaskResult(
                self.display_name,
                "partial" if still_short else "ok",
                "续跑中" if still_short else "周常3/3完成",
                needs_rice_ball_retry=still_short,
            )

    import nmd3.core.runner as _runner_mod
    orig_reg = _runner_mod.get_task_registry
    try:
        _runner_mod.get_task_registry = lambda: {"arena_daily": _FakeResumeArena}
        runner = DailyRunner.__new__(DailyRunner)
        runner.cfg = copy.deepcopy(DEFAULT_CONFIG)
        runner.TIMED_MAINTENANCE_IDS = ()
        runner._pending_rice_ball_ids = ["arena_daily"]
        runner._on_task_update = None
        runner.nav = SimpleNamespace(
            clear_expected_pages=lambda: None,
            return_home=lambda max_steps=6: True,
            capture=lambda **kw: np.zeros((720, 1280, 3), dtype=np.uint8),
            is_home=lambda _im: True,
            check_control=lambda: None,
        )
        runner._run_due_scheduled_game_events=lambda *args,**kw:0
        balance=[0]
        runner.vision = SimpleNamespace(read_rice_balls=lambda _im: balance[0])

        # Pass 1: rice=0 -> does NOT resume yet, keeps arena_daily pending
        runner.run_timed_maintenance_pass("测试饭团为0")
        assert resumed_calls == [] and runner._pending_rice_ball_ids == ["arena_daily"]
        # Pass 2: rice=2 -> resumes, still short -> keeps arena_daily pending
        balance[0]=2
        runner.run_timed_maintenance_pass("测试饭团恢复2")
        assert resumed_calls == [1] and runner._pending_rice_ball_ids == ["arena_daily"]
        # Pass 3: rice=3 -> resumes, finishes 3/3 -> clears pending list!
        balance[0]=3
        runner.run_timed_maintenance_pass("测试饭团恢复3")
        assert resumed_calls == [1, 2] and runner._pending_rice_ball_ids == []
    finally:
        _runner_mod.get_task_registry = orig_reg

    # 4. Arena weekly group detection on real screenshot vs blank ungrouped screen
    if SCRATCH_DIR:
        v = VisionEngine(BASE_DIR / "assets" / "templates")
        ar_p = SCRATCH_DIR / "exp_hub2_arena_inner.png"
        if ar_p.exists():
            assert ArenaDailyTask.is_already_in_weekly_group(imread_unicode(ar_p), v) is True
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        assert ArenaDailyTask.is_already_in_weekly_group(blank, v) is False

        p4_path = SCRATCH_DIR / "p04_select_8h.png"
        if p4_path.exists():
            p4_img = imread_unicode(p4_path)
            bp_task = BeastPatrolTask(SimpleNamespace(vision=v), DEFAULT_CONFIG)
            inv = bp_task._read_extra_food_inventory(p4_img)
            assert inv == {"炭烧牛排": 0, "肥美羊腿": 0, "牛奶": 0}, f"Bad patrol inventory read: {inv}"
            ok8, ef = bp_task._selected_row_matches_hours(p4_img, 8)
            assert ok8 is True and ef is not None, f"p04 must verify 竹叶寨 8小时 selected: {(ok8, ef)}"
            ok2, _ = bp_task._selected_row_matches_hours(p4_img, 2)
            assert ok2 is False, "8h row must NOT match expected_hours=2!"

        p5_path = SCRATCH_DIR / "p05_extra_food_modal.png"
        if p4_path.exists() and p5_path.exists():
            # Verify _select_extra_food on real p04 -> p05 safely rejects all 0-stock greyscale foods & dismisses popover!
            p4_img = imread_unicode(p4_path)
            p5_img = imread_unicode(p5_path)
            taps_ef = []
            frames_ef = [p5_img, p4_img]

            class _MockEfNav:
                def __init__(self):
                    self.vision = v
                def tap(self, x, y, **kw):
                    taps_ef.append((x, y))
                def swipe(self, *a, **kw):
                    pass
                def capture(self, **kw):
                    return frames_ef.pop(0) if frames_ef else p4_img

            bp_ef = BeastPatrolTask(_MockEfNav(), DEFAULT_CONFIG)
            picked, note, _ = bp_ef._select_extra_food(p4_img)
            assert picked is None and "背包无可用额外食物" in note and "炭烧牛排:0/肥美羊腿:0/牛奶:0" in note, (
                f"Expected safe 0-stock extra food skip, got {(picked, note)}"
            )
            # First tap hits '+' button (~1206, 471), second tap dismisses popover cleanly (~640, 443), NEVER hits food or 开始巡逻!
            assert len(taps_ef) == 2 and taps_ef[0][0] >= 1150 and taps_ef[1][0] == 640, f"Bad extra-food taps: {taps_ef}"


def test_2026_12_25_update_dynamic_tabs_s0_arena_promo():
    """2026-12-25 game update & live log regressions:
    1. Call Bounty parse_call_counts decodes RapidOCR 'O'/'〇' -> 0 and 'I'/'l'/'|' -> 1 (fixes S=0 still camping!).
    2. SummonFreeTask._find_and_select_banner scrolls sidebar and taps real OCR coords (immune to new UP pools).
    3. ArenaDailyTask distinguishes Figure 1 pre-group splash vs Figure 2 in-group lobby vs unknown loading frame.
    4. CombatAdapter mid-run Arena '挑战成功' banner with active HUD does NOT abort as settlement.
    5. GameNavigator classifies dimmed holiday gift modals ('万事顺意礼包') as promo_popup (NOT 'patrol' from
       Home's '通灵兽巡逻2次' tracker!), claims strictly-free '免费领取' without touching ¥78, and locates shifted
       Home icons ('忍者小屋'/'通灵兽') on returning/alt accounts.
    6. Zero adb.keyevent(4) calls anywhere under nmd3/tasks/ or nmd3/core/navigator.py.
    """
    import copy
    import numpy as np
    from types import SimpleNamespace
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import TextBox
    from nmd3.tasks.assembly import BountyDailyTask
    from nmd3.tasks.duel_arena import ArenaDailyTask
    from nmd3.tasks.shop_summon import SummonFreeTask

    # 1. S=O / SS+=0 OCR confusion fix (exact live OCR string from 2026-12-25 scroll!)
    assert BountyDailyTask.parse_call_counts("7剩余奖励次数：S悬赏：O/SS+悬赏：0") == (0, 0)
    assert BountyDailyTask.parse_call_counts("剩余奖励次数：S悬赏：1/SS+悬赏：0") == (1, 0)
    assert BountyDailyTask.parse_call_counts("召令悬赏 剩余奖励次数： S悬赏：0SS+悬赏：0") == (0, 0)
    assert BountyDailyTask.parse_call_counts("S悬赏: I / SS+悬赏: O") == (1, 0)
    assert BountyDailyTask.parse_call_counts("SS+悬赏：1") == (None, 1)
    assert BountyDailyTask.parse_call_counts("SS+级 距离悬赏令失效") == (None, None)

    # 2. SummonFreeTask._find_and_select_banner: scrolls down when 白银武库 is off-screen, taps real OCR coords!
    blank_a = np.zeros((720, 1280, 3), dtype=np.uint8)
    blank_b = np.full((720, 1280, 3), 25, dtype=np.uint8)
    state_sm = {"scrolled": False, "selected": False, "taps": [], "swipes": 0}

    class _FakeSummonVision:
        def has_text(self, img, kws, roi=None):
            if roi and roi[0] >= 500:
                return state_sm["selected"] and any(k in ("白银武库", "送铁锤") for k in kws)
            return False

        def find_text(self, img, kws, roi=None, exact=False):
            if state_sm["scrolled"] and any("白银" in k for k in kws):
                return TextBox("白银武库", 0.98, 45, 505, 160, 540)
            return None

        def read_text_concat(self, img, roi=None):
            return "白银武库 送铁锤" if state_sm["selected"] else "历战成锋 极刃血影"

        def screen_diff(self, a, b, roi=None):
            return 25.0 if a is not b else 0.0

    class _FakeSummonNav:
        def __init__(self):
            self.vision = _FakeSummonVision()

        def capture(self, **kw):
            return blank_b if state_sm["scrolled"] else blank_a

        def swipe(self, *a, **kw):
            state_sm["swipes"] += 1
            state_sm["scrolled"] = True

        def tap(self, x, y, **kw):
            state_sm["taps"].append((x, y))
            if 45 <= x <= 160 and 505 <= y <= 540:
                state_sm["selected"] = True

    sf = SummonFreeTask(_FakeSummonNav(), copy.deepcopy(DEFAULT_CONFIG))
    res_frame = sf._find_and_select_banner(
        ["白银武库", "白银"],
        ["白银武库", "送铁锤"],
        (560, 100, 1275, 712),
        strict_verify_fn=SummonFreeTask.is_verified_silver_armory_screen,
    )
    assert res_frame is not None and state_sm["swipes"] == 1 and state_sm["taps"] == [(102, 522)], state_sm
    # Silver key OCR tolerance when RapidOCR drops thin '1' in '3/1 召唤一次' -> '3/召唤一次'
    assert SummonFreeTask.parse_silver_key_count("3/召唤一次", "3/10召唤十次") == 3
    assert SummonFreeTask.parse_silver_key_count("乎1/1召唤一次") == 1
    assert SummonFreeTask.parse_silver_key_count("0/召唤一次") == 0
    assert SummonFreeTask.parse_silver_key_count("4000 召唤一次") is None

    # 3. Arena Figure 1 (not_in_group) vs Figure 2 (in_group) vs unknown transition frame
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    v_fig1 = SimpleNamespace(read_text_concat=lambda _i, roi=None: "竞技场 你的忍王之旅即将开始 50名玩家共同参加小组赛 经典模式")
    v_fig2 = SimpleNamespace(read_text_concat=lambda _i, roi=None: "组别榜 好友榜 周常挑战 距离奖杯结算 经典模式")
    v_unk = SimpleNamespace(read_text_concat=lambda _i, roi=None: "")
    assert ArenaDailyTask.is_pre_group_splash(blank, v_fig1) is True
    assert ArenaDailyTask.check_weekly_group_state(blank, v_fig1) == "not_in_group"
    assert ArenaDailyTask.is_pre_group_splash(blank, v_fig2) is False
    assert ArenaDailyTask.check_weekly_group_state(blank, v_fig2) == "in_group"
    assert ArenaDailyTask.check_weekly_group_state(blank, v_unk) == "unknown"

    # 3b. Weekly Monday 05:00 reset key boundary (Mon 04:59 belongs to previous week; Mon 05:00 starts new week!)
    from datetime import datetime, timedelta, timezone
    from nmd3.tasks.shop_summon import ShopAllInOneTask
    cn = timezone(timedelta(hours=8))
    sat_late = datetime(2026, 12, 26, 23, 30, tzinfo=cn)
    sun_0504 = datetime(2026, 12, 27, 5, 4, tzinfo=cn)
    sun_0505 = datetime(2026, 12, 27, 5, 5, tzinfo=cn)
    mon_0500 = datetime(2026, 12, 28, 5, 0, tzinfo=cn)
    assert ShopAllInOneTask._ss_scroll_week_key(sun_0504) == ShopAllInOneTask._ss_scroll_week_key(sat_late)
    assert ShopAllInOneTask._ss_scroll_week_key(sun_0505) != ShopAllInOneTask._ss_scroll_week_key(sun_0504)
    assert ShopAllInOneTask._ss_scroll_week_key(mon_0500) == ShopAllInOneTask._ss_scroll_week_key(sun_0505)

    # 3c. Figure-1 pre-group '疾风模式' matches '得分翻倍' when calligraphy '疾风' OCRs as '派风', and handles group-picker step!
    fg_stage = {"step": 0, "taps": []}
    class _FakeFig1Vision:
        def read_text_concat(self, _i, roi=None):
            if fg_stage["step"] == 0:
                return "竞技场 你的忍王之旅即将开始 50名玩家共同参加小组赛 派风 得分翻倍 经典 模式"
            if fg_stage["step"] == 1:
                return "选择小组 确认进组 高阶"
            return "随机祝福 备战道具 开始游戏"
        def find_text(self, _i, kws, roi=None):
            if fg_stage["step"] == 0 and "得分翻倍" in kws:
                return TextBox("得分翻倍", 0.99, 722, 546, 785, 566)
            if fg_stage["step"] == 1 and "确认进组" in kws:
                return TextBox("确认进组", 0.98, 580, 500, 700, 545)
            return None
        def has_text(self, _i, kws, roi=None):
            return fg_stage["step"] >= 2 and any(k in ("开始游戏", "备战道具") for k in kws)
        def has_paid_currency(self, _i, roi, is_price_strip=False):
            return False
        def read_rice_balls(self, _i, on_prep_screen=False):
            return 0  # cleanly exits Prep right after proving both clicks reached Prep!
    class _FakeFig1Nav:
        vision = _FakeFig1Vision()
        def capture(self, **kw):
            return blank
        def tap(self, x, y, **kw):
            fg_stage["taps"].append((x, y))
            fg_stage["step"] += 1
    fg_res = ArenaDailyTask.run_single_arena_match(
        _FakeFig1Nav(), SimpleNamespace(), copy.deepcopy(DEFAULT_CONFIG["duel"]["arena"]), "疾风模式", "测试进组"
    )
    assert fg_res == "no_ticket" and len(fg_stage["taps"]) == 3, (fg_res, fg_stage)
    assert 680 <= fg_stage["taps"][0][0] <= 730 and 546 <= fg_stage["taps"][0][1] <= 566, fg_stage["taps"]
    assert fg_stage["taps"][1] == (640, 522), fg_stage["taps"]

    # 3d. Daily rank reward bar MUST reject pre-21:00 countdowns ('10小时08分', '45分', '30秒') & accept '现在点击领取!'
    orange_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    orange_img[420:465, 160:860] = (15, 165, 255)  # BGR vivid orange bar (HSV H≈19, S≈240, V=255)
    v_cd_hr = SimpleNamespace(read_text_concat=lambda _i, roi=None: "当前排名奖励 x1325 10小时08分", find_all_text=lambda *_a, **_k: [])
    v_cd_min = SimpleNamespace(read_text_concat=lambda _i, roi=None: "当前排名奖励 x1325 45分", find_all_text=lambda *_a, **_k: [])
    v_claim = SimpleNamespace(read_text_concat=lambda _i, roi=None: "当前排名奖励 现在点击领取!", find_all_text=lambda *_a, **_k: [])
    assert ArenaDailyTask.find_daily_rank_reward_bar(orange_img, v_cd_hr) is None
    assert ArenaDailyTask.find_daily_rank_reward_bar(orange_img, v_cd_min) is None
    assert ArenaDailyTask.find_daily_rank_reward_bar(orange_img, v_claim) is not None

    # 3e. Login screen with channel SDK ad ('小米游戏|新人福利' covering '登录'): closes ad X FIRST, NEVER taps '登录'!
    ad_taps = []
    ad_stage = {"closed": False}

    class _FakeLoginAdVision:
        def match_template(self, *_a, **_k):
            return None
        def read_text_zones(self, _img, rois):
            return "登录 适龄提示 开场动画" if ad_stage["closed"] else "小米游戏新人福利 新人首单低至1折 登录 适龄提示 开场动画 本期不再提醒"
        def read_text_concat(self, _img, roi=None):
            return "登录 适龄提示 开场动画" if ad_stage["closed"] else "小米游戏新人福利 新人首单低至1折 原价6元 无需领券支付时直减 登录 本期不再提醒"
        def find_close_x_button(self, _img, roi=None):
            return None if ad_stage["closed"] else (895, 172)
        def find_text(self, _img, kws, roi=None, exact=False):
            if ad_stage["closed"] and "登录" in (kws if isinstance(kws, list) else [kws]):
                return TextBox("登录", 0.99, 600, 515, 680, 555)
            return None
        def find_all_text(self, *_a, **_k):
            return []
        def ocr_multi_roi(self, *_a, **_k):
            return []

    class _FakeLoginAdAdb:
        action_delay_ms = 0
        def screencap(self):
            return blank
        def tap(self, x, y, **_k):
            ad_taps.append((x, y))
            if (x, y) == (895, 172):
                ad_stage["closed"] = True

    ad_nav = GameNavigator(_FakeLoginAdAdb(), _FakeLoginAdVision(), copy.deepcopy(DEFAULT_CONFIG))
    ad_nav._speed_cfg["wait_mult"] = 0.01
    ad_nav._speed_cfg["min_wait"] = 0.0
    ad_nav._handle_global_popups_inner(blank)
    assert ad_taps[0] == (895, 172), f"Must close login ad X first, got {ad_taps}"
    assert (640, 535) in ad_taps[1:], f"Must click 登录 after ad closes, got {ad_taps}"

    # 3f. Clan Boss room: opens right drawer -> invites online clanmates (skips 离线) -> sends Family Chat message!
    from nmd3.tasks.clan import ClanDailyTask
    cb_state = {"step": "room", "taps": []}

    class _FakeClanBossVision:
        def has_text(self, _i, kws, roi=None):
            if cb_state["step"] == "room":
                return False
            if cb_state["step"] == "list":
                return any(k in ("邀请族员", "聊天") for k in kws)
            if cb_state["step"] == "chat":
                return any(k in ("邀请族员", "聊天", "发送消息", "忍阶限制") for k in kws)
            return False
        def find_text(self, _i, kws, roi=None):
            if cb_state["step"] == "room" and "点击邀请族员" in kws:
                return TextBox("点击邀请族员", 0.99, 320, 365, 455, 396)
            if cb_state["step"] == "list" and "聊天" in kws:
                return TextBox("聊天", 0.99, 1010, 75, 1072, 106)
            if cb_state["step"] == "chat" and "发送消息" in kws:
                return TextBox("发送消息", 0.99, 980, 560, 1116, 600)
            return None
        def ocr(self, _i, roi=None):
            if cb_state["step"] == "list":
                return [
                    TextBox("邀请", 0.99, 1170, 145, 1245, 175),
                    TextBox("离线", 0.99, 1170, 235, 1245, 265),
                ]
            return []
        def screen_diff(self, *_a, **_k):
            return 0.0

    class _FakeClanBossNav:
        vision = _FakeClanBossVision()
        def capture(self, **_k):
            return blank
        def swipe(self, *_a, **_k):
            pass
        def tap(self, x, y, **_k):
            cb_state["taps"].append((x, y))
            if cb_state["step"] == "room" and 320 <= x <= 455:
                cb_state["step"] = "list"
            elif cb_state["step"] == "list" and 1010 <= x <= 1072 and 75 <= y <= 106:
                cb_state["step"] = "chat"

    cb_task = ClanDailyTask(_FakeClanBossNav(), copy.deepcopy(DEFAULT_CONFIG))
    inv_cnt, chat_ok = cb_task._invite_clan_members_and_chat(blank)
    assert inv_cnt == 1 and chat_ok is True, (inv_cnt, chat_ok, cb_state["taps"])
    assert (1207, 160) in cb_state["taps"] and (1048, 580) in cb_state["taps"], cb_state["taps"]

    # 3g. Unified invite priority (ZERO conflict between auto_accept_clan_bounty_invite & auto_reject_invite!):
    #     - Accepts A级每日悬赏 & 家族首领 (clicks 同意 -> 准备) even when home_shop/home_mail match behind dimmed Home!
    #     - Rejects unrelated 3V3 invites (clicks 拒绝) when both switches are ON!
    assert GameNavigator.classify_team_invite("来自好友 青灯·糖糖 A级每日悬赏 青炎剑") == "bounty"
    assert GameNavigator.classify_team_invite("来自族员 家族Boss 青面鬼") == "clan_boss"
    assert GameNavigator.classify_team_invite("来自好友 3V3排位 邀请") == "other"

    def _run_invite_case(banner_txt: str, accept_on: bool, reject_on: bool):
        taps = []
        stage = {"s": 0}
        cfg_i = copy.deepcopy(DEFAULT_CONFIG)
        cfg_i["safety"]["auto_accept_clan_bounty_invite"] = accept_on
        cfg_i["safety"]["auto_reject_invite"] = reject_on

        class _FakeInvVision:
            def match_template(self, _i, name, roi=None, threshold=0.8):
                if name == "btn_reject" and stage["s"] == 0:
                    return (471, 528, 0.99)
                if name in ("home_shop", "home_summon", "home_mail"):
                    return (572, 647, 0.99)  # simulates dimmed Home behind invite overlay!
                return None
            def mean_brightness(self, _i, roi=None):
                return 120.0 if stage["s"] >= 2 else 40.0  # dimmed on invite & in-room; bright on Home (s>=2)
            def read_text_concat(self, _i, roi=None):
                if stage["s"] == 0:
                    return banner_txt
                if stage["s"] == 1:
                    return "准备 最大接力次数" if (roi and roi[0] >= 800) else "青炎剑 点击邀请好友 队长"
                return ""
            def find_text(self, _i, kws, roi=None, exact=False):
                if stage["s"] == 0 and any(k in ("同意", "接受") for k in (kws if isinstance(kws, list) else [kws])):
                    return TextBox("同意", 0.99, 775, 505, 847, 547)
                if stage["s"] == 1 and "准备" in (kws if isinstance(kws, list) else [kws]):
                    return TextBox("准备", 0.99, 1076, 643, 1153, 688)
                return None
            def find_all_text(self, *_a, **_k):
                return []
            def ocr_multi_roi(self, *_a, **_k):
                return []
            def read_text_zones(self, *_a, **_k):
                return ""

        class _FakeInvAdb:
            action_delay_ms = 0
            def screencap(self):
                return blank
            def screencap_fast(self):
                return blank
            def tap(self, x, y, **_k):
                taps.append((x, y))
                if (x, y) == (811, 526):
                    stage["s"] = 1
                elif (x, y) == (1114, 665):
                    stage["s"] = 2  # simulated return to Home after fight
                elif (x, y) == (471, 528):
                    stage["s"] = 2

        nav_i = GameNavigator(_FakeInvAdb(), _FakeInvVision(), cfg_i)
        nav_i._speed_cfg["wait_mult"] = 0.01
        nav_i._speed_cfg["min_wait"] = 0.0
        nav_i._handle_global_popups_inner(blank)
        return taps

    # Both switches ON: Bounty & Clan Boss ACCEPTED (同意 -> 准备); 3V3 REJECTED (拒绝)!
    assert _run_invite_case("来自好友 青灯·糖糖 A级每日悬赏", True, True) == [(811, 526), (1114, 665)]
    assert _run_invite_case("来自族员 家族Boss 青面鬼", True, True) == [(811, 526), (1114, 665)]
    assert _run_invite_case("来自好友 3V3 邀请", True, True) == [(471, 528)]
    # Accept OFF + Reject ON: Bounty REJECTED (拒绝)!
    assert _run_invite_case("来自好友 青灯·糖糖 A级每日悬赏", False, True) == [(471, 528)]

    # 3h. Bounty MVP early-Ult 11 burst: detects WARNING!! red banner, holds 3式 until boss_exposed, fires 1式 -> 1式 -> 3式!
    from nmd3.tasks.base import CombatAdapter
    warn_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    warn_img[250:410, 320:960] = (10, 15, 240)  # vivid crimson WARNING!! banner
    assert CombatAdapter.has_boss_warning_banner(warn_img) is True
    assert CombatAdapter.has_boss_warning_banner(blank) is False

    # 3i. Multi-UP-banner 10-day sign-in: gold-bar detector works on BOTH Red & Blue skins (never confused by blue cards!)
    ten_pop = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Simulate Blue theme: Day 2..10 locked cards are bright blue (B=240, G=160, R=80 -> gold_px=0!)
    for ry in (370, 560):
        for cx in (245, 440, 635, 830, 1025):
            ten_pop[ry - 82 : ry - 45, cx - 72 : cx + 72] = (240, 160, 80)
    # Day 1 unlocked card is bright yellow-gold (BGR: B=40, G=200, R=250 -> HSV H≈23, S≈214, V=250!)
    ten_pop[370 - 82 : 370 - 45, 245 - 72 : 245 + 72] = (40, 200, 250)
    assert SummonFreeTask._10day_card_gold_pixels(ten_pop, 245, 370) >= 1200
    assert SummonFreeTask._10day_card_gold_pixels(ten_pop, 440, 370) == 0
    assert SummonFreeTask._10day_card_gold_pixels(ten_pop, 635, 560) == 0

    # 3j. Limited-event weapon-lore page (雪原剑客行 etc.): skips claimed red-slash rows, detects unclaimed rows!
    from nmd3.tasks.basic_daily import LimitedEventTask
    assert LimitedEventTask._is_weapon_lore_page("不为人知的忍界秘闻，将带来惊喜的礼物。 前往获取") is True
    lore_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Row 1 claimed (crimson claw-slashes right of title x=890..990, y=295..335)
    lore_img[295:335, 900:960] = (15, 20, 220)
    # Row 2 unclaimed (zero red pixels right of title x=935..1040, y=355..390)
    v_lore = SimpleNamespace(
        ocr=lambda _i, roi=None: [
            TextBox("白雪隐寒芒", 0.98, 750, 300, 892, 330),
            TextBox("踏雪寻白狼", 0.98, 790, 355, 935, 385),
            TextBox("前往获取", 0.99, 800, 515, 905, 545),
        ]
    )
    uncl = LimitedEventTask.find_unclaimed_weapon_lore_rows(lore_img, v_lore)
    assert len(uncl) == 1 and uncl[0][2] == "踏雪寻白狼", uncl

    # 4. Holiday gift popup ('万事顺意礼包') with dimmed Home '通灵兽巡逻2次' MUST classify as promo_popup, NOT patrol!
    assert GameNavigator._looks_like_promo_gift_popup(
        "通灵兽巡逻2次 万事顺意礼包 距离活动结束：2天23小时 免费领取 ￥78购买 限购一次"
    ) is True
    assert GameNavigator._looks_like_promo_gift_popup(
        "超值特惠 外观商店 限购商店 神秘商店 限购一次",
        bot_bar="超值特惠 外观商店 限购商店 神秘商店",
    ) is False

    # 5. Promo free-claim guard: clicks '免费领取' (Row 1), NEVER touches '¥78 购买' (Row 2)
    promo_taps = []

    class _FakePromoVision:
        def find_all_text(self, img, kws, roi=None):
            if len(promo_taps) == 0:
                return [TextBox("免费领取", 0.99, 690, 365, 785, 395)]
            return []

        def read_text_concat(self, img, roi=None):
            if roi and roi[1] >= 440:
                return "万事喜乐豪礼 价值¥168 ¥78购买"
            return "万事平安小礼 免费领取 x1 x10000"

        def has_paid_currency(self, img, roi, is_price_strip=False):
            return False

        def is_safe_non_jade_roi(self, img, roi, strict_no_jade=True):
            return True

    class _FakePromoAdb:
        def tap(self, x, y, **kw):
            promo_taps.append((x, y))

        def screencap(self):
            return blank

        def screencap_fast(self):
            return blank

    pnav = GameNavigator(_FakePromoAdb(), _FakePromoVision(), copy.deepcopy(DEFAULT_CONFIG))
    pnav.dismiss_reward_popups = lambda n=3: 0
    c_free, _ = pnav._claim_free_in_promo_popup(blank)
    assert c_free == 1 and promo_taps == [(737, 380)], (c_free, promo_taps)

    # 6. Zero keyevent(4) calls in tasks/ or navigator.py
    for py_path in list((BASE_DIR / "nmd3" / "tasks").glob("*.py")) + [BASE_DIR / "nmd3" / "core" / "navigator.py"]:
        src_lines = py_path.read_text(encoding="utf-8").splitlines()
        bad_lines = [ln for ln in src_lines if "keyevent(" in ln and not ln.lstrip().startswith("#")]
        assert not bad_lines, f"Forbidden keyevent() found in {py_path.name}: {bad_lines}"


def test_3v3_full_flow_route_hook_boss_shop_reputation_and_alt_fixes(tmp_path: Path):
    """回归：3V3全流程（延迟跑法接口/前后半段解析/卡片商店安全买卡/真Boss判定/1-7卡组识别/
    全段位动态每日任务/今天HH:MM信誉日志）+ 回流小号弹窗与入口修复。"""
    import copy
    import json
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.route import (
        Route,
        RouteAction,
        RoutePlayer,
        get_3v3_route_provider,
        import_route_file,
        parse_delay_route_text,
        register_3v3_route_provider,
        resolve_route,
    )
    from nmd3.core.vision import TextBox
    from nmd3.tasks.base import CombatAdapter
    from nmd3.tasks.duel_arena import Mode3v3Task
    from nmd3.tasks.shop_summon import MaotaiGiftTask

    # 1. Delay-tap (延迟点击) route text parser: relative ms/s + aliases + standalone sleep/tap + absolute t x y
    script = """
    # 炎之窟前半段测试
    延迟 500 跳
    +320ms 下滑
    sleep(400)
    tap(1090, 622)
    2.50 主武器
    """
    acts = parse_delay_route_text(script)
    assert len(acts) == 4, acts
    assert abs(acts[0].t - 0.5) < 1e-4 and (acts[0].x, acts[0].y) == (1090, 622)
    assert abs(acts[1].t - 0.82) < 1e-4 and (acts[1].x, acts[1].y) == (190, 622)
    assert abs(acts[2].t - 1.22) < 1e-4 and (acts[2].x, acts[2].y) == (1090, 622)
    assert abs(acts[3].t - 2.50) < 1e-4 and (acts[3].x, acts[3].y) == (380, 622)

    # 2. LDPlayer .record JSON import + segment="first"/"second" resolution + custom route provider hook
    ld_rec = tmp_path / "ld_macro.record"
    ld_rec.write_text(json.dumps({
        "recordInfo": {"resolutionWidth": 1600, "resolutionHeight": 900},
        "operations": [
            {"timing": 1000, "operationId": "PutMultiTouch", "points": [{"x": 1362, "y": 777, "state": 1}]},
            {"timing": 1500, "operationId": "PutMultiTouch", "points": [{"x": 238, "y": 777, "state": 1}]},
        ],
    }), encoding="utf-8")
    r_seg2 = import_route_file(ld_rec, name="炎窟后半", difficulty="新手", map_name="炎之窟", style="speed", root=tmp_path, segment="second")
    assert r_seg2.segment == "second" and r_seg2.action_count == 2
    assert abs(r_seg2.actions[0].x - 1090) <= 2 and abs(r_seg2.actions[1].t - 0.5) < 1e-3
    assert resolve_route("3v3", "炎之窟", "speed", root=tmp_path, difficulty="新手", segment="second") is not None
    assert resolve_route("3v3", "炎之窟", "speed", root=tmp_path, difficulty="新手", segment="first") is None

    # External route provider hook + async RoutePlayer stop-watcher
    hook_calls = []
    custom_r = Route(name="hook_r", mode="3v3", difficulty="新手", map_name="炎之窟", segment="first",
                     actions=[RouteAction(t=0.01, kind="tap", x=1090, y=622), RouteAction(t=5.0, kind="tap", x=190, y=622)])
    register_3v3_route_provider(lambda d, m, s: (hook_calls.append((d, m, s)) or custom_r))
    try:
        assert get_3v3_route_provider() is not None
        tapped = []
        checks = [0]
        def _stop():
            checks[0] += 1
            return "boss" if checks[0] >= 2 else ""
        reason = RoutePlayer(
            custom_r,
            tap=lambda x, y: tapped.append((x, y)),
            swipe=lambda *a: None,
            should_stop=_stop,
            async_stop_watcher=True,
            stop_check_interval=0.05,
        ).play()
        assert reason == "boss" and (1090, 622) in tapped, (reason, tapped)
    finally:
        register_3v3_route_provider(None)

    # 3. Tier-agnostic 3V3 每日任务 parsing (初心 0/2, 1020/2000, 领取, 已领取) & solo_mode target completion
    boxes = [
        TextBox("累计对BOSS造成10万伤害", 0.99, 542, 217, 792, 243),
        TextBox("领取", 0.99, 1012, 215, 1072, 248),
        TextBox("参加3场3V3比赛", 0.99, 541, 326, 704, 353),
        TextBox("1/3", 0.99, 1092, 301, 1137, 330),
        TextBox("3v3中累计击杀2个boss", 0.99, 540, 436, 769, 462),
        TextBox("1/2", 0.99, 1092, 410, 1136, 440),
        TextBox("收集2000个金鱼币", 0.99, 540, 545, 725, 572),
        TextBox("1020/2000", 0.99, 1001, 519, 1136, 548),
    ]
    prog = Mode3v3Task.parse_daily_progress_boxes(boxes)
    assert prog == {"伤害": (1, 1), "参加3场": (1, 3), "击杀": (1, 2), "金鱼币": (1020, 2000)}, prog
    assert not Mode3v3Task.daily_target_met(prog, 5, solo_mode=True)
    prog_done4 = {"伤害": (1, 1), "参加3场": (1, 1), "击杀": (1, 1), "金鱼币": (1, 1)}
    assert Mode3v3Task.daily_target_met(prog_done4, 5, solo_mode=True)
    prog_with_team = {**prog_done4, "组队参加": (0, 1)}
    assert Mode3v3Task.daily_target_met(prog_with_team, 5, solo_mode=True)

    # 4. Reputation log parser handles BOTH '今天HH:MM' and 'MM-DD HH:MM' + protected passive rows
    rep = Mode3v3Task.parse_reputation(
        "信誉分：100 信誉经验：205599 匹配赛 今天14:31 +0 +1 正常比赛结算 匹配赛 今天14:08 +0 +118 正常比赛结算 "
        "匹配赛 02-02 22:50 -0 -0 消极比赛（信誉等级保护）",
        today="12-25",
    )
    assert rep["score"] == 100 and rep["today_matches"] == 2 and rep["today_passive"] == 0, rep

    # 5. Live-captured 3V3 frames verification (if present locally in logs/3v3_exp)
    exp_dir = BASE_DIR / "logs" / "3v3_exp"
    if (exp_dir / "live_test1" / "cards_after_3_5s.png").exists():
        cimg = cv2.imread(str(exp_dir / "live_test1" / "cards_after_3_5s.png"))
        assert Mode3v3Task.detect_active_card_group(cimg) == 1
    if (exp_dir / "match_run3" / "014_028.2s_combat_boss.png").exists():
        # Lava runner frame MUST NOT trigger 3V3 Boss detector!
        lava_run = cv2.imread(str(exp_dir / "match_run3" / "014_028.2s_combat_boss.png"))
        assert CombatAdapter.is_3v3_boss_battle(lava_run) is False
        assert CombatAdapter._has_bottom_run_controls(lava_run) is True
    if (exp_dir / "match_run3" / "037_071.0s_combat_boss.png").exists():
        boss1 = cv2.imread(str(exp_dir / "match_run3" / "037_071.0s_combat_boss.png"))
        assert CombatAdapter.is_3v3_boss_battle(boss1) is True
    if (exp_dir / "match_run3" / "075_151.1s_combat_no_hud.png").exists():
        lava_seg2 = cv2.imread(str(exp_dir / "match_run3" / "075_151.1s_combat_no_hud.png"))
        assert CombatAdapter._has_bottom_run_controls(lava_seg2) is True
        assert CombatAdapter.is_3v3_boss_battle(lava_seg2) is False

    # 6. 3V3 Card Shop auto-buy strictly skips banned cards (能量奉献/贪婪之壶) AND coins==0 flash!
    shop_taps = []
    class _ShopVision:
        def __init__(self, coins_txt):
            self.coins_txt = coins_txt
        def read_text_concat(self, img, roi=None):
            if roi and roi[1] >= 400:
                return ""
            return self.coins_txt
        def ocr(self, img, roi=None):
            return [
                TextBox("345", 0.99, 240, 255, 290, 280), TextBox("能量奉献", 0.99, 255, 445, 335, 475),
                TextBox("自身忍术能量清空", 0.99, 240, 495, 355, 525),
                TextBox("600", 0.99, 465, 255, 515, 280), TextBox("群体缴械", 0.99, 480, 445, 560, 475),
                TextBox("禁止敌方所有玩家使用武器", 0.99, 460, 495, 580, 525),
                TextBox("550", 0.99, 690, 255, 740, 280), TextBox("勇气战鼓", 0.99, 705, 445, 785, 475),
                TextBox("我方全员攻击力提升14%", 0.99, 685, 495, 810, 525),
                TextBox("80", 0.99, 915, 255, 955, 280), TextBox("贪婪之壶", 0.99, 930, 445, 1010, 475),
                TextBox("消耗40金鱼币和最大生命值", 0.99, 910, 495, 1030, 525),
            ]
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    snav = SimpleNamespace(
        vision=_ShopVision("422"),
        adb=SimpleNamespace(tap=lambda x, y, **kw: shop_taps.append((x, y))),
    )
    ca = CombatAdapter(snav)
    # 422 coins: only banned cards (345, 80) are <= 422 -> MUST buy nothing!
    ok_s, rem_s = ca._handle_3v3_card_shop(blank, "test", set())
    assert ok_s is False and rem_s == 422 and shop_taps == []
    # 0 coins (flash): MUST buy nothing!
    snav.vision = _ShopVision("")
    ok_s, rem_s = ca._handle_3v3_card_shop(blank, "test", set())
    assert ok_s is False and rem_s == 0 and shop_taps == []
    # 1200 coins: buys BOTH 群体缴械 (600) AND 勇气战鼓 (550) sequentially while skipping banned cards!
    snav.vision = _ShopVision("1200")
    bought = set()
    ok1, rem1 = ca._handle_3v3_card_shop(blank, "test", bought)
    assert ok1 is True and rem1 == 600 and shop_taps == [(520, 370)] and bought == {1}, (ok1, rem1, shop_taps, bought)
    snav.vision = _ShopVision("")  # teammate toast hides coins -> uses fallback_coins=600!
    ok2, rem2 = ca._handle_3v3_card_shop(blank, "test", bought, fallback_coins=rem1)
    assert ok2 is True and rem2 == 50 and shop_taps == [(520, 370), (745, 370)] and bought == {1, 2}, (ok2, rem2, shop_taps, bought)

    # 6b. Relay & Settlement Auto-Like switches default OFF in DEFAULT_CONFIG & config.example.yaml
    import yaml as _yaml
    assert DEFAULT_CONFIG["duel"]["mode_3v3"]["relay_enabled"] is False
    assert DEFAULT_CONFIG["duel"]["mode_3v3"]["auto_like_teammates"] is False
    ex_cfg = _yaml.safe_load((BASE_DIR / "config.example.yaml").read_text(encoding="utf-8"))
    assert ex_cfg["duel"]["mode_3v3"]["relay_enabled"] is False
    assert ex_cfg["duel"]["mode_3v3"]["auto_like_teammates"] is False

    # Live-captured settlement screen 4 👍 detection & auto_like=True vs False gating
    settle_pre = exp_dir / "match_run3" / "159_304.3s_settle_step.png"
    settle_s4 = exp_dir / "match_run3" / "160_307.2s_settle_step.png"
    if settle_pre.exists() and settle_s4.exists():
        img_s4_pre = cv2.imread(str(settle_pre))
        img_s4 = cv2.imread(str(settle_s4))
        assert CombatAdapter.detect_3v3_settle_like_buttons(img_s4_pre) == []
        like_pts = CombatAdapter.detect_3v3_settle_like_buttons(img_s4)
        assert len(like_pts) == 2 and abs(like_pts[0][0] - 152) <= 10 and abs(like_pts[1][0] - 730) <= 10, like_pts
        for do_like in (False, True):
            l_adb_taps = []
            l_nav_taps = []
            l_step = [0]
            class _LikeNav:
                vision = SimpleNamespace(
                    ocr=lambda _i: (
                        [TextBox("分享和收藏", 0.99, 20, 670, 95, 700), TextBox("确定", 0.99, 1080, 650, 1215, 700)]
                        if l_step[0] == 0 else [TextBox("3V3决斗场", 0.99, 100, 20, 300, 60)]
                    )
                )
                adb = SimpleNamespace(
                    screencap=lambda: blank,
                    tap=lambda x, y, **kw: l_adb_taps.append((x, y)),
                )
                def check_control(self): pass
                def save_shot(self, *a, **kw): pass
                def tap(self, x, y, **kw):
                    l_nav_taps.append((x, y))
                    l_step[0] += 1
            assert CombatAdapter(_LikeNav())._clear_3v3_settlement("like_t", img_s4, save_settlement=False, auto_like=do_like) is True
            assert len(l_nav_taps) == 1
            if do_like:
                assert len(l_adb_taps) == 2 and abs(l_adb_taps[0][0] - 152) <= 10 and abs(l_adb_taps[1][0] - 730) <= 10, l_adb_taps
            else:
                assert l_adb_taps == [], l_adb_taps

    # Synthetic pitch-black frame (dark-map 暗之狱 guard) MUST NOT trigger is_3v3_boss_battle!
    assert CombatAdapter.is_3v3_boss_battle(blank) is False

    # Verify allow_relay=False taps 跳过 immediately (ZERO backup ninja slot clicks!) vs allow_relay=True clicks (445,365)
    for allow_r in (False, True):
        r_actions = []
        r_step = [0]
        def _mk_nav(allow_flag):
            class _RelayNav:
                vision = SimpleNamespace(
                    read_text_concat=lambda _i, roi=None: (
                        "选择忍者接力 跳过" if r_step[0] == 0 else "3V3决斗场 返回队伍"
                    )
                )
                adb = SimpleNamespace(
                    screencap_fast=lambda: blank,
                    screencap=lambda: blank,
                    tap=lambda x, y, **kw: r_actions.append(("adb", x, y)),
                )
                def check_control(self): pass
                def sleep(self, s): pass
                def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
                    r_actions.append(("tap_text", tuple(kws)))
                    r_step[0] += 1
                    return True
                def tap(self, x, y, wait=0.0, check_drift=True):
                    r_actions.append(("tap", x, y))
                    r_step[0] += 1
            return _RelayNav()
        rnav = _mk_nav(allow_r)
        assert CombatAdapter(rnav).run_3v3_until_settled(max_seconds=5, label="relay_t", allow_relay=allow_r) is True
        if not allow_r:
            assert r_actions == [("tap_text", ("跳过",))], r_actions
        else:
            assert r_actions == [("tap", 445, 365)], r_actions

    # 6c. Live-captured Boss Ult (rejects 70%/85% partial charge, accepts true 100% enlarged/2-btn Ult) +
    #     Slot ready + Floating Card Blessing + Runner Top-Left Ult frames (if present)
    if (exp_dir / "verify_v2" / "boss_01_tick0.png").exists():
        b_live = cv2.imread(str(exp_dir / "verify_v2" / "boss_01_tick0.png"))
        assert CombatAdapter.is_3v3_boss_battle(b_live) is True
        assert CombatAdapter.detect_3v3_boss_ult_ready_xy(b_live) == (76, 330)
        assert CombatAdapter.is_3v3_slot_ready(b_live, 380, 622) is True
        assert CombatAdapter.is_3v3_slot_ready(b_live, 520, 622) is True
        assert CombatAdapter.is_3v3_slot_ready(b_live, 636, 622) is True
    if (exp_dir / "match_run3" / "032_064.2s_combat_no_hud.png").exists():
        b_mono = cv2.imread(str(exp_dir / "match_run3" / "032_064.2s_combat_no_hud.png"))
        assert CombatAdapter.is_ult_monochrome_active(b_mono) is True
    if (exp_dir / "match_run3" / "060_123.5s_combat_boss.png").exists():
        # 85%-charged small orb at (63,218) MUST return None (not full yet -> keep charging via weapons/link!)
        b_85 = cv2.imread(str(exp_dir / "match_run3" / "060_123.5s_combat_boss.png"))
        assert CombatAdapter.detect_3v3_boss_ult_ready_xy(b_85) is None
    if (exp_dir / "match_run3" / "064_131.0s_combat_no_hud.png").exists():
        # 100%-charged enlarged orb dropped to (76,330) right after weapon hit -> MUST fire immediately!
        b_100 = cv2.imread(str(exp_dir / "match_run3" / "064_131.0s_combat_no_hud.png"))
        assert CombatAdapter.detect_3v3_boss_ult_ready_xy(b_100) == (76, 330)
    if (exp_dir / "match_run3" / "123_244.7s_combat_no_hud.png").exists():
        # 70%-charged small orb at (63,218) MUST return None, while Link/Card (636,622) fires to charge Ult!
        b2_live = cv2.imread(str(exp_dir / "match_run3" / "123_244.7s_combat_no_hud.png"))
        assert CombatAdapter.is_3v3_boss_battle(b2_live) is True
        assert CombatAdapter.detect_3v3_boss_ult_ready_xy(b2_live) is None
        assert CombatAdapter.is_3v3_slot_ready(b2_live, 636, 622) is True
    main_boss_img = BASE_DIR / "logs" / "boss_11_probe" / "t15.28_boss_hp.png"
    if main_boss_img.exists():
        # Main-account 2-button ninja (双焰小椒) full Ult at (74,376) + lower Ult orb casing detected on frame 0!
        b_main = cv2.imread(str(main_boss_img))
        assert CombatAdapter.detect_3v3_boss_ult_ready_xy(b_main) == (74, 376)
        assert CombatAdapter._has_lower_ult_orb_casing(b_main) is True
    if (exp_dir / "match_run3" / "071_144.9s_combat_no_hud.png").exists() and (exp_dir / "match_run3" / "072_146.0s_combat_no_hud.png").exists():
        f_b1 = cv2.imread(str(exp_dir / "match_run3" / "071_144.9s_combat_no_hud.png"))
        f_b2 = cv2.imread(str(exp_dir / "match_run3" / "072_146.0s_combat_no_hud.png"))
        assert len(CombatAdapter.detect_floating_card_blessing(f_b1)) >= 1
        assert len(CombatAdapter.detect_floating_card_blessing(f_b2)) >= 1
        assert CombatAdapter._has_runner_top_left_ult(f_b2) is False
    if (exp_dir / "match_run3" / "075_151.1s_combat_no_hud.png").exists():
        f_s2 = cv2.imread(str(exp_dir / "match_run3" / "075_151.1s_combat_no_hud.png"))
        assert CombatAdapter._has_runner_top_left_ult(f_s2) is True
        assert CombatAdapter.detect_floating_card_blessing(f_s2) == []

    # 6d. Reputation summary fields + multi-page scroll pagination stops cleanly at first older date!
    assert rep["today_normal"] == 2 and rep["today_score_delta"] == 0 and rep["today_exp_delta"] == 119 and rep["has_older_date"] is True, rep
    rep_all_today = Mode3v3Task.parse_reputation(
        "信誉分：100 匹配赛 今天17:02 +0 +2 正常比赛结算 匹配赛 今天16:46 +0 +2 正常比赛结算",
        today="12-25",
    )
    assert rep_all_today["today_matches"] == 2 and rep_all_today["has_older_date"] is False, rep_all_today

    # 6e. Full 2-Stage 3V3 state-machine test (Seg 1 -> Shop 1 -> Boss 1 w/ Ult cut-in debounce ->
    #     Post-Boss-1 Floating '?' Blessing Jump -> Seg 2 -> Shop 2 -> Boss 2 -> Lobby) on real frames!
    req_frames = [
        exp_dir / "match_run3" / "001_002.2s_combat_hud_0s.png",
        exp_dir / "match_run3" / "023_049.5s_mid_shop.png",
        exp_dir / "match_run3" / "037_071.0s_combat_boss.png",
        exp_dir / "match_run3" / "065_132.8s_combat_run.png",
        exp_dir / "match_run3" / "072_146.0s_combat_no_hud.png",
        exp_dir / "match_run3" / "075_151.1s_combat_no_hud.png",
        exp_dir / "match_run3" / "101_215.5s_mid_shop.png",
        exp_dir / "match_run3" / "123_244.7s_combat_no_hud.png",
        exp_dir / "match_run3" / "064_131.0s_combat_no_hud.png",
    ]
    if all(p.exists() for p in req_frames):
        im_s1, im_sh1, im_b1, im_cut, im_bl, im_s2, im_sh2, im_b2, im_b1_full = [cv2.imread(str(p)) for p in req_frames]
        # Build sequence: Seg1 -> Shop1 -> Boss1 -> Ult cut-in (MUST NOT exit Boss1!) -> Boss1 ->
        # Boss1 death + Floating Blessing (3 ticks) -> Seg2 ('速度提升') -> Shop2 -> Boss2 -> Return to 3V3 main!
        timeline = [
            (im_s1, ""),
            (im_sh1, "卡片商店"),
            (im_b1, "Lv.30 x5"),
            (im_cut, "四周年 景优千舞"),   # 1-frame Ult cut-in MUST NOT prematurely trigger Seg 2!
            (im_b1, "Lv.30 x2"),
            (im_bl, ""),                   # Boss1 dead -> debounce + blessing frame
            (im_bl, ""),
            (im_bl, ""),                   # 3rd miss -> Boss1 exits, blessing jump fires!
            (im_bl, ""),                   # Blessing jump frame
            (im_s2, "速度提升"),            # Top-left runner Ult orb returns -> Seg 2 dispatches!
            (im_sh2, "卡片商店"),
            (im_b2, "Lv.30 x6"),           # Boss 2 at 70% energy -> fires Link/Card (636,622) to charge Ult!
            (im_b1_full, "Lv.30 x2"),      # Energy now 100% full -> fires full Ult (76,330)!
            (blank, "3V3决斗场 返回队伍"),
        ]
        st_idx = [0]
        seg_events = []
        sim_taps = []
        class _Sim2Vision:
            def read_text_concat(self, img, roi=None):
                cur_img, cur_txt = timeline[min(st_idx[0] - 1, len(timeline) - 1)]
                if roi == (1055, 4, 1225, 58):
                    return "700" if cur_img is im_sh1 else ("650" if cur_img is im_sh2 else "")
                return cur_txt
            def ocr(self, img, roi=None):
                cur_img, _ = timeline[min(st_idx[0] - 1, len(timeline) - 1)]
                if cur_img is im_sh1:
                    return [
                        TextBox("345", 0.99, 240, 255, 290, 280), TextBox("能量奉献", 0.99, 255, 445, 335, 475),
                        TextBox("600", 0.99, 465, 255, 515, 280), TextBox("群体缴械", 0.99, 480, 445, 560, 475),
                    ]
                if cur_img is im_sh2:
                    return [
                        TextBox("600", 0.99, 465, 255, 515, 280), TextBox("群体缴械", 0.99, 480, 445, 560, 475),
                        TextBox("80", 0.99, 915, 255, 955, 280), TextBox("贪婪之壶", 0.99, 930, 445, 1010, 475),
                    ]
                return []
        class _Sim2Adb:
            def screencap_fast(self):
                i = min(st_idx[0], len(timeline) - 1)
                st_idx[0] += 1
                return timeline[i][0]
            def screencap(self):
                return blank
            def tap(self, x, y, **kw):
                sim_taps.append((st_idx[0] - 1, x, y))
        sim_clock = [1000.0]
        class _Sim2Nav:
            vision = _Sim2Vision()
            adb = _Sim2Adb()
            def check_control(self): pass
            def sleep(self, s): sim_clock[0] += max(0.8, s)
            def save_shot(self, *a, **kw): pass
        import nmd3.tasks.base as _base_mod
        _orig_time = _base_mod.time.time
        try:
            _base_mod.time.time = lambda: sim_clock[0]
            def _on_seg(seg, _t0):
                seg_events.append((seg, st_idx[0] - 1))
                sim_clock[0] += 20.0  # advance past 12s shop reset window between Shop 1 & Shop 2!
                return True
            ok_2s = CombatAdapter(_Sim2Nav()).run_3v3_until_settled(
                max_seconds=300, label="sim2stage", save_settlement=False,
                on_segment_start=_on_seg, allow_relay=False,
            )
            assert ok_2s is True
            # Verify Segment 1 fired at frame 0, Ult cut-in (frame 3) did NOT fire Segment 2,
            # and Segment 2 fired right at frame 9 (075_151.1s '速度提升')!
            assert [e[0] for e in seg_events] == ["first", "second"], seg_events
            assert seg_events[0][1] == 0 and seg_events[1][1] == 9, seg_events
            # Verify Card Shop #1 (frame 1) AND Card Shop #2 (frame 10) BOTH bought 群体缴械 (x=520, y=370)!
            shop_buys = [(idx, x, y) for idx, x, y in sim_taps if y == 370]
            assert len(shop_buys) == 2 and shop_buys[0][0] == 1 and shop_buys[1][0] == 10, shop_buys
            # Verify Boss 2 (frame 11 at 70% energy) fires Link/Card (636,622) to charge Ult without false full-Ult,
            # and frame 12 (100% full enlarged orb) immediately fires full Ult (76,330)!
            b2_charge_taps = [(x, y) for idx, x, y in sim_taps if idx == 11]
            b2_full_taps = [(x, y) for idx, x, y in sim_taps if idx == 12]
            assert (636, 622) in b2_charge_taps, b2_charge_taps
            assert (76, 330) in b2_full_taps, b2_full_taps
        finally:
            _base_mod.time.time = _orig_time

    # 7. Returning/alt-account fixes:
    #    - Real Home with 圣诞礼包 icon is NOT promo_popup; 三千日答谢礼 IS promo_popup & never auto-picks 自选!
    assert GameNavigator._looks_like_promo_gift_popup(
        "青灯·糖糖 回归 刃间飘雪 忍者小屋 猫太酬宾礼 答谢礼 圣诞礼包 家族 集会所 决斗场 忍者 小队 武器 宝物 秘卷 商店 召唤",
        bot_bar="忍者 小队 武器 宝物 秘卷 商店 召唤 集会所 决斗场",
    ) is False
    assert GameNavigator._looks_like_promo_gift_popup(
        "三千日答谢礼 感恩同行！自选豪礼免费相送 以上宝物图卷组合任选其一"
    ) is True
    self_sel_taps = []
    ss_nav = GameNavigator(
        SimpleNamespace(tap=lambda x, y, **kw: self_sel_taps.append((x, y)), screencap=lambda: blank),
        SimpleNamespace(read_text_concat=lambda img, roi=None: "三千日答谢礼 免费领取 以上奖励任选其一"),
        copy.deepcopy(DEFAULT_CONFIG),
    )
    assert ss_nav._claim_free_in_promo_popup(blank)[0] == 0 and self_sel_taps == []

    #    - Maotai icon on returning account col-3 row-1 (merged '忍者小屋猫太酬宾礼') resolves to col-3 x≈225!
    m_task = MaotaiGiftTask.__new__(MaotaiGiftTask)
    m_task.nav = SimpleNamespace(
        vision=SimpleNamespace(
            find_text=lambda img, kws, roi=None: TextBox("忍者小屋猫太酬宾礼", 0.99, 103, 217, 269, 240)
        )
    )
    m_xy = m_task._find_home_maotai_icon(blank)
    assert m_xy is not None and 210 <= m_xy[0] <= 250 and 190 <= m_xy[1] <= 220, m_xy


def test_non_ideal_runtime_state_hardening(tmp_path: Path):
    """Comprehensive regression tests for non-ideal runtime states across Core, Shop, Daily, Combat, Arena & Clan."""
    import copy
    import json
    from types import SimpleNamespace
    import numpy as np
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.gift_codes import classify_redeem_toast
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.resilience import CheckpointStore
    from nmd3.core.vision import TextBox
    from nmd3.tasks.base import CombatAdapter
    from nmd3.tasks.clan import ClanDailyTask
    from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
    from nmd3.tasks.shop_summon import SummonFreeTask
    from nmd3.tasks.village_trial import VillageTrialTask

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 1. CheckpointStore preserves intact file on Windows PermissionError/OSError (NEVER .corrupt-* backup!)
    cp_path = tmp_path / "cp_lock.json"
    cp_path.write_text(
        json.dumps({"version": 1, "days": {"2026-12-25": {"mail_claim": {"status": "ok", "summary": "ok"}}}}),
        encoding="utf-8",
    )
    orig_open = Path.open

    def _raise_perm(self, *a, **kw):
        if self == cp_path:
            raise PermissionError("locked by antivirus")
        return orig_open(self, *a, **kw)

    Path.open = _raise_perm
    try:
        store = CheckpointStore(cp_path)
        assert store.is_completed("mail_claim", day="2026-12-25") is False
        store.mark_completed("daily_sign_in", summary="ok", day="2026-12-25")  # must refuse overwrite while locked
    finally:
        Path.open = orig_open
    assert not list(tmp_path.glob("*.corrupt-*")), "Transient PermissionError must NOT quarantine valid checkpoint!"
    saved = json.loads(cp_path.read_text(encoding="utf-8"))
    assert "mail_claim" in saved["days"]["2026-12-25"] and "daily_sign_in" not in saved["days"]["2026-12-25"]

    # 2. Gift-code toast classifier treats 未开始 & 频繁/网络 as retryable 'unknown' (never blacklisted!)
    assert classify_redeem_toast("兑换码活动尚未开始，敬请期待")[0] == "unknown"
    assert classify_redeem_toast("操作过于频繁，请稍后再试")[0] == "unknown"
    assert classify_redeem_toast("网络超时，请检查连接")[0] == "unknown"
    assert classify_redeem_toast("该兑换码已过期")[0] == "expired"

    # 3. Navigator & Clan not-joined-clan guard + chat-before-promo priority
    class _PageVis:
        def __init__(self, txt: str):
            self.txt = txt

        def match_template(self, img, name, roi=None, threshold=0.8):
            return None

        def mean_brightness(self, img, roi=None):
            return 120.0

        def read_text_zones(self, img, rois, min_score=0.45):
            return self.txt

        def read_text_concat(self, img, roi=None):
            return self.txt

        def ocr_multi_roi(self, img, rois, min_score=0.45):
            return [TextBox(self.txt, 0.99, 100, 100, 500, 140)]

    no_clan_nav = GameNavigator(SimpleNamespace(), _PageVis("加入家族 创建家族 一键申请 家族商店 推荐家族"), copy.deepcopy(DEFAULT_CONFIG))
    assert no_clan_nav.detect_page(blank) != "clan"
    assert ClanDailyTask(no_clan_nav, copy.deepcopy(DEFAULT_CONFIG))._is_clan_hall(blank) is False

    chat_promo_nav = GameNavigator(SimpleNamespace(), _PageVis("世界 地区 家族 好友 私聊 免费领取 限时礼包 发送"), copy.deepcopy(DEFAULT_CONFIG))
    assert chat_promo_nav.detect_page(blank) == "chat"

    # 4. Summon _dismiss_summon_result intercepts centered shortage modal BEFORE 'back on summon main' return!
    summon_taps = []

    class _ShortageSummonVis:
        def read_text_concat(self, img, roi=None):
            return "白银武库 召唤一次 忍币不足，是否消耗50勾玉继续召唤？"

        def has_text(self, img, kws, roi=None):
            t = self.read_text_concat(img, roi)
            return any(k in t for k in kws)

        def find_text(self, img, kws, roi=None, exact=False):
            return None

    class _ShortageSummonNav:
        def __init__(self):
            self.vision = _ShortageSummonVis()

        def capture(self, handle_interrupts=True, check_drift=True):
            return blank

        def tap(self, x, y, wait=0.0, check_drift=True):
            summon_taps.append((x, y))

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
            if "取消" in kws:
                summon_taps.append(("取消",))
                return True
            return False

    assert SummonFreeTask(_ShortageSummonNav(), copy.deepcopy(DEFAULT_CONFIG))._dismiss_summon_result() is False
    assert ("取消",) in summon_taps

    # 5. VillageTrialTask._read_card_remaining returns None on empty OCR (never fakes 0!)
    vt_nav = SimpleNamespace(vision=SimpleNamespace(read_text_concat=lambda img, roi=None: ""))
    assert VillageTrialTask(vt_nav, copy.deepcopy(DEFAULT_CONFIG))._read_card_remaining(blank, 100, 300) is None

    # 6. CombatAdapter monochrome Ult rejects flat dark-grey frames (std==0), accepts high-contrast ink frame!
    flat_grey = np.full((720, 1280, 3), 65, dtype=np.uint8)
    assert CombatAdapter.is_ult_monochrome_active(flat_grey) is False
    ink_frame = np.full((720, 1280, 3), 210, dtype=np.uint8)
    ink_frame[340:520, 260:920] = 20  # stark white sky + black silhouette (std > 80, sat = 0)
    assert CombatAdapter.is_ult_monochrome_active(ink_frame) is True

    # 7. CombatAdapter._perform_auto_combat_tick with hold_opening_runway=False (Clan Prep / Workshop) acts at t=2.5s!
    prep_taps = []
    prep_nav = SimpleNamespace(
        adb=SimpleNamespace(tap=lambda x, y, **kw: prep_taps.append((x, y))),
        vision=SimpleNamespace(read_text_concat=lambda img, roi=None: ""),
    )
    CombatAdapter(prep_nav)._perform_auto_combat_tick(
        blank, tick=1, label="家族备战副本-消灭河豚", boss_exposed=False, hud_elapsed=2.5,
        ult_burst_until=0.0, last_slot_tap={}, is_arena=False, hold_opening_runway=False,
    )
    assert len(prep_taps) >= 1, "Non-Boss minigame with hold_opening_runway=False must jump/act before 18s!"

    # 8. CombatAdapter._clear_settlement_screens blocks premature LOBBY_PAGES return on 悬赏失败 and allows free 勾玉 drops!
    settle_steps = [
        ("bounty", "每日悬赏 悬赏失败 失败不消耗饭团 返回 再来一次"),
        ("unknown", "恭喜获得 勾玉x10 点击空白处关闭"),
        ("bounty", "每日悬赏 快捷加入 创建队伍"),
    ]
    settle_state = {"i": 0, "taps": []}

    class _SettleNav:
        def __init__(self):
            self._expected_pages = None
            self.adb = SimpleNamespace(screencap=self._cap)
            self.vision = SimpleNamespace(
                read_text_concat=lambda img, roi=None: settle_steps[min(settle_state["i"], len(settle_steps) - 1)][1],
                read_text_zones=lambda img, rois: settle_steps[min(settle_state["i"], len(settle_steps) - 1)][1],
                match_template=lambda *a, **kw: None,
            )

        def _cap(self):
            return blank

        def sleep(self, s):
            pass

        def save_shot(self, img, name):
            pass

        def clear_expected_pages(self):
            pass

        def set_expected_pages(self, p):
            pass

        def detect_page(self, img):
            return settle_steps[min(settle_state["i"], len(settle_steps) - 1)][0]

        def is_pure_reward_modal(self, top_txt, modal_txt=""):
            return "恭喜获得" in (top_txt or "")

        def tap(self, x, y, wait=0.0, check_drift=True):
            settle_state["taps"].append((x, y))
            settle_state["i"] += 1

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
            if "返回" in kws and "返回" in settle_steps[min(settle_state["i"], len(settle_steps) - 1)][1]:
                settle_state["taps"].append(("返回",))
                settle_state["i"] += 1
                return True
            return False

    assert CombatAdapter(_SettleNav())._clear_settlement_screens("悬赏测试", blank, save_settlement=False) is True
    assert ("返回",) in settle_state["taps"] and settle_state["i"] == 2

    # 9. Mode3v3Task.parse_reputation catches 中途退出 / 挂机 as non-normal penalties
    rep = Mode3v3Task.parse_reputation(
        "信誉分：92 匹配赛今天10:05+0+1正常比赛结算 匹配赛今天10:20-5-2中途退出 匹配赛今天10:35-3-1挂机",
        today="12-25",
    )
    assert rep["score"] == 92 and rep["today_matches"] == 3
    assert rep["today_normal"] == 1 and rep["today_passive"] == 2 and rep["today_score_delta"] == -8

    # 10. ArenaDailyTask._do_cat_lottery handles chests-only mode (draw_enabled=False) & 1.2万 + coin rebate
    cat_state = {"coins_txt": "1.2万", "chest_claimed": False, "taps": []}

    class _CatVis:
        def read_text_concat(self, img, roi=None):
            if roi == (1000, 650, 1220, 718):
                return cat_state["coins_txt"]
            return "竞技场商店 猫猫抽奖 抽1次 抽5次"

        def read_text_zones(self, img, rois):
            return "竞技场商店 猫猫抽奖 抽1次 抽5次"

        def has_text(self, img, kws, roi=None):
            return any(k in "周常挑战 抽5次 抽1次" for k in kws)

        def find_text(self, img, kws, roi=None, exact=False):
            if "一键领取" in kws and not cat_state["chest_claimed"]:
                return TextBox("一键领取", 0.99, 1140, 560, 1220, 595)
            if "抽5次" in kws:
                return TextBox("抽5次", 0.99, 980, 390, 1080, 430)
            if "抽1次" in kws:
                return TextBox("抽1次", 0.99, 980, 300, 1080, 340)
            if "竞技商店" in kws:
                return TextBox("竞技商店", 0.99, 1180, 35, 1250, 75)
            return None

    class _CatNav:
        def __init__(self):
            self.vision = _CatVis()

        def capture(self, check_drift=True):
            return blank

        def detect_page(self, img):
            return "arena"

        def dismiss_reward_popups(self, n=2):
            pass

        def sleep(self, s):
            pass

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=True):
            return False

        def tap(self, x, y, wait=0.0, check_drift=True):
            cat_state["taps"].append((x, y))
            if 1140 <= x <= 1220 and 555 <= y <= 605:
                cat_state["chest_claimed"] = True
            elif 960 <= x <= 1100 and 380 <= y <= 440:
                # Simulate coin rebate (spent 1000, won 100 back -> net -900, drops below 200 to stop)
                cat_state["coins_txt"] = "150"

    msg_chests_only = ArenaDailyTask(_CatNav(), copy.deepcopy(DEFAULT_CONFIG))._do_cat_lottery(claim_chests=True, draw_enabled=False)
    assert "已领累计箱(已核验)" in msg_chests_only and "未核验" not in msg_chests_only and cat_state["coins_txt"] == "1.2万"
    cat_state["chest_claimed"] = False
    msg_rebate = ArenaDailyTask(_CatNav(), copy.deepcopy(DEFAULT_CONFIG))._do_cat_lottery(claim_chests=True, draw_enabled=True)
    assert "抽5次" in msg_rebate or "已抽5次" in msg_rebate or cat_state["coins_txt"] == "150"

    # 11. ClanDailyTask._do_clan_war skips immediately on off_day without entering patrol loop
    cw_task = ClanDailyTask(SimpleNamespace(), copy.deepcopy(DEFAULT_CONFIG))
    cw_task._clan_war_schedule_state = lambda: ("off_day", None)
    cw_msg = cw_task._do_clan_war()
    assert "跳过" in cw_msg and "off_day" in cw_msg


def test_cold_start_boot_game_to_home():
    """Verify full cold-start state machine: Desktop -> launch -> black boot -> 小白工作室 ->
    检测到新版本(Cancel) -> 升级提示(X) -> 登录中 -> SDK gap wait -> 小米游戏超级福利 ad(X, NEVER 立即参与)
    -> 登录 -> 载入中 -> 每日签到(1245,360) -> 限定十抽签到领 -> verified Home, plus fast-path when already on Home!
    """
    import copy
    import numpy as np
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import TextBox

    dark_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bright_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bright_frame[:, :640] = 200
    bright_frame[:, 640:] = 40  # high contrast (mean=120, std=80)

    # Sequence of (fg, sdk_fg, frame, ocr_txt, close_x, page_override)
    stages = [
        (True, False, dark_frame, "", None),                                                     # 0: black boot
        (True, False, bright_frame, "小白工作室", None),                                           # 1: splash logo
        (True, True, bright_frame, "检测到新版本 取消 一键更新", None),                            # 2: optional APK update
        (True, True, bright_frame, "升级提示 游戏服务新版本来啦 升级", (996, 91)),                 # 3: SDK service upgrade
        (True, True, bright_frame, "学不会c的小z，登录中 切换账号", None),                         # 4: SDK auto-login
        (True, True, bright_frame, "二服·云之国 登录 适龄提示", None),                             # 5: SDK focus gap (MUST wait!)
        (True, True, bright_frame, "小米游戏！超级福利 立即参与 米币礼券", (980, 54)),             # 6: Xiaomi carousel ad
        (True, False, bright_frame, "二服·云之国 登录 适龄提示 开场动画", None),                   # 7: clean Title screen
        (True, False, bright_frame, "载入中", None),                                               # 8: post-login loading
        (True, False, bright_frame, "本月累计签到24次 每日签到 第25天", None),                     # 9: auto Daily Sign-In
        (True, False, bright_frame, "银定十抽签到领 连续登录累计可获得 第3天", None),              # 10: auto 10-day Sign-In
        (True, False, bright_frame, "商店 召唤 故事 家族 集会所 决斗场", None),                    # 11: Home (1st check)
        (True, False, bright_frame, "商店 召唤 故事 家族 集会所 决斗场", None),                    # 12: Home (1.8s re-verify)
    ]

    class _BootAdb:
        def __init__(self):
            self.launched = 0
            self.idx = -1  # -1 = Desktop before launch
            self.taps = []

        def is_game_foreground(self):
            return self.idx >= 0 and stages[min(self.idx, len(stages) - 1)][0]

        def is_channel_sdk_foreground(self):
            return self.idx >= 0 and stages[min(self.idx, len(stages) - 1)][1]

        def launch_game(self):
            self.launched += 1
            self.idx = 0
            return True

        def screencap(self):
            st = stages[min(max(0, self.idx), len(stages) - 1)]
            return st[2]

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((self.idx, x, y))
            if self.idx in (2, 3, 6, 7, 9, 10):
                self.idx += 1

    class _BootVis:
        def __init__(self, adb: _BootAdb):
            self.adb = adb

        def _cur(self):
            return stages[min(max(0, self.adb.idx), len(stages) - 1)]

        def read_text_concat(self, img, roi=None):
            return self._cur()[3]

        def read_text_zones(self, img, rois, min_score=0.45):
            return self._cur()[3]

        def ocr_multi_roi(self, img, rois, min_score=0.45):
            t = self._cur()[3]
            return [TextBox(t, 0.99, 200, 200, 600, 250)] if t else []

        def find_text(self, img, kws, roi=None, exact=False, min_score=0.45):
            t = self._cur()[3]
            for kw in (kws if isinstance(kws, (list, tuple)) else [kws]):
                if kw in t:
                    if kw == "取消":
                        return TextBox("取消", 0.99, 410, 520, 500, 565)
                    if kw == "登录":
                        return TextBox("登录", 0.99, 590, 490, 690, 540)
            return None

        def find_close_x_button(self, img, roi=None):
            return self._cur()[4]

        def match_template(self, img, name, roi=None, threshold=0.8):
            return None

        def mean_brightness(self, img, roi=None):
            return 120.0

    b_adb = _BootAdb()
    b_vis = _BootVis(b_adb)
    b_nav = GameNavigator(b_adb, b_vis, copy.deepcopy(DEFAULT_CONFIG))

    def _boot_sleep(s):
        # Pure-wait stages advance cleanly on sleep!
        if b_adb.idx in (0, 1, 4, 5, 8, 11):
            b_adb.idx += 1

    b_nav.sleep = _boot_sleep
    b_nav._find_close_x = lambda img, roi=None, threshold=0.55: b_vis._cur()[4]
    ok = b_nav.boot_game_to_home(max_wait_sec=60.0, launch_if_needed=True)
    assert ok is True
    assert b_adb.launched == 1
    # Verify exact safe actions: Cancel on stage 2, X on stage 3, ZERO taps on stage 5 (SDK gap!), X on stage 6, Login on stage 7, (1245,360) on stage 9 & 10!
    assert (2, 455, 542) in b_adb.taps, b_adb.taps
    assert (3, 996, 91) in b_adb.taps, b_adb.taps
    assert not any(st == 5 for st, _, _ in b_adb.taps), f"Must NOT tap 登录 during SDK gap! taps={b_adb.taps}"
    assert (6, 980, 54) in b_adb.taps, b_adb.taps
    assert (7, 640, 515) in b_adb.taps, b_adb.taps
    assert (9, 1245, 360) in b_adb.taps, b_adb.taps
    assert (10, 1245, 360) in b_adb.taps, b_adb.taps

    # Fast-path: already on Home -> ZERO launch_game calls, ZERO taps!
    b_adb.taps.clear()
    b_adb.launched = 0
    assert b_nav.boot_game_to_home(max_wait_sec=30.0, launch_if_needed=True) is True
    assert b_adb.launched == 0 and b_adb.taps == []


def test_snow_realm_all_buttons_combat_and_reskin_guards():
    """Verify every Snow Realm button/toggle, reskin entry fallback, 100w+ seasonal combat rotation,
    0-jade relay blocking, spectate board fast-exit, and Solo progress-preserving navigation."""
    import copy
    import cv2
    import numpy as np
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import TextBox
    from nmd3.tasks.base import CombatAdapter
    from nmd3.tasks.parrot_parity import SnowRealmDailyTask

    blank = np.full((720, 1280, 3), 60, dtype=np.uint8)

    # 1. Navigator detect_page: ALL Snow Realm sub-pages classify as 'snow_realm' (NEVER bounty/village_trial/ninja_gear/combat_pause!)
    class _StaticVis:
        def __init__(self, text: str):
            self.text = text

        def match_template(self, img, name, roi=None, threshold=0.8):
            return None

        def read_text_concat(self, img, roi=None):
            return self.text

        def read_text_zones(self, img, rois, min_score=0.45):
            return self.text

    for sample_txt in (
        "雪落忍界 商店 任务 排行榜 单人模式 多人模式 活动剩余：4天08小时",
        "多人模式 日常挑战 今日对何罗神造成伤害 276万 队伍列表 创建队伍 战斗加成",
        "日常挑战 点击邀请好友 允许队员邀请好友 战斗部署 队伍至少需要三人",
        "战斗内用时：13分43秒 1220",
        "已获得秘籍 核心 力量 敏捷 功效",
        "菜单 游戏设置 放弃本局 暂时离开 继续游戏",
    ):
        pg = GameNavigator(adb=None, vision=_StaticVis(sample_txt), cfg=DEFAULT_CONFIG).detect_page(blank)
        assert pg == "snow_realm", f"Expected snow_realm for {sample_txt!r}, got {pg!r}"

    # 2. Reskin entry fallback: renamed seasonal event card with '后结束' is found; permanent 悬赏令 card is excluded!
    class _ReskinVis:
        def find_text(self, img, kws, roi=None, exact=False):
            return None

        def find_all_text(self, img, kws, roi=None):
            return [
                TextBox("6天06小时后结束", 0.95, 1020, 640, 1180, 675),
                TextBox("3天12小时后结束", 0.95, 310, 640, 470, 675),
            ]

        def read_text_concat(self, img, roi=None):
            if roi and roi[0] >= 800:
                return "悬赏令 距离悬赏令失效 6天06小时后结束"
            return "炎夏忍界 3天12小时后结束"

    class _DummyNav:
        def __init__(self, vis):
            self.vision = vis
            self.adb = None

    sr_task = SnowRealmDailyTask(_DummyNav(_ReskinVis()), copy.deepcopy(DEFAULT_CONFIG))
    entry_box = sr_task._find_entry_box(blank)
    assert entry_box is not None and 250 <= entry_box.cx <= 500, f"Expected reskin card at x~390, got {entry_box}"

    # 3. Modes & Daily task progress & Multi damage progress parsing
    cfg_both = copy.deepcopy(DEFAULT_CONFIG)
    cfg_both["parity"]["snow_realm_daily"] = {"enabled": True, "modes": ["single", "multi"]}
    assert [m[0] for m in SnowRealmDailyTask(_DummyNav(None), cfg_both)._modes()] == ["多人", "单人"]
    cfg_empty = copy.deepcopy(DEFAULT_CONFIG)
    cfg_empty["parity"]["snow_realm_daily"] = {"enabled": True, "modes": []}
    assert SnowRealmDailyTask(_DummyNav(None), cfg_empty)._modes() == []
    cfg_single = copy.deepcopy(DEFAULT_CONFIG)
    cfg_single["parity"]["snow_realm_daily"] = {"enabled": True, "modes": ["single"]}
    assert [m[0] for m in SnowRealmDailyTask(_DummyNav(None), cfg_single)._modes()] == ["单人"]

    prog1 = SnowRealmDailyTask._parse_daily_task_progress(
        "每日任务 1/3 在单人模式中累计获得3个圣物 0/3 在单人模式累计击杀3个怪物 成就任务 9/10 完成10次"
    )
    assert prog1 == [("圣物", 1, 3), ("怪物", 0, 3)], prog1
    prog2 = SnowRealmDailyTask._parse_daily_task_progress(
        "每日任务 0/3 在单人模式累计击杀3个怪物 已领取 在单人模式中累计获得3个圣物 成就任务 3/5"
    )
    assert prog2 == [("怪物", 0, 3)], prog2
    assert SnowRealmDailyTask.parse_multi_damage_progress("今日对何罗神 造成伤害 276万", "100万 150万 200万 300万 400万") == (276.0, 400.0)

    # 4. Solo mode policy: 完成每日任务 skips when daily complete; 闯关拿狂雪头像 does NOT skip!
    cfg_done_daily = copy.deepcopy(DEFAULT_CONFIG)
    cfg_done_daily["parity"]["snow_realm_daily"] = {"enabled": True, "auto_combat": True, "modes": ["single"]}
    cfg_done_daily["parrot"]["snow_detail"]["single_mode"] = "完成每日任务"
    rooms_d, ok_d, msg_d = SnowRealmDailyTask(_DummyNav(None), cfg_done_daily)._run_solo_roguelike_daily(
        1, 9999999999.0, [("圣物", 3, 3), ("怪物", 3, 3)]
    )
    assert rooms_d == 0 and ok_d is True and "跳过" in msg_d, (rooms_d, ok_d, msg_d)

    cfg_push = copy.deepcopy(DEFAULT_CONFIG)
    cfg_push["parity"]["snow_realm_daily"] = {"enabled": True, "auto_combat": False, "modes": ["single"]}
    cfg_push["parrot"]["snow_detail"]["single_mode"] = "闯关拿狂雪头像（一键挂机）"
    rooms_p, ok_p, msg_p = SnowRealmDailyTask(_DummyNav(None), cfg_push)._run_solo_roguelike_daily(
        1, 9999999999.0, [("圣物", 3, 3), ("怪物", 3, 3)]
    )
    assert rooms_p == 0 and ok_p is True and "自动战斗未开启" in msg_p, (rooms_p, ok_p, msg_p)

    # 5. Buff picker: rejects 走火入魔 (受到的伤害+100%), prioritizes sustain/Ult energy/DPS, skips fade-in blank cards!
    class _BuffVis:
        def __init__(self, cards):
            self.cards = cards

        def read_text_concat(self, img, roi=None):
            for idx, (x1, _, x2, _, _, _) in enumerate(CombatAdapter.BUFF_CARD_ROIS):
                if roi and abs(roi[0] - x1) <= 10:
                    return self.cards[idx]
            return ""

    xy_b, desc_b = CombatAdapter.pick_roguelike_buff(
        blank,
        _BuffVis([
            "百战不殆 每次飞剑命中boss时，获得2秒10%攻击加成",
            "走火入魔 所有攻击+15%，受到的伤害+100%",
            "贯穿之刃 每命中五枚飞剑，对boss造成1.5万固定伤害",
        ]),
    )
    assert xy_b == (286, 570) and "走火入魔" not in desc_b, (xy_b, desc_b)

    xy_fade, desc_fade = CombatAdapter.pick_roguelike_buff(blank, _BuffVis(["", "16", ""]))
    assert desc_fade.startswith("未渲染"), (xy_fade, desc_fade)

    # 6. Seasonal combat rotation:
    #    - Bright orange 飞剑(307,535) fires 2x burst; NEVER fires 剑反(972,536) while 飞剑 still full!
    #    - Darkened 飞剑 + bright cyan 剑反 fires 剑反(972,536) immediately!
    #    - ZERO FLIP_XY (190,622) taps & ZERO (60,200) tag-out taps!
    #    - allow_top=False NEVER returns (63,67)!
    class _MockCombatAdb:
        def __init__(self):
            self.taps = []

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))

        def tap_burst(self, pts, jitter=0, gap_sec=0.0):
            self.taps.extend(pts)

        def swipe(self, *args, **kwargs):
            self.taps.append(("swipe", args[:4]))

    class _MockCombatNav:
        def __init__(self):
            self.adb = _MockCombatAdb()
            self.vision = _StaticVis("")

    c_nav = _MockCombatNav()
    ca = CombatAdapter(c_nav)

    # Frame A: bright orange 飞剑 (H=15, S=220, V=230 in BGR -> (30, 125, 230)) + bright cyan 剑反 (BGR (220, 220, 20))
    frame_swords = np.full((720, 1280, 3), 30, dtype=np.uint8)
    frame_swords[500:570, 272:342] = (30, 130, 235)   # bright orange 飞剑
    frame_swords[500:570, 938:1008] = (225, 225, 20)  # bright cyan 剑反
    assert CombatAdapter.is_seasonal_swords_ready(frame_swords) is True
    assert CombatAdapter.is_seasonal_recall_ready(frame_swords) is True
    ca._perform_auto_combat_tick(
        frame_swords, 1, "雪落多人第1局", True, 20.0, 0.0, {},
        is_arena=False, mvp_state={}, seasonal_event_combat=True,
    )
    assert c_nav.adb.taps.count(CombatAdapter.EVENT_SWORDS_XY) == 2, c_nav.adb.taps
    assert CombatAdapter.EVENT_RECALL_XY not in c_nav.adb.taps, "Must NOT fire 剑反 while 飞剑 still full!"
    assert CombatAdapter.FLIP_XY not in c_nav.adb.taps, "Must NEVER tap FLIP_XY!"
    assert CombatAdapter.CHAR_SKILL_2BTN_XY not in c_nav.adb.taps, "Must NEVER blindly tag-switch (60,200)!"

    # Frame B: 飞剑 emptied (dark) + bright cyan 剑反 -> IMMEDIATELY fires 剑反 (972,536)!
    c_nav.adb.taps.clear()
    frame_recall = np.full((720, 1280, 3), 30, dtype=np.uint8)
    frame_recall[500:570, 938:1008] = (225, 225, 20)
    assert CombatAdapter.is_seasonal_swords_ready(frame_recall) is False
    assert CombatAdapter.is_seasonal_recall_ready(frame_recall) is True
    ca._perform_auto_combat_tick(
        frame_recall, 2, "雪落多人第1局", True, 21.0, 0.0, {},
        is_arena=False, mvp_state={}, seasonal_event_combat=True,
    )
    assert CombatAdapter.EVENT_RECALL_XY in c_nav.adb.taps, c_nav.adb.taps

    # 7. 5-jade Snow Realm Relay (ZERO '勾玉' text, ONLY green jade icons!) -> STRICTLY skips (0 勾玉)!
    #    Followed by post-death spectate board ('Lv.130何罗神 ... 返回') -> taps 返回(640,667) -> 确定(809,530) -> settles!
    class _RelaySpectateFlow:
        def __init__(self):
            self.stage = 0  # 0=combat HUD, 1=5-jade relay, 2=spectate board, 3=confirm leave, 4=snow_realm lobby
            self.taps = []

        def screencap_fast(self):
            return blank

        def screencap(self):
            return blank

    flow = _RelaySpectateFlow()

    class _RSVis:
        def has_jade_icon(self, img, roi=None, min_pixels=25):
            return flow.stage == 1

        def read_text_zones(self, img, rois, min_score=0.45):
            return [
                "",
                "选择忍者接力 本局还可接力2次 5 5 5 跳过",
                "209:17 Lv.130何罗神 沐沐 1980000 返回",
                "确认离开队伍？（离开以后将不能返回队伍） 取消 确定",
                "雪落忍界 单人模式 多人模式",
            ][flow.stage]

        def read_text_concat(self, img, roi=None):
            return self.read_text_zones(img, ())

        def find_text(self, img, kws, roi=None, exact=False):
            t = self.read_text_zones(img, ())
            for kw in (kws if isinstance(kws, (list, tuple)) else [kws]):
                if kw in t:
                    if kw == "跳过":
                        return TextBox("跳过", 0.99, 600, 670, 680, 710)
                    if kw == "返回":
                        return TextBox("返回", 0.99, 580, 645, 700, 690)
                    if kw == "确定":
                        return TextBox("确定", 0.99, 760, 505, 860, 555)
            return None

    class _RSNav:
        def __init__(self):
            self.adb = flow
            self.vision = _RSVis()
            self._expected_pages = None

        def check_control(self):
            pass

        def sleep(self, s):
            if flow.stage == 0:
                flow.stage = 1

        def detect_page(self, img):
            return "snow_realm" if flow.stage == 4 else "unknown"

        def clear_expected_pages(self):
            pass

        def set_expected_pages(self, p):
            pass

        def tap(self, x, y, wait=0.0, check_drift=False):
            flow.taps.append((flow.stage, x, y))
            if flow.stage == 1 and y >= 650:
                flow.stage = 2
            elif flow.stage == 2 and (600 <= x <= 700 and 630 <= y <= 700):
                flow.stage = 3
            elif flow.stage == 3 and (750 <= x <= 860 and 490 <= y <= 570):
                flow.stage = 4

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=False):
            box = self.vision.find_text(img, kws, roi=roi)
            if box is None:
                return False
            self.tap(box.cx, box.cy, wait=wait, check_drift=check_drift)
            return True

    rs_ca = CombatAdapter(_RSNav())
    orig_has_ctrl = CombatAdapter._has_bottom_run_controls
    try:
        CombatAdapter._has_bottom_run_controls = staticmethod(lambda img: flow.stage == 0)
        settled_rs = rs_ca.run_until_settled(
            mode="auto", max_seconds=15,
            allow_free_relay=True, allow_paid_relay=False,
            label="雪落多人第1局", seasonal_event_combat=True,
        )
    finally:
        CombatAdapter._has_bottom_run_controls = orig_has_ctrl

    assert settled_rs is True, f"Expected clean settlement via 跳过 + spectate fast-exit, taps={flow.taps}"
    # Verify NEVER tapped any relay slot (y=365) despite allow_free_relay=True because jade icons were present!
    assert not any(st == 1 and y < 500 for st, _, y in flow.taps), f"Paid 5-jade relay was clicked!! {flow.taps}"
    assert any(st == 1 and y >= 650 for st, _, y in flow.taps), f"Expected 跳过 tap on stage 1, got {flow.taps}"
    assert any(st == 2 and 600 <= x <= 700 for st, x, _ in flow.taps), f"Expected 返回 tap on spectate board, got {flow.taps}"
    assert any(st == 3 and 750 <= x <= 860 for st, x, _ in flow.taps), f"Expected 确定 tap on leave confirm, got {flow.taps}"


def test_snow_realm_solo_buddha_hall_and_multi_milestone_claiming():
    """Unit tests for fresh Solo 佛堂 hub, centered 恭喜获得/确定 modal, Talent tree, Solo pause,
    smart-skip when all daily rows are 已领取, squad slot override, and verified one-by-one Multi milestone claiming."""
    import copy
    import cv2
    import numpy as np
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import TextBox
    from nmd3.tasks.parrot_parity import SnowRealmDailyTask

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _TxtVis:
        def __init__(self, txt):
            self._t = txt

        def match_template(self, *a, **kw):
            return None

        def read_text_concat(self, img, roi=None):
            return self._t

        def ocr_multi_roi(self, img, rois):
            return []

        def read_text_zones(self, img, rois):
            return self._t

    # 1. detect_page: 佛堂 / 难度弹窗 / 流派确认 / 未拾取的奖励 / 天赋树(重置+返回主界面) MUST classify as snow_realm!
    for sample in (
        "1045/1045 单局 尚未开始 强化天赋",
        "1045/1045 尚未开始 狂雪 保留当前难度 5/5",
        "七剑修罗 确认选择流派 确定选择【七剑修罗·连击】吗？ 确认选择",
        "未拾取的奖励 当前尚有未拾取的奖励，是否进入下一个地图？ 取消 继续前往",
        "29 命 杀 炼 重置 返回主界面",
    ):
        pg = GameNavigator(adb=None, vision=_TxtVis(sample), cfg=DEFAULT_CONFIG).detect_page(blank)
        assert pg == "snow_realm", f"Expected snow_realm for {sample!r}, got {pg!r}"

    # 2. return_home on centered '恭喜获得 / 确定' (WITHOUT '再抽/再炼') MUST search full width & tap (640,645), NOT (330,650)!
    class _CenteredRewardAdb:
        action_delay_ms = 0

        def __init__(self):
            self.taps = []
            self.closed = False

        def is_game_foreground(self):
            return True

        def screencap(self):
            return blank

        def screencap_fast(self):
            return blank

        def tap(self, x, y, jitter=0, delay_after=0.0):
            self.taps.append((x, y))
            if 560 <= x <= 720 and 580 <= y <= 700:
                self.closed = True

    class _CenteredRewardVis:
        def __init__(self, adb_ref):
            self.adb_ref = adb_ref

        def match_template(self, *a, **kw):
            return None

        def screen_diff(self, a, b):
            return 10.0

        def read_text_concat(self, img, roi=None):
            return "" if self.adb_ref.closed else "恭喜获得 纯净雪花 x250 确定"

        def ocr_multi_roi(self, img, rois):
            return []

        def read_text_zones(self, img, rois):
            return self.read_text_concat(img)

        def find_text(self, img, kws, roi=None, exact=False):
            if self.adb_ref.closed:
                return None
            # Centered '确定' sits at x=640, y=645 — MUST be inside roi!
            if roi is not None and not (roi[0] <= 640 <= roi[2] and roi[1] <= 645 <= roi[3]):
                return None
            for kw in (kws if isinstance(kws, (list, tuple)) else [kws]):
                if kw == "确定":
                    return TextBox("确定", 0.99, 580, 620, 700, 670)
            return None

    cr_adb = _CenteredRewardAdb()
    cr_vis = _CenteredRewardVis(cr_adb)
    cr_nav = GameNavigator(adb=cr_adb, vision=cr_vis, cfg=DEFAULT_CONFIG)
    cr_nav.handle_global_popups = lambda im: im
    cr_nav.sleep = lambda _s: None
    orig_dp = cr_nav.detect_page
    cr_nav.detect_page = lambda im: "home" if cr_adb.closed else orig_dp(im)
    assert cr_nav.return_home(max_steps=4) is True, f"Failed to dismiss centered reward_modal! taps={cr_adb.taps}"
    assert cr_adb.taps == [(640, 645)], f"Expected centered (640,645) tap, got {cr_adb.taps}"

    # 3. _parse_daily_task_progress: all daily tasks '已领取' (with X/Y hidden) emits satisfied sentinel so Solo skips!
    all_done = SnowRealmDailyTask._parse_daily_task_progress(
        "每日任务 在单人模式累计击杀3个怪物 已领取 在单人模式中累计获得3个圣物 已领取 成就任务 1/5"
    )
    assert all_done == [("每日已领", 1, 1)], f"Expected satisfied sentinel, got {all_done}"
    has_pending = SnowRealmDailyTask._parse_daily_task_progress(
        "每日任务 0/3 在单人模式累计击杀3个怪物 前往 在单人模式中累计获得3个圣物 已领取 成就任务"
    )
    assert has_pending == [("怪物", 0, 3)], has_pending

    # 4. 独立的雪落方案不受旧总开关影响，关闭后跟随默认。
    cfg_sq = copy.deepcopy(DEFAULT_CONFIG)
    cfg_sq["squad"].update(enabled=False, default_slot=1, snow_slot=4)
    assert SnowRealmDailyTask(cr_nav, cfg_sq).required_squad_slot() == 4
    cfg_sq["squad"]["active"]["snow_slot"] = False
    assert SnowRealmDailyTask(cr_nav, cfg_sq).required_squad_slot() == 1

    # 5. _inspect_multi_milestone_slot + _claim_multi_milestones:
    #    Claimed (dark) vs Claimable (golden glowing border) -> claims 150万 & 300万 ONE BY ONE, closing 恭喜获得 each time!
    def _make_multi_lobby(unclaimed_indices):
        im = np.full((720, 1280, 3), 40, dtype=np.uint8)
        for idx, (cx, cy) in enumerate(SnowRealmDailyTask.MULTI_REWARD_SLOTS):
            if idx in unclaimed_indices:
                # Golden glowing border (BGR (30, 210, 245) -> H~24, S~223, V~245) + bright core (V~180)
                im[cy - 36:cy + 36, cx - 36:cx + 36] = (30, 210, 245)
                im[cy - 22:cy + 22, cx - 22:cx + 22] = (180, 180, 180)
            else:
                # Claimed dimmed dark slot (V~50, no gold)
                im[cy - 36:cy + 36, cx - 36:cx + 36] = (55, 45, 50)
        return im

    lob_2 = _make_multi_lobby({1, 3})  # 150万 (idx 1) and 300万 (idx 3) unclaimed; 100/200/400万 claimed!
    g0, v0 = SnowRealmDailyTask._inspect_multi_milestone_slot(lob_2, 682, 188)
    g1, v1 = SnowRealmDailyTask._inspect_multi_milestone_slot(lob_2, 781, 188)
    assert g0 < 100 and v0 < 95.0, (g0, v0)
    assert g1 >= 600 and v1 >= 120.0, (g1, v1)

    state = {"unclaimed": {1, 3}, "popup": False, "taps": []}

    class _ClaimVis:
        def ocr(self, img, roi=None):
            if state["popup"]:
                return []
            return [
                TextBox(lbl, 0.99, cx - 25, 222, cx + 25, 245)
                for lbl, (cx, _) in zip(("100万", "150万", "200万", "300万", "400万"), SnowRealmDailyTask.MULTI_REWARD_SLOTS)
            ]

        def read_text_concat(self, img, roi=None):
            return "恭喜获得 纯净雪花 确定" if state["popup"] else "多人模式 日常挑战 队伍列表 造成伤害"

        def find_text(self, img, kws, roi=None, exact=False):
            if state["popup"] and "确定" in (kws if isinstance(kws, (list, tuple)) else [kws]):
                return TextBox("确定", 0.99, 590, 620, 690, 670)
            return None

    class _ClaimNav:
        def __init__(self):
            self.vision = _ClaimVis()

        def capture(self, handle_interrupts=False, check_drift=False):
            return blank if state["popup"] else _make_multi_lobby(state["unclaimed"])

        def tap(self, x, y, wait=0.0, check_drift=False):
            state["taps"].append((x, y, state["popup"]))
            if state["popup"] and 560 <= x <= 720 and 580 <= y <= 700:
                state["popup"] = False
                return
            if not state["popup"]:
                for idx, (cx, cy) in enumerate(SnowRealmDailyTask.MULTI_REWARD_SLOTS):
                    if abs(x - cx) <= 25 and abs(y - cy) <= 25 and idx in state["unclaimed"]:
                        state["unclaimed"].remove(idx)
                        state["popup"] = True
                        return

        def tap_text(self, kws, roi=None, wait=0.0, img=None, check_drift=False):
            b = self.vision.find_text(img, kws, roi=roi)
            if b is None:
                return False
            self.tap(b.cx, b.cy, wait=wait, check_drift=check_drift)
            return True

        def dismiss_reward_popups(self, n=2):
            state["popup"] = False

    sr_claim_task = SnowRealmDailyTask(_ClaimNav(), DEFAULT_CONFIG)
    got_cnt = sr_claim_task._claim_multi_milestones(cur_dmg=497.0)
    assert got_cnt == 2, f"Expected 2 verified milestone claims (150万 + 300万), got {got_cnt}, taps={state['taps']}"
    assert state["unclaimed"] == set() and state["popup"] is False, state
    # Verify exact sequential order: tap 150万 -> close popup (640,645) -> tap 300万 -> close popup (640,645)!
    assert state["taps"] == [(781, 188, False), (640, 645, True), (980, 188, False), (640, 645, True)], state["taps"]


def test_invite_interruption_bounty_room_and_non_idempotent_resume():
    """Regressions from 2026-12-26 19:27 live incident (Mystery Shop interrupted by Bounty invite + user takeover):
    1) Bounty team room ('点击邀请好友 + 战斗部署 + 每日悬赏') MUST classify as 'bounty', NEVER 'snow_realm'!
    2) _accept_and_play_invite() MUST stay in a Bounty room (even though detect_page=='bounty'), click '准备',
       verify '取消准备', survive '载入中', run combat, return Home, and set _invite_interrupted_task=True!
    3) Non-idempotent tasks (idempotent=False, e.g. ShopAllInOneTask / SummonFreeTask) MUST auto-resume after
       accepted invite (by_invite=True) AND user takeover drift (PageDriftError), while still NOT replaying crashes!
    4) return_home(max_steps=8) MUST wait out user-ready '取消准备' + 15+ frames of unquittable co-op combat
       without kicking the user or tripping [熔断保护], then exit settlement cleanly back to Home!
    """
    import copy
    import numpy as np
    from nmd3.core.config import DEFAULT_CONFIG
    from nmd3.core.navigator import GameNavigator, PageDriftError
    from nmd3.core.vision import TextBox
    from nmd3.tasks.base import BaseTask, TaskResult

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _TxtVis:
        def __init__(self, txt):
            self._t = txt

        def match_template(self, *a, **kw):
            return None

        def read_text_concat(self, img, roi=None):
            return self._t

        def ocr_multi_roi(self, img, rois):
            return []

        def read_text_zones(self, img, rois):
            return self._t

    # 1. Bounty team room vs Snow Realm multi room classification
    bounty_room_txt = "每日悬赏 A级 点击邀请好友 战斗部署 最大接力次数 准备"
    snow_room_txt = "多人模式 日常挑战 点击邀请好友 允许队员邀请好友 战斗部署 准备"
    assert GameNavigator(adb=None, vision=_TxtVis(bounty_room_txt), cfg=DEFAULT_CONFIG).detect_page(blank) == "bounty"
    assert GameNavigator(adb=None, vision=_TxtVis(snow_room_txt), cfg=DEFAULT_CONFIG).detect_page(blank) == "snow_realm"
    assert GameNavigator._is_team_room_screen("点击邀请好友 战斗部署 最大接力次数", "准备") is True
    assert GameNavigator._is_team_room_screen("忍村试炼 关卡列表 战斗部署", "开始挑战") is False

    # 2. _accept_and_play_invite() MUST stay in Bounty room ('bounty'), tap 准备, wait 载入中, fight, return Home!
    inv_state = {"stage": 0, "taps": []}
    # stages: 0=bounty_room(准备), 1=bounty_room(取消准备), 2=loading(载入中), 3=combat_settle(恭喜获得), 4=home

    class _InvAdb:
        action_delay_ms = 0

        def is_game_foreground(self):
            return True

        def screencap(self):
            return blank

        def screencap_fast(self):
            return blank

        def tap(self, x, y, jitter=0, delay_after=0.0):
            inv_state["taps"].append((inv_state["stage"], x, y))
            if inv_state["stage"] == 0 and 900 <= x <= 1250 and 580 <= y <= 710:
                inv_state["stage"] = 1

    class _InvVis:
        def match_template(self, *a, **kw):
            return None

        def screen_diff(self, a, b):
            return 10.0

        def read_text_concat(self, img, roi=None):
            st = inv_state["stage"]
            if st == 0:
                return "准备" if (roi and roi[0] >= 800) else "每日悬赏 点击邀请好友 战斗部署"
            if st == 1:
                return "取消准备" if (roi and roi[0] >= 800) else "每日悬赏 点击邀请好友 战斗部署"
            if st == 2:
                return "载入中"
            if st == 3:
                return "伤害排行 恭喜获得 确定"
            return "商店 召唤 故事 家族 集会所 决斗场"

        def ocr_multi_roi(self, img, rois):
            return []

        def read_text_zones(self, img, rois):
            return self.read_text_concat(img)

        def find_text(self, img, kws, roi=None, exact=False):
            ks = kws if isinstance(kws, (list, tuple)) else [kws]
            if "同意" in ks:
                return TextBox("同意", 0.99, 760, 500, 860, 550)
            if inv_state["stage"] == 0 and "准备" in ks:
                return TextBox("准备", 0.99, 1050, 620, 1200, 690)
            return None

    inv_adb = _InvAdb()
    inv_nav = GameNavigator(adb=inv_adb, vision=_InvVis(), cfg=DEFAULT_CONFIG)
    def _inv_sleep(_s):
        if inv_state["stage"] in (1, 2):
            inv_state["stage"] += 1
    inv_nav.sleep = _inv_sleep
    inv_nav.dismiss_reward_popups = lambda n=3: inv_state.__setitem__("stage", 4)
    inv_nav.return_home = lambda max_steps=8: True
    inv_nav._accept_and_play_invite(blank, "悬赏令")
    assert any(st == 0 and 1000 <= x <= 1220 for st, x, _ in inv_state["taps"]), f"Never tapped 准备 in Bounty room! {inv_state}"
    assert inv_nav._invite_interrupted_task is True, "Must mark _invite_interrupted_task=True after invite battle!"

    # 3. Non-idempotent task (idempotent=False):
    #    - Resumes cleanly on accepted invite (by_invite=True) AND user takeover drift (by_invite=False)
    #    - Still does NOT replay on unexpected RuntimeError (max_error_retries == 0)!
    class _ShopResumeNav:
        def __init__(self):
            self.adb = None
            self.safety = {}
            self.home_calls = 0
            self._invite_interrupted_task = False

        def clear_expected_pages(self):
            pass

        def return_home(self, max_steps=14):
            self.home_calls += 1
            return True

    class _NonIdemTask(BaseTask):
        idempotent = False
        task_id = "_mock_shop_resume"
        display_name = "模拟神秘商店续做"

        def __init__(self, nav, cfg, mode):
            super().__init__(nav, cfg)
            self.mode = mode
            self.calls = 0

        def is_enabled(self):
            return True

        def run(self):
            self.calls += 1
            if self.calls == 1:
                if self.mode == "invite":
                    raise PageDriftError({"shop"}, "home", note="受邀参战结束", by_invite=True)
                if self.mode == "user_bounty":
                    raise PageDriftError({"shop"}, "bounty", by_invite=False)
                if self.mode == "crash":
                    raise RuntimeError("模拟消费异常")
            return TaskResult(self.display_name, "ok", "已续做买完剩余商品", write_checkpoint=False)

    n_inv = _ShopResumeNav()
    r_inv = _NonIdemTask(n_inv, DEFAULT_CONFIG, "invite").execute(force=True)
    assert r_inv.status == "ok" and "受邀参战后自动续做" in r_inv.summary and n_inv.home_calls == 1, r_inv

    n_usr = _ShopResumeNav()
    r_usr = _NonIdemTask(n_usr, DEFAULT_CONFIG, "user_bounty").execute(force=True)
    assert r_usr.status == "ok" and "1次偏离纠偏" in r_usr.summary and n_usr.home_calls == 1, r_usr

    n_cr = _ShopResumeNav()
    r_cr = _NonIdemTask(n_cr, DEFAULT_CONFIG, "crash").execute(force=True)
    assert r_cr.status == "error", f"Non-idempotent task MUST NOT replay on unexpected crash! got {r_cr}"

    # 4. return_home(max_steps=8): waits patiently through '取消准备' (3 frames) + 15 frames of unquittable
    #    co-op combat (exceeds max_steps=8!) -> clears settlement -> exits bounty -> reaches Home!
    # Build a synthetic combat-HUD frame so _looks_like_combat_hud returns True
    hud_frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    hud_frame[595:640, 165:210] = (240, 240, 240)
    hud_frame[595:640, 1065:1110] = (240, 240, 240)
    assert GameNavigator._looks_like_combat_hud(hud_frame) is True

    rh_state = {"tick": 0, "taps": []}
    # ticks 0..2: ready room ('取消准备'), ticks 3..17: 15 frames of co-op combat HUD, tick 18: combat_settle, tick 19: home

    class _CoopWaitAdb:
        action_delay_ms = 0

        def is_game_foreground(self):
            return True

        def screencap(self):
            t = rh_state["tick"]
            return hud_frame if 3 <= t <= 17 else blank

        def screencap_fast(self):
            return self.screencap()

        def tap(self, x, y, jitter=0, delay_after=0.0):
            rh_state["taps"].append((rh_state["tick"], x, y))
            if rh_state["tick"] == 18 and 380 <= x <= 900 and 580 <= y <= 718:
                rh_state["tick"] = 19

    class _CoopWaitVis:
        def match_template(self, *a, **kw):
            return None

        def screen_diff(self, a, b):
            return 10.0

        def read_text_concat(self, img, roi=None):
            t = rh_state["tick"]
            if t <= 2:
                return "每日悬赏 点击邀请好友 取消准备"
            if t <= 17:
                return ""
            if t == 18:
                return "每日悬赏 分享和收藏 伤害排行 确定"
            return "商店 召唤 故事 家族 集会所 决斗场"

        def ocr_multi_roi(self, img, rois):
            return []

        def read_text_zones(self, img, rois):
            return self.read_text_concat(img)

        def find_text(self, img, kws, roi=None, exact=False):
            if rh_state["tick"] == 18 and "确定" in (kws if isinstance(kws, (list, tuple)) else [kws]):
                return TextBox("确定", 0.99, 590, 650, 690, 700)
            return None

    cw_adb = _CoopWaitAdb()
    cw_nav = GameNavigator(adb=cw_adb, vision=_CoopWaitVis(), cfg=DEFAULT_CONFIG)
    cw_nav.handle_global_popups = lambda im: im
    def _cw_sleep(_s):
        if rh_state["tick"] < 18:
            rh_state["tick"] += 1
    cw_nav.sleep = _cw_sleep
    assert cw_nav.return_home(max_steps=8) is True, f"return_home gave up during co-op combat! state={rh_state}"
    # MUST NOT have tapped back (60,52) during user's ready room (ticks 0..2)!
    assert not any(t <= 2 for t, _, _ in rh_state["taps"]), f"Kicked user out of ready room! {rh_state['taps']}"
    # MUST have tapped Pause (1242,34) at most ONCE during the 15 frames of co-op combat!
    pause_taps = [xy for t, x, y in rh_state["taps"] if 3 <= t <= 17 and (x, y) == (1242, 34) for xy in [(x, y)]]
    assert len(pause_taps) <= 1, f"Spammed Pause during co-op combat! {rh_state['taps']}"

    # 5. Regression (2026-12-26 19:55 live 家族Boss room):
    #    - Bright golden avatar border at (60,200) in team waiting room MUST NOT trigger _looks_like_active_combat_hud()!
    #    - ClanDailyTask._handle_clan_boss_room() MUST invite 2 waves when nobody joins and exit promptly via _leave_clan_boss_room()!
    from nmd3.tasks.base import CombatAdapter
    from nmd3.tasks.clan import ClanDailyTask

    room_with_avatar = np.full((720, 1280, 3), 40, dtype=np.uint8)
    # Paint bright golden square/ring at (60,200) simulating captain portrait border (沐沐 in 家族Boss room)
    room_with_avatar[160:240, 20:100] = (40, 200, 245)
    assert CombatAdapter._looks_like_active_combat_hud(room_with_avatar) is False, (
        "Captain avatar at (60,200) must NEVER false-trigger active combat HUD!"
    )

    cb_state = {"invites": 0, "left": False, "combat_called": False, "now": 1000.0}

    class _CbVis:
        def read_text_concat(self, img, roi=None):
            return "家族Boss 青面鬼 点击邀请族员 战斗部署 未就绪 队伍至少需要二人"

        def read_text_zones(self, img, rois):
            return self.read_text_concat(img)

        def find_all_text(self, img, kws, roi=None):
            return [TextBox("点击邀请族员", 0.99, 360 + i * 220, 300, 480 + i * 220, 340) for i in range(4)]

        def ocr(self, img, roi=None):
            return []

    class _CbNav:
        def __init__(self):
            self.vision = _CbVis()
            self.strict_no_jade = True

        def capture(self, handle_interrupts=False, check_drift=False):
            return room_with_avatar

        def sleep(self, s):
            cb_state["now"] += float(s)

    import time as _tmod
    orig_time = _tmod.time
    try:
        _tmod.time = lambda: cb_state["now"]
        # Default config: 3 recruit attempts -> leaves cleanly when nobody joins!
        cb_task = ClanDailyTask(_CbNav(), DEFAULT_CONFIG)
        cb_task._invite_clan_members_and_chat = lambda _im: (cb_state.__setitem__("invites", cb_state["invites"] + 1) or 0, True)
        cb_task._leave_clan_boss_room = lambda: cb_state.__setitem__("left", True)
        cb_task.combat.run_until_settled = lambda **kw: cb_state.__setitem__("combat_called", True) or False
        out_cb = cb_task._handle_clan_boss_room()
        assert cb_state["combat_called"] is False, "Must NEVER launch combat while in empty 家族Boss waiting room!"
        assert cb_state["invites"] == 3 and cb_state["left"] is True and out_cb.startswith("wait_timeout:"), (cb_state, out_cb)

        # Custom user option: boss_recruit_attempts=5 -> runs exactly 5 recruit attempts then leaves!
        cb_state.update({"invites": 0, "left": False, "combat_called": False, "now": 2000.0})
        cfg_cb5 = copy.deepcopy(DEFAULT_CONFIG)
        cfg_cb5["clan"]["boss_recruit_attempts"] = 5
        cb_task5 = ClanDailyTask(_CbNav(), cfg_cb5)
        cb_task5._invite_clan_members_and_chat = lambda _im: (cb_state.__setitem__("invites", cb_state["invites"] + 1) or 0, True)
        cb_task5._leave_clan_boss_room = lambda: cb_state.__setitem__("left", True)
        cb_task5.combat.run_until_settled = lambda **kw: cb_state.__setitem__("combat_called", True) or False
        out_cb5 = cb_task5._handle_clan_boss_room()
        assert cb_state["invites"] == 5 and cb_state["left"] is True and out_cb5.startswith("wait_timeout:"), (cb_state, out_cb5)
    finally:
        _tmod.time = orig_time

    # 6. Regression (2026-12-26 live 青面鬼 0% loading screen + 挑战成功+确定 settlement + gentle anti-fling scroll + BossRoomHelper):
    from nmd3.tasks.base import BossRoomHelper

    # (a) detect_page() classifies Clan Boss '挑战成功 + 确定' (no 分享和收藏 / no 返回) as combat_settle!
    class _SettleVis:
        def match_template(self, *a, **kw):
            return None

        def ocr_multi_roi(self, img, rois):
            return [
                TextBox("青面鬼 (普通) 挑战成功 29秒", 0.99, 100, 30, 800, 100),
                TextBox("确定", 0.99, 560, 635, 720, 695),
            ]

        def read_text_zones(self, img, rois):
            return "青面鬼 (普通) 挑战成功 29秒 确定"

        def read_text_concat(self, img, roi=None):
            return "青面鬼 (普通) 挑战成功 29秒 确定"

    nav_settle = GameNavigator(adb=None, vision=_SettleVis(), cfg=DEFAULT_CONFIG)
    assert nav_settle.detect_page(blank) == "combat_settle", "挑战成功 + 确定 MUST classify as combat_settle!"

    # (b) Co-op black '0% 0%' loading screen MUST be detected as loading (NEVER bailed out as unknown_streak!)
    load_black = np.zeros((720, 1280, 3), dtype=np.uint8)
    load_black[180:560, 440:840] = 120
    assert BossRoomHelper.is_loading_screen(load_black, "猎魁 沐沐 沐辞云曦 0% 0%") is True
    bright_ui = np.full((720, 1280, 3), 180, dtype=np.uint8)
    assert BossRoomHelper.is_loading_screen(bright_ui, "攻击力加成 50%") is False

    # (c) Unified BossRoomHelper excludes 家族Boss/异鬼BOSS rooms from combat detection
    assert BossRoomHelper.is_team_room("家族Boss 青面鬼 点击邀请族员 战斗部署 未就绪") is True
    assert BossRoomHelper.is_settlement_screen("unknown", "青面鬼 挑战成功 29秒 确定") is True
    assert BossRoomHelper.check_abort_reason("今日奖励次数已用完") == "cap_reached"
    assert BossRoomHelper.check_abort_reason("队伍已解散") == "full_or_closed"

    # (d) Gentle anti-fling Clan invite scroll: slow ms>=1000, short dy<=280, humanize=False, scans across pages until 离线!
    sc_state = {"page": 0, "swipes": [], "taps": []}

    class _ScrollVis:
        def has_text(self, img, kws, roi=None):
            return any(k in ("邀请族员", "聊天") for k in kws)

        def find_text(self, img, kws, roi=None):
            if "聊天" in kws:
                return TextBox("聊天", 0.99, 1000, 50, 1080, 80)
            if "发送消息" in kws:
                return TextBox("发送消息", 0.99, 980, 580, 1120, 620)
            return None

        def ocr(self, img, roi=None):
            if sc_state["page"] == 0:
                return [
                    TextBox("战斗中", 0.99, 1170, 140, 1245, 175),
                    TextBox("邀请", 0.99, 1170, 440, 1245, 475),
                    TextBox("邀请", 0.99, 1170, 540, 1245, 575),
                ]
            return [
                TextBox("已邀请", 0.99, 1170, 240, 1245, 275),
                TextBox("邀请", 0.99, 1170, 340, 1245, 375),
                TextBox("离线", 0.99, 1170, 440, 1245, 475),
            ]

        def screen_diff(self, a, b, roi=None):
            return 12.0

    class _ScrollNav:
        vision = _ScrollVis()

        def capture(self, **kw):
            return blank

        def tap(self, x, y, **kw):
            sc_state["taps"].append((x, y))

        def swipe(self, x1, y1, x2, y2, ms=380, wait=0.8, humanize=True, check_drift=True):
            sc_state["swipes"].append((y1 - y2, ms, humanize))
            sc_state["page"] += 1

    sc_task = ClanDailyTask(_ScrollNav(), copy.deepcopy(DEFAULT_CONFIG))
    inv_n, chat_ok = sc_task._invite_clan_members_and_chat(blank)
    assert inv_n == 3 and chat_ok is True, (inv_n, chat_ok, sc_state)
    assert len(sc_state["swipes"]) == 1, sc_state["swipes"]
    dy_s, ms_s, hum_s = sc_state["swipes"][0]
    assert dy_s <= 280 and ms_s >= 1000 and hum_s is False, f"Swipe too fast / fling risk: {sc_state['swipes']}"

    # (e) Boss combat with 忍宗 (full Ult at start) + Boss HP bar exposed:
    #     - On opening runway (boss_exposed=False, hud_elapsed=2.0), MUST hold Ult/weapons (zero premature cast!).
    #     - The instant boss_exposed=True, MUST fire full Ult + 主武器 + 副武器 + 连携技 (NEVER tap 角色小技能 (60,212)!)
    #       and enter a >=12s segmented Ult burst window!
    boss_taps = []

    class _BossAdb:
        def tap(self, x, y, jitter=0, delay_after=0.0):
            boss_taps.append((x, y))

    class _BossNav:
        adb = _BossAdb()

    boss_ca = CombatAdapter(_BossNav())
    boss_ca.detect_ultimate_ready_xy = lambda img, is_bounty=False, allow_top=True: CombatAdapter.ULTIMATE_MID_LOW_XY
    boss_ca.is_skill_slot_ready = lambda img, cx, cy: (cx, cy) in (
        CombatAdapter.PRIMARY_WEAPON_XY,
        CombatAdapter.SECONDARY_WEAPON_XY,
        CombatAdapter.CHARACTER_SKILL_XY,
        CombatAdapter.LINK_SKILL_XY,
    )
    boss_ca.detect_ult_sub_orbs = lambda img: []
    boss_ca.has_danger_ahead = lambda img: False

    ms_boss = {}
    # 1) Pre-boss runway: hold everything!
    boss_ca._perform_auto_combat_tick(
        blank, tick=0, label="家族首领", boss_exposed=False, hud_elapsed=2.0,
        ult_burst_until=0.0, last_slot_tap={}, is_arena=False,
        bounty_mvp_burst=False, mvp_state=ms_boss, hold_opening_runway=True,
    )
    assert boss_taps == [], f"Must hold Ult/weapons on pre-boss runway! got {boss_taps}"

    # 2) Boss HP bar appears: immediately unleash full Ult + 主武器 + 副武器 + 连携技 (NO 角色小技能)!
    ub_until, _, _ = boss_ca._perform_auto_combat_tick(
        blank, tick=1, label="家族首领", boss_exposed=True, hud_elapsed=6.0,
        ult_burst_until=0.0, last_slot_tap={}, is_arena=False,
        bounty_mvp_burst=False, mvp_state=ms_boss, hold_opening_runway=True,
    )
    assert ub_until > _tmod.time() + 10.0, f"Expected >=12s segmented Ult window, got {ub_until - _tmod.time():.1f}s"
    assert CombatAdapter.ULTIMATE_MID_LOW_XY in boss_taps, f"Did not fire full Ult! {boss_taps}"
    assert CombatAdapter.PRIMARY_WEAPON_XY in boss_taps, f"Did not fire 主武器! {boss_taps}"
    assert CombatAdapter.SECONDARY_WEAPON_XY in boss_taps, f"Did not fire 副武器! {boss_taps}"
    assert CombatAdapter.LINK_SKILL_XY in boss_taps, f"Did not fire 连携技 on exposed Boss! {boss_taps}"
    assert CombatAdapter.CHARACTER_SKILL_XY not in boss_taps, f"Must NEVER tag-switch via (60,212)! {boss_taps}"

    # (f) Own-S Bounty recruitment priority order (2026-12-26 user rule):
    #     1) MUST invite 好友 & 邀请族员 FIRST, wait priority grace window, and ONLY THEN broadcast 聊天->发送消息!
    #     2) If 好友/族员 fill the room (0 empty slots) during the grace window, MUST SKIP 聊天->发送消息 completely!
    from nmd3.tasks.assembly import BountyDailyTask

    def _run_own_s_recruit_case(room_fills_during_grace=False, open_fails=False, send_ack=True, fill_after_friend=False):
        events=[]
        state={"drawer":False,"tab":"friends","invited":set(),"sent":False,"filled":False}
        class _RecVis:
            def find_text(self,img,kws,roi=None):
                ks=kws if isinstance(kws,(list,tuple)) else [kws]
                if not state["drawer"]:
                    # Old broad drawer test would mistake the visible card
                    # text containing 邀请好友 for the drawer.
                    if roi and roi[1]>=280 and "点击邀请好友" in ks and not state["filled"]:
                        return TextBox("点击邀请好友",.99,320,360,460,400)
                    return None
                choices=[("好友",886,60),("邀请族员",1041,60),("聊天",1197,60)]
                if state["tab"]=="chat":
                    choices += [("选择频道",872,444),("发送消息",1048,604)]
                for word,x,y in choices:
                    if any(k in word for k in ks) and (roi is None or (roi[0]<=x<=roi[2] and roi[1]<=y<=roi[3])):
                        return TextBox(word,.99,x-30,y-15,x+30,y+15)
                return None
            def find_all_text(self,img,kws,roi=None):
                return [] if state["drawer"] or state["filled"] else [TextBox("点击邀请好友",.99,320,360,460,400)]
            def ocr(self,img,roi=None):
                if not state["drawer"] or state["tab"]=="chat":
                    return []
                status="已邀请" if state["tab"] in state["invited"] else "邀请"
                return [TextBox(status,.99,1170,200,1245,240),TextBox("离线",.99,1170,310,1245,350)]
            def read_text_concat(self,img,roi=None):
                if roi==(1000,415,1190,468):return "组队频道"
                if roi and roi[0]==1110:return "已邀请" if state["tab"] in state["invited"] else "邀请"
                if roi==(925,550,1175,650):return "已发送" if state["sent"] and send_ack else "发送消息"
                if state["sent"] and send_ack:return "发送成功"
                return "队长 队员未准备" if state["filled"] else "队长 点击邀请好友 队伍至少需要三人"
            def read_text_zones(self,img,rois):return " ".join(self.read_text_concat(img,r) for r in rois)
            def screen_diff(self,*a,**k):return 0.
        class _RecNav:
            vision=_RecVis()
            def check_control(self):pass
            def capture(self,**kw):
                frame=np.zeros((720,1280,3),dtype=np.uint8)
                if state["drawer"]:
                    x={"friends":886,"clan":1041,"chat":1197}[state["tab"]]
                    frame[74:82,x-20:x+20]=(110,85,69)
                    frame[204:236,1150:1270]=(0,180,245)
                    frame[588:620,988:1108]=(0,180,245)
                return frame
            def sleep(self,s):pass
            def tap(self,x,y,**kw):
                if not state["drawer"] and 300<=x<=480 and 320<=y<=420:
                    events.append("open")
                    if not open_fails:state.update(drawer=True,tab="friends")
                elif (x,y)==(700,90):
                    state["drawer"]=False
                    if (room_fills_during_grace and len(state["invited"])==2) or (fill_after_friend and "friends" in state["invited"]):state["filled"]=True
                elif y<=90 and state["drawer"]:
                    state["tab"]="friends" if x<960 else "clan" if x<1125 else "chat"
                elif 1170<=x<=1245 and 200<=y<=240:
                    events.append(f"invite_{state['tab']}");state["invited"].add(state["tab"])
                elif 980<=x<=1120 and 550<=y<=650:
                    events.append("send_chat");state["sent"]=True
                else:raise AssertionError((x,y))
            def swipe(self,*a,**k):pass
        nav=_RecNav()
        bt=BountyDailyTask(nav,copy.deepcopy(DEFAULT_CONFIG))
        assert not bt._drawer_is_open(nav.capture()),"卡片的邀请好友字样不得误判抽屉"
        result=bt._recruit_in_room(nav.capture(),invite_friends=True,invite_clan=True,send_chat=True,priority_wait_sec=.05)
        return events,result
    ev,result=_run_own_s_recruit_case()
    assert ev==["open","invite_friends","open","invite_clan","open","send_chat"] and result==(2,"sent"),(ev,result)
    ev,result=_run_own_s_recruit_case(room_fills_during_grace=True)
    assert ev==["open","invite_friends","open","invite_clan"] and result==(2,"not_needed"),(ev,result)
    ev,result=_run_own_s_recruit_case(fill_after_friend=True)
    assert ev==["open","invite_friends"] and result==(1,"not_needed"),(ev,result)
    ev,result=_run_own_s_recruit_case(open_fails=True)
    assert ev==["open","open"] and result==(0,"failed"),(ev,result)
    ev,result=_run_own_s_recruit_case(send_ack=False)
    assert ev[-1]=="send_chat" and result==(2,"unverified"),(ev,result)

    class _GateVision:
        text="队伍至少需要三人"
        def read_text_concat(self,img,roi=None):return self.text
        def find_text(self,img,kws,roi=None):
            return TextBox("出发",.99,1030,640,1170,691) if self.text=="出发" else None
        def find_all_text(self,*a,**k):return []
    from types import SimpleNamespace
    gv=_GateVision()
    gate_task=BountyDailyTask(SimpleNamespace(vision=gv),copy.deepcopy(DEFAULT_CONFIG))
    room=np.zeros((720,1280,3),dtype=np.uint8)
    # Gold card + white cross survives missing OCR ("点击邀请好友").
    room[145:575,270:505]=(85,140,177)
    room[332:343,362:415]=(255,255,255)
    room[310:365,382:394]=(255,255,255)
    assert gate_task._leader_room_gate(room)==("short",None)
    # The white reward-limit toast occupies a similar header location but
    # MUST NOT be mistaken for a slate-blue selected drawer tab.
    room[74:82,866:906]=(114,114,114)
    assert not gate_task._active_drawer_tab(room)
    assert gate_task._leader_room_gate(room)==("short",None)
    assert [b.cx for b in gate_task._empty_invite_boxes(room)]==[388]
    dim=(room.astype(np.float32)*.53).astype(np.uint8)
    assert gate_task._visual_empty_invite_slots(dim,810)==[388]
    gv.text="队员未准备"
    assert gate_task._leader_room_gate(room)==("waiting",None)
    gv.text="出发"
    assert gate_task._leader_room_gate(room)==("unknown",None),"灰/黑出发绝不点击"
    room[630:700,955:1260]=(25,220,100)
    assert gate_task._leader_room_gate(room)[0]=="ready"
    gv.text=""
    assert gate_task._leader_room_gate(room)==("unknown",None),"仅绿色无文字不得开战"

    # (g) Saturday/Sunday 20:00 (Beijing Time) Clan War highest-priority global preemption + log fixes:
    from datetime import datetime as _dt, timezone as _tz, timedelta as _td
    from nmd3.core import runner as _rmod
    from nmd3.core.navigator import ClanWarPreemptError
    from nmd3.tasks.region_hangup import RegionHangupTask

    cn_tz = _tz(_td(hours=8))
    cfg_cw = copy.deepcopy(DEFAULT_CONFIG)
    # 2026-12-26 is Saturday; 2026-12-27 is Sunday; 2026-12-25 is Friday
    sat_1959 = _dt(2026, 12, 26, 19, 59, 0, tzinfo=cn_tz)
    sat_2000 = _dt(2026, 12, 26, 20, 0, 1, tzinfo=cn_tz)
    sun_2015 = _dt(2026, 12, 27, 20, 15, 0, tzinfo=cn_tz)
    fri_2005 = _dt(2026, 12, 25, 20, 5, 0, tzinfo=cn_tz)
    assert _rmod.DailyRunner.is_clan_war_preempt_due(cfg_cw, "", sat_1959) is None
    assert _rmod.DailyRunner.is_clan_war_preempt_due(cfg_cw, "", fri_2005) is None
    assert _rmod.DailyRunner.is_clan_war_preempt_due(cfg_cw, "", sat_2000) is not None
    assert _rmod.DailyRunner.is_clan_war_preempt_due(cfg_cw, "2026-12-26", sat_2000) is None
    assert _rmod.DailyRunner.is_clan_war_preempt_due(cfg_cw, "2026-12-26", sun_2015) is not None
    cfg_cw_off = copy.deepcopy(cfg_cw)
    cfg_cw_off["clan"]["clan_war"] = False
    assert _rmod.DailyRunner.is_clan_war_preempt_due(cfg_cw_off, "", sat_2000) is None

    # End-to-end preemption test inside DailyRunner.run_once():
    # A running task hits check_control() at 20:00 -> immediately yields via ClanWarPreemptError ->
    # Clan War runs FIRST -> interrupted task resumes automatically -> completes cleanly!
    order_log = []
    preempt_armed = {"fire": True}

    class _MockInterruptedTask(BaseTask):
        task_id = "mock_preempted"
        display_name = "被家族战抢占的模块"
        checkpoint_exempt = True

        def is_enabled(self) -> bool:
            return True

        def run(self) -> TaskResult:
            order_log.append("task_enter")
            self.nav.check_control()
            order_log.append("task_finish")
            return TaskResult(self.display_name, "ok", "抢占后成功续完")

    orig_tcs = list(_rmod.TASK_CLASSES)
    try:
        _rmod.TASK_CLASSES[:] = [_MockInterruptedTask]
        import tempfile as _tf
        with _tf.TemporaryDirectory() as td_cw:
            c_cfg_t = copy.deepcopy(DEFAULT_CONFIG)
            c_cfg_t["logging"]["log_dir"] = td_cw
            c_cfg_t["safety"]["_disable_checkpoint_write"] = True
            dr_cw = _rmod.DailyRunner(c_cfg_t, Path(td_cw))
            dr_cw.prepare = lambda: None
            dr_cw.adb.close_shell = lambda: None
            dr_cw.nav.return_home = lambda max_steps=6: True
            dr_cw.nav.capture = lambda **kw: blank
            dr_cw.nav.is_home = lambda _im: True
            dr_cw.nav.ensure_known_page = lambda _im=None: "home"
            dr_cw.nav._preempt_check = lambda: ("周六20:00家族战" if preempt_armed["fire"] else None)

            def _fake_cw_exec(reason: str):
                preempt_armed["fire"] = False
                order_log.append("clan_war_preempt")
                return TaskResult("家族战(周六/日20:00优先参战领箱)", "ok", "已打团队战并领完宝箱")

            dr_cw._execute_preempted_clan_war = _fake_cw_exec
            res_cw = dr_cw.run_once(mode_label="周六20点家族战抢占测试")
            assert order_log == ["clan_war_preempt", "task_enter", "task_finish"], f"Bad preempt order: {order_log}"
            assert any("家族战" in r.name and r.status == "ok" for r in res_cw), res_cw
            assert any(r.name == "被家族战抢占的模块" and r.status == "ok" for r in res_cw), res_cw

            # Mid-task preemption: task enters first, then clock hits 20:00 mid-execution -> interrupts -> runs Clan War -> resumes task!
            order_log.clear()
            mid_state = {"calls": 0}
            class _MidInterruptedTask(BaseTask):
                task_id = "mock_mid_preempted"
                display_name = "执行中被家族战打断的模块"
                checkpoint_exempt = True
                def is_enabled(self) -> bool:
                    return True
                def run(self) -> TaskResult:
                    order_log.append("mid_enter")
                    mid_state["calls"] += 1
                    if mid_state["calls"] == 1:
                        preempt_armed["fire"] = True
                    self.nav.check_control()
                    order_log.append("mid_finish")
                    return TaskResult(self.display_name, "ok", "被打断后成功续完")

            _rmod.TASK_CLASSES[:] = [_MidInterruptedTask]
            res_mid = dr_cw.run_once(mode_label="执行中20点家族战打断测试")
            assert order_log == ["mid_enter", "clan_war_preempt", "mid_enter", "mid_finish"], f"Bad mid-task preempt: {order_log}"
            assert any("家族战" in r.name and r.status == "ok" for r in res_mid), res_mid
    finally:
        _rmod.TASK_CLASSES[:] = orig_tcs

    # (h) Region tab locator MUST ignore Home top-bar coins ('323万+', '7319') outside drawer and stay within [575..695]!
    class _RegTabVis:
        def ocr(self, img, roi=None):
            return [
                TextBox("323万+", 0.99, 705, 20, 745, 50),
                TextBox("福建省", 0.99, 595, 22, 685, 54),
            ]

    from types import SimpleNamespace as _SNS
    rt_nav = _SNS(vision=_RegTabVis())
    rx, ry = RegionHangupTask(rt_nav, copy.deepcopy(DEFAULT_CONFIG))._locate_region_tab_xy(blank)
    assert 575 <= rx <= 695, f"Region tab X leaked outside chat drawer: {(rx, ry)}"

    # (i) Live-calibrated Clan War Team Battle regressions (2026-12-26 20:03 screenshots):
    #     1) Top header '本场积分' MUST NOT set 'summary' flag!
    cw_hdr_flags = ClanDailyTask._classify_clan_war_text("本场积分 团队战 参战阶段 全员参战 胜者获得3积分 进入战场 参与家族战即可领取 先锋战1")
    assert "list" in cw_hdr_flags and "preparing" in cw_hdr_flags and "summary" not in cw_hdr_flags, cw_hdr_flags
    #     2) Real 290px vertical span between 团队战(y=205) and 进入战场(y=495) MUST match!
    cw_boxes = [
        TextBox("团队战", 0.99, 583, 185, 699, 225),
        TextBox("参战阶段", 0.99, 455, 255, 564, 288),
        TextBox("全员参战", 0.99, 559, 324, 739, 372),
        TextBox("进入战场", 0.99, 581, 475, 702, 515),
    ]
    assert ClanDailyTask._find_joinable_team_battle(cw_boxes) == (641, 495, 205), ClanDailyTask._find_joinable_team_battle(cw_boxes)
    #     3) Inside team battle: settlement ('挑战结束 本局贡献 点击任意位置继续') -> tap (641,662) ->
    #        team scoreboard ('成绩总和 再次挑战 只提交更好的成绩') -> NEVER tap 再次挑战, tap (60,52) back to list -> returns 'joined'!
    tb_stage = {"s": 0, "taps": [], "relay_args": None}

    class _TbVis:
        def read_text_zones(self, img, rois):
            s = tb_stage["s"]
            if s == 0:
                return "挑战结束 本局贡献 点击任意位置继续 分享和收藏"
            if s == 1:
                return "云岫听澜 殇之空 团队战 收集礼带 成绩总和 已参战：26 剩余可参战时间：44秒 再次挑战 只提交更好的成绩"
            return "本场积分 团队战 参战阶段 44秒 进入战场 奖励可领取 先锋战1"

        def read_text_concat(self, img, roi=None):
            return self.read_text_zones(img, ())

        def ocr(self, img, roi=None):
            return []

    class _TbNav:
        vision = _TbVis()
        strict_no_jade = True

        def capture(self, **kw):
            return blank

        def save_shot(self, *a, **kw):
            pass

        def sleep(self, s):
            pass

        def tap(self, x, y, **kw):
            tb_stage["taps"].append((x, y))
            if tb_stage["s"] == 0 and (x, y) == (641, 662):
                tb_stage["s"] = 1
            elif tb_stage["s"] == 1 and (x, y) == (60, 52):
                tb_stage["s"] = 2

        def tap_text(self, *a, **kw):
            return False

    tb_task = ClanDailyTask(_TbNav(), copy.deepcopy(DEFAULT_CONFIG))
    tb_task.combat._looks_like_active_combat_hud = lambda _im: False
    tb_out = tb_task._handle_team_battle_inside()
    assert tb_out == "joined", (tb_out, tb_stage)
    assert (641, 662) in tb_stage["taps"] and (60, 52) in tb_stage["taps"], tb_stage["taps"]

    # (j) Universal team-invite shield (2026-12-26 live 家族BOSS组队邀请 over Clan War during boot & patrol):
    #     1) OCR fallback catches '拒绝' + '同意' even when btn_reject template returns None!
    #     2) force_reject=True / _in_clan_war=True IMMEDIATELY rejects even 家族BOSS invites instead of hanging!
    inv_sh_taps = []

    class _InvShVis:
        def match_template(self, *a, **kw):
            return None  # Simulate template miss!

        def find_text(self, img, kws, roi=None, exact=False):
            ks = kws if isinstance(kws, (list, tuple)) else [kws]
            if "拒绝" in ks:
                return TextBox("拒绝", 0.99, 430, 510, 520, 550)
            if "同意" in ks:
                return TextBox("同意", 0.99, 750, 510, 840, 550)
            return None

        def read_text_concat(self, img, roi=None):
            return "来自族员 云岫、青铜时代 家族BOSS组队邀请 青面鬼 精英 5分钟内忽略该玩家请求"

    class _InvShAdb:
        action_delay_ms = 50
        def screencap(self):
            return blank
        def tap(self, x, y, jitter=0, delay_after=0.0):
            inv_sh_taps.append((x, y))

    inv_sh_nav = GameNavigator(adb=_InvShAdb(), vision=_InvShVis(), cfg=copy.deepcopy(DEFAULT_CONFIG))
    handled_cw_inv, _ = inv_sh_nav.handle_invite_overlay(blank, force_reject=True, check_ocr_fallback=True)
    assert handled_cw_inv is True and inv_sh_taps == [(475, 530)], f"Failed to reject invite via OCR fallback: {inv_sh_taps}"
    # Unknown invite type during normal run with auto_reject_invite=True MUST also reject cleanly!
    inv_sh_taps.clear()
    inv_sh_nav.vision.read_text_concat = lambda img, roi=None: "来自好友 未知新玩法组队邀请 5分钟内忽略该玩家请求"
    handled_unk_inv, _ = inv_sh_nav.handle_invite_overlay(blank, force_reject=False, check_ocr_fallback=True)
    assert handled_unk_inv is True and inv_sh_taps == [(475, 530)], f"Failed to reject unknown invite: {inv_sh_taps}"

    # (k) Clan War active-window invite rejection + OCR '剩余时间' edge-clipped chest detection +
    #     smart UP-first / future-only early turnaround patrol (2026-12-26 live 5fe1137d / aa7dfefb)!
    from types import SimpleNamespace
    #     1) Active Clan War preempt window forces instant 拒绝 even on 家族BOSS invite (never stalls or accepts!)
    inv_sh_taps.clear()
    inv_sh_nav.vision.read_text_concat = lambda img, roi=None: "来自族员 家族BOSS组队邀请 青面鬼 困难"
    inv_sh_nav.auto_accept_clan_bounty_invite = True
    inv_sh_nav._in_clan_war = False
    inv_sh_nav._preempt_check = lambda: "周六 20:00 家族战进行中"
    handled_preempt_inv, _ = inv_sh_nav.handle_invite_overlay(blank, force_reject=False, check_ocr_fallback=True)
    assert handled_preempt_inv is True and inv_sh_taps == [(475, 530)], f"Must force-reject during Clan War window: {inv_sh_taps}"

    #     2) OCR '剩余时间' chest co-detector catches edge-clipped chests (y=682) even when template matching misses!
    ocr_chest_task = ClanDailyTask.__new__(ClanDailyTask)
    ocr_chest_task._clan_war_tpl_cache = {}
    ocr_chest_task.nav = SimpleNamespace(
        vision=SimpleNamespace(
            ocr=lambda img, roi=None: [
                TextBox("剩余时间", 0.99, 291, 667, 402, 698),
                TextBox("6分钟02秒", 0.99, 297, 693, 427, 719),
            ]
        )
    )
    ocr_found = ocr_chest_task._find_clan_war_chests(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert len(ocr_found) == 1 and ocr_found[0][0] == 215 and ocr_found[0][1] == 682 and ocr_found[0][3] == "ocr_timer_chest", ocr_found

    #     3) Smart patrol: '上方有战场正在进行' prioritizes UP swipe FIRST (y1=260 -> y2=520), AND
    #        2 consecutive future-only ('20:20开始') screens while swiping DOWN trigger early turnaround!
    patrol_swipes = []
    patrol_frames = [
        ("upper_start", {"list", "not_started", "running", "upper_active"}),   # initial screen -> go UP first!
        ("up_active", {"list", "finished", "chest_banner"}),                   # UP step 1 -> active chest zone
        ("up_top", {"list", "finished"}),                                      # UP step 2 -> clamp at top
        ("down_fut1", {"list", "not_started", "running", "upper_active"}),     # DOWN step 1 -> future-only #1
        ("down_fut2", {"list", "not_started", "running", "upper_active"}),     # DOWN step 2 -> future-only #2 -> EARLY STOP!
    ]
    p_idx = {"i": 0}
    img_a = np.full((720, 1280, 3), 20, dtype=np.uint8)
    img_b = np.full((720, 1280, 3), 200, dtype=np.uint8)

    class _PatrolNav:
        strict_no_jade = True
        adb = None
        def __init__(self):
            self.vision = SimpleNamespace(
                screen_diff=lambda a, b, roi=None: 0.0 if (p_idx["i"] == 2) else 50.0,
                ocr=lambda img, roi=None: [],
            )
        def capture(self, **kw):
            return img_a if (p_idx["i"] % 2 == 0) else img_b
        def swipe(self, x1, y1, x2, y2, **kw):
            patrol_swipes.append((y1, y2))
            p_idx["i"] = min(len(patrol_frames) - 1, p_idx["i"] + 1)

    p_task = ClanDailyTask.__new__(ClanDailyTask)
    p_task.nav = _PatrolNav()
    p_task._enter_clan_war_list = lambda: True
    p_task._clan_war_scan_view = lambda img: (0, set(patrol_frames[p_idx["i"]][1]), 0)
    c_p, f_p, u_p, saw_p = p_task._clan_war_patrol_round(try_join_team=False)
    assert saw_p is True and len(patrol_swipes) >= 3, patrol_swipes
    # First swipe MUST go UP (y1 < y2: 180 -> 560), NOT down (560 -> 180)!
    assert patrol_swipes[0][0] < patrol_swipes[0][1], f"Must swipe UP first on upper_active! got {patrol_swipes}"
    # Total swipes must stop early after 2 future-only screens (<< 16)!
    assert len(patrol_swipes) <= 5, f"Must early-stop on future-only unstarted cards! swipes={patrol_swipes}"

    # (l) 2026-12-26 live 18ff2525 fixes:
    #     1) Team battle ONLY triggers when '参与家族战即可领取' (not_participated_hint) is present!
    #        When user already claimed 家族战参与宝箱 (no not_participated_hint), MUST NEVER click 进入战场!
    join_called = []
    no_join_task = ClanDailyTask.__new__(ClanDailyTask)
    no_join_task.nav = SimpleNamespace(
        vision=SimpleNamespace(screen_diff=lambda a, b, roi=None: 0.0, ocr=lambda img, roi=None: []),
        capture=lambda **kw: img_a,
        swipe=lambda *a, **kw: None,
    )
    no_join_task._enter_clan_war_list = lambda: True
    no_join_task._clan_war_scan_view = lambda img: (0, {"list", "preparing", "team_card"}, 0)  # NO not_participated_hint!
    no_join_task._try_join_team_on_view = lambda img: (join_called.append("joined") or "joined")
    no_join_task._clan_war_patrol_round(try_join_team=True)
    assert join_called == [], f"Must NOT enter team battle when participation chest is already claimed! {join_called}"

    #     2) Inside Team Battle lobby (18ff2525): '加入战斗' button is tapped immediately & starts combat!
    tb2_state = {"step": 0, "taps": []}
    tb2_frames = [
        "胜方将获得5积分 团队战 消灭河豚 成绩总和 2440 剩余可参战时间 55秒 加入战斗",
        "挑战结束 本局贡献 120个 点击任意位置继续",
        "胜方将获得5积分 团队战 成绩总和 再次挑战 只提交更好的成绩",
        "本场积分 团队战 查看战报 先锋战1",
    ]

    class _TB2Vis:
        def read_text_zones(self, img, rois):
            return tb2_frames[min(tb2_state["step"], len(tb2_frames) - 1)]
        def read_text_concat(self, img, roi=None):
            return tb2_frames[min(tb2_state["step"], len(tb2_frames) - 1)]
        def ocr(self, img, roi=None):
            if tb2_state["step"] == 0:
                return [TextBox("加入战斗", 0.99, 823, 658, 941, 691)]
            return []
        def is_safe_non_jade_roi(self, *a, **kw):
            return True

    class _TB2Nav:
        strict_no_jade = True
        def __init__(self):
            self.vision = _TB2Vis()
        def capture(self, **kw):
            return blank
        def tap(self, x, y, **kw):
            tb2_state["taps"].append((x, y))
            tb2_state["step"] += 1
        def tap_text(self, *a, **kw):
            return False
        def save_shot(self, *a, **kw):
            pass
        def sleep(self, s):
            pass

    tb2_task = ClanDailyTask.__new__(ClanDailyTask)
    tb2_task.nav = _TB2Nav()
    tb2_task.combat = SimpleNamespace(_looks_like_active_combat_hud=lambda img: False)
    tb2_out = tb2_task._handle_team_battle_inside()
    assert tb2_out == "joined" and (882, 674) in tb2_state["taps"] and (60, 52) in tb2_state["taps"], (tb2_out, tb2_state)

    #     3) Clan War bright cards with '战场效果：弱火' MUST NOT false-trigger _looks_like_team_loading_screen()!
    bright_cw = np.full((720, 1280, 3), 140, dtype=np.uint8)
    assert GameNavigator._looks_like_team_loading_screen(bright_cw, "先锋战3 困难 炎之窟 战场效果：弱火 胜者获得1积分") is False

    # (m) 2026-12-26 Clan War v3 speed + instant focus-jump claim + end-of-war full-sweep exit + no re-entry:
    #     1) Focus jump during watch immediately wakes up & claims the focused chest on-screen (0 swipes!)
    focus_scans = []
    focus_task = ClanDailyTask.__new__(ClanDailyTask)
    focus_task._clan_war_tpl_cache = {}
    focus_task.nav = SimpleNamespace(
        vision=SimpleNamespace(screen_diff=lambda a, b, roi=None: 25.0),
        adb=SimpleNamespace(screencap_fast=lambda: img_b, screencap=lambda: img_b),
        capture=lambda **kw: img_b,
        sleep=lambda s: None,
    )
    focus_task._clan_war_scan_view = lambda img: (
        focus_scans.append("scanned") or ((1, {"list", "finished", "chest_banner"}, 0) if len(focus_scans) == 1 else (0, {"list", "finished"}, 0))
    )
    fc_j, ff_j, fu_j, _ = focus_task._clan_war_watch_for_focus_jump(5.0, baseline_img=img_a)
    assert fc_j == 1 and len(focus_scans) >= 1, (fc_j, focus_scans)

    #     2) End-of-war final full top-to-bottom sweep claims remaining late chest, re-verifies 0 left, stamps done & exits!
    sweep_calls = []
    cw_end_task = ClanDailyTask.__new__(ClanDailyTask)
    cw_end_task.cfg = copy.deepcopy(DEFAULT_CONFIG)
    cw_end_task.cfg["safety"]["_disable_checkpoint_write"] = True
    cw_end_task._clan_war_tpl_cache = {"dummy": np.zeros((10, 10), dtype=np.uint8)}
    cw_end_task.nav = SimpleNamespace(
        vision=SimpleNamespace(ocr=lambda img, roi=None: [TextBox("本场积分 领取倒计时 奖励已领取 查看战报", 0.99, 100, 100, 400, 140)]),
        capture=lambda **kw: img_a,
        return_home=lambda **kw: True,
        sleep=lambda s: None,
    )
    def _fake_patrol(try_join_team=False, force_full_top_to_bottom=False):
        sweep_calls.append(bool(force_full_top_to_bottom))
        if len(sweep_calls) == 1:
            return 1, {"list", "finished", "summary", "summary_claimed"}, 0, True   # round 1 sees summary + 1 chest
        if len(sweep_calls) == 2:
            return 1, {"list", "finished", "summary", "summary_claimed"}, 0, True   # final sweep 1 catches 1 late chest!
        return 0, {"list", "finished", "summary", "summary_claimed"}, 0, True       # final sweep 2 confirms 0 chests left -> EXIT!
    cw_end_task._clan_war_patrol_round = _fake_patrol
    end_msg = cw_end_task._do_clan_war_body(patrol_minutes=30, interval_sec=10, auto_join=True, sched_state="active")
    assert sweep_calls == [False, True, True], f"Expected 1 normal round + 2 full top-to-bottom final sweeps! got {sweep_calls}"
    assert "完整复查" in end_msg and "领箱2个" in end_msg, end_msg
    #     3) After finishing today's Clan War, _is_clan_war_done_today() returns True so ClanDailyTask.run() NEVER re-enters!
    assert cw_end_task._is_clan_war_done_today() is True

    # (n) Bounty daily free count (+ 获取, 2026-12-26 live e53d13d3):
    #     1) Anchors from '每日首次免费' (418,112) -> (386,169) when '获取' OCR misses;
    #     2) Retries opening modal when 1st tap lands on empty room list ('当前没有队伍，请尝试刷新'),
    #        claims free button cleanly, and verifies count 0 -> 1!
    from nmd3.tasks.assembly import BountyDailyTask
    bf_state = {"taps": [], "modal_open": False, "claimed": False, "rem": 0}

    class _BFVis:
        def read_text_concat(self, img, roi=None):
            if roi == (430, 155, 860, 545):
                if bf_state["claimed"]:
                    return "领取成功"
                return "购买奖励次数 首次购买免费 免费" if bf_state["modal_open"] else "当前没有队伍，请尝试刷新"
            return "今日奖励剩余次数 0 每日首次免费"
        def has_red_dot(self, *a, **kw):
            return False
        def find_text(self, img, kws, roi=None, exact=False):
            ks = kws if isinstance(kws, (list, tuple)) else [kws]
            if "获取" in ks:
                return None  # Force anchor fallback from 每日首次免费!
            if "每日首次免费" in ks:
                return TextBox("每日首次免费", 0.99, 357, 99, 479, 125)
            if "免费" in ks and roi == (500, 435, 780, 525):
                return TextBox("免费", 0.99, 580, 455, 690, 505)
            return None
        def has_paid_currency(self, *a, **kw):
            return False
        def is_safe_non_jade_roi(self,*a,**kw):
            return True
        def has_text(self, *a, **kw):
            return False

    class _BFNav:
        def __init__(self):
            self.vision = _BFVis()
        def capture(self, **kw):
            return blank
        def sleep(self, s):
            pass
        def dismiss_reward_popups(self, n=2):
            pass
        def tap(self, x, y, **kw):
            bf_state["taps"].append((x, y))
            if len(bf_state["taps"]) == 1:
                pass  # Simulate 1st tap not opening modal (exact 20:36:40 failure!)
            elif len(bf_state["taps"]) == 2:
                bf_state["modal_open"] = True  # 2nd retry opens 购买奖励次数 modal!
            elif len(bf_state["taps"]) == 3 and 500 <= x <= 780 and 435 <= y <= 525:
                bf_state["claimed"] = True
                bf_state["rem"] = 1

    bf_task = BountyDailyTask.__new__(BountyDailyTask)
    bf_task.nav = _BFNav()
    bf_task._read_daily_remaining = lambda img: bf_state["rem"]
    bf_task._is_daily_board = lambda img: not bf_state["modal_open"] or bf_state["claimed"]
    ok_bf, msg_bf = bf_task._claim_free_daily_count()
    assert ok_bf is True and "0->1" in msg_bf, (ok_bf, msg_bf, bf_state)
    assert bf_state["taps"][0] == (386, 169), f"Expected 每日首次免费 anchor (386,169), got {bf_state['taps']}"


def test_maotai_weekly_top_hub_regression():
    from types import SimpleNamespace
    from nmd3.tasks.shop_summon import MaotaiGiftTask
    from nmd3.core.vision import TextBox

    class Vision:
        def read_text_concat(self, img, roi=None):
            return {
                "entry": "雪寂寒芒现 活动时间",
                "claim": "猫太酬宾礼 活动时间 每日限购1个礼包",
                "reward": "恭喜获得 金钥匙",
                "claimed": "猫太酬宾礼 活动时间 每日限购1个礼包",
                "blocked": "猫太酬宾礼 活动时间",
            }.get(img, "")
        def find_text(self, img, keywords, roi=None):
            if roi == MaotaiGiftTask.SIDEBAR_ROI:
                return TextBox("猫太酬宾礼", .99, 55, 475, 190, 508)
            if roi == MaotaiGiftTask.WEEKLY_ROI and img in ("claim", "blocked"):
                return TextBox("每周惊喜", .99, 833, 232, 930, 260)
            return None
        def has_red_dot_badge(self, img, roi, threshold=.52):
            return img in ("claim", "blocked")
        def is_safe_non_jade_roi(self, img, roi, strict_no_jade=True):
            return img != "blocked"

    class Nav:
        vision = Vision()
        def __init__(self, stage="entry"):
            self.stage = stage
            self.taps = []
        def detect_page(self, img):
            return "reward_modal" if img == "reward" else "limited_event"
        def tap(self, x, y, **kw):
            self.taps.append((x, y))
            self.stage = "claim" if self.stage == "entry" else "reward"
        def capture(self, **kw):
            return self.stage
        def dismiss_reward_popups(self, _n):
            self.stage = "claimed"
            return 1

    nav = Nav()
    status, summary = MaotaiGiftTask.claim_weekly_in_hub(nav, "entry")
    assert status == "ok" and "已领取" in summary
    assert len(nav.taps) == 2 and nav.taps[-1] == (881, 246), nav.taps
    assert MaotaiGiftTask.claim_weekly_in_hub(nav, "claimed")[0] == "skipped"
    assert len(nav.taps) == 2  # No repeat or paid click.
    blocked = Nav("blocked")
    assert MaotaiGiftTask.claim_weekly_in_hub(blocked, "blocked")[0] == "partial"
    assert not blocked.taps


def test_live_20261227_state_regressions():
    import numpy as np
    from types import SimpleNamespace
    from nmd3.tasks.clan import ClanDailyTask
    from nmd3.tasks.duel_arena import ArenaDailyTask
    from nmd3.tasks.base import CombatAdapter
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    def vision(txt):
        return SimpleNamespace(read_text_concat=lambda *_a, **_k: txt)
    assert ArenaDailyTask.is_verified_arena_lobby(blank, vision("黄金组 组别榜 周常挑战 经典模式 老板娘问答"))
    assert ArenaDailyTask.is_verified_arena_lobby(blank, vision("忍王之旅 参加小组赛 经典模式"))
    assert not ArenaDailyTask.is_verified_arena_lobby(blank, vision("组别榜 周常挑战 经典模式 本局获得宝箱"))
    assert not ArenaDailyTask.is_verified_arena_lobby(blank, vision("经典模式 备战道具 开始游戏"))
    assert not ArenaDailyTask.is_verified_arena_lobby(blank, vision("载入中"))
    assert "挑战结束" in CombatAdapter.SETTLE_OVERLAY_BLOCKERS
    assert "选择忍者接力" in CombatAdapter.SETTLE_OVERLAY_BLOCKERS
    assert ClanDailyTask._prep_progress_signature("奖励信息 134/200 领取 134/400 领取") == ((134, 200), (134, 400))
    assert ClanDailyTask._prep_progress_signature("134 / 200 己领 134/400") == ((134, 200), (134, 400))
    assert ClanDailyTask._prep_progress_signature("无有效分数") == ()
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 200/200 已领取") == (1, 1, False)
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 200/200 已领取 200/200 已领取") == (2, 2, False)
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 200/200 已领取 200/400 已领取") == (2, 1, False)
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 70/70 已领取 130/130 已领取") == (2, 2, True)
    assert ClanDailyTask._parse_prep_reward_status("奖励信息 1200/1200 已领取 2400/2400 已领取") == (2, 2, True)


def test_clan_prep_relay_no_slot_or_blind_clicks():
    import numpy as np
    from types import SimpleNamespace
    from nmd3.tasks.base import CombatAdapter
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    for cue, skip_visible, expected in (
        ("选择忍者接力 每日首次接力免费 跳过", True, True),
        ("选择忍者接力 勾玉5 跳过", True, True),
        ("选择忍者接力 勾玉5", False, False),
        ("", False, False),
    ):
        state = {"lobby": False, "skip": 0, "blind": []}
        def text(*_a, **_kw):
            return "备战副本" if state["lobby"] else cue
        def tap_text(keywords, **_kw):
            assert keywords == ["跳过"]
            if skip_visible:
                state["skip"] += 1
                state["lobby"] = True
                return True
            return False
        nav = SimpleNamespace(
            adb=SimpleNamespace(screencap=lambda: blank, screencap_fast=lambda: blank),
            vision=SimpleNamespace(read_text_concat=text, read_text_zones=text,
                                   has_jade_icon=lambda *_a, **_k: "勾玉" in cue),
            check_control=lambda: None, sleep=lambda *_a: None,
            detect_page=lambda _img: "clan_prep" if state["lobby"] else "combat_relay",
            tap_text=tap_text, tap=lambda *a, **_k: state["blind"].append(a),
            _expected_pages=None, clear_expected_pages=lambda: None,
        )
        ca = CombatAdapter(nav)
        assert ca.run_until_settled(mode="auto", max_seconds=10,
                                    allow_free_relay=False, allow_paid_relay=False,
                                    relay_slot=0, label="家族备战副本") is expected
        assert state["blind"] == []
        assert state["skip"] == int(expected)
        state.update(lobby=False, skip=0)
        assert ca._clear_settlement_screens("家族备战副本", blank, save_settlement=False) is expected
        assert state["blind"] == []
        assert state["skip"] == int(expected)


def test_prep_bats_timed_route_landmarks_and_no_relay():
    import numpy as np
    from types import SimpleNamespace
    from nmd3.tasks.prep_bats_route import BatsTimedRoute, POINTS
    route = BatsTimedRoute()
    assert len(route.actions) == 89
    assert all(point[0] < 300 or point[1] > 550 for point in POINTS.values())
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert not route.matches_loadout(blank)
    loadout = blank.copy()
    loadout[416:470, 615:954] = route.templates["loadout"]
    assert route.matches_loadout(loadout)
    orb = blank.copy()
    orb[372:426, 894:948] = route.templates["orb"]
    assert abs(route.try_orb_offset(orb)) < .002
    moved = blank.copy()
    moved[372:426, 1030:1084] = route.templates["orb"]
    assert abs(route.try_orb_offset(moved) - 136 / 880) < .002
    edge = blank.copy()
    edge[498:569, 744:804] = route.templates["edge"]
    assert abs(route.try_edge_shift(edge, 17.334 - 300/720)) < .002
    # A relay frame before combat must cause zero taps, even with the test plan armed.
    relay = blank.copy()
    relay[49:100, 499:780] = route.templates["relay"]
    taps = []
    adb = SimpleNamespace(screencap_fast=lambda: relay,
                          precise_route_tap=lambda *a, **k: taps.append(a),
                          release_route_touches=lambda: None)
    assert route.play(SimpleNamespace(adb=adb, check_control=lambda: None)) is False
    assert not taps
    # A combat frame can play a fixed tap; when relay appears, no subsequent tap runs.
    live = blank.copy()
    live[21:51, 580:702] = route.templates["title"]
    step = {"n": 0}
    def shot():
        step["n"] += 1
        return live if step["n"] <= 6 else relay
    route.actions = [(0.05, "J"), (1.00, "O")]
    adb.screencap_fast = shot
    assert route.play(SimpleNamespace(adb=adb, check_control=lambda: None)) is True
    assert taps == [POINTS["J"]]


def test_precise_route_tap_uses_ack_and_releases_failed_contact():
    from nmd3.core.adb_client import AdbClient
    from nmd3.core.touch_input import TouchDevice
    adb = AdbClient.__new__(AdbClient)
    adb._get_touch_device = lambda: TouchDevice("/dev/input/event2", 0, 1279, 0, 719, 53, 54)
    calls, tracked, releases = [], [], []
    adb._exec_shell_fast = lambda cmd, timeout: calls.append(cmd) or "__NMD3_TOUCH_RC:0"
    adb._track_touch_state = lambda ev, confirmed: tracked.append((ev, confirmed))
    adb.release_route_touches = lambda: releases.append(True)
    adb.precise_route_tap(1090, 622)
    assert "3 53 1090" in calls[0] and "sleep 0.035" in calls[0] and "3 57 -1" in calls[0]
    assert [confirmed for _, confirmed in tracked] == [False, True] and not releases
    adb._exec_shell_fast = lambda *_a, **_k: None
    try:
        adb.precise_route_tap(1090, 622)
        assert False, "Missing ack must fail"
    except RuntimeError:
        assert releases == [True]


def test_weekly_bulk_claim_unlocks_next_tier_and_refuses_stuck_claim():
    import numpy as np
    import cv2
    import time
    from types import SimpleNamespace
    from nmd3.tasks.duel_arena import ArenaDailyTask
    fixture=BASE_DIR/"tests"/"fixtures"
    ready=np.zeros((720,1280,3),dtype=np.uint8)
    after=ready.copy()
    ready[115:458,894:1260]=cv2.imread(str(fixture/"arena_weekly_before.png"))
    after[115:458,894:1260]=cv2.imread(str(fixture/"arena_weekly_after.png"))
    state={"img":ready,"stuck":False,"taps":[]}
    class Vision:
        def read_text_concat(self,img,roi=None):
            if roi==(0,0,1275,718): return "周常挑战 经典模式 组别榜"
            if roi==(1105,120,1254,170): return "一键领取" if img is ready else ""
            if roi and roi[0]==899:
                idx=(roi[1]-170)//95
                if img is ready:
                    return ["忍术达人 释放4次忍术 4/4","武器大师 8/8","击杀BOSS 2/2"][idx]
                return ["忍术达人 10/10","武器大师 释放24次武器技能 19/24","击杀BOSS 6/6"][idx]
            return ""
        def find_text(self,*a,**k): raise AssertionError("不要点击奖励图标，必须用顶部一键领取")
    def tap(x,y,**kw):
        state["taps"].append((x,y))
        if not state["stuck"]:state["img"]=after
    nav=SimpleNamespace(vision=Vision(),capture=lambda:state["img"],tap=tap,
                        sleep=lambda *_:None,dismiss_reward_popups=lambda *_:1)
    task=ArenaDailyTask(nav,{})
    assert task.inspect_weekly_challenges(ready,nav.vision)==(0,[215,310,405],[])
    n,done,inc=task._claim_weekly_panel_rewards(ready)
    assert n==1 and done==2 and "19/24" in inc[0] and state["taps"]==[(1180,146)]
    state.update(img=ready,stuck=True,taps=[])
    n,done,inc=task._claim_weekly_panel_rewards(ready)
    assert n==0 and any("未核验" in t for t in inc) and len(state["taps"])==1
    nav._task_deadline=time.time()+100
    task.run_single_arena_match=lambda *a,**k:"ok"
    assert task._run_one_arena_match({},"经典模式","测试")=="ok"
    # OCR spelling must not disguise a repeated progress state.
    assert task._weekly_progress_key(2,["武器大师 [19/24]"]) == task._weekly_progress_key(2,["武器大 师 [19/24]"])
    assert task._weekly_progress_key(2,["武器大师 [19/24]"]) != task._weekly_progress_key(2,["武器大师 [20/24]"])

    # More than seven tier claims, all at the SAME row positions. The
    # previously fixed claim cap and position-only signature must not stop it.
    step={"n":0}
    nav.capture=lambda:ready
    nav.vision.read_text_concat=lambda img,roi=None: f"{step['n']+1}/{step['n']+1}"
    nav.tap=lambda *a,**k:step.update(n=step["n"]+1)
    task.is_verified_arena_lobby=lambda *a:True
    task._weekly_bulk_claim_available=lambda *a:step["n"]<9
    task.inspect_weekly_challenges=lambda *a: (0,[215],[]) if step["n"]<9 else (3,[],[])
    count,done,inc=task._claim_weekly_panel_rewards(ready)
    assert (count,done,inc)==(9,3,[])


def test_clan_firstclear_two_chests_and_all_four_tiers():
    import numpy as np
    from types import SimpleNamespace
    from nmd3.tasks.clan import ClanDailyTask
    blank=np.zeros((720,1280,3),dtype=np.uint8)
    red=blank.copy();red[13:31,1222:1242]=(0,0,255)
    state={"tier":0,"popup":False,"claim_taps":[]}
    def chest_image():
        return red if state["tier"]<2 and not state["popup"] else blank
    class ChestVision:
        def read_text_concat(self,img,roi=None):
            name=("灾祸","湮灭","")[state["tier"]]
            if roi==(100,5,400,82):return "家族首领"
            if roi==(1128,1,1279,100):return name+"首领奖励" if name else ""
            if roi==(500,140,790,205):return name+"首领奖励"
            if roi==(230,290,1050,351):return "本周首次通关BOSS，所有成员可以领取奖励"
            return ""
        def find_text(self,*a,**k):
            return SimpleNamespace(cx=640,cy=570,text="领取奖励") if state["popup"] else None
        def is_safe_non_jade_roi(self,*a,**k):return True
    def chest_tap(x,y,**k):
        state["claim_taps"].append((x,y))
        if (x,y)==(1200,43):state["popup"]=True
        elif (x,y)==(640,570):
            state["popup"]=False;state["tier"]+=1
        else:raise AssertionError((x,y))
    nav=SimpleNamespace(vision=ChestVision(),capture=lambda **k:chest_image(),
                        tap=chest_tap,dismiss_reward_popups=lambda *_:1)
    task=ClanDailyTask(nav,{})
    n,ok,img=task._claim_boss_firstclear_rewards(red)
    assert n==2 and ok and state["claim_taps"]==[(1200,43),(640,570)]*2
    # Four actual difficulties require four fight/claim pairs; old six-step loop failed.
    st={"tier":0,"fought":False,"fight_count":0,"claims":0}
    class TierVision:
        def read_text_concat(self,img,roi=None):
            if roi==(100,5,400,82) or roi==(60,10,520,125):return "家族首领"
            if roi==(550,205,815,275):return ["普通","困难","灾祸","湮灭","完成"][st["tier"]]
            if roi==(150,480,860,680):
                return "本周已完成首领击杀" if st["tier"]>=4 else ("领取奖励" if st["fought"] else "创建队伍")
            return ""
        def find_text(self,img,kws,roi=None):
            if st["tier"]>=4:return None
            key="领取奖励" if st["fought"] else "创建队伍"
            if key in kws:return SimpleNamespace(text=key,cx=600,cy=595,x1=520,x2=680,y1=570,y2=618)
            return None
        def is_safe_non_jade_roi(self,*a,**k):return True
        def has_jade_icon(self,*a,**k):return False
        def find_all_text(self,*a,**k):return []
    def tier_tap(x,y,**kw):
        if st["fought"]:st.update(tier=st["tier"]+1,fought=False,claims=st["claims"]+1)
    nav=SimpleNamespace(vision=TierVision(),capture=lambda **kw:blank,tap=tier_tap,
        strict_no_jade=True,clear_expected_pages=lambda:None,set_expected_pages=lambda *_:None,
        dismiss_reward_popups=lambda *_:1)
    task=ClanDailyTask(nav,{})
    task._dismiss_stray_profile=lambda _:False
    task._safe_back_to_clan_hall=lambda *_:None
    def fight():
        st.update(fought=True,fight_count=st["fight_count"]+1)
        return "fought"
    task._handle_clan_boss_room=fight
    msg=task._do_clan_boss()
    assert st["fight_count"]==4 and st["claims"]==4 and "全部击杀" in msg,msg
    task._claim_boss_firstclear_rewards = lambda img: (0, False, img)
    msg = task._do_clan_boss()
    assert "首通宝箱未核验" in msg and "并核验领奖" not in msg


def test_progress_watchdog_allows_long_valid_work_but_not_oscillation():
    from nmd3.core import navigator as nm
    nav=nm.GameNavigator(adb=object(),vision=object(),cfg={})
    orig=nm.time.time
    clock=[100.]
    try:
        nm.time.time=lambda:clock[0]
        nav.set_task_deadline(10,"进度测试")
        for i in range(15):
            clock[0]+=9
            nav.check_control()
            assert nav.note_task_progress("quest",(i,15))
        # Total elapsed 135s > original 10s cap, but every interval advanced.
        last=nav._task_deadline
        clock[0]+=4
        assert not nav.note_task_progress("quest",(13,15))
        assert not nav.note_task_progress("quest",(14,15))
        assert nav._task_deadline==last
        clock[0]+=7
        try:
            nav.check_control()
        except nm.TaskTimeoutError:
            pass
        else:
            raise AssertionError("重复/来回跳动的状态必须触发看门狗")
        nav.clear_task_deadline()
        assert not nav.note_task_progress("quest",(16,16))
    finally:
        nm.time.time=orig


def test_daily_retry_only_unfinished_or_never_started_and_not_unknown_spend():
    from nmd3.core import runner as rm
    from nmd3.tasks.base import BaseTask,TaskResult
    from types import SimpleNamespace
    class Mock(BaseTask):
        def is_enabled(self): return True
        def run(self): raise AssertionError("纯调度测试不得执行任务")
    def mk(name,safe=True):
        return type(name,(Mock,),{"task_id":name,"display_name":name,"idempotent":safe})
    classes=[mk("done"),mk("partial"),mk("never",False),mk("spend",False),mk("rice",False)]
    old=rm.TASK_CLASSES
    try:
        rm.TASK_CLASSES=classes
        dr=rm.DailyRunner.__new__(rm.DailyRunner)
        dr.nav=SimpleNamespace()
        dr.cfg={}
        results=[TaskResult("done","ok"),TaskResult("partial","partial"),
                 TaskResult("spend","error"),TaskResult("rice","partial",needs_rice_ball_retry=True)]
        pending=dr._daily_retry_ids(results)
        assert pending==["partial","never"]
        # Repeated partial remains pending even after arbitrary retry counts.
        for _ in range(8):
            assert dr._daily_retry_ids([TaskResult("partial","partial")],pending)==pending
        assert dr._daily_retry_ids([TaskResult("partial","ok"),TaskResult("never","ok")],pending)==[]
        dr._remember_safe_daily_retry(classes[1],TaskResult("partial","partial"))
        dr._remember_safe_daily_retry(classes[3],TaskResult("spend","error"))
        assert dr._pending_daily_retry_ids==["partial"]
        dr._remember_safe_daily_retry(classes[1],TaskResult("partial","ok"))
        assert dr._pending_daily_retry_ids==[]
    finally:
        rm.TASK_CLASSES=old


def test_arena_rank_rise_confirm_only_left_and_wait_for_lobby():
    import numpy as np
    from types import SimpleNamespace
    from nmd3.core.navigator import arena_rank_rise_text,arena_rank_rise_layout,handle_arena_rank_rise
    from nmd3.core.vision import TextBox
    from nmd3.tasks.base import CombatAdapter
    # Geometry of the supplied 1280x720 screenshot: left yellow confirmation
    # and right blue share; deliberately no full screenshot / player info.
    popup=np.zeros((720,1280,3),np.uint8)
    popup[615:688,335:600]=(75,210,252)
    popup[615:688,700:960]=(220,150,50)
    score=np.zeros_like(popup)
    lobby=np.zeros_like(popup)
    state={"img":popup,"taps":[],"title":"排名上升了！","ocr_confirm":True}
    class V:
        def read_text_concat(self,img,roi=None):
            if img is popup:return state["title"]+" 确定 分享 最高分 距离"
            if img is score:return "本轮最佳 距离 忍币 确定"
            return "竞技场 组别榜 周常挑战 经典模式"
        def find_text(self,img,kws,roi=None,**kw):
            if img is popup and state["ocr_confirm"] and roi==(330,610,610,695):
                return TextBox("确定",.99,430,630,504,672)
            return None
    class N:
        vision=V()
        _expected_pages=None
        def __init__(self):
            self.adb=SimpleNamespace(screencap=lambda:state["img"])
        def sleep(self,*a):pass
        def clear_expected_pages(self):pass
        def detect_page(self,img):return "arena" if img is lobby else "combat_settle"
        def tap(self,x,y,**kw):
            state["taps"].append((x,y))
            if state["img"] is popup:
                assert 330<=x<=610 and 610<=y<=695,"排名上升严禁点分享"
                state["img"]=score
            elif state["img"] is score:
                assert x==1065 and y==658
                state["img"]=lobby
        def tap_text(self,*a,**kw):return False
    nav=N()
    assert arena_rank_rise_text("排 名 上 升 了!")
    assert arena_rank_rise_layout(popup)
    # Normal OCR and OCR-button-missing path both use the left verified button.
    assert handle_arena_rank_rise(nav,popup)==True
    assert state["taps"]==[(467,651)]
    state.update(img=popup,taps=[],ocr_confirm=False)
    assert handle_arena_rank_rise(nav,popup)==True
    assert state["taps"]==[(467,651)]
    state.update(img=popup,taps=[],title="购买确认")
    assert handle_arena_rank_rise(nav,popup) is None
    assert not state["taps"],"相似颜色但非排名上升不得点确定"
    state.update(title="排名上升了！",img=popup,taps=[])
    dim=popup.copy();dim[615:688,335:600]=30
    assert handle_arena_rank_rise(nav,dim,"排名上升了") is False
    assert not state["taps"]
    # Real settlement dispatcher must consume overlay then underlying score,
    # and succeed only when stable lobby is confirmed, not at popup dismissal.
    assert CombatAdapter(nav)._clear_settlement_screens("竞技场",popup,save_settlement=False)
    assert state["taps"]==[(467,651),(1065,658)]


def test_snow_online_battle_timer_can_exceed_old_cap_and_spectate_wins_over_mono():
    import numpy as np
    from types import SimpleNamespace
    from unittest.mock import patch
    import nmd3.tasks.base as bm
    from nmd3.core.navigator import snow_spectate_scoreboard_layout
    from nmd3.core.vision import TextBox
    C=bm.CombatAdapter
    active=np.full((720,1280,3),60,np.uint8)
    board=np.zeros_like(active)
    for y in (283,346,407,468,530):
        board[y-22:y+22,420:875]=(125,125,125)
    board[646:689,545:735]=(60,205,250)
    confirm=np.full_like(active,30)
    lobby=np.full_like(active,90)
    assert snow_spectate_scoreboard_layout(board)
    assert not snow_spectate_scoreboard_layout(active)
    assert not snow_spectate_scoreboard_layout(confirm)
    state={"now":100.,"count":0,"stage":"active","taps":[],"progress":[],"freeze":False}
    def frame():
        return {"active":active,"board":board,"confirm":confirm,"lobby":lobby}[state["stage"]]
    class V:
        def read_text_concat(self,img,roi=None):
            if img is active:
                timer=180 if state["freeze"] else 180-9*state["count"]
                return f"{timer}:01 何罗神"
            if img is board:return "250:7 Lv.130 何罗神 返回"
            if img is confirm:return "确认离开队伍（离开以后将不能返回队伍） 确定"
            return "雪落忍界 单人模式 多人模式"
        def read_text_zones(self,img,rois):return self.read_text_concat(img)
        def find_text(self,img,kws,roi=None,**kw):
            if img is board:return TextBox("返回",.99,590,645,690,689)
            if img is confirm:return TextBox("确定",.99,760,500,860,560)
            return None
    class N:
        vision=V()
        _expected_pages=None
        def __init__(self):self.adb=SimpleNamespace(screencap_fast=frame,screencap=frame)
        def check_control(self):pass
        def sleep(self,*a):
            state["now"]+=9 if state["stage"]=="active" else .2
            if state["stage"]=="active":
                state["count"]+=1
                if not state["freeze"] and state["count"]==4:state["stage"]="board"
        def note_task_progress(self,key,value):state["progress"].append((key,value))
        def detect_page(self,img):return "snow_realm" if img is lobby else "unknown"
        def tap(self,x,y,**kw):
            state["taps"].append((state["stage"],x,y))
            if state["stage"]=="board":
                assert 580<=x<=700 and 630<=y<=700
                state["stage"]="confirm"
            elif state["stage"]=="confirm":
                assert 750<=x<=870 and 490<=y<=575
                state["stage"]="lobby"
            else:raise AssertionError("不得点战斗暂停/观战大招")
        def save_shot(self,*a,**kw):pass
    # The old total cap would cut off this progressing battle after 10s.
    # Force a monochrome detector false-positive even on the dead scoreboard.
    with patch.object(bm.time,"time",side_effect=lambda:state["now"]), \
         patch.object(C,"_has_bottom_run_controls",side_effect=lambda img:img is active), \
         patch.object(C,"is_ult_monochrome_active",return_value=True), \
         patch.object(C,"has_boss_hp_bar",return_value=True), \
         patch.object(C,"_perform_auto_combat_tick",return_value=(10000.,0.,0.)):
        c=C(N())
        assert c.run_until_settled(max_seconds=10,label="雪落多人第1局",seasonal_event_combat=True)
        assert state["now"]>130 and state["taps"]==[("board",640,667),("confirm",810,530)],state
        assert len([k for k,_ in state["progress"] if k=="snow_multi_timer"])>=4
        # A real frozen timer does not renew a no-progress budget; the
        # multiplayer timeout returns partial without touching Pause/back.
        state.update(now=100.,count=0,stage="active",taps=[],progress=[],freeze=True)
        assert not c.run_until_settled(max_seconds=10,label="雪落多人第2局",seasonal_event_combat=True)
        assert not state["taps"],state["taps"]



if __name__ == "__main__":
    import inspect as _inspect
    import tempfile as _tempfile

    _tests = [
        (name, fn)
        for name, fn in list(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for _name, _fn in _tests:
        _params = list(_inspect.signature(_fn).parameters)
        if _params == ["tmp_path"]:
            with _tempfile.TemporaryDirectory() as _td:
                _fn(Path(_td))
        elif not _params:
            _fn()
        else:
            raise RuntimeError(f"Unsupported test fixture params for {_name}: {_params}")
    print(f"ALL {len(_tests)} OFFLINE UNIT & ABLATION TESTS PASSED!")
