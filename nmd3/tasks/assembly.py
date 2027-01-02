"""Assembly Hall daily tasks: Unified Bounty Hall (C/D Books + Free Count + Auto-Join/Fight + 200 Dragon Blood), Workshop, Snow Realm."""

from __future__ import annotations

import logging
import re
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from nmd3.tasks.base import BaseTask, BossRoomHelper, TaskResult, read_zones_safe
from nmd3.tasks.ssplus import card_label
from nmd3.core.vision import TextBox
from nmd3.core.navigator import GameNavigator

logger = logging.getLogger("nmd3.tasks.assembly")


def find_and_tap_assembly_card(
    nav,
    keywords: List[str],
    verify_fn=None,
    card_label: str = "",
    swipe_left_first: bool = False,
) -> Optional[np.ndarray]:
    """Dynamically locate an Assembly Hall carousel card via OCR across horizontal scroll pages,
    tap its real OCR card center (never hardcoded card slot X!), and verify the target screen opened.
    Uses slow inertia-free ~1.5-card drags so middle cards (e.g. 悬赏令 in a 7-card carousel) are
    never leapfrogged and settled card positions never drift under a tap.
    Returns the verified landed frame, or None on failure.
    """
    if card_label == "雪落忍界":
        nav._snow_card_seen = False
    card_roi = (90, 80, 1275, 680)
    swipe_plan = (
        [None, "left", "left", "left", "left", "right", "right", "right", "right"]
        if swipe_left_first
        else [None, "right", "left", "left", "left", "left", "right", "right", "right"]
    )
    prev_dir = None
    prev_img = None
    hit_left_edge = False
    hit_right_edge = False
    cur = nav.capture(check_drift=False)
    if verify_fn is not None and verify_fn(cur):
        return cur
    # Wait briefly if Assembly Hall just opened and cards/spinner are still loading
    if not nav.vision.has_text(cur, keywords, roi=card_roi):
        cur = nav.wait_stable(timeout=2.2, interval=0.30)
        if verify_fn is not None and verify_fn(cur):
            return cur

    for step_dir in swipe_plan:
        if step_dir is not None:
            if hit_left_edge and hit_right_edge:
                break
            if prev_dir == step_dir and prev_img is not None:
                if nav.vision.screen_diff(prev_img, cur, roi=(150, 100, 1265, 660)) < 1.5:
                    if step_dir == "right":
                        hit_left_edge = True
                    else:
                        hit_right_edge = True
                    if hit_left_edge and hit_right_edge:
                        break
                    continue
            prev_img = cur
            prev_dir = step_dir
            # Slow inertia-free drag (~500px in 720ms ≈ 1.5 cards) prevents leapfrogging middle cards
            # like 悬赏令 when seasonal events add extra cards to 集会所, and prevents fling overshoot!
            if step_dir == "left":
                nav.swipe(900, 360, 400, 360, ms=720, wait=1.0, check_drift=False)
            else:
                nav.swipe(400, 360, 900, 360, ms=720, wait=1.0, check_drift=False)
            cur = nav.capture(check_drift=False)
            if verify_fn is not None and verify_fn(cur):
                return cur
            if nav.vision.screen_diff(prev_img, cur, roi=(150, 100, 1265, 660)) < 1.5:
                if step_dir == "right":
                    hit_left_edge = True
                else:
                    hit_right_edge = True
                continue

        box = nav.vision.find_text(cur, keywords, roi=card_roi)
        if box is None:
            continue
        # If the matched card sits clipped near the left/right screen edge, gently nudge it inward first
        if card_label == "雪落忍界":
            nav._snow_card_seen = True
        if box.cx < 200 or box.cx > 1150:
            if box.cx < 200:
                nav.swipe(420, 360, 700, 360, ms=620, wait=0.85, check_drift=False)
            else:
                nav.swipe(860, 360, 580, 360, ms=620, wait=0.85, check_drift=False)
            cur = nav.capture(check_drift=False)
            if verify_fn is not None and verify_fn(cur):
                return cur
            box = nav.vision.find_text(cur, keywords, roi=card_roi)
            if box is None or not 200 <= box.cx <= 1150:
                continue

        tap_x = min(1180, max(200, box.cx))
        tap_y = min(500, max(320, box.cy + 160)) if box.cy < 300 else min(520, max(280, box.cy))
        logger.info(
            "[集会所] 动态定位到卡片「%s」(%s, 点击 %d,%d)...",
            card_label or keywords[0],
            box.text,
            tap_x,
            tap_y,
        )
        for _tap_try in range(2):
            nav.tap(tap_x, tap_y, wait=1.8, check_drift=False)
            landed = nav.capture(check_drift=False)
            if verify_fn is None:
                return landed
            if verify_fn(landed):
                return landed
            landed = nav.wait_stable(timeout=2.2, interval=0.30)
            if verify_fn(landed):
                return landed
            # Re-locate fresh settled card center on retry (prevents stale coordinate taps after bounce!)
            fresh_box = nav.vision.find_text(landed, keywords, roi=card_roi)
            if fresh_box is None:
                break
            tap_x = min(1180, max(200, fresh_box.cx))
            tap_y = min(500, max(320, fresh_box.cy + 160)) if fresh_box.cy < 300 else min(520, max(280, fresh_box.cy))
        return None
    return None


class BountyDailyTask(BaseTask):
    task_id = "bounty_daily"
    display_name = "悬赏一站式(除SS+外全打满/全0秒退/200龙血)"
    hub_key = "assembly"
    expectations = (
        "勾选等级持续蹲至每日/S 次数归 0 并领 200 龙血，已全 0 直接秒退",
        "清理自持普通 S 仅在勾选时经「我的召令悬赏」点 S 卡本身，绝不碰 SS/SS+ 卷轴",
    )

    squad_key = "bounty_slot"
    _resume_blocked: Optional[TaskResult] = None

    def _current_game_day(self) -> str:
        """Effective game day rolled over at daily reset (default 05:05) so unlimited camping yields for new day."""
        return self._game_day().isoformat()

    def _maintenance_interval_sec(self) -> float:
        sched = self.cfg.get("schedule", {})
        return float(max(5, int(sched.get("daemon_poll_minutes", 15))) * 60)

    def _checkpoint_can_skip(self,record):
        if not super()._checkpoint_can_skip(record):return False
        # A checkpoint written under different switches, or by an older
        # build that only assumed success, must not hide a newly selected
        # subtask. Check the actual evidence for every currently requested
        # component of this one-stop daily task.
        b=self.cfg.get("assembly",{}).get("bounty",{})
        text=str(record.get("summary", ""))
        grades={str(g).upper() for g in b.get("target_grades",["A","S","SS+"])}
        checks=[]
        if b.get("buy_cd_books_ninbi",False):
            checks.append(any(k in text for k in ("C/D奖册已在商店一站式核验完成","C/D奖册今日均已买完(0次)","C/D奖册已买空并核验")))
        if b.get("claim_free_reward_count",False):
            checks.append("免费奖励次数今日已领(弹窗已核验需勾玉)" in text or "免费次数+1(剩余" in text)
        if b.get("claim_daily_200_blood",True):
            checks.append("200龙血任务今日已全领(2/2" in text)
        if b.get("auto_join_daily",False) and grades & {"D","C","B","A"} and b.get("team_mode","quick_join")!="call_only":
            checks.append("每日悬赏已为0" in text or "每日悬赏已全打满(" in text)
        if b.get("join_call_bounty",False) and "S" in grades:
            checks.append(any(k in text for k in ("除SS+外悬赏已全为0","S召令已为0","每日S召令今日已清","剩余S:0/SS+:")))
        if b.get("clear_own_s_bounty",False):
            checks.append("背包无自持普通S悬赏(已核验库存)" in text or "已核验背包无剩余普通S悬赏" in text)
        return all(checks)

    def _is_bounty_hall(self, img) -> bool:
        """悬赏令 hall markers: evidence from BOTH scrolls (inside one scroll
        only its own side shows, so a single side never proves the hall).

        Three independent pairs, any one pair passing proves the hall:
        1. Plain-font count labels 今日奖励剩余次数 (left) + 剩余奖励次数
           (right) — OCR-friendly, unlike the brush-calligraphy titles
           (2026-12-21 live single-run: tapped into the hall correctly but
           title OCR failed twice and the module aborted).
        2. Calligraphy titles 每日悬赏 + 召令悬赏 via OCR (original check).
        3. Calligraphy title templates cropped from the live hall screen.
        """
        vision = self.nav.vision
        if (vision.has_text(img, ["今日奖励剩余次数"], roi=(80, 420, 620, 620))
                and vision.has_text(img, ["剩余奖励次数"], roi=(680, 420, 1180, 620))):
            return True
        roi = (150, 350, 1150, 650)
        # 召今悬赏: RapidOCR's stable misread of the brush 令 (live hall shot).
        if (vision.has_text(img, ["每日悬赏"], roi=roi)
                and vision.has_text(img, ["召令悬赏", "召今悬赏"], roi=roi)):
            return True
        return (vision.match_template(img, "bounty_hall_daily_title",
                                      roi=(200, 450, 500, 600), threshold=0.82) is not None
                and vision.match_template(img, "bounty_hall_call_title",
                                          roi=(750, 450, 1050, 600), threshold=0.82) is not None)

    def _enter_bounty_hall(self):
        """Shared 集会所 -> 悬赏令 entry for all three callers (daily run,
        SS+ camp, periodic-maintenance re-entry). Dynamically OCR-locates the
        「悬赏令」card across Assembly carousel pages (immune to seasonal event
        cards shifting X positions!) and verifies the hall markers."""
        for attempt in range(2):
            img = self.nav.capture()
            if self._is_bounty_hall(img):
                return img
            if self.nav.vision.has_text(img, ["快捷加入", "创建队伍", "我的召令悬赏"], roi=(40, 500, 1270, 718)):
                self.nav.tap(60, 52, wait=1.3)
                img = self.nav.capture()
                if self._is_bounty_hall(img):
                    return img
            if attempt:
                if not self.nav.vision.has_text(img, ["集会所", "忍村试炼", "创意工坊", "悬赏令"], roi=(60, 60, 1240, 660)):
                    self.nav.tap(60, 52, wait=1.0)
                    img = self.nav.capture()
                    if self._is_bounty_hall(img):
                        return img
            hall_img = find_and_tap_assembly_card(
                self.nav,
                ["悬赏令"],
                verify_fn=self._is_bounty_hall,
                card_label="悬赏令",
                swipe_left_first=True,
            )
            if hall_img is not None:
                return hall_img
            seen_img = self.nav.capture(check_drift=False)
            if self._is_bounty_hall(seen_img):
                return seen_img
            seen = self.nav.vision.read_text_concat(seen_img, roi=(80, 400, 1180, 650))
            logger.warning("[悬赏令] 第%d次进悬赏令后未核验到大厅标志（每日悬赏/召令悬赏），"
                           "当前页 OCR: %s", attempt + 1, seen[:120] or "(无文字)")
        return None

    def _should_interrupt_for_wudao_guess(self, now=None) -> Optional[str]:
        """During long-running Bounty/SS+ camping, interrupt promptly once a 5-min Wudao knockout voting
        window is >=35s open (crowd % populated) and not yet checkpointed today!"""
        if not callable(getattr(self.nav, "_timed_maintenance_fn", None)):
            return None
        w_duel = ((self.cfg.get("parrot", {}) or {}).get("duel", {}) or {}) if isinstance(self.cfg, dict) else {}
        if not (w_duel.get("wudao_dahui", False) and (w_duel.get("wudao_guess", True) or w_duel.get("wudao_claim_rewards", True))):
            return None
        from datetime import datetime, timedelta, timezone
        from nmd3.tasks.parrot_parity import WudaoDahuiTask
        cn_tz = timezone(timedelta(hours=8))
        cn = datetime.now(cn_tz) if now is None else WudaoDahuiTask._to_beijing_dt(now)
        wid = WudaoDahuiTask.knockout_guess_window_id(cn)
        if wid is None:
            return None
        start_m = next((s for w, s, _ in WudaoDahuiTask.KNOCKOUT_GUESS_WINDOWS_CN if w == wid), 0)
        elapsed_sec = (cn.hour * 60 + cn.minute - start_m) * 60 + cn.second
        if elapsed_sec < 35:
            return None
        try:
            gday = self._game_day(cn)
            if self._checkpoint_store().get_record("_scheduled_" + wid, day=gday):
                return None
        except Exception:
            pass
        return wid

    def _should_interrupt_for_mode_3v3(self) -> bool:
        """During long-running Bounty/SS+ camping, interrupt promptly when Beijing 11:00 3V3 opens
        (or before evening close) so 3V3 daily tasks finish early instead of getting pushed past close."""
        if not callable(getattr(self.nav, "_timed_maintenance_fn", None)):
            return False
        chk = getattr(self.nav, "_mode_3v3_due_check", None)
        if not callable(chk):
            return False
        try:
            return bool(chk())
        except Exception:
            return False

    def _run_periodic_maintenance_and_reenter_bounty(self, reason: str, reopen_scroll: str = "") -> bool:
        """Step out of Bounty Hall, run one periodic timed-task pass (patrol/cabin/friends/mail/pouches/pass/rank/trial),
        then immediately re-enter 集会所 -> 悬赏令 (and optionally re-unroll daily or call scroll) to keep camping!
        """
        maint_fn = getattr(self.nav, "_timed_maintenance_fn", None)
        if not callable(maint_fn):
            return False
        maint_fn(reason)
        if blocked := self.prepare_squad(label="悬赏巡检后续跑"):
            self._resume_blocked = blocked
            return False
        if not self.nav.goto_home_entry("assembly", wait=1.5, expected_pages={"assembly", "bounty"}):
            return False
        if self._enter_bounty_hall() is None:
            logger.warning("[悬赏令] 定时穿插后未能核验回到悬赏令大厅，中止后续盲点。")
            return False
        if reopen_scroll == "daily":
            self.nav.tap(360, 400, wait=2.6)
        elif reopen_scroll == "call":
            self.nav.tap(920, 400, wait=0.4)
            self._wait_call_scroll_unrolled(timeout=6.0)
        return True

    @staticmethod
    def parse_helper_grades(b_cfg: dict) -> List[str]:
        """Parse 悬赏帮打工具人 target grades.

        helper_grades 在场时只读它（list 或旧格式字符串如 "ABCD"/"A"），
        不再被 helper_mode 的 off/缺失否决；helper_grades 缺失时才回退
        解析旧 helper_mode（保留旧格式兼容）。
        """
        valid_order = ("D", "C", "B", "A", "S", "SS+")
        if "helper_enabled" in b_cfg and not bool(b_cfg.get("helper_enabled", False)):
            return []
        raw_list = b_cfg.get("helper_grades")
        if isinstance(raw_list, (list, tuple, set)):
            picked = {str(g).strip().upper() for g in raw_list}
            return [g for g in valid_order if g in picked]
        if isinstance(raw_list, str) and raw_list.strip():
            return BountyDailyTask._parse_helper_mode_grades(raw_list, b_cfg)
        raw_mode = str(b_cfg.get("helper_mode", "off")).strip().upper()
        if raw_mode in ("", "OFF", "NONE", "FALSE"):
            return ["A"] if bool(b_cfg.get("helper_enabled", False)) else []
        return BountyDailyTask._parse_helper_mode_grades(raw_mode, b_cfg)

    @staticmethod
    def _parse_helper_mode_grades(raw_mode: str, b_cfg: dict) -> List[str]:
        mode = str(raw_mode or "").strip().upper()
        if mode in ("", "OFF", "NONE", "FALSE"):
            return ["A"] if bool(b_cfg.get("helper_enabled", False)) else []
        if "ABCDS" in mode:
            return ["D", "C", "B", "A", "S"]
        if "ABCD" in mode:
            return ["D", "C", "B", "A"]
        if "无限帮打A" in mode:
            return ["A"]
        if mode in ("D", "C", "B", "A", "S", "SS+"):
            return [mode]
        # 旧格式自由组合如 "AS"/"DCA"：逐字取有效等级（SS+ 需整体出现）
        picked = {g for g in ("D", "C", "B", "A", "S") if g in mode}
        if "SS+" in mode:
            picked.add("SS+")
            picked.discard("S") if mode.replace("SS+", "").find("S") < 0 else None
        if picked:
            return [g for g in ("D", "C", "B", "A", "S", "SS+") if g in picked]
        return ["A"] if bool(b_cfg.get("helper_enabled", False)) else []

    @staticmethod
    def _recruit_text(text: str) -> str:
        return re.sub(r"\s+", "", text or "")

    def _drawer_tabs(self, img) -> dict:
        """Only actual top tabs prove a drawer exists. Room cards also say
        点击邀请好友, so substring matching the entire right half is unsafe."""
        tabs = {}
        for name, aliases, roi in (
            ("friends", ("好友", "邀请好友"), (810, 25, 960, 96)),
            ("clan", ("邀请族员", "族员"), (965, 25, 1125, 96)),
            ("chat", ("聊天",), (1125, 25, 1275, 96)),
        ):
            box = self.nav.vision.find_text(img, list(aliases), roi=roi)
            if box and self._recruit_text(box.text) in aliases:
                tabs[name] = box
        return tabs

    def _drawer_is_open(self, img) -> bool:
        return len(self._drawer_tabs(img)) >= 2

    @staticmethod
    def _active_drawer_tab(img) -> str:
        # Real selected tab is slate-blue, other headers are near-black.
        # Sample below text, not the white glyphs.
        vals = []
        for key,x in (("friends",886),("clan",1041),("chat",1197)):
            patch=img[74:82,x-20:x+20]
            blue,green,red=map(float,np.median(patch,axis=(0,1))) if patch.size else (0.,0.,0.)
            # White text in the daily-reward-limit toast can be bright at
            # the same coordinates. Only the blue slate tab is selected.
            vals.append((blue if blue-red>=15 and blue-green>=8 else 0.,key))
        vals.sort(reverse=True)
        return vals[0][1] if vals[0][0]>=55 and vals[0][0]-vals[1][0]>=18 else ""

    @staticmethod
    def _recruit_yellow_button(img, box) -> bool:
        patch=img[max(0,box.cy-16):min(720,box.cy+16),max(0,box.cx-60):min(1280,box.cx+60)]
        if not patch.size:
            return False
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        return float(((hsv[:,:,0]>=10)&(hsv[:,:,0]<=45)&(hsv[:,:,1]>=100)&(hsv[:,:,2]>=170)).mean())>=.25

    @staticmethod
    def _visual_empty_invite_slots(img, max_x=1270) -> list:
        """White cross on the large flat gold empty player card, not a name.
        Calibrated at the real 1280x720 S and A room card centers. The
        evidence is positive (gold background + white plus in both axes).
        """
        out=[]
        for x in (388,641,894,1145):
            if x+36>max_x or img.shape[0]<390 or img.shape[1]<x+36:
                continue
            bg=img[257:302,x-55:x+55]
            hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV)
            gold=((hsv[:,:,0]>=12)&(hsv[:,:,0]<=40)&(hsv[:,:,1]>=65)&(hsv[:,:,2]>=75))
            if float(gold.mean())<.85:
                continue
            roi=img[302:372,x-34:x+34]
            hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
            neutral=(hsv[:,:,1]<65)&(hsv[:,:,2]>=max(100,float(np.median(bg.max(axis=2)))+25))
            # Drawer dimming lowers both brightnesses; relative contrast
            # and the shape still distinguish the white plus from gold.
            yy,xx=np.where(neutral)
            if len(xx)<250 or len(xx)>1700:
                continue
            if np.ptp(xx)<35 or np.ptp(yy)<35:
                continue
            if float(neutral[29:40,8:60].mean())<.40 or float(neutral[9:62,29:40].mean())<.40:
                continue
            out.append(x)
        return out

    def _empty_invite_boxes(self, img) -> list:
        boxes=[b for b in self.nav.vision.find_all_text(
            img, ["点击邀请好友"], roi=(260,295,1270,480))
            if self._recruit_text(b.text)=="点击邀请好友"]
        # OCR can miss an actual empty card. Fall back only to its distinctive
        # white-plus and gold card geometry; never infer "full" from zero OCR.
        for x in self._visual_empty_invite_slots(img):
            if not any(abs(b.cx-x)<65 for b in boxes):
                boxes.append(TextBox("点击邀请好友",.95,x-30,306,x+30,366))
        return boxes

    def _leader_room_gate(self,img):
        """Read the game's authoritative bottom-right leader state.
        '队伍至少需要三人' = short, '队员未准备' = waiting; only an
        explicitly labeled enabled green 出发/开始 button allows starting.
        An OCR miss is unknown, not a full room.
        """
        if self._active_drawer_tab(img):
            return "unknown",None
        roi=(920,620,1270,711)
        txt=self._recruit_text(self.nav.vision.read_text_concat(img,roi=roi))
        if "至少需要" in txt or "人数不足" in txt:
            return "short",None
        if any(k in txt for k in ("队员未准备","队员未就绪","未全部准备","等待队员准备")):
            return "waiting",None
        if any(k in txt for k in ("出发","开始挑战","开始战斗")):
            pt=BossRoomHelper.find_green_ready_button(img)
            btn=self.nav.vision.find_text(img,["出发","开始挑战","开始战斗"],roi=roi)
            if pt and btn and self._recruit_text(btn.text) in ("出发","开始挑战","开始战斗"):
                return "ready",(btn.cx,btn.cy)
        return "unknown",None

    def _recruit_room_text(self, img) -> str:
        return read_zones_safe(self.nav.vision, img, ((40, 10, 760, 145), (20, 300, 1270, 718)))

    def _open_invite_drawer(self, room_img=None) -> bool:
        """Open a verified empty slot, then require the real drawer header."""
        # Always use a fresh frame (drawer may have changed after inviting).
        img = self.nav.capture(handle_interrupts=False, check_drift=False)
        if self._drawer_is_open(img):
            return True
        for _ in range(2):
            boxes = self._empty_invite_boxes(img)
            if not boxes:
                logger.warning("[招募] 未核验空位邀请入口，未点击。")
                return False
            box = min(boxes, key=lambda b: b.cx)
            self.nav.tap(box.cx, box.cy, wait=.85, check_drift=False)
            img = self.nav.capture(handle_interrupts=False, check_drift=False)
            if self._drawer_is_open(img):
                return True
            self.nav.sleep(.35)
            img = self.nav.capture(handle_interrupts=False, check_drift=False)
            if self._drawer_is_open(img):
                return True
        logger.warning("[招募] 点击空位后未核验邀请抽屉顶部页签。")
        return False

    def _close_invite_drawer(self) -> bool:
        cur = self.nav.capture(handle_interrupts=False, check_drift=False)
        if not self._drawer_is_open(cur):
            return True
        self.nav.tap(700, 90, wait=.7, check_drift=False)
        cur = self.nav.capture(handle_interrupts=False, check_drift=False)
        if self._drawer_is_open(cur):
            logger.warning("[招募] 未核验邀请抽屉已关闭，停止继续招募。")
            return False
        return True

    @classmethod
    def _invite_status(cls, text: str) -> bool:
        t = cls._recruit_text(text)
        return any(k in t for k in ("已邀请","己邀请","邀请成功","邀请已发送","等待接受")) or bool(re.search(r"\d+秒",t))

    def _invite_drawer_tab_members(
        self, tab_keywords: List[str], tab_label: str, max_pages: int = 2, max_invites: int = 2,
    ) -> Tuple[int,int]:
        """Bound the initial batch, validate each fresh row, and stop when
        visible slots change. The caller checks the full room after every tab.
        Reuse one cropped right-column OCR result for both next tap and receipt.
        """
        img=self.nav.capture(handle_interrupts=False,check_drift=False)
        tabs=self._drawer_tabs(img)
        key="clan" if tab_label=="族员" else "friends"
        tab=tabs.get(key)
        if len(tabs)<2 or tab is None:
            logger.warning("[招募] %s页签未核验。",tab_label)
            return 0,0
        if self._active_drawer_tab(img)!=key:
            self.nav.tap(tab.cx,tab.cy,wait=.35,check_drift=False)
        drawer=self.nav.capture(handle_interrupts=False,check_drift=False)
        attempted=confirmed=0
        for page in range(max_pages):
            if self._active_drawer_tab(drawer)!=key:
                logger.warning("[招募] %s页签未核验选中，停止邀请。",tab_label)
                break
            touched_rows=set()
            statuses=sorted(self.nav.vision.ocr(drawer,roi=(1110,102,1275,690)),key=lambda b:b.cy)
            visible_before=set(self._visual_empty_invite_slots(drawer,max_x=810))
            changed=False
            while attempted<max_invites:
                candidate=next((b for b in statuses if 115<=b.cy<=685
                    and self._recruit_text(b.text) in ("邀请","组队邀请")
                    and self._recruit_yellow_button(drawer,b)
                    and all(abs(b.cy-y)>24 for y in touched_rows)),None)
                if not candidate:
                    break
                touched_rows.add(candidate.cy)
                self.nav.tap(candidate.cx,candidate.cy,wait=.16,jitter=2,check_drift=False)
                attempted+=1
                after=self.nav.capture(handle_interrupts=False,check_drift=False)
                if self._active_drawer_tab(after)!=key:
                    logger.warning("[招募] 点击%s邀请后抽屉状态变化，未核验发送。",tab_label)
                    drawer=after
                    changed=True
                    break
                statuses=sorted(self.nav.vision.ocr(after,roi=(1110,102,1275,690)),key=lambda b:b.cy)
                status=" ".join(b.text for b in statuses if abs(b.cy-candidate.cy)<=32)
                if self._invite_status(status):
                    confirmed+=1
                else:
                    toast=self.nav.vision.read_text_concat(after,roi=(320,240,950,480))
                    if "邀请成功" in toast or "邀请已发送" in toast:
                        confirmed+=1
                    else:
                        logger.warning("[招募] %s邀请按钮已点击，但回执未核验。",tab_label)
                drawer=after
                if visible_before-set(self._visual_empty_invite_slots(drawer,max_x=810)):
                    # A visible slot filled: don't keep inviting on stale
                    # assumptions. Close the drawer and read game readiness.
                    changed=True
                    break
            if changed or attempted>=max_invites or page==max_pages-1:
                break
            if any("离线" in (b.text or "") for b in statuses):
                break
            prev=drawer
            self.nav.swipe(1040,560,1040,310,ms=700,wait=.4,humanize=False,check_drift=False)
            drawer=self.nav.capture(handle_interrupts=False,check_drift=False)
            if self.nav.vision.screen_diff(prev,drawer,roi=(820,115,1270,695))<1.2:
                break
        logger.info("[招募] %s邀请点击%d次，核验成功%d次，未核验%d次。",tab_label,attempted,confirmed,attempted-confirmed)
        return attempted,confirmed

    def _broadcast_bounty_room(self) -> str:
        """Select the actual team recruitment channel; only report sent with evidence."""
        img=self.nav.capture(handle_interrupts=False,check_drift=False)
        tabs=self._drawer_tabs(img)
        if len(tabs)<2 or "chat" not in tabs:
            return "failed"
        tab=tabs["chat"]
        self.nav.tap(tab.cx,tab.cy,wait=.65,check_drift=False)
        img=self.nav.capture(handle_interrupts=False,check_drift=False)
        for _ in range(4):  # verified actual choices: 组队、竞赛、家族; never send to an unintended channel
            label=self.nav.vision.find_text(img,"选择频道",roi=(810,400,950,480))
            send=self.nav.vision.find_text(img,"发送消息",roi=(925,550,1175,650))
            if not self._drawer_is_open(img) or self._active_drawer_tab(img)!="chat" or not label or not send:
                logger.warning("[招募] 聊天页/频道控件未核验，不发送。")
                return "failed"
            channel=self._recruit_text(self.nav.vision.read_text_concat(img,roi=(1000,415,1190,468)))
            if channel in ("组队频道","地区频道"):
                break
            if channel not in ("竞赛频道","家族频道"):
                logger.warning("[招募] 当前频道未识别(%s)，不发送。",channel)
                return "failed"
            self.nav.tap(1212,440,wait=.45,check_drift=False)
            img=self.nav.capture(handle_interrupts=False,check_drift=False)
        else:
            return "failed"
        # Yellow send button is enabled in the verified live capture. The
        # acknowledgement may be a short toast or a timed/cooldown button.
        if self._recruit_text(send.text)!="发送消息" or not self._recruit_yellow_button(img,send):
            logger.warning("[招募] 发送按钮非已核验的可用黄色按钮。")
            return "failed"
        self.nav.tap(send.cx,send.cy,wait=.15,check_drift=False)
        last_text=""
        for _ in range(3):
            after=self.nav.capture(handle_interrupts=False,check_drift=False)
            last_text=self._recruit_text(read_zones_safe(self.nav.vision,after,((300,185,1000,535),(925,550,1175,650))))
            if any(k in last_text for k in ("发送失败","发送过于频繁","请勿频繁","不能发送","发送间隔","稍后再试")):
                logger.warning("[招募] %s发送被游戏拒绝或限频。",channel)
                return "failed"
            if any(k in last_text for k in ("发送成功","消息已发送","已发送消息","招募已发布","发布成功")):
                logger.info("[招募] 地区招募（%s）已发送（游戏回执已核验）。",channel)
                return "sent"
            status=self.nav.vision.read_text_concat(after,roi=(925,550,1175,650))
            if re.search(r"\d+\s*秒",status) or "已发送" in status:
                logger.info("[招募] 地区招募（%s）按钮已变为发送冷却/已发送（已核验）。",channel)
                return "sent"
            self.nav.sleep(.2)
        logger.warning("[招募] 已点击地区招募（%s）发送消息，未核验游戏回执；不计已发送。",channel)
        return "unverified"

    @staticmethod
    def _recruit_result_label(result: str) -> str:
        return {"sent":"已核验发送","unverified":"已点击但回执未核验","failed":"招募未发送/失败",
                "not_needed":"无需补发","disabled":"配置不发送"}.get(result,result)

    def _recruit_in_room(
        self, room_img, invite_clan: bool = True, invite_friends: bool = True,
        send_chat: bool = True, priority_wait_sec: float = 0.0,
    ) -> Tuple[int,str]:
        """Quick first-wave recruitment. After each small batch, close and
        check the actual leader button; once enough members joined, no more
        invites or broadcasts. If still short, post to the regional team
        channel after only a short grace period, never exhaust long lists.
        """
        attempted=confirmed=0
        cur=self.nav.capture(handle_interrupts=False,check_drift=False)
        gate,_=self._leader_room_gate(cur)
        if gate in ("ready","waiting"):
            logger.info("[招募] 游戏已显示%s，不再发邀请。","可以出发" if gate=="ready" else "人数达标等待准备")
            return 0,"not_needed"
        if invite_friends or invite_clan:
            self._recruit_initial_invites_pending=True
            for enabled,keywords,label in ((invite_friends,["邀请好友","好友"],"好友"),
                                          (invite_clan,["邀请族员","族员"],"族员")):
                if not enabled:
                    continue
                if not self._open_invite_drawer(cur):
                    return confirmed,"failed"
                self._recruit_initial_invites_pending=False
                n,c=self._invite_drawer_tab_members(keywords,label,max_pages=2,max_invites=2)
                attempted+=n;confirmed+=c
                if not self._close_invite_drawer():
                    return confirmed,"failed"
                cur=self.nav.capture(handle_interrupts=False,check_drift=False)
                gate,_=self._leader_room_gate(cur)
                if gate in ("ready","waiting"):
                    logger.info("[招募] %s批次后人数已达标(%s)，结束招募。",label,gate)
                    return confirmed,"not_needed"
            if send_chat and priority_wait_sec>0 and attempted:
                grace=min(2.0,priority_wait_sec)
                logger.info("[招募] 好友/族员已尝试%d次、核验%d次，最多等待%.1f秒即复核地区招募。",attempted,confirmed,grace)
                end=time.time()+grace
                while time.time()<end:
                    self.nav.check_control()
                    cur=self.nav.capture(handle_interrupts=False,check_drift=False)
                    gate,_=self._leader_room_gate(cur)
                    if gate in ("ready","waiting"):
                        return confirmed,"not_needed"
                    self.nav.sleep(.25)
        if not send_chat:
            return confirmed,"disabled"
        cur=self.nav.capture(handle_interrupts=False,check_drift=False)
        gate,_=self._leader_room_gate(cur)
        if gate in ("ready","waiting"):
            return confirmed,"not_needed"
        if not self._open_invite_drawer(cur):
            logger.warning("[招募] 人数/空位未核验，无法打开地区招募，不虚报满员或已发送。")
            return confirmed,"failed"
        result=self._broadcast_bounty_room()
        self._close_invite_drawer()
        return confirmed,result

    def _invite_clan_and_friends_in_room(self, room_img: np.ndarray) -> None:
        """Inside a self-created bounty team room: invite friends & clanmates FIRST, then shout to channel."""
        self._recruit_in_room(
            room_img,
            invite_friends=True,
            invite_clan=True,
            send_chat=True,
            priority_wait_sec=2.0,
        )

    @staticmethod
    def _decode_ocr_count_token(tok: str) -> Optional[int]:
        """Decode count digits while tolerating RapidOCR's '0'->'O'/'〇' and '1'->'I'/'l'/'|' confusions."""
        if not tok:
            return None
        mapped = (
            tok.upper()
            .replace("O", "0")
            .replace("〇", "0")
            .replace("I", "1")
            .replace("L", "1")
            .replace("|", "1")
        )
        return int(mapped) if mapped.isdigit() else None

    @classmethod
    def parse_call_counts(cls, txt: str) -> Tuple[Optional[int], Optional[int]]:
        """Parse 'S悬赏：X / SS+悬赏：Y' (either order) without S stealing SS+'s number.
        Tolerates RapidOCR reading 'S悬赏：0' as 'S悬赏：O' (verified live on 2026-12-25 scroll screenshot!).
        """
        t = (txt or "").upper()
        m_ss = re.search(r"SS\+?(?:悬赏|赏|县赏)?\s*[:：]\s*([0-9O〇IL|]+)", t)
        if not m_ss:
            m_ss = re.search(r"SS\+?[^/\d]{0,6}(\d+)", t)
        ss_val = cls._decode_ocr_count_token(m_ss.group(1)) if m_ss else None

        # Remove the SS+ segment before looking for plain S, otherwise the
        # first S of "SS+" matches and reads SS+'s count as S's.
        t_no_ss = re.sub(r"SS\+?(?:悬赏|赏|县赏)?\s*[:：]\s*[0-9O〇IL|]+", " ", t)
        t_no_ss = re.sub(r"SS\+?[^/\d]{0,6}\d+", " ", t_no_ss)

        m_s = re.search(r"(?<![A-Z])S(?![A-Z+])(?:悬赏|赏|县赏)?\s*[:：]\s*([0-9O〇IL|]+)", t_no_ss)
        if not m_s:
            m_s = re.search(r"(?<![A-Z])S(?![A-Z+])[^/\d]{0,6}(\d+)", t_no_ss)
        s_val = cls._decode_ocr_count_token(m_s.group(1)) if m_s else None
        return s_val, ss_val

    @staticmethod
    def read_hall_remaining_counts(img: np.ndarray, vision) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        """Read remaining counts DIRECTLY on the 悬赏令 Hall screen (verified on s01_bounty.png):
        - Left scroll '每日悬赏 今日奖励剩余次数：X'
        - Right scroll '召令悬赏 剩余奖励次数：S悬赏：X  SS+悬赏：Y'
        Returns (rem_daily, rem_s, rem_ss).
        """
        left_txt = vision.read_text_concat(img, roi=(80, 420, 620, 620))
        right_txt = vision.read_text_concat(img, roi=(680, 420, 1180, 620))
        m_d = re.search(r"剩余次数[^\d]{0,5}(\d+)", left_txt)
        if not m_d:
            m_d = re.search(r"(\d+)\s*$", left_txt.strip())
        rem_s, rem_ss = BountyDailyTask.parse_call_counts(right_txt)
        return (int(m_d.group(1)) if m_d else None, rem_s, rem_ss)

    def is_enabled(self) -> bool:
        b = self.cfg.get("assembly", {}).get("bounty", {})
        if not bool(b.get("enabled", True)):
            return False
        grades = {str(g).upper() for g in b.get("target_grades", ["A", "S", "SS+"])}
        has_daily_grade = bool(grades & {"D", "C", "B", "A"})
        has_s_grade = "S" in grades
        return bool(
            b.get("buy_cd_books_ninbi", True)
            or b.get("claim_free_reward_count", True)
            or b.get("claim_daily_200_blood", True)
            or (b.get("auto_join_daily", True) and has_daily_grade)
            or (b.get("join_call_bounty", True) and has_s_grade)
            or b.get("clear_own_s_bounty", False)
        )

    def _read_scroll_white_text(self, img: np.ndarray, roi: Tuple[int, int, int, int]) -> str:
        """Read white-outlined text on beige parchment scrolls (e.g. 今日奖励剩余次数 / S悬赏:1 / SS+悬赏:1)."""
        txt = self.nav.vision.read_text_concat(img, roi=roi)
        if re.search(r"\d+", txt):
            return txt
        x1, y1, x2, y2 = roi
        sub = img[y1:y2, x1:x2]
        if sub.size == 0:
            return txt
        big = cv2.resize(sub, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        wmask = ((hsv[:, :, 2] >= 210) & (hsv[:, :, 1] <= 50)).astype(np.uint8) * 255
        inv = cv2.cvtColor(255 - wmask, cv2.COLOR_GRAY2BGR)
        return self.nav.vision.read_text_concat(inv) or txt

    def _read_daily_remaining(self, img) -> Optional[int]:
        """Read '今日奖励剩余次数: N' inside 每日悬赏 scroll (top-left 75..345, 145..205)."""
        txt = self._read_scroll_white_text(img, (75, 145, 345, 205))
        m = re.search(r"(\d+)", txt)
        return int(m.group(1)) if m else None

    def _claim_free_daily_count(self) -> Tuple[bool, str]:
        """Inside 每日悬赏 scroll, claim the 1 daily FREE reward count via '[+ 获取] -> 首次购买免费' (0 勾玉).

        2026-12-26 实测 e53d13d3.png（1280x720 坐标）：
        - 黄色气泡「每日首次免费」中心 (418, 112)，红点在右上角 (480, 98)；
        - 「+ 获取」按钮整块位于 x=320..428, y=152..188（'+'圆心≈338，'获取'文字中心≈391，整体中心≈(380, 170)）；
        - 气泡中心到按钮中心相对偏移恒为 dx=-32, dy=+57。
        """
        img = self.nav.capture()
        # 等待「每日悬赏」卷轴展开动画完全落定（避免从悬赏商店退回刚展开时首点落空）
        for _settle in range(2):
            settle_txt = self.nav.vision.read_text_concat(img, roi=(70, 80, 620, 220))
            if any(k in settle_txt for k in ("今日奖励", "获取", "免费", "每日悬赏")):
                break
            self.nav.sleep(1.0)
            img = self.nav.capture()

        # A missing red dot/free label is not proof of payment or completion
        # when the scroll is still loading or OCR briefly misses the marker.
        if not self._is_daily_board(img):
            return False, "免费奖励次数未核验每日悬赏卷轴"
        rem_before = self._read_daily_remaining(img)
        if rem_before is None:
            return False, "免费奖励次数未核验当前剩余次数"

        def _locate_get_xy(frame) -> Optional[Tuple[int, int]]:
            get_box = self.nav.vision.find_text(frame, ["获取", "+获取"], roi=(290, 135, 500, 215))
            if get_box is not None:
                # '获取' 文字偏按钮右侧，左移 8px 命中「+ 获取」整块药丸正中
                return max(330, min(410, int(get_box.cx) - 8)), int(get_box.cy)
            free_box = self.nav.vision.find_text(frame, ["每日首次免费", "首次免费", "免费"], roi=(260, 75, 540, 160))
            if free_box is not None:
                return max(330, min(410, int(free_box.cx) - 32)), max(155, min(195, int(free_box.cy) + 57))
            return None

        def _is_buy_modal_open(txt: str) -> bool:
            # 严格匹配弹窗本体文案（roi y1=155 已避开顶部 y=99..125 背景「每日首次免费」气泡，绝不误判已弹窗！）
            return "购买奖励次数" in (txt or "") or "首次购买免费" in (txt or "")

        get_xy = _locate_get_xy(img)
        if get_xy is None:
            return False, "免费奖励次数未核验获取入口，未盲点"
        tx, ty = get_xy
        logger.info("[悬赏令] 点击已识别「+ 获取」(%d, %d) 核验是否仍有每日免费次数（付费绝不点）...", tx, ty)
        pop = img
        pop_txt = ""
        modal_opened = False
        attempt_pts = (
            (tx, ty),
            (max(335, tx - 26), ty),  # 重试 1：点左侧「+」圆钮偏中
            (tx, ty),                 # 重试 2：仍以当前帧证据计算
        )
        for att_i, (ax, ay) in enumerate(attempt_pts):
            if att_i > 0:
                fresh = self.nav.capture()
                # 若上一击其实已经把次数领到了（无弹窗直领或延迟），直接退出重试
                cur_rem = self._read_daily_remaining(fresh)
                if rem_before is not None and cur_rem is not None and cur_rem > rem_before:
                    return True, f"免费次数+1(剩余{rem_before}->{cur_rem})"
                if not self._is_daily_board(fresh):
                    break
                retry_xy = _locate_get_xy(fresh)
                if retry_xy is None:
                    break
                rtx, rty = retry_xy
                ax, ay = (max(335, rtx - 24), rty) if att_i == 1 else (rtx, rty)
                logger.info("[悬赏令] 「购买奖励次数」弹窗未打开，第 %d 次重试点击「+ 获取」(%d, %d)...", att_i + 1, ax, ay)
            self.nav.tap(ax, ay, wait=1.25, jitter=2)
            pop = self.nav.capture()
            pop_txt = self.nav.vision.read_text_concat(pop, roi=(430, 155, 860, 545))
            if _is_buy_modal_open(pop_txt):
                modal_opened = True
                break

        btn_roi = (500, 435, 780, 525)
        claimed = False
        verified_already_paid = False
        if not modal_opened:
            logger.warning("[悬赏令] 多次点击「+ 获取」均未打开购买奖励次数弹窗(当前OCR=%s)，安全跳过。", pop_txt[:30])
        elif (
            any(k in pop_txt for k in ("首次购买免费", "首次免费", "免费领取", "免费"))
            and self.nav.vision.is_safe_non_jade_roi(pop, btn_roi, strict_no_jade=True)
        ):
            free_btn = self.nav.vision.find_text(pop, ["免费", "领取", "购买", "确定"], roi=btn_roi)
            btn_text = re.sub(r"\s+", "", free_btn.text or "") if free_btn is not None else ""
            if btn_text in ("首次购买免费", "首次免费", "免费", "免费领取", "领取", "购买", "确定"):
                self.nav.tap(free_btn.cx, free_btn.cy, wait=1.3)
                reward = self.nav.capture(handle_interrupts=False, check_drift=False)
                reward_txt = self.nav.vision.read_text_concat(reward, roi=(430, 155, 860, 545))
                self.nav.dismiss_reward_popups(2)
                # Explicit领取成功 or actual remaining increase proves this claim.
                claimed = "领取成功" in reward_txt or "恭喜获得" in reward_txt
            else:
                logger.warning("[悬赏令] 免费次数确认按钮未核验，停止点击。")
        else:
            # Generic modal title is not evidence of a paid-only state. Verify
            # the actual currency/price area, or leave this as unresolved.
            if self.nav.vision.has_paid_currency(pop, btn_roi, is_price_strip=False):
                verified_already_paid = True
            logger.info("[悬赏令] 购买奖励次数弹窗非免费或含勾玉(%s)，安全跳过。", pop_txt[:30])

        # Close 购买奖励次数 modal via its X only if it is still open;
        # blind-tapping (810,170) on the board behind it can hit a card.
        img_after = self.nav.capture()
        if self.nav.vision.has_text(img_after, ["购买奖励次数"], roi=(420, 140, 860, 260)):
            self.nav.tap(810, 170, wait=0.9)
            img_after = self.nav.capture()
        if self.nav.vision.has_text(img_after, ["购买奖励次数"], roi=(420, 140, 860, 260)):
            self.nav.tap(810, 170, wait=0.9)
            img_after = self.nav.capture()

        rem_after = self._read_daily_remaining(img_after)
        if self._is_daily_board(img_after) and (claimed or (rem_before is not None and rem_after is not None and rem_after > rem_before)):
            return True, f"免费次数+1(剩余{rem_before}->{rem_after})"
        if verified_already_paid and self._is_daily_board(img_after):
            return True, "免费奖励次数今日已领(弹窗已核验需勾玉)"
        # 有免费提示却没核验到次数增加：不能报已检查成功，降级未核验重试。
        return False, f"免费次数未核验领取(剩余{rem_before}->{rem_after})"

    def _claim_200_dragon_blood(self, btn_xy: Tuple[int, int]) -> Tuple[bool, str]:
        """Open bottom-left 每日任务 gift box, claim all available 200 Dragon Blood tasks, and strictly verify."""
        self.nav.tap(btn_xy[0], btn_xy[1], wait=1.2)
        pop = self.nav.capture()
        if not self.nav.vision.has_text(pop, ["与好友组队", "与家族成员", "每日任务"], roi=(280, 150, 960, 500)):
            self.nav.tap(btn_xy[0], btn_xy[1], wait=1.2)
            pop = self.nav.capture()
        if not self.nav.vision.has_text(pop, ["与好友组队", "与家族成员"], roi=(280, 190, 860, 500)):
            return False, "未能打开悬赏200龙血弹窗"

        # Only tap 领取/领取奖励. "直接完成" is deliberately NOT tapped:
        # whether it costs 勾玉 is unconfirmed, and a daily-claim task must
        # never guess on a spend button.
        claimed = 0
        unverified_clicks = 0
        done_before = None
        for _ in range(4):
            boxes = self.nav.vision.find_all_text(pop, ["领取奖励", "领取"], roi=(760, 215, 1040, 520))
            target_box = None
            for b in boxes:
                if any(done_k in b.text for done_k in ("已领取", "己领取", "已完成", "己完成", "已领", "直接完成")):
                    continue
                if self.nav.vision.has_paid_currency(pop, (b.x1 - 90, b.y1 - 25, b.x2 + 60, b.y2 + 25)):
                    logger.warning("[200龙血] 领取按钮旁检测到付费货币，跳过。")
                    continue
                target_box = b
                break
            if target_box:
                if done_before is None:
                    _t = self.nav.vision.read_text_concat(pop, roi=(760, 215, 1040, 520))
                    done_before = sum(_t.count(k) for k in ("已领取", "己领取", "已完成", "己完成"))
                self.nav.tap(target_box.cx, target_box.cy, wait=1.1)
                self.nav.dismiss_reward_popups(2)
                pop = self.nav.capture()
                _t = self.nav.vision.read_text_concat(pop, roi=(760, 215, 1040, 520))
                done_now = sum(_t.count(k) for k in ("已领取", "己领取", "已完成", "己完成"))
                still = [b for b in self.nav.vision.find_all_text(pop, ["领取奖励", "领取"], roi=(760, 215, 1040, 520))
                         if abs(b.cx - target_box.cx) <= 60 and abs(b.cy - target_box.cy) <= 40
                         and not any(k in b.text for k in ("已领取", "己领取", "已完成", "己完成", "直接完成"))]
                if still and done_now <= (done_before or 0):
                    logger.warning("[200龙血] 点击领取后按钮仍在且已领数未增，未核验到账")
                    unverified_clicks += 1
                    break
                claimed += 1
                done_before = done_now
            else:
                break

        right_txt = self.nav.vision.read_text_concat(pop, roi=(760, 215, 1040, 520))
        done_count = right_txt.count("已领取") + right_txt.count("己领取") + right_txt.count("已完成") + right_txt.count("己完成")
        # Close modal via X at (1020, 158)
        self.nav.tap(1020, 158, wait=0.9)

        if done_count >= 2 and not unverified_clicks:
            return True, f"200龙血任务今日已全领(2/2，本次领取{claimed}项已核验)"
        # 未领满（任务未完成/点击未核验）不报成功：降级未核验，下次重试。
        return False, (f"200龙血任务未领满(已领{done_count}/2，本次核验领取{claimed}项"
                       + (f"，{unverified_clicks}次点击未核验" if unverified_clicks else "") + ")")

    def _recheck_200_dragon_blood(self) -> Tuple[bool, str]:
        hall = self._enter_bounty_hall()
        if hall is None or not self._is_bounty_hall(hall):
            return False, "200龙血任务未核验大厅，保留待补领"
        return self._claim_200_dragon_blood((150, 668))

    def _is_call_scroll_fast(self, img: np.ndarray) -> bool:
        """~2ms template check for the unique yellow '我的召令悬赏' button (bottom-right) -> we are on the 召令悬赏 board.
        Verified: 0.96~1.0 on call boards, no match on daily board / hall / home / settlement / rooms.
        """
        # 弹窗后面的按钮仍有模板轮廓。正常金色按钮区域亮度约 230，遮罩下不能点。
        if img is None or img.shape[0] < 690 or img.shape[1] < 1210:
            return False
        if img[639:689, 1020:1210].max(axis=2).mean() < 150:
            return False
        return self.nav.vision.match_template(img, "call_my_btn", roi=(960, 610, 1270, 718), threshold=0.80) is not None

    def _is_call_refresh_ready(self, img: np.ndarray) -> bool:
        """<1ms template check for the '刷新' button text (1095..1230, 145..205).
        Calibrated: 刷新=0.95..1.00, 04秒=0.67, 01秒=0.72, 00秒=0.25 -> threshold 0.85 fires on the EXACT frame 5s ends!
        """
        return (
            self.nav.vision.match_template(img, "call_refresh_ready", roi=(1095, 145, 1230, 205), threshold=0.85)
            is not None
        )

    def _is_in_bounty_team_room(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((40, 10, 560, 145), (20, 535, 1265, 718)))
        if any(k in txt for k in ("快捷加入", "创建队伍", "当前没有队伍", "我的召令悬赏")):
            return False
        if any(k in txt for k in ("离开队伍", "取消准备", "开始挑战", "开始战斗", "等待房主", "等待队长", "房间号", "邀请好友", "世界招募")) or (
            "准备" in txt
        ):
            return True
        mid_txt = self.nav.vision.read_text_concat(img, roi=(360, 280, 920, 450))
        if "当前没有队伍" in mid_txt:
            return False
        return any(k in mid_txt for k in ("等待房主", "等待队长", "房间号"))

    @staticmethod
    def _find_green_ready_button(img: np.ndarray) -> Optional[Tuple[int, int]]:
        """Locate OUR OWN bright GREEN '准备' button in the bottom-right of a bounty team room via HSV mask.
        Strictly scoped to bottom-right (x=780..1265, y=535..715) so green teammate badges/avatars NEVER false-trigger!
        """
        x1, y1, x2, y2 = 780, 535, 1265, 715
        patch = img[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        green_mask = (
            (hsv[:, :, 0] >= 35)
            & (hsv[:, :, 0] <= 85)
            & (hsv[:, :, 1] >= 85)
            & (hsv[:, :, 2] >= 120)
        ).astype(np.uint8)
        num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(green_mask, connectivity=8)
        best_area = 2800
        best_xy: Optional[Tuple[int, int]] = None
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area > best_area and w >= 85 and h >= 32:
                best_area = area
                best_xy = (x1 + int(round(centroids[i][0])), y1 + int(round(centroids[i][1])))
        return best_xy

    @staticmethod
    def _find_bounty_join_plus_buttons(img: np.ndarray) -> List[Tuple[int, int]]:
        """Ultra-fast (<2ms) HSV + shape detector for the bright golden diamond '+' join buttons on bounty cards.
        Calibrated on real 1280x720 召令悬赏 screenshot (media_1797222835968: center=(398, 304), fill=0.52, white+=169px)
        with 0 false positives across empty parchment scrolls, hall screens, and dimmed modals.
        """
        x1, y1, x2, y2 = 300, 210, 1235, 585
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 15)
            & (hsv[:, :, 0] <= 32)
            & (hsv[:, :, 1] >= 135)
            & (hsv[:, :, 2] >= 195)
        ).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        closed = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, kernel)
        num, _labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
        found: List[Tuple[int, int]] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            if not (1300 <= area <= 7000 and 44 <= bw <= 108 and 44 <= bh <= 108):
                continue
            aspect = bw / max(1, bh)
            fill_ratio = area / max(1, bw * bh)
            if not (0.72 <= aspect <= 1.35 and 0.38 <= fill_ratio <= 0.80):
                continue
            cx_l = int(round(centroids[i][0]))
            cy_l = int(round(centroids[i][1]))
            # Verify bright white '+' inside the diamond center
            c_hsv = hsv[max(0, cy_l - 14) : cy_l + 15, max(0, cx_l - 14) : cx_l + 15]
            white_px = int(np.count_nonzero((c_hsv[:, :, 2] >= 225) & (c_hsv[:, :, 1] <= 75)))
            gold_px = int(np.count_nonzero(gold[by : by + bh, bx : bx + bw]))
            if white_px >= 55 and gold_px >= 950:
                found.append((x1 + cx_l, y1 + cy_l))
        # Sort top-to-bottom row, then left-to-right column
        found.sort(key=lambda pt: (pt[1] // 140, pt[0]))
        return found

    # ---------------- SAFE READY (never cancels a ready state!) ----------------
    _room_ready_taps: int = 0
    _last_ready_tap_ts: float = 0.0

    def _reset_room_ready_state(self) -> None:
        self._room_ready_taps = 0
        self._last_ready_tap_ts = 0.0

    def _ready_button_state(self, img: np.ndarray) -> Tuple[str, Optional[Tuple[int, int]]]:
        """Classify OUR OWN bottom-right team-room button (`roi=(820, 555, 1265, 718)`).
        CRITICAL: NEVER inspect full-screen/upper teammate cards for '已准备' — OTHER teammates' ready badges
        say '已准备' even when WE have not pressed Ready yet!
        Returns ('already_ready', xy) ONLY when OUR bottom-right button shows '取消准备'/'取消' (NEVER tap!),
        ('ready_needed', xy) when OUR bottom-right button reads standalone '准备',
        ('unknown_green', xy) when OUR green button is visible without readable text, or ('none', None).
        """
        own_btn_roi = (820, 555, 1265, 718)
        right_btn_txt = self.nav.vision.read_text_concat(img, roi=own_btn_roi)
        g_xy = self._find_green_ready_button(img)
        if "取消准备" in right_btn_txt or "取消" in right_btn_txt:
            return "already_ready", g_xy
        box = self.nav.vision.find_text(img, ["准备"], roi=own_btn_roi)
        if box and "取消" not in box.text and "已" not in box.text:
            return "ready_needed", (box.cx, box.cy)
        if g_xy:
            return "unknown_green", g_xy
        return "none", None

    def _tap_ready_immediately(self, img, label: str, fast_green_first: bool = False) -> bool:
        """Press '准备' ONCE as fast as possible. Strict anti-cancel rules:
        - Never tap when '取消准备' / '已准备' is visible (user or script already readied).
        - A green button with unreadable text is tapped only if we have NOT tapped Ready in this room yet.
        - A re-tap requires OCR to positively read a standalone '准备' AND >= 2.5s since our last tap.
        Returns True when the room is (or was just made) ready.
        """
        state, xy = self._ready_button_state(img)
        now = time.time()
        if state == "already_ready":
            return True
        if xy is None:
            return False
        if state == "ready_needed":
            if self._room_ready_taps > 0 and (now - self._last_ready_tap_ts) < 2.5:
                return True  # Our tap is still taking effect -> do NOT tap again (would cancel!)
            if self._room_ready_taps >= 3:
                return False
        elif state == "unknown_green":
            if self._room_ready_taps > 0:
                return True  # Already tapped once; unreadable green button could be '取消准备' -> leave it alone!
        logger.info("[%s] 极速点击「准备」(%d, %d) [%s]", label, xy[0], xy[1], state)
        self.nav.adb.tap(xy[0], xy[1], jitter=2, delay_after=0.0)
        self._room_ready_taps += 1
        self._last_ready_tap_ts = now
        return True

    def _fast_cap(self) -> np.ndarray:
        """Latency-critical capture: RAW framebuffer, no foreground dumpsys, no global-popup OCR."""
        self.nav.check_control()
        try:
            return self.nav.adb.screencap_fast()
        except Exception:
            return self.nav.adb.screencap()

    def _wait_and_fight_in_team_room(
        self,
        combat_mode: str,
        label: str,
        wait_team_sec: int = 45,
        first_img: Optional[np.ndarray] = None,
        relay_slot: int = 1,
    ) -> bool:
        """Inside a joined bounty team room: press 准备 ONCE immediately (never cancel!), wait for combat, fight until settled.
        NEVER taps avatars/other coordinates inside the room.
        """
        start_wait = time.time()
        ready_confirmed = False
        seen_room = False
        img = first_img

        while time.time() - start_wait < wait_team_sec:
            if img is None:
                img = self._fast_cap()
            txt = read_zones_safe(self.nav.vision, img, ((40, 10, 560, 145), (20, 535, 1265, 718)))

            # Kicked back / room disbanded -> back on a positively visible board.
            is_call = "召令" in label
            if self._is_call_scroll_fast(img) or (not is_call and any(k in txt for k in ("快捷加入", "创建队伍", "当前没有队伍", "我的召令悬赏"))):
                logger.info("[%s] 队伍已解散或回到悬赏列表。", label)
                return False
            if is_call and self._find_green_ready_button(img) is None and not self.combat._looks_like_active_combat_hud(img):
                notice = self._call_join_modal(img)
                if notice in ("closed", "blocked"):
                    logger.info("[%s] 队伍离开/额度提示，回到列表后重新核验。", label)
                    return False

            in_room = self._is_in_bounty_team_room(img) or self._find_green_ready_button(img) is not None
            if in_room:
                seen_room = True
            elif not seen_room and time.time() - start_wait < 6.0 and not self.combat._looks_like_active_combat_hud(img):
                # Still transitioning into the room -> wait, tap NOTHING
                self.nav.sleep(0.15)
                img = None
                continue
            # 召令抢进房后先核验自己右下角的绿色准备键，跳过耗时的全页分类。
            if (in_room and "召令" in label and not self._room_ready_taps
                    and self._find_green_ready_button(img) is not None):
                if self._tap_ready_immediately(img, label):
                    self.nav.sleep(0.15)
                    img = None
                    continue
            p1 = self.nav.detect_page(img)
            in_combat_candidate = (
                p1 in ("unknown", "combat_relay", "combat_settle", "combat_result", "combat_pause")
                or self.combat._looks_like_active_combat_hud(img)
            )
            # Non-ideal center modal guard: kicked / team dissolved / rice-ball shortage / daily cap!
            modal_txt = self.nav.vision.read_text_concat(img, roi=(240, 180, 1040, 560))
            if any(k in modal_txt for k in ("踢出", "踢离", "请离", "被移出", "被请出", "已解散", "队伍解散", "房主已离开", "饭团不足", "已达上限", "次数不足", "无法加入")) or GameNavigator.looks_like_payment_request_text(modal_txt):
                logger.warning("[%s] 队内检测到异常提示(%s)，立即关闭并退出等待！", label, modal_txt[:35])
                if GameNavigator.looks_like_payment_request_text(modal_txt):
                    self.nav.tap_text(["取消", "关闭", "返回"], roi=(260, 420, 960, 640), wait=0.9, img=img, exact=True, check_drift=False)
                else:
                    self.nav.tap_text(["确定", "确认", "我知道了", "取消", "关闭"], roi=(260, 420, 1020, 640), wait=0.9, img=img, exact=True, check_drift=False)
                return False

            if not in_room and in_combat_candidate:
                # Confirm on a second frame with POSITIVE combat HUD / combat_* page / team loading cards!
                self.nav.sleep(0.35)
                img2 = self._fast_cap()
                p2 = self.nav.detect_page(img2)
                t2 = read_zones_safe(self.nav.vision, img2, ((40, 10, 560, 145), (20, 535, 1265, 718)))
                if (
                    not (self._is_in_bounty_team_room(img2) or self._find_green_ready_button(img2) is not None)
                    and (
                        p2 in ("combat_relay", "combat_settle", "combat_result", "combat_pause")
                        or self.combat._looks_like_active_combat_hud(img2)
                        or BossRoomHelper.is_loading_screen(img2, t2)
                    )
                ):
                    logger.info("[%s] 检测到悬赏战斗开始！", label)
                    b_cfg_now = self.cfg.get("assembly", {}).get("bounty", {})
                    eff_relay = int(b_cfg_now.get("relay_slot", relay_slot))
                    save_shot = bool(b_cfg_now.get("save_settlement_screenshots", True))
                    return bool(self.combat.run_until_settled(
                        mode=combat_mode,
                        max_seconds=180,
                        allow_free_relay=(eff_relay > 0),
                        relay_slot=max(1, eff_relay),
                        label=label,
                        save_settlement=save_shot,
                    ))
                img = img2
                continue

            if in_room:
                # CRITICAL: Check OUR OWN bottom-right button state ONLY (never full-screen '已准备' from teammates!)
                btn_state, _ = self._ready_button_state(img)
                if btn_state == "already_ready":
                    if not ready_confirmed:
                        ready_confirmed = True
                        logger.info("[%s] 已核验右下角按钮为「取消准备」(已准备就绪)，等待队长开战...", label)
                else:
                    # Anti-cancel rules live inside _tap_ready_immediately (tap once; re-tap only on positive '准备' read)
                    self._tap_ready_immediately(img, label)

                # If we are the leader ('开始挑战' / '开始战斗' / '出发') -> start (skip if teammates not ready!)
                room_bar_txt = self.nav.vision.read_text_concat(img, roi=(420, 480, 1265, 715))
                if not any(w in room_bar_txt for w in ("队员未准备", "至少需要", "未就绪")):
                    btn_start = self.nav.vision.find_text(img, ["开始挑战", "开始战斗", "出发"], roi=(500, 480, 1265, 715))
                    if btn_start:
                        logger.info("[%s] 检测到开始按钮「%s」，启动悬赏战斗...", label, btn_start.text)
                        self.nav.tap(btn_start.cx, btn_start.cy, wait=2.0, check_drift=False)

            # Poll fast until ready confirmed; calmer once ready
            self.nav.sleep(0.25 if not ready_confirmed else 0.8)
            img = None

        # Leader AFK timeout -> leave room cleanly so we don't hang forever!
        logger.warning("[%s] 队伍等待开战超时 (%ds)，退出队伍换一队...", label, wait_team_sec)
        img = self.nav.capture(check_drift=False)
        if not self.nav.tap_text(["离开队伍", "退出队伍"], roi=(20, 0, 420, 710), wait=1.0, img=img, check_drift=False):
            self.nav.tap(60, 52, wait=1.0, check_drift=False)
        confirm = self.nav.capture(check_drift=False)
        leave_text = self.nav.vision.read_text_concat(confirm, roi=(280,200,1000,620)) or ""
        if GameNavigator.looks_like_payment_request_text(leave_text):
            self.nav.tap_text(["取消", "关闭", "返回"], roi=(260,420,960,640), wait=.8, img=confirm, exact=True, check_drift=False)
        elif any(k in leave_text for k in ("离开队伍", "确定退出", "确认离开", "解散队伍", "退出队伍")):
            btn=self.nav.vision.find_text(confirm,["确定","确认","离开"],roi=(560,420,1000,620),exact=True)
            if btn is not None:
                guard=(max(0,btn.x1-40),max(0,btn.y1-20),min(1280,btn.x2+40),min(720,btn.y2+20))
                if self.nav.vision.is_safe_non_jade_roi(confirm,guard,strict_no_jade=True):
                    self.nav.tap(btn.cx,btn.cy,wait=1.0,check_drift=False)
        return False

    def _is_daily_board(self, img: np.ndarray) -> bool:
        # 弹窗后的两个按钮仍可 OCR。实机按钮区平均亮度约 220，遮罩下仅 90。
        if img is None or img.shape[0] < 690 or img.shape[1] < 1210:
            return False
        buttons = img[640:690, 785:1210]
        if np.max(buttons, axis=2).mean() < 145:
            return False
        return self.nav.vision.has_text(img, ["快捷加入", "创建队伍"], roi=(600, 620, 1270, 718))

    # Live-calibrated 2026-12-29 (1280x720):
    # - 每日悬赏 bottom gear pill [⚙A] sits left of blue 「创建队伍」 at (732, 667) (`create_box.x1 - 88, cy`).
    # - Tapping ⚙ opens modal 「选择每日悬赏难度」 (single-select D/C/B/A bars + 「确定」 at (639, 491)).
    # - Selected bar HSV: H≈23.5, V≈254.9 vs unselected bar HSV: H≈14.6, V≈206.6 (clean 48-unit brightness gap!).
    # - 「快捷加入」 strictly honors the difficulty selected in ⚙ (live-verified: ⚙D refuses A rooms!).
    DAILY_DIFFICULTY_PRIORITY = ("A", "B", "C", "D")
    DAILY_DIFFICULTY_ROW_Y = {"D": 248, "C": 306, "B": 364, "A": 422}
    DAILY_DIFFICULTY_GEAR_XY = (732, 667)
    DAILY_DIFFICULTY_CONFIRM_XY = (639, 491)
    DAILY_DIFFICULTY_CLOSE_XY = (895, 160)

    def _is_daily_difficulty_modal(self, img: np.ndarray) -> bool:
        return self.nav.vision.has_text(img, ["选择每日悬赏难度", "每日悬赏难度"], roi=(420, 155, 860, 240))

    @classmethod
    def _detect_selected_daily_difficulty(cls, img: np.ndarray) -> Optional[str]:
        """Identify which D/C/B/A row is bright-yellow selected inside 「选择每日悬赏难度」."""
        if img is None or img.shape[0] < 450 or img.shape[1] < 600:
            return None
        scores: List[Tuple[float, float, str]] = []
        for grade, y in cls.DAILY_DIFFICULTY_ROW_Y.items():
            patch = img[y - 14 : y + 14, 460:560]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            scores.append((float(hsv[:, :, 2].mean()), float(hsv[:, :, 0].mean()), grade))
        if len(scores) < 2:
            return None
        scores.sort(reverse=True)
        best_v, best_h, best_g = scores[0]
        second_v = scores[1][0]
        if best_v >= 235.0 and best_h >= 19.0 and (best_v - second_v) >= 25.0:
            return best_g
        return None

    def _locate_daily_difficulty_gear_xy(self, img: np.ndarray) -> Tuple[int, int]:
        box = self.nav.vision.find_text(img, ["创建队伍"], roi=(740, 615, 1030, 718))
        if box is not None:
            return max(700, min(758, int(box.x1) - 88)), max(638, min(695, int(box.cy)))
        return self.DAILY_DIFFICULTY_GEAR_XY

    def _ensure_daily_difficulty(self, target_grade: str, board_img: Optional[np.ndarray] = None) -> bool:
        """同一次列表停留可以复用已确认难度。切换难度或离开列表后必须重新核验。"""
        want = str(target_grade or "").strip().upper()
        if want not in self.DAILY_DIFFICULTY_ROW_Y:
            return False
        cur = board_img if board_img is not None else self._fast_cap()
        on_board = self._is_daily_board(cur)
        if on_board and getattr(self, "_verified_daily_grade", None) == want:
            return True
        self._verified_daily_grade = None
        if on_board:
            gx, gy = self._locate_daily_difficulty_gear_xy(cur)
            self.nav.adb.tap(gx, gy, jitter=2, delay_after=0.0)
            self.nav.sleep(0.75)
            pop = self._fast_cap()
        else:
            pop = cur
        if not self._is_daily_difficulty_modal(pop):
            logger.warning("[悬赏令] 未核验「选择每日悬赏难度」弹窗，跳过本次加入。")
            return False

        selected = self._detect_selected_daily_difficulty(pop)
        if selected != want:
            row_y = self.DAILY_DIFFICULTY_ROW_Y[want]
            for _sel_try in range(2):
                self.nav.adb.tap(636, row_y, jitter=4, delay_after=0.0)
                self.nav.sleep(0.45)
                pop = self._fast_cap()
                if not self._is_daily_difficulty_modal(pop):
                    logger.warning("[悬赏令] 选级时弹窗已消失，停止点选。")
                    return False
                selected = self._detect_selected_daily_difficulty(pop)
                if selected == want:
                    break
            if selected != want:
                logger.warning("[悬赏令] 切换每日悬赏难度至 %s 级未核验(当前=%s)，关闭弹窗中止本次加入。", want, selected)
                self.nav.adb.tap(self.DAILY_DIFFICULTY_CLOSE_XY[0], self.DAILY_DIFFICULTY_CLOSE_XY[1], jitter=2, delay_after=0.0)
                self.nav.sleep(0.6)
                return False

        ok_box = self.nav.vision.find_text(pop, ["确定"], roi=(520, 450, 760, 535))
        ok_x, ok_y = (ok_box.cx, ok_box.cy) if ok_box is not None else self.DAILY_DIFFICULTY_CONFIRM_XY
        self.nav.adb.tap(ok_x, ok_y, jitter=2, delay_after=0.0)
        self.nav.sleep(0.85)
        after = self._fast_cap()
        if self._is_daily_difficulty_modal(after):
            if self._detect_selected_daily_difficulty(after) != want:
                return False
            self.nav.adb.tap(ok_x, ok_y, jitter=2, delay_after=0.0)
            self.nav.sleep(0.85)
            after = self._fast_cap()
        if not self._is_daily_board(after):
            logger.warning("[悬赏令] 确认难度后未返回每日悬赏列表，中止本次加入。")
            return False

        self._verified_daily_grade = want
        logger.info("[悬赏令] 已核验并锁定每日悬赏难度 = %s 级。", want)
        return True

    def _try_quick_join_daily(self, target_grade: str, board_img: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], str]:
        """Select `target_grade` via ⚙ -> 「选择每日悬赏难度」, then tap 「快捷加入」 directly (no '+' card clicks!).
        Returns (room_frame_or_None, status_tag) where status_tag is 'joined' | 'no_team' | 'filter_failed' | 'no_btn'.
        """
        if not self._ensure_daily_difficulty(target_grade, board_img=board_img):
            return None, "filter_failed"
        after = self._fast_cap()
        if not self._is_daily_board(after):
            self._verified_daily_grade = None
            return None, "no_btn"
        quick = self.nav.vision.find_text(after, "快捷加入", roi=(980, 600, 1265, 718))
        if quick is None or "快捷加入" not in quick.text:
            self._verified_daily_grade = None
            return None, "no_btn"
        logger.info("[悬赏令] 已锁定 %s 级，点击「快捷加入」(%d, %d) 极速进队...", target_grade, quick.cx, quick.cy)
        self.nav.adb.tap(quick.cx, quick.cy, jitter=2, delay_after=0.0)
        return self._wait_for_daily_room(timeout=2.6)

    def _wait_for_daily_room(self, timeout: float) -> Tuple[Optional[np.ndarray], str]:
        """快捷加入和自己建队都要看到房间标志。列表消失也可能是黑屏或弹窗。"""
        t0 = time.time()
        toast_checked = False
        on_board = False
        while time.time() - t0 < timeout:
            cur = self._fast_cap()
            on_board = self._is_daily_board(cur)
            if not on_board:
                self._verified_daily_grade = None
                if self._is_in_bounty_team_room(cur):
                    return cur, "joined"
            elif not toast_checked and time.time() - t0 >= 0.45:
                toast_checked = True
                toast = self.nav.vision.read_text_concat(cur, roi=(280, 220, 1000, 320))
                if any(k in toast for k in ("暂未找到", "当前没有队伍", "加入队伍失败", "未找到队伍")):
                    return None, "no_team"
            self.nav.sleep(0.1)
        return None, "no_team" if on_board else "no_btn"

    def _daily_card_grade(self, img: np.ndarray, px: int, py: int) -> Optional[str]:
        """Read only the badge above and left of this card's join button (1280×720)."""
        # The live board uses a stylized letter without 级. Check both its
        # saturated outline and its lighter strokes, away from the boss avatar.
        roi = (px - 302, py - 120, px - 228, py - 40)
        x1, y1, x2, y2 = roi
        if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0]:
            return None
        h, s, v = cv2.split(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV))
        for grade, low, high in (("A", 130, 169), ("B", 80, 116), ("C", 26, 52)):
            hue = (h >= low) & (h <= high)
            outline = hue & (s >= 60) & (v < 155)
            if not 600 <= np.count_nonzero(outline) <= 1300:
                continue
            x, y, width, height = cv2.boundingRect(outline.astype(np.uint8))
            if not (36 <= width <= 56 and 44 <= height <= 69 and 10 <= x <= 26 and 4 <= y <= 20):
                continue
            strokes = hue & (s >= 25) & (v > 170)
            if 300 <= np.count_nonzero(strokes[y:y+height, x:x+width]) <= 950:
                return grade

        # Uncalibrated badges (including D) require an isolated OCR label.
        # Never search a name or the word BOSS for a single matching letter.
        boxes = self.nav.vision.ocr(img, roi=roi, min_score=0.90)
        if len(boxes) == 1 and boxes[0].x2 - boxes[0].x1 >= 24 and boxes[0].y2 - boxes[0].y1 >= 30:
            match = re.fullmatch(r"([DCBA])\s*级?", boxes[0].text.strip().upper())
            if match:
                return match.group(1)
        return None

    def _try_join_visible_card(
        self, img: np.ndarray, target_grades: List[str], *, observed: Optional[set[str]] = None
    ) -> bool:
        """Attempt at most one join, only for an explicitly selected daily grade."""
        wanted = {g.upper() for g in target_grades} & {"D", "C", "B", "A"}
        if not wanted:
            return False
        for px, py in self._find_bounty_join_plus_buttons(img):
            grade = self._daily_card_grade(img, px, py)
            if observed is not None:
                observed.add(grade or "?")
            if grade in wanted:
                logger.info("[悬赏令] 识别到 %s 级队伍，点击「+」(%d, %d) 抢队...", grade, px, py)
                self.nav.adb.tap(px, py, jitter=2, delay_after=0.0)
                return True
        return False

    @staticmethod
    def _quick_join_matches_all_grades(grades) -> bool:
        return {str(g).upper() for g in grades} >= {"D", "C", "B", "A"}

    def _run_daily_bounties(self, b_cfg: dict) -> Tuple[int, Optional[int]]:
        """Auto-join & fight Daily Bounties until 今日奖励剩余次数 == 0 or max attempts reached.
        Returns (bounties_completed, final_remaining).
        """
        target_grades = [str(g).upper() for g in b_cfg.get("target_grades", ["A", "S", "SS+"])]
        # Order user-selected daily grades highest-first (A -> B -> C -> D) for ⚙ difficulty selection + 快捷加入
        daily_grades = [g for g in self.DAILY_DIFFICULTY_PRIORITY if g in target_grades]
        team_mode = str(b_cfg.get("team_mode", "quick_join"))
        if team_mode == "call_only" or not daily_grades:
            logger.info("[悬赏令] 当前配置跳过普通每日悬赏(team_mode=%s, daily_grades=%s)。", team_mode, daily_grades)
            return 0, None
        combat_mode = str(b_cfg.get("combat_mode", "auto"))
        raw_max_runs = int(b_cfg.get("max_daily_runs", 0))
        max_runs = raw_max_runs if raw_max_runs > 0 else 0  # 0 = unlimited until daily remaining hits 0!
        start_day = self._current_game_day()
        maint_interval = self._maintenance_interval_sec()
        last_maint_ts = time.time()

        completed = 0
        consecutive_no_room = 0
        filter_fail_rounds = 0
        grade_cursor = 0
        self._verified_daily_grade = None

        while self._current_game_day() == start_day:
            self.nav.check_control()
            if max_runs > 0 and completed >= max_runs:
                break
            due_3v3 = self._should_interrupt_for_mode_3v3()
            if due_3v3 or time.time() - last_maint_ts >= maint_interval:
                if due_3v3:
                    logger.info("[悬赏令] 3V3匹配赛已开放且每日未完成，先暂离去完成3V3避免晚间关闭，完成后再回来继续！")
                else:
                    logger.info("[悬赏令] 每日悬赏持续蹲守满 %d 分钟，先穿插一轮定时任务再继续打满...", int(maint_interval // 60))
                if self._run_periodic_maintenance_and_reenter_bounty(
                    "3V3匹配开放优先完成" if due_3v3 else "每日悬赏蹲守定时穿插",
                    reopen_scroll="daily",
                ):
                    last_maint_ts = time.time()
                    consecutive_no_room = 0
                    filter_fail_rounds = 0
                    self._verified_daily_grade = None
                elif callable(getattr(self.nav, "_timed_maintenance_fn", None)):
                    logger.warning("[悬赏令] 定时穿插后未核验回到悬赏令大厅，中止每日悬赏盲点。")
                    break
                else:
                    last_maint_ts = time.time()

            img = self.nav.capture()
            # Make sure we are on the 每日悬赏 scroll board
            board_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 620, 185), (40, 560, 1265, 718)))
            if not any(k in board_txt for k in ("快捷加入", "创建队伍", "今日奖励剩余次数")):
                if any(k in board_txt for k in ("每日悬赏", "召令悬赏")) or self.nav.vision.has_text(
                    img, ["每日悬赏", "召令悬赏"], roi=(160, 160, 1120, 580)
                ):
                    self._verified_daily_grade = None
                    self.nav.tap(360, 400, wait=3.2)
                    img = self.nav.capture()
                else:
                    break

            rem_before = self._read_daily_remaining(img)
            if rem_before is not None and rem_before <= 0:
                logger.info("[悬赏令] ✓ 今日每日悬赏奖励次数已全部打完 (剩余=0)。")
                return completed, 0

            logger.info("[悬赏令] 每日悬赏剩余 %s 次，尝试「%s」组队(目标=%s)...", rem_before, team_mode, "/".join(daily_grades))
            joined = False
            round_filter_failed = False
            first_room_img: Optional[np.ndarray] = None
            for _ref in range(6):
                self.nav.check_control()
                self._reset_room_ready_state()
                active_grade = daily_grades[grade_cursor % len(daily_grades)]
                if team_mode == "create_room":
                    # Lock the user's checked difficulty via ⚙ before creating own team room!
                    cur_board = self._fast_cap()
                    if not self._ensure_daily_difficulty(active_grade, board_img=cur_board):
                        round_filter_failed = True
                        break
                    cur_board = self._fast_cap()
                    if not self._is_daily_board(cur_board):
                        self._verified_daily_grade = None
                        round_filter_failed = True
                        break
                    if self.nav.tap_text("创建队伍", roi=(740, 600, 1020, 718), wait=0.4, img=cur_board, check_drift=False):
                        first_room_img, _ = self._wait_for_daily_room(timeout=3.5)
                        if first_room_img is not None:
                            self._invite_clan_and_friends_in_room(first_room_img)
                            joined = True
                            break
                    # 建队失败时只重试建队，不转为快捷加入。
                    round_filter_failed = True
                    break

                # Direct ⚙ difficulty lock + 「快捷加入」 (no '+' card clicking needed!):
                # Game's 快捷加入 strictly joins only the difficulty selected in 「选择每日悬赏难度」.
                room_img, q_status = self._try_quick_join_daily(active_grade)
                if q_status == "joined" and room_img is not None:
                    first_room_img = room_img
                    joined = True
                    break
                if q_status in ("filter_failed", "no_btn"):
                    round_filter_failed = True
                    break
                # Rotate across checked daily grades if multiple are selected (e.g. A -> B -> C -> D)
                if len(daily_grades) > 1 and (_ref % 2 == 1):
                    grade_cursor = (grade_cursor + 1) % len(daily_grades)
                # Refresh only while confirmed on the daily board (never tap (1148,174) inside a room!)
                if self._is_daily_board(self._fast_cap()):
                    self.nav.tap(1148, 174, wait=1.0)

            if not joined:
                if round_filter_failed:
                    filter_fail_rounds += 1
                    if filter_fail_rounds >= 3:
                        logger.warning(
                            "[悬赏令] 连续 %d 轮未能核验难度或加入按钮(%s)，中止每日悬赏以防加入错误等级，剩余 %s 次。",
                            filter_fail_rounds, "/".join(daily_grades), rem_before,
                        )
                        return completed, rem_before
                    self.nav.sleep(1.5)
                    continue
                filter_fail_rounds = 0
                consecutive_no_room += 1
                logger.info(
                    "[悬赏令] 快捷加入(%s)暂未匹配到队伍 (第 %d 轮)，稍候继续蹲守直至打满...",
                    "/".join(daily_grades), consecutive_no_room,
                )
                self.nav.sleep(3.5 if consecutive_no_room >= 5 else 1.8)
                continue

            consecutive_no_room = 0
            filter_fail_rounds = 0
            fought = self._wait_and_fight_in_team_room(
                combat_mode, f"每日悬赏({active_grade})", wait_team_sec=60, first_img=first_room_img
            )
            if fought:
                # Thoroughly clear BOTH '恭喜获得(点击空白处关闭)' AND 'A级每日悬赏(确定)' screens until back on 每日悬赏!
                for _clr in range(6):
                    self.nav.sleep(0.9)
                    after_img = self.nav.capture(check_drift=False)
                    after_txt = read_zones_safe(self.nav.vision, after_img, ((60, 15, 1040, 195), (40, 560, 1265, 718)))
                    if any(k in after_txt for k in ("快捷加入", "创建队伍", "今日奖励剩余次数")):
                        break
                    if any(k in after_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续")):
                        self.nav.tap(640, 665, wait=0.8, check_drift=False)
                        continue
                    if self.nav.tap_text(["确定", "返回", "离开队伍"], roi=(200, 500, 1080, 718), wait=1.0, img=after_img, check_drift=False):
                        continue
                    self.nav.tap(640, 675, wait=0.8, check_drift=False)

                after_img = self.nav.capture(check_drift=False)
                rem_after = self._read_daily_remaining(after_img)
                if rem_before is not None and rem_after is not None and rem_after < rem_before:
                    completed += 1
                    logger.info("[悬赏令] ✓ 每日悬赏核验完成！剩余次数 %d -> %d。", rem_before, rem_after)
                else:
                    logger.info("[悬赏令] 本次悬赏结束 (剩余=%s)。", rem_after)
                if (max_runs > 0 and completed >= max_runs) or (rem_after is not None and rem_after <= 0):
                    return completed, rem_after

        final_rem = self._read_daily_remaining(self.nav.capture())
        return completed, final_rem

    @staticmethod
    def _is_call_grade_checked(img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect whether the circular S (878,172) or SS+ (980,172) filter toggle in 召令悬赏 is checked (● vs ○).
        Measured on real 1280x720 screenshot: checked ● = ~267 dark px, unchecked ○ = ~6 dark px.
        """
        patch = img[cy - 9 : cy + 9, cx - 9 : cx + 9]
        if patch.size == 0:
            return False
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        dark_px = int(np.count_nonzero(gray < 110))
        return dark_px >= 90

    def _read_call_remaining_in_scroll(self, img: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """Read '剩余奖励次数: S悬赏: 1 / SS+悬赏: 1' top-left inside 召令悬赏 scroll."""
        txt = self._read_scroll_white_text(img, (75, 145, 580, 202))
        return self.parse_call_counts(txt)

    def _locate_call_filter_circles(self, img: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Locate the S and SS+ circular filter toggles dynamically via OCR of 'S' and 'SS+' labels
        in top-right bar (760..1110, 140..205); falls back to calibrated (878,172)/(980,172) on OCR miss.
        """
        s_xy = (878, 172)
        ss_xy = (980, 172)
        boxes = self.nav.vision.ocr(img, roi=(760, 140, 1110, 205))
        for b in boxes:
            bt = re.sub(r"\s+", "", b.text or "").upper()
            if bt in ("SS+", "SS"):
                ss_xy = (max(780, b.x1 - 24), b.cy)
            elif bt == "S":
                s_xy = (max(780, b.x1 - 24), b.cy)
        return s_xy, ss_xy

    def _set_call_filter(self, want_s: bool, want_ss: bool) -> Tuple[bool, bool]:
        """Toggle the INDEPENDENT S / SS+ checkboxes (dynamically OCR-anchored) to the wanted state and VERIFY."""
        s_on = ss_on = False
        for attempt in range(3):
            cur = self._fast_cap()
            if not self._is_call_scroll_fast(cur):
                self.nav.sleep(0.4)
                continue
            s_xy, ss_xy = self._locate_call_filter_circles(cur)
            s_on = self._is_call_grade_checked(cur, s_xy[0], s_xy[1])
            ss_on = self._is_call_grade_checked(cur, ss_xy[0], ss_xy[1])
            if (s_on, ss_on) == (want_s, want_ss):
                if attempt:
                    logger.info("[召令悬赏] 筛选已核验生效: S=%s, SS+=%s", s_on, ss_on)
                return s_on, ss_on
            logger.info("[召令悬赏] 当前筛选: S=%s, SS+=%s -> 目标 S=%s, SS+=%s", s_on, ss_on, want_s, want_ss)
            if s_on != want_s:
                self.nav.adb.tap(s_xy[0], s_xy[1], jitter=2, delay_after=0.0)
                self.nav.sleep(0.45)
            if ss_on != want_ss:
                self.nav.adb.tap(ss_xy[0], ss_xy[1], jitter=2, delay_after=0.0)
                self.nav.sleep(0.45)
        logger.warning("[召令悬赏] 筛选勾选多次未生效 (S=%s, SS+=%s)，调用方将中止本轮抢队。", s_on, ss_on)
        return s_on, ss_on

    def _is_on_call_bounty_scroll(self, img: np.ndarray) -> bool:
        """Robust check that we are inside the unrolled 召令悬赏 scroll (template first, tight ROI OCR fallback)."""
        if self._is_call_scroll_fast(img):
            return True
        txt = read_zones_safe(
            self.nav.vision, img, ((40, 10, 620, 185), (360, 290, 920, 450), (880, 600, 1270, 718))
        )
        return any(k in txt for k in ("我的召令", "当前没有队伍", "剩余奖励次数"))

    def _clear_call_settlement(self) -> bool:
        """Clear only verified post-bounty rewards/results; unknown OCR is a
        reason to re-read/wait, not to tap old settlement coordinates."""
        for _clr in range(10):
            self.nav.sleep(.8)
            c_img=self.nav.capture(check_drift=False)
            if self._is_on_call_bounty_scroll(c_img):
                return True
            c_txt=read_zones_safe(self.nav.vision,c_img,((240,20,1040,195),(120,560,1265,718))) or ""
            center=self.nav.vision.read_text_concat(c_img,roi=(250,160,1030,640)) or ""
            if GameNavigator.looks_like_payment_request_text(c_txt+center):
                logger.warning("[悬赏结算] 检测到明确付费提示，仅尝试关闭，不点击确认")
                if GameNavigator.looks_like_recharge_shop_text(c_txt+center):
                    self.nav.close_verified_recharge_page(c_img,c_txt+center)
                else:
                    self.nav.tap_text(["取消","关闭","返回"],roi=(260,420,1020,650),wait=.8,img=c_img,exact=True,check_drift=False)
                return False
            if any(k in c_txt for k in ("恭喜获得","领取奖励","点击空白处","点击屏幕继续")):
                # Existing shared popups guard handles free reward overlays,
                # including a reward *of* jade (distinct from paying jade).
                self.nav.dismiss_reward_popups(2)
                continue
            settled_page=self.nav.detect_page(c_img) in ("combat_result","combat_settle")
            bounty_result=bool(re.search(r"(?:[DCBAS]|SS\+?)\s*级.{0,6}悬赏",c_txt)) and any(k in c_txt+center for k in ("完成","战斗","分享","挑战","结算"))
            if settled_page or bounty_result:
                btn=self.nav.vision.find_text(c_img,["确定","返回","离开队伍"],roi=(200,480,1080,718),exact=True)
                if btn is not None:
                    guard=(max(0,btn.x1-50),max(0,btn.y1-25),min(1280,btn.x2+50),min(720,btn.y2+25))
                    if self.nav.vision.is_safe_non_jade_roi(c_img,guard,strict_no_jade=True):
                        self.nav.tap(btn.cx,btn.cy,wait=.9,check_drift=False)
                        continue
                logger.warning("[悬赏结算] 已确认结算页面但免费确认按钮未核验，等待刷新")
        logger.warning("[悬赏结算] 未核验回到召令悬赏页，保留现场待恢复。")
        return False

    @staticmethod
    def _call_slot(px: int, py: int) -> Tuple[int, int]:
        # 用最近的列/行标识卡位，避免同一个加号在 399 和 400 之间抖动时被算成两队。
        return round((px - 400) / 375), round((py - 306) / 190)

    @staticmethod
    def _call_join_notice(text: str) -> str:
        """满员是临时竞争状态；只有明确不可加入的回执才能跳过该队。"""
        text = re.sub(r"\s+", "", text or "")
        if any(k in text for k in ("饭团不足", "需要勾玉", "次数不足", "已达上限", "次数已满")) or GameNavigator.looks_like_payment_request_text(text):
            return "blocked"
        if any(k in text for k in ("已经开始战斗", "已开始战斗", "已经战斗", "已进入战斗", "已开战",
            "队伍已解散", "队伍已经解散", "房主已离开", "队伍不存在", "队伍已结束", "队伍已关闭", "密码错误", "需要密码",
            "条件不符", "不满足", "被踢", "被请离", "被移出", "被请出", "踢离")):
            return "closed"
        if any(k in text for k in ("人数已满", "队伍已满", "满员", "人满", "没有空位")):
            return "full"
        if "失败" not in text and any(k in text for k in ("加入队伍成功", "加入成功", "成功加入", "已加入队伍")):
            return "success"
        return "unknown"

    def _call_join_modal(self, img) -> str:
        """只关闭已读到明确原因且无付费风险的弹窗。"""
        txt = self.nav.vision.read_text_concat(img, roi=(240,180,1040,560)) or ""
        status = self._call_join_notice(txt)
        if GameNavigator.looks_like_recharge_shop_text(txt):
            self.nav.close_verified_recharge_page(img,txt)
            return "blocked"
        if GameNavigator.looks_like_payment_request_text(txt):
            status = "blocked"
        if status not in ("closed", "blocked", "full"):
            return "unknown"
        choices = ["取消", "关闭", "返回"] if status == "blocked" else ["确定", "确认", "我知道了", "关闭", "取消"]
        btn = self.nav.vision.find_text(img, choices, roi=(260,420,1020,640), exact=True)
        if btn is not None:
            guard = (max(0,btn.x1-50),max(0,btn.y1-25),min(1280,btn.x2+50),min(720,btn.y2+25))
            if self.nav.vision.is_safe_non_jade_roi(img,guard,strict_no_jade=True):
                self.nav.tap(btn.cx,btn.cy,wait=.35,check_drift=False)
                logger.info("[召令悬赏] 关闭已核验提示「%s」",txt[:40])
        return status

    def _join_call_room(self, px: int, py: int, label: str, combat_mode: str) -> Tuple[str, bool]:
        """一次请求、逐帧核验，满员/无回执继续抢，开战/解散/踢出换队。

        实机失败文字通常在点击后0.56–0.86s读到。不能在0.30s首个空OCR就退出，
        更不能在成功、黑屏、遮罩、房间/战斗期间补点旧加号。
        """
        self._reset_room_ready_state()
        self.nav.check_control()
        self.nav.adb.tap(px, py, jitter=2, delay_after=0.0)
        t_tap = time.monotonic()
        slot = self._call_slot(px, py)
        logger.debug("[%s] 点击召令加号 (%d, %d)。", label, px, py)
        joining = False
        transition = False
        while time.monotonic() - t_tap < (5.0 if joining or transition else 2.4):
            img = self._fast_cap()
            elapsed = time.monotonic() - t_tap
            if not self._is_call_scroll_fast(img):
                transition = True
                room = self._find_green_ready_button(img) is not None and self._is_in_bounty_team_room(img)
                if not room:
                    notice = self._call_join_modal(img)
                    if notice == "blocked":
                        return "blocked", False
                    if notice in ("closed", "full"):
                        return ("resync" if notice == "closed" else "retry"), False
                    room = self._is_in_bounty_team_room(img)
                if room or self.combat._looks_like_active_combat_hud(img):
                    logger.info("[%s] 已核验组队房间/战斗，停止抢队并准备。", label)
                    fought = self._wait_and_fight_in_team_room(combat_mode, label, wait_team_sec=60, first_img=img)
                    if fought:
                        self._clear_call_settlement()
                    else:
                        logger.info("[%s] 离队或未开战，返回列表继续蹲守。", label)
                    return "entered", fought
                self.nav.sleep(0.08)
                continue
            if joining or transition:
                if transition and not joining and elapsed >= 1.2:
                    return "resync", False
                self.nav.sleep(0.08)
                continue
            if elapsed < 0.42:
                self.nav.sleep(0.04)
                continue
            toast = self.nav.vision.read_text_concat(img, roi=(320,225,960,295)) or ""
            notice = self._call_join_notice(toast)
            # 上一队的浮动提示可能尚未消失，不能把旧回执算到新卡位。
            prior = getattr(self, "_last_call_notice", None)
            stale = (prior is not None and prior[0] != slot and prior[1] == toast and t_tap - prior[2] < 1.5)
            if stale and elapsed < 1.25:
                self.nav.sleep(.08)
                continue
            if stale:
                return "retry", False
            if notice != "unknown":
                self._last_call_notice = (slot, toast, time.monotonic())
            if notice == "success":
                joining = True
                logger.info("[%s] 加入成功，等待房间打开。", label)
            elif notice == "blocked":
                logger.warning("[%s] 「%s」，停止抢队并保留待核验状态。",label,toast[:40])
                return "blocked", False
            elif notice == "closed":
                logger.info("[%s] 「%s」，停止点本队，继续找队。", label, toast[:32])
                return "closed", False
            elif notice == "full":
                logger.info("[%s] 队伍暂满，继续尝试仍有加号的队伍。", label)
                return "retry", False
            elif elapsed >= 1.10:
                logger.debug("[%s] 未收到明确回执，重新定位加号继续尝试。", label)
                return "retry", False
            self.nav.sleep(.08)
        logger.info("[%s] 切页后未核验进房，重新检查召令列表。", label)
        return "resync", False

    @classmethod
    def _call_retry_order(cls, points, last_slot):
        """循环尝试所有仍可加入的房间，只有一队时继续点同一加号。"""
        points = list(points)
        for i, pt in enumerate(points):
            if cls._call_slot(*pt) == last_slot:
                return points[i+1:] + points[:i+1]
        return points

    def _wait_call_scroll_unrolled(self, timeout: float = 6.0) -> None:
        """Wait until BOTH bottom-right '我的召令悬赏' AND right-side '刷新/秒' are rendered (scroll fully unrolled)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            img = self._fast_cap()
            if self._is_call_scroll_fast(img):
                if self._is_call_refresh_ready(img) or self.nav.vision.has_text(
                    img, ["刷新", "秒"], roi=(1065, 145, 1230, 205)
                ):
                    self.nav.sleep(0.3)
                    return
            self.nav.sleep(0.15)

    @staticmethod
    def _detect_card_star_count(img: np.ndarray, px: int, py: int, vision=None) -> Optional[int]:
        """Estimate the 1..6 star count on an SS+ bounty card left of its '+' button at (px, py).
        Uses fast (<2ms) HSV bright gold/orange star-shape cluster detection across the card body,
        plus optional OCR check for explicit 'X星'. Returns 1..6 or None if undetermined.
        """
        h, w = img.shape[:2]
        x1 = max(0, px - 330)
        y1 = max(0, py - 95)
        x2 = max(x1 + 40, px - 42)
        y2 = min(h, py + 72)

        if vision is not None:
            txt = vision.read_text_concat(img, roi=(x1, y1, x2, y2))
            m = re.search(r"([1-6])\s*星", txt)
            if m:
                return int(m.group(1))
            star_glyphs = txt.count("★") + txt.count("☆")
            if 1 <= star_glyphs <= 6:
                return star_glyphs

        # Visual star row detector: SS+ cards display 1..6 small bright yellow/gold/orange stars horizontally
        patch = img[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # Bright gold/orange-yellow stars (distinct from muted beige parchment S < 95)
        star_mask = (
            (hsv[:, :, 0] >= 10)
            & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 135)
            & (hsv[:, :, 2] >= 190)
        ).astype(np.uint8)
        num, _labels, stats, centroids = cv2.connectedComponentsWithStats(star_mask, connectivity=8)
        star_pts: List[Tuple[int, int]] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if not (45 <= area <= 520 and 10 <= bw <= 32 and 10 <= bh <= 32):
                continue
            aspect = bw / max(1, bh)
            if not (0.65 <= aspect <= 1.50):
                continue
            star_pts.append((int(round(centroids[i][0])), int(round(centroids[i][1]))))

        if not star_pts:
            return None
        # Group into horizontal rows (within 14px in Y) and pick the widest row of 1..6 stars
        rows: List[List[Tuple[int, int]]] = []
        for cx, cy in sorted(star_pts, key=lambda p: p[1]):
            placed = False
            for r in rows:
                if abs(cy - r[0][1]) <= 14:
                    r.append((cx, cy))
                    placed = True
                    break
            if not placed:
                rows.append([(cx, cy)])
        # Filter each row by plausible horizontal star spacing (12..46px between adjacent stars)
        best_count = 0
        for r in rows:
            r.sort(key=lambda p: p[0])
            dedup = [r[0]]
            for pt in r[1:]:
                if pt[0] - dedup[-1][0] >= 12:
                    dedup.append(pt)
            if 1 <= len(dedup) <= 6 and len(dedup) > best_count:
                # For multi-star rows, verify stars are reasonably close together (not random icons far apart)
                if len(dedup) == 1 or all(dedup[j][0] - dedup[j - 1][0] <= 48 for j in range(1, len(dedup))):
                    best_count = len(dedup)
        return best_count if 1 <= best_count <= 6 else None

    @staticmethod
    def _get_allowed_ss_stars(b_cfg: dict) -> set[int]:
        # SS+ 星级只读 min/max（删 ss_plus_allowed_stars 双源）
        try:
            lo = max(1, min(6, int(b_cfg.get("ss_plus_min_star", 1))))
        except (TypeError, ValueError):
            lo = 1
        try:
            hi = min(6, int(b_cfg.get("ss_plus_max_star", 5)))  # min>max = 不打SS+
        except (TypeError, ValueError):
            hi = max(lo, 5)
        return set(range(lo, hi + 1))

    def _try_snatch_call_bounty(
        self,
        b_cfg: dict,
        override_grades: Optional[List[str]] = None,
        timeout_sec_override: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """召令悬赏 (S=每日1次 / SS+=每周1次): refresh on the EXACT frame '刷新' lights up (5s CD), scan every raw
        frame (~0.27s) for the gold '+', filter SS+ by 1~6 stars when configured, tap immediately, Ready once
        (never cancel), auto-fight, and verify remaining count.
        Returns (all_wanted_done, summary_msg).
        """
        raw_grades = override_grades if override_grades is not None else b_cfg.get("target_grades", ["A", "S", "SS+"])
        target_grades = [str(g).upper() for g in raw_grades]
        want_s_cfg = "S" in target_grades
        allowed_stars = self._get_allowed_ss_stars(b_cfg)
        want_ss_cfg = ("SS+" in target_grades) and bool(allowed_stars)
        if not (want_s_cfg or want_ss_cfg):
            return True, ""

        need_star_filter = want_ss_cfg and allowed_stars != {1, 2, 3, 4, 5, 6}
        star_desc = ",".join(f"{s}星" for s in sorted(allowed_stars)) if need_star_filter else "1~6星全选"

        hall = self.nav.capture()
        _, rem_s, rem_ss = self.read_hall_remaining_counts(hall, self.nav.vision)

        # Only skip entering 召令悬赏 when OCR CONFIRMED 0 for every wanted grade!
        if ((not want_s_cfg) or rem_s == 0) and ((not want_ss_cfg) or rem_ss == 0):
            if want_ss_cfg and not want_s_cfg:
                return True, f"每周SS+悬赏已完成(剩余0)，无需蹲守"
            if want_s_cfg and not want_ss_cfg:
                return True, f"每日S召令今日已清(剩余0，SS+剩余:{rem_ss if rem_ss is not None else '?'})"
            return True, f"召令悬赏今日已清(S:{rem_s or 0}/SS+:{rem_ss or 0})"

        hunt_budget_sec = max(
            0,
            int(timeout_sec_override if timeout_sec_override is not None else b_cfg.get("call_bounty_timeout_sec", 0)),
        )
        maint_interval = self._maintenance_interval_sec()
        start_day = self._current_game_day()
        budget_desc = f"限时 {hunt_budget_sec}s" if hunt_budget_sec > 0 else f"不限时直至打满(每{int(maint_interval // 60)}分穿插定时任务)"
        logger.info(
            "[召令悬赏] 检测到剩余额度 (S=%s, SS+=%s)，进入召令悬赏 5秒卡点刷新 + 秒点「+」抢队 (目标=%s, SS+星级=%s, 策略=%s)...",
            rem_s,
            rem_ss,
            "/".join(g for g, ok in (("S", want_s_cfg), ("SS+", want_ss_cfg)) if ok),
            star_desc,
            budget_desc,
        )
        self.nav.tap(920, 400, wait=0.4)
        self._wait_call_scroll_unrolled(timeout=6.0)

        combat_mode = str(b_cfg.get("combat_mode", "auto"))
        hunt_start = time.time()
        last_maint_ts = time.time()
        maint_passes = 0
        snatched = 0
        refreshes = 0
        refreshes_since_sync = 0
        last_refresh_ts = 0.0
        need_sync = True
        just_fought = False
        misses = 0
        label = "召令悬赏"
        cur_only_ss = False
        skipped_star_cards = 0
        # 仅跳过已开战、已解散、明确不符合条件或星级不匹配的卡位。满员时留在列表继续抢。
        dead_slots: set = set()
        last_retry_slot = None
        filter_failed: Optional[Tuple[bool, bool, bool, bool]] = None

        while (hunt_budget_sec <= 0 or (time.time() - hunt_start < hunt_budget_sec)) and self._current_game_day() == start_day:
            self.nav.check_control()
            # Periodically step out during long-running / unlimited camping to run enabled timed tasks, then resume!
            wudao_win = self._should_interrupt_for_wudao_guess()
            due_3v3 = (not wudao_win) and self._should_interrupt_for_mode_3v3()
            if wudao_win or due_3v3 or time.time() - last_maint_ts >= maint_interval:
                if wudao_win:
                    logger.info("[%s] 武道大会竞猜窗口「%s」已开启，立即暂离去跟风投票/领奖后再回来继续蹲！", label, wudao_win)
                elif due_3v3:
                    logger.info("[%s] 3V3匹配赛已开放且每日未完成，立即暂离去打完3V3避免晚间关闭后再回来继续蹲！", label)
                else:
                    logger.info(
                        "[%s] 已持续蹲守 %d 分钟 (累计刷新 %d 次)，暂离穿插一轮定时任务后再回来继续蹲！",
                        label,
                        int((time.time() - last_maint_ts) // 60),
                        refreshes,
                    )
                if self._run_periodic_maintenance_and_reenter_bounty(
                    f"武道大会竞猜({wudao_win})" if wudao_win else ("3V3匹配开放优先完成" if due_3v3 else f"{label}定时穿插巡检"),
                    reopen_scroll="call",
                ):
                    maint_passes += 1
                    last_maint_ts = time.time()
                    need_sync = True
                    dead_slots.clear()
                    misses = 0
                    continue
                logger.warning("[%s] 定时穿插后未能回到悬赏令召令卷轴，停止本轮蹲守。", label)
                break

            img = self._fast_cap()

            if self._is_call_scroll_fast(img):
                misses = 0
                # 1. A room is visible -> skip dead slots already tried since last refresh, check SS+ star filter & tap '+'!
                if not need_sync:
                    pts = self._find_bounty_join_plus_buttons(img)
                    if pts:
                        chosen_pt: Optional[Tuple[int, int]] = None
                        for px, py in self._call_retry_order(pts, last_retry_slot):
                            slot_key = self._call_slot(px, py)
                            if slot_key in dead_slots:
                                continue
                            if cur_only_ss and need_star_filter:
                                self.nav.save_shot(img, "call_ss_plus_card")
                                stars = self._detect_card_star_count(img, px, py, vision=self.nav.vision)
                                if stars is None:
                                    # Unknown star count must not pass the filter.
                                    skipped_star_cards += 1
                                    dead_slots.add(slot_key)
                                    logger.info("[%s] SS+卡片星级未识别 (%d, %d)，跳过该卡不放行。", label, px, py)
                                    continue
                                if stars not in allowed_stars:
                                    skipped_star_cards += 1
                                    dead_slots.add(slot_key)
                                    logger.info(
                                        "[%s] 检测到 %d星 SS+悬赏 (%d, %d)，不在勾选星级 [%s] 内，跳过！",
                                        label,
                                        stars,
                                        px,
                                        py,
                                        star_desc,
                                    )
                                    continue
                                if stars is not None:
                                    logger.info("[%s] 命中目标 %d星 SS+悬赏 (%d, %d)！", label, stars, px, py)
                            chosen_pt = (px, py)
                            break

                        if chosen_pt is not None:
                            battle_label = card_label(label, img, *chosen_pt)
                            status, fought = self._join_call_room(*chosen_pt, battle_label, combat_mode)
                            if fought:
                                snatched += 1
                                just_fought = True
                                hunt_start = time.time()
                            if status == "blocked":
                                break
                            last_retry_slot = self._call_slot(*chosen_pt) if status == "retry" else None
                            if status in ("entered", "resync"):
                                need_sync = True
                                dead_slots.clear()
                                if status == "entered" and not fought:
                                    # 被踢或队伍解散后不要立刻反复进原房；刷新后可重新识别新房。
                                    dead_slots.add(self._call_slot(*chosen_pt))
                            elif status == "closed":
                                dead_slots.add(self._call_slot(*chosen_pt))
                            continue

                # 2. Sync pass: read remaining quota + set checkboxes (entry / after a fight / every ~50s)
                if need_sync or refreshes_since_sync >= 10:
                    rs_now, rss_now = self._read_call_remaining_in_scroll(img)
                    # Anti-misread: a changed value must be confirmed on a 2nd frame, and counts never INCREASE mid-hunt
                    if (rs_now is not None and rs_now != rem_s) or (rss_now is not None and rss_now != rem_ss):
                        self.nav.sleep(0.3)
                        rs2, rss2 = self._read_call_remaining_in_scroll(self._fast_cap())
                        rs_now = rs_now if rs_now == rs2 else None
                        rss_now = rss_now if rss_now == rss2 else None
                    # Safety net right after combat: if scroll OCR STILL failed to read a wanted grade (None),
                    # back out once to Bounty Hall to read the larger, crisp Hall digits so we NEVER camp at 0!
                    if just_fought and ((want_s_cfg and rs_now is None) or (want_ss_cfg and rss_now is None)):
                        logger.info(
                            "[召令悬赏] 战后卷轴次数读数不完整 (S=%s, SS+=%s)，退回大厅二次核验避免0次继续蹲守...",
                            rs_now,
                            rss_now,
                        )
                        hall_chk = None
                        for _back_try in range(3):
                            self.nav.tap(60, 52, wait=1.5, check_drift=False)
                            cand_h = self.nav.capture(check_drift=False)
                            if self._is_bounty_hall(cand_h):
                                hall_chk = cand_h
                                break
                        if hall_chk is not None:
                            _, h_s, h_ss = self.read_hall_remaining_counts(hall_chk, self.nav.vision)
                            if h_s is not None:
                                rs_now = h_s
                            if h_ss is not None:
                                rss_now = h_ss
                            logger.info("[召令悬赏] 战后大厅二次核验剩余次数: S=%s, SS+=%s", rs_now, rss_now)
                            need_s_h = want_s_cfg and (rs_now is None or rs_now > 0)
                            need_ss_h = want_ss_cfg and (rss_now is None or rss_now > 0)
                            if rs_now is not None and (rem_s is None or rs_now <= rem_s):
                                rem_s = rs_now
                            if rss_now is not None and (rem_ss is None or rss_now <= rem_ss):
                                rem_ss = rss_now
                            just_fought = False
                            if not (need_s_h or need_ss_h):
                                logger.info("[召令悬赏] 目标额度已全部打完！(S=%s, SS+=%s)", rem_s, rem_ss)
                                break
                            # Still have remaining quota -> re-unroll 召令悬赏 scroll and verify before filtering!
                            self.nav.tap(920, 400, wait=0.4)
                            self._wait_call_scroll_unrolled(timeout=6.0)
                            need_sync = True
                            continue
                        # If we exited the scroll onto Hall/unknown without reading Hall, skip filter on wrong page!
                        chk_after_b = self.nav.capture(check_drift=False)
                        if not self._is_call_scroll_fast(chk_after_b):
                            need_sync = True
                            continue
                    if rs_now is not None and (rem_s is None or rs_now <= rem_s):
                        rem_s = rs_now
                    if rss_now is not None and (rem_ss is None or rss_now <= rem_ss):
                        rem_ss = rss_now
                    if just_fought:
                        logger.info("[召令悬赏] 战后核验剩余次数: S=%s, SS+=%s", rem_s, rem_ss)
                        just_fought = False
                    eff_s = rem_s if rem_s is not None else (1 if want_s_cfg else 0)
                    eff_ss = rem_ss if rem_ss is not None else (1 if want_ss_cfg else 0)
                    need_s = want_s_cfg and eff_s > 0
                    need_ss = want_ss_cfg and eff_ss > 0
                    if not (need_s or need_ss):
                        logger.info("[召令悬赏] 目标额度已全部打完！(S=%d, SS+=%d)", eff_s, eff_ss)
                        break
                    # When SS+ star filtering is active AND both S & SS+ are needed, clear S first with SS+ unchecked
                    # so 6★ SS+ cards cannot sneak past while S is also shown; once S reaches 0, switches to SS+-only + star filter.
                    filter_s = need_s
                    filter_ss = need_ss and not (need_s and need_star_filter)
                    got_filter = self._set_call_filter(filter_s, filter_ss)
                    if got_filter != (filter_s, filter_ss):
                        # Wrong grade filter = could snatch an unwanted grade.
                        logger.warning(
                            "[召令悬赏] 筛选与目标不一致 (实际S=%s,SS+=%s, 目标S=%s,SS+=%s)，中止本轮抢队。",
                            got_filter[0], got_filter[1], filter_s, filter_ss)
                        filter_failed = (got_filter[0], got_filter[1], filter_s, filter_ss)
                        break
                    cur_only_ss = filter_ss and not filter_s
                    label = f"召令悬赏({'/'.join(g for g, ok in (('S', filter_s), ('SS+', filter_ss)) if ok)})"
                    need_sync = False
                    refreshes_since_sync = 0
                    continue

                # 3. Exact 5s frame-locked refresh: tap (1148, 174) on the VERY FRAME '刷新' appears (<1ms template)!
                now = time.time()
                if self._is_call_refresh_ready(img) and now - last_refresh_ts >= 1.2:
                    self.nav.check_control()
                    self.nav.adb.tap(1148, 174, jitter=2, delay_after=0.0)
                    last_refresh_ts = now
                    refreshes += 1
                    refreshes_since_sync += 1
                    dead_slots.clear()  # Fresh scroll loaded -> allow snatching any newly spawned cards!
                    last_retry_slot = None
                continue  # no sleep: each RAW capture already takes ~0.27s

            # ---- Not on the 召令 board ----
            misses += 1
            if misses == 1:
                continue  # transient animation / toast
            if self._find_green_ready_button(img) is None:
                notice = self._call_join_modal(img)
                if notice == "blocked":
                    break
                if notice in ("closed", "full"):
                    need_sync = True
                    dead_slots.clear()
                    self.nav.sleep(.25)
                    continue
            if self._is_in_bounty_team_room(img) or self._find_green_ready_button(img) is not None:
                self._reset_room_ready_state()
                fought = self._wait_and_fight_in_team_room(combat_mode, label, wait_team_sec=60, first_img=img)
                if fought:
                    snatched += 1
                    just_fought = True
                    self._clear_call_settlement()
                    hunt_start = time.time()
                need_sync = True
                misses = 0
                continue
            if self.nav.vision.has_text(img, ["每日悬赏", "召令悬赏"], roi=(150, 380, 1100, 620)):
                self.nav.tap(920, 400, wait=0.4)  # back on 悬赏令 hall -> re-open 召令悬赏
                self._wait_call_scroll_unrolled(timeout=6.0)
                need_sync = True
                misses = 0
                continue
            if misses >= 4:
                self.nav.capture(check_drift=False)  # lets the global popup handler clear invites/rewards
            if misses >= 8:
                logger.warning("[召令悬赏] 多次未检测到召令列表界面，退出抢队循环。")
                break
            self.nav.sleep(0.3)

        logger.info("[召令悬赏] 本轮共刷新 %d 次，参与 %d 场 (星级跳过 %d 次)。", refreshes, snatched, skipped_star_cards)
        if self._is_call_scroll_fast(self._fast_cap()):
            self.nav.tap(60, 52, wait=1.4)
        if filter_failed is not None:
            gs, gss, ws, wss = filter_failed
            return False, (f"召令悬赏筛选未生效(实际S={gs},SS+={gss},目标S={ws},SS+={wss})，"
                           f"已中止本轮抢队(参与{snatched}次，未核验)")
        # A wanted grade whose remaining count was never read (None) is
        # unverified — it must not be reported as 已打完/剩余0.
        s_done = (not want_s_cfg) or (rem_s is not None and rem_s <= 0)
        ss_done = (not want_ss_cfg) or (rem_ss is not None and rem_ss <= 0)
        all_done = s_done and ss_done
        disp_s = rem_s if rem_s is not None else "未核验"
        disp_ss = rem_ss if rem_ss is not None else "未核验"
        if want_ss_cfg and not want_s_cfg:
            if all_done:
                return True, f"SS+专蹲完成(参与{snatched}次, 星级={star_desc}, 剩余SS+:0)"
            return False, f"SS+专蹲未打满(刷新{refreshes}次, 星级={star_desc}, 仍剩SS+:{disp_ss})"
        if all_done:
            return True, f"召令悬赏已全部打完(参与{snatched}次, 剩余S:{disp_s}/SS+:{disp_ss})"
        return False, f"召令悬赏未抢满(已打{snatched}次, 仍剩S:{disp_s}/SS+:{disp_ss})"

    def _helper_call_snatch_pass(
        self,
        want_s: bool,
        want_ss: bool,
        allowed_stars: set[int],
        combat_mode: str,
        max_refreshes: int = 4,
    ) -> int:
        """Run one S / SS+ call-bounty helper pass on the currently open 召令悬赏 scroll (ignores 0 remaining count!)."""
        # Enforce SS+ star filter strictly even when both S and SS+ are enabled by splitting into S-only + SS+-only sub-passes!
        if want_s and want_ss and allowed_stars != {1, 2, 3, 4, 5, 6}:
            half_s = max(1, max_refreshes // 2)
            half_ss = max(1, max_refreshes - half_s)
            h_s = self._helper_call_snatch_pass(True, False, allowed_stars, combat_mode, max_refreshes=half_s)
            if h_s > 0:
                return h_s
            return self._helper_call_snatch_pass(False, True, allowed_stars, combat_mode, max_refreshes=half_ss)
        need_star_filter = want_ss and (not want_s) and allowed_stars != {1, 2, 3, 4, 5, 6}
        lbl = f"帮打召令({'/'.join(g for g, ok in (('S', want_s), ('SS+', want_ss)) if ok)})"
        got_filter = self._set_call_filter(want_s, want_ss)
        if got_filter != (want_s, want_ss):
            logger.warning(
                "[%s] 筛选与目标不一致 (实际S=%s,SS+=%s, 目标S=%s,SS+=%s)，中止本轮抢队。",
                lbl, got_filter[0], got_filter[1], want_s, want_ss)
            self.nav.sleep(2.0)
            return 0
        helped_now = 0
        refreshes = 0
        last_refresh_ts = 0.0
        dead_slots: set = set()
        last_retry_slot = None
        start_day = self._current_game_day()
        maintenance_due = time.monotonic() + self._maintenance_interval_sec()
        while (refreshes < max_refreshes and time.monotonic() < maintenance_due
               and self._current_game_day() == start_day):
            self.nav.check_control()
            s_img = self._fast_cap()
            if not self._is_call_scroll_fast(s_img):
                break
            pts = self._find_bounty_join_plus_buttons(s_img)
            chosen_pt: Optional[Tuple[int, int]] = None
            for px, py in self._call_retry_order(pts, last_retry_slot):
                sk = self._call_slot(px, py)
                if sk in dead_slots:
                    continue
                if need_star_filter:
                    stars = self._detect_card_star_count(s_img, px, py, vision=self.nav.vision)
                    if stars is None:
                        # Unknown star count must not pass the filter.
                        dead_slots.add(sk)
                        logger.info("[%s] SS+卡片星级未识别 (%d, %d)，跳过该卡不放行。", lbl, px, py)
                        continue
                    if stars not in allowed_stars:
                        dead_slots.add(sk)
                        continue
                chosen_pt = (px, py)
                break
            if chosen_pt is not None:
                battle_label = card_label(lbl, s_img, *chosen_pt)
                status, fought = self._join_call_room(*chosen_pt, battle_label, combat_mode)
                if fought:
                    return helped_now + 1  # _join_call_room 已清理结算
                if status == "blocked":
                    break
                last_retry_slot = self._call_slot(*chosen_pt) if status == "retry" else None
                if status in ("entered", "resync"):
                    dead_slots.clear()
                    if status == "entered":
                        dead_slots.add(self._call_slot(*chosen_pt))
                    if self._set_call_filter(want_s, want_ss) != (want_s, want_ss):
                        break
                elif status == "closed":
                    dead_slots.add(self._call_slot(*chosen_pt))
                continue
            now = time.time()
            if self._is_call_refresh_ready(s_img) and now - last_refresh_ts >= 1.2:
                self.nav.check_control()
                self.nav.adb.tap(1148, 174, jitter=2, delay_after=0.0)
                last_refresh_ts = now
                refreshes += 1
                dead_slots.clear()
                last_retry_slot = None
        return helped_now

    def _run_helper_bounties(self, b_cfg: dict) -> int:
        """Tail-stage 悬赏帮打工具人: infinitely (or up to helper_max_runs if >0) helps clear ANY custom subset of
        D / C / B / A / S / SS+ bounties, stepping out every daemon_poll_minutes to run enabled timed tasks,
        until manual Stop or 05:05 daily reset!
        """
        helper_grades = self.parse_helper_grades(b_cfg)
        if not helper_grades:
            return 0
        daily_help = [g for g in self.DAILY_DIFFICULTY_PRIORITY if g in helper_grades]
        want_help_s = "S" in helper_grades
        want_help_ss = "SS+" in helper_grades
        want_call_help = want_help_s or want_help_ss
        allowed_stars = self._get_allowed_ss_stars(b_cfg)
        raw_max = int(b_cfg.get("helper_max_runs", 0))
        max_help = raw_max if raw_max > 0 else 0  # 0 = infinite until Stop or daily reset!
        combat_mode = str(b_cfg.get("combat_mode", "auto"))
        relay_slot = int(b_cfg.get("relay_slot", 1))
        maint_interval = self._maintenance_interval_sec()
        start_day = self._current_game_day()
        last_maint_ts = time.time()
        helped = 0
        mode_tag = "/".join(helper_grades)
        logger.info(
            "[悬赏帮打工具人] 启动无限帮打「%s」(%s，每 %d 分钟穿插定时任务)...",
            mode_tag,
            f"上限{max_help}场" if max_help > 0 else "无上限直至停止或次日重置",
            int(maint_interval // 60),
        )

        # Case 1: Pure S / SS+ call-bounty helper (no D/C/B/A checked) -> stay directly on 召令悬赏 scroll!
        if want_call_help and not daily_help:
            self.nav.tap(920, 400, wait=0.4)
            self._wait_call_scroll_unrolled(timeout=6.0)
            board_misses = 0
            while self._current_game_day() == start_day:
                self.nav.check_control()
                if max_help > 0 and helped >= max_help:
                    break
                wudao_win = self._should_interrupt_for_wudao_guess()
                due_3v3 = (not wudao_win) and self._should_interrupt_for_mode_3v3()
                if wudao_win or due_3v3 or time.time() - last_maint_ts >= maint_interval:
                    if self._run_periodic_maintenance_and_reenter_bounty(
                        f"武道大会竞猜({wudao_win})" if wudao_win else ("3V3匹配开放优先完成" if due_3v3 else "悬赏帮打定时穿插巡检"),
                        reopen_scroll="call",
                    ):
                        last_maint_ts = time.time()
                        board_misses = 0
                    elif callable(getattr(self.nav, "_timed_maintenance_fn", None)):
                        logger.warning("[悬赏帮打] 定时穿插后未核验回到悬赏令大厅，中止帮打盲点。")
                        break
                    else:
                        last_maint_ts = time.time()
                cur_chk = self._fast_cap()
                if not self._is_call_scroll_fast(cur_chk):
                    if self.nav.vision.has_text(cur_chk, ["每日悬赏", "召令悬赏"], roi=(150, 380, 1100, 620)):
                        self.nav.tap(920, 400, wait=0.4)
                        self._wait_call_scroll_unrolled(timeout=5.0)
                    else:
                        self.nav.capture(check_drift=False)
                        if self._enter_bounty_hall() is not None:
                            self.nav.tap(920, 400, wait=0.4)
                            self._wait_call_scroll_unrolled(timeout=5.0)
                    if not self._is_call_scroll_fast(self._fast_cap()):
                        board_misses += 1
                        if board_misses >= 3:
                            logger.warning("[悬赏帮打] 连续多次未核验到召令悬赏列表，中止帮打循环防盲点。")
                            break
                        self.nav.sleep(1.5)
                        continue
                board_misses = 0
                helped += self._helper_call_snatch_pass(
                    want_help_s, want_help_ss, allowed_stars, combat_mode, max_refreshes=8
                )
            if self._is_call_scroll_fast(self._fast_cap()):
                self.nav.tap(60, 52, wait=1.3)
            return helped

        # Case 2: Daily grades checked (D/C/B/A), optionally mixed with S / SS+ call passes!
        self.nav.tap(360, 400, wait=2.6)
        rounds_since_call = 0
        board_misses = 0
        help_grade_cursor = 0
        filter_fail_rounds = 0
        self._verified_daily_grade = None
        while self._current_game_day() == start_day:
            self.nav.check_control()
            if max_help > 0 and helped >= max_help:
                break
            wudao_win = self._should_interrupt_for_wudao_guess()
            due_3v3 = (not wudao_win) and self._should_interrupt_for_mode_3v3()
            if wudao_win or due_3v3 or time.time() - last_maint_ts >= maint_interval:
                if self._run_periodic_maintenance_and_reenter_bounty(
                    f"武道大会竞猜({wudao_win})" if wudao_win else ("3V3匹配开放优先完成" if due_3v3 else "悬赏帮打定时穿插巡检"),
                    reopen_scroll="daily",
                ):
                    last_maint_ts = time.time()
                    board_misses = 0
                    self._verified_daily_grade = None
                elif callable(getattr(self.nav, "_timed_maintenance_fn", None)):
                    logger.warning("[悬赏帮打] 定时穿插后未核验回到悬赏令大厅，中止帮打盲点。")
                    break
                else:
                    last_maint_ts = time.time()

            # Ensure we are genuinely on 每日悬赏 board before tapping Quick Join / Refresh!
            pre_img = self._fast_cap()
            if not self._is_daily_board(pre_img) and not self._is_daily_difficulty_modal(pre_img):
                self._verified_daily_grade = None
                if self.nav.vision.has_text(pre_img, ["每日悬赏", "召令悬赏"], roi=(150, 380, 1100, 620)):
                    self.nav.tap(360, 400, wait=2.4)
                else:
                    self.nav.capture(check_drift=False)
                    if self._enter_bounty_hall() is not None:
                        self.nav.tap(360, 400, wait=2.4)
                if not self._is_daily_board(self._fast_cap()):
                    board_misses += 1
                    if board_misses >= 3:
                        logger.warning("[悬赏帮打] 连续多次未核验到每日悬赏列表，中止帮打循环防盲点。")
                        break
                    self.nav.sleep(1.5)
                    continue
            board_misses = 0

            # Mixed mode (daily + S/SS+): periodically peek 召令悬赏 scroll every 2 daily rounds
            if want_call_help and rounds_since_call >= 2:
                rounds_since_call = 0
                if self._is_daily_board(self._fast_cap()):
                    self.nav.tap(60, 52, wait=1.3)
                hall_chk = self._fast_cap()
                if self.nav.vision.has_text(hall_chk, ["每日悬赏", "召令悬赏"], roi=(150, 380, 1100, 620)):
                    self.nav.tap(920, 400, wait=0.4)
                    self._wait_call_scroll_unrolled(timeout=5.0)
                    helped += self._helper_call_snatch_pass(
                        want_help_s, want_help_ss, allowed_stars, combat_mode, max_refreshes=4
                    )
                    if self._is_call_scroll_fast(self._fast_cap()):
                        self.nav.tap(60, 52, wait=1.3)
                    self.nav.tap(360, 400, wait=2.4)
                    self._verified_daily_grade = None
                continue

            joined_img = None
            for _ref in range(6):
                self.nav.check_control()
                self._reset_room_ready_state()
                cur_help_grade = daily_help[help_grade_cursor % len(daily_help)]
                room_img, q_status = self._try_quick_join_daily(cur_help_grade)
                if q_status == "joined" and room_img is not None:
                    joined_img = room_img
                    break
                if q_status in ("filter_failed", "no_btn"):
                    break
                if len(daily_help) > 1 and (_ref % 2 == 1):
                    help_grade_cursor = (help_grade_cursor + 1) % len(daily_help)
                if self._is_daily_board(self._fast_cap()):
                    self.nav.tap(1148, 174, wait=1.0)
            if q_status in ("filter_failed", "no_btn"):
                filter_fail_rounds += 1
                if filter_fail_rounds >= 3:
                    logger.warning("[悬赏帮打] 连续三轮未能核验每日悬赏难度或加入按钮，停止帮打。")
                    break
                self.nav.sleep(1.5)
                continue
            filter_fail_rounds = 0
            rounds_since_call += 1
            if joined_img is None:
                self.nav.sleep(3.0)
                continue
            fought = self._wait_and_fight_in_team_room(
                combat_mode, f"悬赏帮打({mode_tag})第{helped + 1}场", wait_team_sec=60, first_img=joined_img, relay_slot=relay_slot
            )
            if fought:
                helped += 1
                for _clr in range(6):
                    self.nav.sleep(0.85)
                    after_img = self.nav.capture(check_drift=False)
                    if self._is_daily_board(after_img):
                        break
                    after_txt = read_zones_safe(self.nav.vision, after_img, ((240, 20, 1040, 195), (120, 560, 1265, 718)))
                    if any(k in after_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续")):
                        self.nav.tap(640, 665, wait=0.7, check_drift=False)
                        continue
                    if self.nav.tap_text(["确定", "返回", "离开队伍"], roi=(200, 500, 1080, 718), wait=0.9, img=after_img, check_drift=False):
                        continue
                    self.nav.tap(640, 675, wait=0.7, check_drift=False)
        return helped

    @staticmethod
    def _is_ordinary_s_card_text(text: str) -> bool:
        """True ONLY for ordinary S级悬赏令 card titles. SS级/SS+级/A级 etc.
        must never be touched — 'SS级悬赏令' contains 'S级悬赏令' as a
        substring, so a naive substring search would mis-tap an SS card
        (user rule 2026-12-17: only own ordinary S scrolls may be cleared,
        and only when 清理自己获得的普通S悬赏 is checked)."""
        t = "".join((text or "").split()).upper()
        return t.startswith("S级悬赏令") and not t.startswith("SS")

    def _find_ordinary_s_card(self, img):
        for box in self.nav.vision.find_all_text(img, ["级悬赏令"], roi=(60, 140, 1240, 640)):
            if self._is_ordinary_s_card_text(box.text):
                return box
        return None

    def _card_region_has_ss(self, img, card_box) -> bool:
        """Second check before tapping an own-S card: re-read the card
        region around the title; any SS/SS+ feature means the title OCR
        may have dropped an S — skip that card, never touch SS scrolls."""
        roi = (max(0, card_box.x1 - 120), max(0, card_box.y1 - 30),
               min(1280, card_box.x2 + 180), min(720, card_box.y2 + 220))
        txt = "".join(self.nav.vision.read_text_concat(img, roi=roi).split()).upper()
        return bool(re.search(r"SS\+?级|SS\+悬赏|SS\+", txt))

    def _own_s_card_tap_xy(self, img, card_box) -> Tuple[int, int]:
        """Tap point on the card body, kept clear of the 寻找队伍 button
        area (that button goes to other people's teams, never tap it)."""
        tap_x = card_box.cx
        tap_y = min(560, card_box.cy + 190)
        btn = self.nav.vision.find_text(img, ["寻找队伍"], roi=(60, 140, 1240, 718))
        if btn and btn.x1 - 40 <= tap_x <= btn.x2 + 40 and tap_y >= btn.y1 - 40:
            tap_y = max(card_box.cy + 40, btn.y1 - 80)
        return tap_x, tap_y

    def _own_s_inventory(self, img):
        """Return visible safe ordinary-S cards only on verified own-scroll
        inventory, or None when OCR/page identity is unresolved. An empty
        list must be supported by other grade cards or an explicit empty
        inventory message, not by absence of OCR text alone."""
        title = self.nav.vision.read_text_concat(img,roi=(50,5,900,140)) or ""
        text = self.nav.vision.read_text_concat(img,roi=(60,60,1240,700)) or ""
        boxes = self.nav.vision.find_all_text(img,["级悬赏令"],roi=(60,140,1240,640))
        own_page = "我的召令" in title or ("寻找队伍" in text and bool(boxes))
        empty = any(k in text for k in ("还未获得", "没有悬赏令", "暂无悬赏令"))
        if not own_page or not (boxes or empty):
            return None
        ordinary = []
        for box in boxes:
            if self._is_ordinary_s_card_text(box.text):
                if self._card_region_has_ss(img,box):
                    return None
                ordinary.append(box)
        return ordinary

    def _open_own_s_inventory_from_scroll(self, img):
        current = self._own_s_inventory(img)
        if current is not None:
            return img
        # Returning from battle normally lands on the 召令 list. Confirm
        # the actual 我的召令 button before tapping; never click old XY.
        if not self._is_on_call_bounty_scroll(img):
            return None
        box = self.nav.vision.find_text(img,"我的召令悬赏",roi=(960,610,1270,715))
        if box is None or "我的召令" not in box.text:
            return None
        self.nav.tap(box.cx,box.cy,wait=1.5,check_drift=False)
        for _ in range(3):
            cur = self.nav.capture(check_drift=False)
            if self._own_s_inventory(cur) is not None:
                return cur
            self.nav.sleep(.45)
        return None

    def _clear_own_s_bounty(self, b_cfg: dict) -> str:
        """Clear own S bounty scroll(s): 召令悬赏 -> 我的召令悬赏 -> tap the
        bounty CARD itself -> leader room -> recruit (chat shout to
        组队频道 + clan invites) -> start once >=3 players -> fight.
        Verified layout 2026-12-17 (咒·弑神 S card, 队伍至少需要三人)."""
        hall=self.nav.capture(check_drift=False)
        if not self._is_bounty_hall(hall):
            hall=self._enter_bounty_hall()
        if hall is None:
            return "自持S悬赏未核验大厅，未盲点"
        self.nav.tap(920, 400, wait=0.4)
        self._wait_call_scroll_unrolled(timeout=6.0)
        img=self._open_own_s_inventory_from_scroll(self.nav.capture(check_drift=False))
        if img is None:
            return "自持S悬赏页未识别(未核验)"
        initial=self._own_s_inventory(img)
        if initial is None:
            return "自持S悬赏库存未核验，未盲点"
        if not initial:
            logger.info("[自持S] 已核验无自持普通S悬赏（其他等级悬赏令不动）。")
            self.nav.tap(60,52,wait=1.3,check_drift=False)
            return "背包无自持普通S悬赏(已核验库存)"

        combat_mode = str(b_cfg.get("combat_mode", "auto"))
        relay_slot = int(b_cfg.get("relay_slot", 1))
        wait_team_sec = max(60, int(b_cfg.get("own_s_wait_team_sec", 240)))
        cleared = 0
        last_note = ""
        cur=img
        while True:
            self.nav.check_control()
            inventory=self._own_s_inventory(cur)
            if inventory is None:
                last_note="自持S悬赏库存未核验，停止重复挑战"
                break
            if not inventory:
                last_note="已核验背包无剩余普通S悬赏"
                break
            before_count=len(inventory)
            entered_room = False
            insufficient = ""
            for attempt in range(2):
                # Enter the team by tapping the bounty CARD itself (left card
                # ~(235,410)) — NOT the bottom-right 寻找队伍 button, which
                # goes to the find-others'-teams board (user-verified
                # 2026-12-17; tapping it bounced straight back to the list).
                card_box = None
                fresh_inventory=self._own_s_inventory(cur)
                if fresh_inventory:
                    card_box=fresh_inventory[0]
                if card_box is None:
                    last_note = "自持S卡片二次核验含SS特征或无普通S卡，已跳过(未核验)"
                    break
                tap_x, tap_y = self._own_s_card_tap_xy(cur, card_box)
                self.nav.tap(tap_x, tap_y, wait=1.8)
                # Poll up to ~6s: room load can lag, and the game may instead
                # pop 饭团不足 (own S entry costs rice balls; 13 was not enough
                # on 2026-12-17) — that must be reported as-is, not as a
                # generic room-entry failure, and never auto-purchase rice.
                for _poll in range(8):
                    room = self.nav.capture(check_drift=False)
                    # Inspect the central notification before accepting the room
                    # behind it. Mere generic purchase words do not stop a room.
                    pop_txt = self.nav.vision.read_text_concat(room, roi=(300, 200, 980, 560)) or ""
                    rice_shortage = any(k in pop_txt for k in ("饭团不足","体力不足","饭团不够"))
                    if rice_shortage or GameNavigator.looks_like_payment_request_text(pop_txt):
                        insufficient = pop_txt[:60]
                        self.nav.save_shot(room, "own_s_rice_insufficient" if rice_shortage else "own_s_payment_request", subfolder="errors")
                        logger.warning("[自持S] 实际不足/付费请求，拒绝确认：%s", insufficient)
                        if GameNavigator.looks_like_recharge_shop_text(pop_txt):
                            self.nav.close_verified_recharge_page(room,pop_txt)
                        else:
                            self.nav.tap_text(["取消", "关闭", "返回"], roi=(260,420,960,640), wait=.8, img=room, exact=True, check_drift=False)
                        break
                    if (self._is_in_bounty_team_room(room)
                            or self.nav.vision.has_text(room, ["点击邀请好友", "至少需要", "队长"], roi=(40, 40, 1270, 718))):
                        entered_room = True
                        break
                    self.nav.sleep(0.45)
                if entered_room or insufficient:
                    break
                cur = self.nav.capture(check_drift=False)
                cur_txt2 = self.nav.vision.read_text_concat(cur, roi=(60, 60, 1240, 700))
                if "当前没有队伍" in cur_txt2 or "请尝试刷新" in cur_txt2:
                    # Bounced back to the 召令悬赏 board (camp/抢 list): the
                    # card tap did not create a room.
                    # Screenshot for diagnosis.
                    self.nav.save_shot(cur, "own_s_bounced_to_board", subfolder="errors")
                    logger.warning("[自持S] 点击悬赏令卡片后被弹回召令悬赏列表页。")
                    last_note = "自持S点击卡片后被弹回列表页(未核验)"
                    break
                if "寻找队伍" not in cur_txt2:
                    break
                logger.info("[自持S] 仍在卡片页，重试点击悬赏令卡片...")
            if "二次核验" in last_note and not entered_room:
                break
            if insufficient:
                last_note = ("自持S因饭团不足未开战(悬赏令未消耗)" if rice_shortage else "自持S出现未授权付费提示(未核验)")
                break
            if not entered_room:
                room = self.nav.capture(check_drift=False)
                self.nav.save_shot(room, "own_s_no_room", subfolder="errors")
                frag = self.nav.vision.read_text_concat(room, roi=(60, 60, 1240, 700))[:80]
                logger.warning("[自持S] 点击悬赏令卡片后未进入组队房间，页面文本片段: %s", frag)
                last_note = "未能进入自持S组队房间(未核验)"
                break
            logger.info("[自持S] 已创建房间（队长），先优先邀请好友/族员，再补发地区/组队频道（至少3人开战）...")
            self._reset_room_ready_state()
            invited, broadcast = self._recruit_in_room(
                room,
                invite_friends=True,
                invite_clan=True,
                send_chat=True,
                priority_wait_sec=2.0,
            )
            logger.info("[自持S] 首轮招募核验：成功邀请%d人，地区招募(组队频道)=%s。",invited,self._recruit_result_label(broadcast))
            fought = self._wait_leader_room_and_fight(combat_mode, wait_team_sec, relay_slot)
            if fought:
                self._clear_call_settlement()
                # A battle settlement alone does not prove the player's S
                # scroll was consumed. Re-open actual own inventory and
                # verify the count, then continue without a fixed fight cap.
                back=self._open_own_s_inventory_from_scroll(self.nav.capture(check_drift=False))
                if back is None:
                    last_note="自持S结算后未核验回到库存，保留待复核"
                    break
                after_inventory=self._own_s_inventory(back)
                if after_inventory is None or len(after_inventory) >= before_count:
                    last_note="自持S已结算但普通S卡片数量未核验减少，停止重复挑战"
                    break
                cleared += before_count-len(after_inventory)
                self.note_progress("own_s_consumed",(cleared,len(after_inventory)))
                cur=back
                continue
            last_note = f"自持S悬赏招募{wait_team_sec}秒未满3人，已退出房间(悬赏令未消耗)"
            break
        # Leave card page back to call board / hall cleanly
        cur = self.nav.capture(check_drift=False)
        if self.nav.vision.has_text(cur, ["寻找队伍", "S级悬赏令"], roi=(60, 60, 1270, 718)):
            self.nav.tap(60, 52, wait=1.3)
        if cleared:
            return f"清理自持S悬赏 {cleared} 张（已核验消耗）"+(f"；{last_note}" if last_note else "；库存未核验")
        return last_note or "自持S悬赏库存未核验"

    def _wait_leader_room_and_fight(self, combat_mode: str, wait_team_sec: int, relay_slot: int) -> bool:
        """As room leader: wait for >=3 players, re-shout periodically, tap
        开始挑战 when it appears, then fight. Leaves the room on timeout."""
        start = time.time()
        last_shout = time.time()
        while time.time() - start < wait_team_sec:
            img = self._fast_cap()
            gate, start_xy=self._leader_room_gate(img)
            if gate=="ready" and start_xy:
                logger.info("[自持S] 绿色出发按钮已核验，人数及准备均达标，立即开战。")
                self.nav.tap(*start_xy,wait=.7,check_drift=False)
                self.nav.sleep(.3)
                continue
            if gate=="waiting":
                # Enough players but not all ready. Do not invite more.
                self.nav.sleep(.45)
                continue
            if gate=="short":
                if time.time()-last_shout>=25:
                    logger.info("[自持S] 游戏仍提示人数不足，尝试补发地区招募。")
                    retry_invites=bool(getattr(self,"_recruit_initial_invites_pending",False))
                    _, result=self._recruit_in_room(img,invite_friends=retry_invites,invite_clan=retry_invites,send_chat=True,priority_wait_sec=2.0 if retry_invites else 0.0)
                    logger.info("[自持S] 补发地区招募结果：%s。",self._recruit_result_label(result))
                    last_shout=time.time()
                self.nav.sleep(.45)
                continue
            txt = read_zones_safe(self.nav.vision, img, ((40, 10, 760, 145), (20, 300, 1270, 718)))
            # Combat already started (leader pressed start / auto-start; active combat classifies as "unknown"!)
            page = self.nav.detect_page(img)
            in_leader_room = any(
                k in txt for k in ("点击邀请好友", "至少需要", "开始挑战", "开始战斗", "队长", "出发", "队员未准备", "已准备", "离开队伍")
            )
            hud_check = getattr(self.combat, "_looks_like_active_combat_hud", None)
            has_hud = bool(hud_check is not None and hud_check(img))
            if not in_leader_room and (
                has_hud
                or page in ("combat_relay", "combat_settle", "combat_result", "combat_pause")
                or BossRoomHelper.is_loading_screen(img, txt)
            ):
                logger.info("[自持S] 检测到悬赏战斗开始！")
                save_settle = bool(self.cfg.get("safety", {}).get("save_settlement_screenshots", True))
                return bool(self.combat.run_until_settled(
                    mode=combat_mode, max_seconds=180,
                    allow_free_relay=(relay_slot > 0), relay_slot=max(1, relay_slot),
                    label="清理自持S悬赏",
                    save_settlement=save_settle,
                ))
            # Room disbanded / kicked back to board
            if self._is_call_scroll_fast(img) or "寻找队伍" in txt:
                logger.warning("[自持S] 房间已解散或回到召令列表。")
                return False
            # Re-shout every ~45s while still short of players
            if time.time() - last_shout >= 25:
                empty = len(self._empty_invite_boxes(img))
                if empty == 0:
                    # Room full: no empty slot to open the drawer from; just
                    # wait for everyone to ready up and 出发 to appear.
                    logger.info("[自持S] 未核验空位，不盲点招募，继续等待房间状态...")
                else:
                    logger.info("[自持S] 仍有空位≈%d，尝试重新招募...", empty)
                    retry_invites=bool(getattr(self,"_recruit_initial_invites_pending",False))
                    _, result = self._recruit_in_room(img, invite_friends=retry_invites, invite_clan=retry_invites, send_chat=True, priority_wait_sec=2.0 if retry_invites else 0.0)
                    logger.info("[自持S] 补发招募结果：%s。",self._recruit_result_label(result))
                last_shout = time.time()
            self.nav.sleep(1.2)
        logger.warning("[自持S] 招募超时 (%ds)，退出房间。", wait_team_sec)
        BossRoomHelper.leave_room(self.nav)
        return False

    def run(self) -> TaskResult:
        b_cfg = self.cfg.get("assembly", {}).get("bounty", {})
        self._resume_blocked = None
        grades = {str(g).upper() for g in b_cfg.get("target_grades", ["A", "S", "SS+"])}
        will_fight = (
            (b_cfg.get("auto_join_daily", True) and b_cfg.get("team_mode") != "call_only"
             and bool(grades & {"A", "B", "C", "D"}))
            or (b_cfg.get("join_call_bounty", True) and "S" in grades)
            or b_cfg.get("clear_own_s_bounty", False)
        )
        if will_fight and (blocked := self.prepare_squad()):
            return blocked
        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly", "bounty"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")

        # Open 悬赏令 via the shared verified entry; abort on failure
        # instead of blind-tapping scrolls on an unknown page.
        hall_img = self._enter_bounty_hall()
        if hall_img is None:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "error", "未能进入悬赏令大厅(未核验)，已中止")
        rem_daily_hall, rem_s_hall, rem_ss_hall = self.read_hall_remaining_counts(hall_img, self.nav.vision)
        logger.info(
            "[悬赏令] 大厅剩余次数快检: 每日悬赏=%s | S召令=%s | SS+召令=%s",
            rem_daily_hall,
            rem_s_hall,
            rem_ss_hall,
        )
        details: List[str] = []
        has_unverified = False

        # Step 1: Buy C/D Bounty Books with Ninbi (skip if ShopAllInOne already verified 0 in this same run!)
        if b_cfg.get("buy_cd_books_ninbi", True):
            if getattr(self.nav, "_cd_books_verified_in_run", False):
                details.append("C/D奖册已在商店一站式核验完成")
            else:
                from nmd3.tasks.shop_summon import BountyShopBooksTask

                ok_books, msg_books, _ = BountyShopBooksTask(self.nav, self.cfg).buy_books_in_current_bounty()
                details.append(msg_books)
                if not ok_books:
                    has_unverified = True

        # Step 2: 每日悬赏 — enter to claim daily free +1 & fight ALL remaining until 0!
        #         Fast-skip unrolling 每日悬赏 ONLY when hall already shows 0 AND free count isn't needed.
        want_free = bool(b_cfg.get("claim_free_reward_count", True))
        daily_grades_selected = grades & {"D", "C", "B", "A"}
        want_fight = bool(b_cfg.get("auto_join_daily", True)) and bool(daily_grades_selected)
        need_enter_daily = (
            want_free
            or (want_fight and (rem_daily_hall is None or rem_daily_hall > 0))
        )
        daily_final_rem = rem_daily_hall
        want_200 = bool(b_cfg.get("claim_daily_200_blood", True))
        ok_200 = not want_200
        if need_enter_daily:
            self.nav.tap(360, 400, wait=2.6)  # Scroll unroll animation
            if want_free:
                ok_free, free_msg = self._claim_free_daily_count()
                details.append(free_msg)
                if not ok_free:
                    has_unverified = True

            if want_fight:
                t_mode = str(b_cfg.get("team_mode", "quick_join"))
                if t_mode == "call_only":
                    details.append("普通每日悬赏已按设置跳过")
                else:
                    won_cnt, final_rem = self._run_daily_bounties(b_cfg)
                    if self._resume_blocked:
                        return self._resume_blocked
                    daily_final_rem = final_rem
                    if final_rem is None:
                        # Unread remaining count is NOT 已打完/已为0.
                        has_unverified = True
                        details.append(f"每日悬赏剩余次数未核验(已打{won_cnt}次)")
                    elif final_rem > 0:
                        has_unverified = True
                        details.append(f"每日悬赏未打完(已打{won_cnt}次, 仍剩{final_rem}次)")
                    elif won_cnt > 0:
                        details.append(f"每日悬赏已全打满({won_cnt}次, 剩余0)")
                    else:
                        details.append("每日悬赏已为0")
            else:
                rem_now = self._read_daily_remaining(self.nav.capture())
                daily_final_rem = rem_now
                if rem_now is None:
                    has_unverified = True
                    details.append("每日悬赏剩余次数未核验(未选D/C/B/A)")
                else:
                    details.append(f"每日悬赏剩余{rem_now}次(未选D/C/B/A)")

            # Step 3 (inside 每日悬赏): Claim bottom-left 每日任务 200 Dragon Blood right here!
            if b_cfg.get("claim_daily_200_blood", True):
                ok_200, msg_200 = self._claim_200_dragon_blood((275, 672))
                details.append(msg_200)

            # Exit 每日悬赏 scroll back to 悬赏令 hall
            self.nav.tap(60, 52, wait=1.4)
        else:
            if rem_daily_hall == 0:
                details.append("每日悬赏已为0")
            if b_cfg.get("claim_daily_200_blood", True):
                ok_200, msg_200 = self._claim_200_dragon_blood((150, 668))
                details.append(msg_200)

        # Step 4: Daily S 召令悬赏 (driven directly by 'S' in target_grades; camps until S==0, 0s fast-exit if already 0!)
        #         Rare weekly SS+ & infinite Helper are handled at tail end (CallBountyCampTask) so easy dailies run first!
        if b_cfg.get("join_call_bounty", True):
            want_s = "S" in grades
            if want_s:
                if rem_s_hall == 0:
                    ss_note = f"，SS+剩余:{rem_ss_hall}(留待尾置无限专蹲SS+)" if rem_ss_hall is not None else ""
                    if daily_final_rem == 0:
                        details.append(f"除SS+外悬赏已全为0(直接结束{ss_note})")
                    else:
                        details.append(f"S召令已为0(直接跳过{ss_note})")
                else:
                    ok_call, call_msg = self._try_snatch_call_bounty(b_cfg, override_grades=["S"])
                    if self._resume_blocked:
                        return self._resume_blocked
                    if call_msg:
                        details.append(call_msg)
                    if not ok_call:
                        has_unverified = True
            elif "SS+" in grades:
                details.append(f"SS+悬赏(剩余:{rem_ss_hall if rem_ss_hall is not None else '?'})留待「尾置无限专蹲SS+」处理")

        # Step 4.5: Optional clear own S bounty scrolls in 我的召令悬赏
        own_rice_short = False
        if b_cfg.get("clear_own_s_bounty", False):
            own_msg = self._clear_own_s_bounty(b_cfg)
            details.append(own_msg)
            if "饭团不足" in own_msg:
                own_rice_short = True
                has_unverified = True
            elif any(k in own_msg for k in ("未核验", "未满3人", "未能")):
                has_unverified = True

        # Step 4.8: A subsequent S/own-S battle may unlock the two daily
        # blood tasks. Retry from the verified hall, using the actual shared
        # claimant and the same configuration switch. An earlier incomplete
        # claim is superseded only by a verified 2/2 recheck.
        if want_200 and not ok_200:
            ok_200, blood_msg2 = self._recheck_200_dragon_blood()
            details = [d for d in details if not ("200龙血" in d)]
            details.append(f"战后复核:{blood_msg2}")
        if want_200 and not ok_200:
            has_unverified = True

        self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
        status = "partial" if has_unverified else "ok"
        res_out = TaskResult(self.display_name, status, "；".join(details), details=details)
        if own_rice_short:
            res_out.needs_rice_ball_retry = True
        return res_out


class CallBountyCampTask(BaseTask):
    """Dedicated tail-stage task: after ALL easy/fast daily tasks finish, circles back to 悬赏令 to:
      1. Camp weekly SS+ infinitely (camp_ss_plus_minutes=0 -> NO cap until SS+ remaining == 0!),
         automatically stepping out every daemon_poll_minutes (default 15m) to run timed tasks and returning!
      2. Optionally run infinite 悬赏帮打工具人 (无限帮打A / ABCD / ABCDS) with the same periodic timed-task pass!
    """

    task_id = "call_bounty_camp"
    squad_key = "bounty_slot"
    display_name = "尾置无限专蹲SS+与帮打工具人(含定时穿插)"

    @staticmethod
    def _wants_ss_camp(b: dict) -> bool:
        grades = {str(g).upper() for g in b.get("target_grades", ["A", "S", "SS+"])}
        return bool(
            b.get("enabled", True)
            and b.get("join_call_bounty", True)
            and b.get("camp_ss_plus_after_daily", True)
            and "SS+" in grades
            and BountyDailyTask._get_allowed_ss_stars(b)
        )

    @staticmethod
    def _wants_helper(b: dict) -> bool:
        return bool(b.get("enabled", True) and BountyDailyTask.parse_helper_grades(b))

    def is_enabled(self) -> bool:
        b = self.cfg.get("assembly", {}).get("bounty", {})
        return self._wants_ss_camp(b) or self._wants_helper(b)

    def _checkpoint_can_skip(self, record) -> bool:
        if not super()._checkpoint_can_skip(record):
            return False
        b = self.cfg.get("assembly", {}).get("bounty", {})
        if self._wants_helper(b):
            return False  # Helper mode is repeatable/continuous; never lock out via daily checkpoint
        summary = str(record.get("summary", ""))
        if self._wants_ss_camp(b) and not any(k in summary for k in ("SS+ 悬赏次数已满", "SS+专蹲完成")):
            return False
        return True

    def run(self) -> TaskResult:
        b_cfg = self.cfg.get("assembly", {}).get("bounty", {})
        camp_minutes = max(0, int(b_cfg.get("camp_ss_plus_minutes", 0)))  # 0 = UNLIMITED until SS+ == 0!
        want_ss = self._wants_ss_camp(b_cfg)
        want_helper = self._wants_helper(b_cfg)

        if blocked := self.prepare_squad():
            return blocked
        if not self.nav.goto_home_entry("assembly", wait=1.5, expected_pages={"assembly", "bounty"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")

        helper = BountyDailyTask(self.nav, self.cfg)
        if helper._enter_bounty_hall() is None:
            self.nav.return_home()
            return TaskResult(self.display_name, "error", "未能进入悬赏令大厅(未核验)，已中止")
        details: List[str] = []
        ok_all = True

        # Phase 1: Unlimited (or timed) weekly SS+ camping until remaining == 0!
        if want_ss:
            hall_img = self.nav.capture()
            _, _, rem_ss_hall = helper.read_hall_remaining_counts(hall_img, self.nav.vision)
            logger.info("[专蹲SS+悬赏] 大厅扫描本周 SS+ 剩余次数: %s", rem_ss_hall if rem_ss_hall is not None else "待展开核验")
            if rem_ss_hall == 0:
                logger.info("[专蹲SS+悬赏] ✓ 本周 SS+ 悬赏次数已满(剩余0次)，无需蹲守！")
                details.append("本周 SS+ 悬赏次数已满(剩余0次)")
            else:
                mode_s = f"限时 {camp_minutes} 分钟" if camp_minutes > 0 else "无上限直至打满(定时穿插日常)"
                logger.info("[专蹲SS+悬赏] ▶ 展开召令卷轴专蹲 SS+ 悬赏 (%s)...", mode_s)
                ok_ss, msg_ss = helper._try_snatch_call_bounty(
                    b_cfg,
                    override_grades=["SS+"],
                    timeout_sec_override=camp_minutes * 60,
                )
                if helper._resume_blocked:
                    return helper._resume_blocked
                if msg_ss:
                    details.append(msg_ss)
                if not ok_ss:
                    ok_all = False

        # Phase 2: Optional infinite 悬赏帮打工具人 (无限帮打A / ABCD / ABCDS) with periodic timed maintenance!
        if want_helper:
            if want_ss:
                # Re-verify we are still in Bounty Hall after Phase 1 before starting helper loop
                chk_hall = self.nav.capture(check_drift=False)
                if not self.nav.vision.has_text(chk_hall, ["每日悬赏", "召令悬赏"], roi=(150, 380, 1100, 620)):
                    if helper._enter_bounty_hall() is None:
                        ok_all = False
                        details.append("悬赏帮打前未能核验回到悬赏令大厅，已跳过")
                        self.nav.return_home()
                        return TaskResult(self.display_name, "partial", "；".join(details), details=details)
            helped = helper._run_helper_bounties(b_cfg)
            if helper._resume_blocked:
                return helper._resume_blocked
            mode_tag = "".join(BountyDailyTask.parse_helper_grades(b_cfg))
            details.append(f"悬赏帮打工具人({mode_tag})完成 {helped} 场")

        self.nav.return_home()
        return TaskResult(self.display_name, "ok" if ok_all else "partial", "；".join(details) or "SS+专蹲与帮打结束", details=details)


class WorkshopDailyTask(BaseTask):
    task_id = "workshop_daily"
    squad_key = "default_slot"
    display_name = "创意工坊每日地图(+10试炼)"
    hub_key = "assembly"

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("assembly", {}).get("workshop_daily", {}).get("enabled", False))

    @staticmethod
    def _workshop_bounty_tab_selected(img: np.ndarray) -> bool:
        # Real workshop golden: selected sidebar tab is a broad yellow
        # stripe; unselected 工坊赏金 is dark. Check only the left row.
        patch = img[505:604, 5:221]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        yellow = (hsv[:,:,0] >= 12) & (hsv[:,:,0] <= 42) & (hsv[:,:,1] >= 55) & (hsv[:,:,2] >= 160)
        return float(yellow.mean()) >= .35

    def _enter_bounty_tab(self, frame):
        if not self._workshop_bounty_tab_selected(frame):
            tab = self.nav.vision.find_text(frame, "工坊赏金", roi=(0, 500, 230, 605))
            if tab is None or re.sub(r"\s+", "", tab.text or "") != "工坊赏金":
                return None
            self.nav.tap(tab.cx, tab.cy, wait=1.2, check_drift=False)
        for _ in range(4):
            cur = self.nav.capture(check_drift=False)
            if self._workshop_bounty_tab_selected(cur):
                return cur
            self.nav.sleep(.5)
        return None

    def _open_verified_workshop_card(self, frame):
        """Golden workshop screenshots show the first map card thumbnail
        and category tag in x274..744,y186..444. A separate real screenshot
        shows that exact region completely empty while the page loads.
        Do not click its center until category/card text has loaded."""
        for i in range(5):
            cur = frame if i == 0 else self.nav.capture(check_drift=False)
            title=self.nav.vision.read_text_concat(cur,roi=(55,0,410,100)) or ""
            card=self.nav.vision.read_text_concat(cur,roi=(270,180,748,445)) or ""
            category=self.nav.vision.read_text_concat(cur,roi=(275,186,744,245)) or ""
            if "创意工坊" in title and any(k in category for k in ("金币","合作","竞速","闯关","挑战","战斗")) and card.strip():
                self.nav.tap(490,315,wait=1.4,check_drift=False)
                return self.nav.capture(check_drift=False)
            self.nav.sleep(.65)
        return None

    def _tap_verified_workshop_start(self, frame) -> bool:
        # Card-details can load slowly; require an exact single-player start
        # button plus a proved free cost area. Never fall back to fixed XY.
        roi=(760,620,1275,718)
        for i in range(4):
            cur = frame if i == 0 else self.nav.capture(check_drift=False)
            button=self.nav.vision.find_text(cur,["单人挑战","开始挑战","开始"],roi=roi)
            label=re.sub(r"\s+", "", button.text or "") if button is not None else ""
            if label in ("单人挑战","开始挑战","开始"):
                btn_roi=(max(0,button.x1-55),max(0,button.y1-30),min(1280,button.x2+55),min(720,button.y2+30))
                detail=self.nav.vision.read_text_concat(cur,roi=(100,80,1180,620)) or ""
                if any(k in detail for k in ("地图","作者","作品","通关","挑战","工坊")) and self.nav.vision.is_safe_non_jade_roi(cur,btn_roi,strict_no_jade=True):
                    self.nav.tap(button.cx,button.cy,wait=2.2,check_drift=False)
                    return True
            self.nav.sleep(.6)
        return False

    def run(self) -> TaskResult:
        if blocked := self.prepare_squad():
            return blocked
        w_cfg = self.cfg.get("assembly", {}).get("workshop_daily", {})
        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly", "workshop"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")

        # Dynamically OCR-locate 创意工坊 across Assembly carousel (never blind-tap fixed X!)
        def _is_workshop_screen(frame) -> bool:
            t = read_zones_safe(self.nav.vision, frame, ((40, 10, 1240, 250), (60, 560, 1245, 718)))
            return any(k in t for k in ("地图作品", "工坊挑战", "工坊赏金", "随机匹配"))

        inner = find_and_tap_assembly_card(
            self.nav,
            ["创意工坊", "合作玩法上线"],
            verify_fn=_is_workshop_screen,
            card_label="创意工坊",
            swipe_left_first=True,
        )
        if inner is None:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "error", "未能进入创意工坊页面")

        # Optional timed 工坊赏金-通关挑战 mode (when bounty_challenge_minutes > 0), else 1 quick daily map!
        bounty_mins = max(0, int(w_cfg.get("bounty_challenge_minutes", 0)))
        combat_mode = str(w_cfg.get("combat_mode", "auto"))
        max_run_sec = max(30, int(w_cfg.get("max_run_seconds", 90)))
        runs_done = 0

        if bounty_mins > 0:
            deadline = time.time() + bounty_mins * 60.0
            inner = self._enter_bounty_tab(inner)
            if inner is None:
                self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
                return TaskResult(self.display_name, "partial", "工坊赏金左侧页签未核验选中，未盲点地图")
            stop_reason = ""
            while time.time() < deadline:
                self.nav.check_control()
                ws_cur = self.nav.capture(check_drift=False)
                ws_cur_txt = read_zones_safe(self.nav.vision, ws_cur, ((40, 10, 1240, 250), (60, 560, 1245, 718)))
                if not any(k in ws_cur_txt for k in ("地图作品", "工坊挑战", "工坊赏金", "随机匹配", "单人挑战")):
                    logger.warning("[创意工坊] 未核验停留在创意工坊页面，停止继续盲点。")
                    stop_reason = "工坊页面未核验"
                    break
                if not self._workshop_bounty_tab_selected(ws_cur):
                    ws_cur = self._enter_bounty_tab(ws_cur)
                    if ws_cur is None:
                        stop_reason = "工坊赏金页签未核验选中"
                        break
                detail = self._open_verified_workshop_card(ws_cur)
                if detail is None or not self._tap_verified_workshop_start(detail):
                    stop_reason = "工坊地图详情/免费开始按钮未核验"
                    break
                self.nav.clear_expected_pages()
                settled = self.combat.run_until_settled(mode=combat_mode, max_seconds=max_run_sec, label=f"工坊赏金第{runs_done + 1}局")
                if not settled:
                    self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
                    return TaskResult(self.display_name, "partial",
                                      f"创意工坊赏金第{runs_done + 1}局未正常结算（未核验），已核验完成 {runs_done} 局")
                runs_done += 1
                self.note_progress("workshop_settled",runs_done)
                self.nav.dismiss_reward_popups(2)
                if self.nav.is_home() and time.time() < deadline:
                    stop_reason = "限时尚未结束但已返回主界面"
                    break
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            if runs_done == 0:
                return TaskResult(self.display_name, "partial", "创意工坊赏金未核验完成任何一局，下次重试")
            if stop_reason:
                return TaskResult(self.display_name, "partial", f"创意工坊已结算{runs_done}局，{stop_reason}，等待续做")
            return TaskResult(self.display_name, "ok", f"创意工坊赏金限时({bounty_mins}分钟)完成 {runs_done} 局（已结算）")

        # Default: confirmed loaded featured card then exact free start;
        # never click into a blank loading page or assume a missing button.
        detail=self._open_verified_workshop_card(inner)
        if detail is None or not self._tap_verified_workshop_start(detail):
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "partial", "创意工坊地图详情/免费开始按钮未核验，未进入战斗")

        self.nav.clear_expected_pages()
        settled = self.combat.run_until_settled(
            mode=combat_mode,
            max_seconds=max_run_sec,
            label="创意工坊",
        )
        self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
        if not settled:
            return TaskResult(self.display_name, "partial", "创意工坊单人地图未正常结算（未核验），下次重试")
        return TaskResult(self.display_name, "ok", "创意工坊单人地图已运行并结算（已核验）")


class SnowRealmEventTask(BaseTask):
    task_id = "snow_realm_event"
    display_name = "雪落忍界限时活动领奖"
    hub_key = "assembly"

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("assembly", {}).get("snow_realm_event", {}).get("enabled", False))

    def run(self) -> TaskResult:
        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly", "snow_realm"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")

        # Dynamically OCR-locate 「雪落忍界」 across Assembly carousel (NEVER match bare 「结束」 or blind-tap 375,400!)
        # CRITICAL (caught live!): Exclude 「集会所」 so _is_snow_screen NEVER false-matches the Assembly carousel card itself!
        def _is_snow_screen(frame) -> bool:
            t = read_zones_safe(self.nav.vision, frame, ((40, 10, 1245, 220), (140, 220, 1180, 560), (40, 560, 1245, 718)))
            if "集会所" in t or "四象探秘" in t:
                return False
            return (
                any(k in t for k in ("单人模式", "多人模式"))
                or ("雪落" in t and any(k in t for k in ("任务", "商店", "排行榜", "活动剩余")))
            )

        self.nav._snow_absent_this_run = False
        sr_img = find_and_tap_assembly_card(
            self.nav,
            ["雪落忍界", "雪落"],
            verify_fn=_is_snow_screen,
            card_label="雪落忍界",
        )
        # Do not guess arbitrary timed cards after an event rotates: the
        # current checkbox specifically refers to 雪落忍界.
        if sr_img is None:
            cur_asm = self.nav.capture(check_drift=False)
            if self.nav.detect_page(cur_asm) == "assembly":
                self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
                if getattr(self.nav, "_snow_card_seen", False) is True:
                    return TaskResult(self.display_name, "partial", "雪落卡片可见，尚未核验进入活动页")
                self.nav._snow_absent_this_run = True
                return TaskResult(self.display_name, "skipped", "集会所未找到雪落忍界，本轮跳过")
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "error", "未能进入雪落忍界界面")

        return self.claim_current_event(sr_img)

    def claim_current_event(self, sr_img) -> TaskResult:
        """Reuse the guarded reward scan from an already verified Snow homepage."""
        # OCR-locate 「任务」 button top-right and verify task modal opened (NEVER blind-tap fixed X onto 商店!)
        task_btn = self.nav.vision.find_text(sr_img, ["任务"], roi=(920, 20, 1255, 160))
        if task_btn is None:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "partial", "雪落忍界页未定位到「任务」入口，未盲点")
        self.nav.tap(task_btn.cx, task_btn.cy, wait=1.3)
        def _task_modal_text(frame):
            title = self.nav.vision.read_text_concat(frame,roi=(420,80,870,205)) or ""
            body = self.nav.vision.read_text_concat(frame,roi=(200,140,1180,660)) or ""
            if "任务" not in title or not any(k in body for k in ("领取","前往","进度","完成")):
                return None
            return body

        modal_chk = self.nav.capture(check_drift=False)
        if _task_modal_text(modal_chk) is None:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "partial", "点击雪落忍界「任务」后未核验打开任务弹窗")
        claimed = 0
        claim_unverified = 0
        last_modal_txt = ""
        verified_claimed_rows = False
        pending_rows = False
        for scroll_pass in range(2):
            for _ in range(5):
                cur = self.nav.capture(check_drift=False)
                modal_text = _task_modal_text(cur)
                if modal_text is None:
                    claim_unverified += 1
                    break
                last_modal_txt = modal_text
                boxes = self.nav.vision.find_all_text(cur, ["一键领取", "领取"], roi=(200, 140, 1180, 660))
                tapped = False
                for box in boxes:
                    if any(done_k in box.text for done_k in ("已领取", "己领取", "已领", "不可领取", "未领取",
                                                             "已完成", "前往", "购买", "充值", "勾玉", "龙玉", "解锁")):
                        continue
                    if re.sub(r"\s+", "", box.text or "") not in ("一键领取", "领取", "领取奖励"):
                        continue
                    if self.nav.vision.is_safe_non_jade_roi(
                        cur, (max(0, box.x1 - 40), max(0, box.y1 - 20), min(1280, box.x2 + 40), min(720, box.y2 + 20)), strict_no_jade=True
                    ):
                        self.nav.tap(box.cx, box.cy, wait=1.0, check_drift=False)
                        reward = self.nav.capture(handle_interrupts=False, check_drift=False)
                        reward_title = self.nav.vision.read_text_concat(reward,roi=(340,25,940,200)) or ""
                        explicit_reward = any(k in reward_title for k in ("恭喜获得","领取成功","获得奖励"))
                        self.nav.dismiss_reward_popups(2)
                        after = self.nav.capture(check_drift=False)
                        still = [b for b in self.nav.vision.find_all_text(after, ["一键领取", "领取"], roi=(200, 140, 1180, 660))
                                 if abs(b.cx - box.cx) <= 60 and abs(b.cy - box.cy) <= 40
                                 and not any(k in b.text for k in ("已领取", "己领取", "已领", "已完成", "不可领取", "未领取"))]
                        local_roi = (max(0, box.x1 - 55), max(0, box.y1 - 28), min(1280, box.x2 + 55), min(720, box.y2 + 28))
                        local_txt = self.nav.vision.read_text_concat(after, roi=local_roi)
                        row_claimed = any(k in local_txt for k in ("已领取", "己领取", "领取成功"))
                        if _task_modal_text(after) is None or not (row_claimed or (explicit_reward and not still)):
                            logger.warning("[雪落忍界] 领取后未核验奖励弹窗/同一行已领状态，停止重复点击")
                            claim_unverified += 1
                            tapped = True
                            break
                        claimed += 1
                        tapped = True
                        break
                if not tapped or claim_unverified:
                    break
            if not claim_unverified:
                latest = self.nav.capture(check_drift=False)
                last_modal_txt = _task_modal_text(latest) or ""
                if not last_modal_txt:
                    claim_unverified += 1
                else:
                    verified_claimed_rows |= any(k in last_modal_txt for k in ("已领取", "己领取"))
                    pending_rows |= any(k in last_modal_txt for k in ("前往", "未完成", "未领取", "未达成", "不可领取"))
                    # Daily rows can display 0/3 with a plain progress bar (no 前往 text).
                    # Do not report all event rewards claimed just because an achievement
                    # below them shows 已领取, as happened in the 12/29 log.
                    pending_rows |= any(int(cur) < int(goal) for cur,goal in re.findall(r"(?<!\d)(\d{1,3})\s*/\s*(\d{1,3})(?!\d)",last_modal_txt) if 0<int(goal)<=50)
                    pending_rows |= any(re.sub(r"\s+", "", b.text or "") in ("一键领取", "领取", "领取奖励")
                                        for b in self.nav.vision.find_all_text(latest,["领取"],roi=(200,140,1180,660)))
            if claim_unverified or scroll_pass == 1:
                break
            self.nav.swipe(640, 560, 640, 260, ms=500, wait=0.8, check_drift=False)

        # 同轮战斗模块仅在活动明确结束且本页已核验领奖时才能省略二次进场。
        if not claim_unverified and not pending_rows and (claimed or verified_claimed_rows):
            footer = self.nav.vision.read_text_concat(sr_img, roi=(300, 600, 980, 720)) or ""
            if "活动已结束" in footer:
                self.nav._snow_finished_this_run = True

        # Close task modal only while its actual title/body are still verified.
        if _task_modal_text(self.nav.capture(check_drift=False)) is not None:
            self.nav.tap(1190, 108, wait=0.8)
        self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
        if claim_unverified:
            return TaskResult(self.display_name, "partial",
                              f"雪落忍界领取 {claimed} 项（已核验），{claim_unverified} 次点击未核验到账")
        if pending_rows:
            return TaskResult(self.display_name, "partial", f"雪落忍界已核验领取{claimed}项；仍有未完成/待领奖励，保留后续复核")
        if claimed == 0:
            if verified_claimed_rows:
                return TaskResult(self.display_name, "ok", "雪落忍界任务奖励已全部领取（已核验）")
            # 无已核验领取证据：任务可能未完成，也可能领取按钮未识别，
            # 不恒报 ok 写 checkpoint，报未核验下次重试。
            return TaskResult(self.display_name, "partial",
                              "雪落忍界任务巡检未核验到可领取项（任务未完成或按钮未识别），下次重试")
        return TaskResult(self.display_name, "ok", f"雪落忍界任务巡检完成，领取 {claimed} 项（已核验）")
