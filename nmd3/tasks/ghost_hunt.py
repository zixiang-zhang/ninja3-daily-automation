"""讨伐鬼族。只自开一至三星，按活动页今日奖励次数核验战果。"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from nmd3.core.navigator import GameNavigator
from nmd3.tasks.base import TaskResult

logger = logging.getLogger("nmd3.tasks.ghost_hunt")
NAME = "讨伐鬼族"
LIMITS = (4, 3, 2)
GIFT_X = (328, 531, 748, 965)


def title(text):
    # 美术字在卡片、介绍、地图、房间里有不同 OCR 结果。进页后还要复核活动特有控件。
    return bool(re.search(r"[讨付][伐代][鬼魂电][族旅]", re.sub(r"\s+", "", text or "")))


@dataclass(frozen=True)
class Board:
    kills: tuple
    centers: tuple = field(compare=False)  # 地图进入动画会平移几像素，复核进度时只比较次数和贡献。
    points: int

    def next_star(self):
        # 首通逐级解锁，解锁后优先高星，绝不进入四星榜。
        for star in (3, 2, 1):
            if self.kills[star-1] < LIMITS[star-1] and all(self.kills[:star-1]):
                return star
        return None


def parse_board(boxes):
    counts, coords = {}, {}
    for b in boxes:
        t = re.sub(r"\s+", "", b.text)
        m = re.search(r"今日奖励次数[:：]?([0-4])[/／]([234])", t)
        if not m:
            continue
        used, cap = map(int, m.groups())
        star = LIMITS.index(cap) + 1
        if used > cap or star in counts:
            return None
        # 贡献度与次数必须属于同一菱形，避免点到全国排名或右边的四星。
        if not any(f"{star * 30}贡献度" in re.sub(r"\s+", "", v.text)
                   and abs(v.cx-b.cx) < 60 and 10 <= b.cy-v.cy <= 70 for v in boxes):
            return None
        counts[star] = used
        coords[star] = (b.cx, b.cy-140)
    if len(counts) != 3:
        return None
    centers = tuple(coords[k] for k in (1, 2, 3))
    x1, x2, x3 = (xy[0] for xy in centers)
    if not (65 < x1 < x2 < x3 < 720 and x2-x1 > 130 and x3-x2 > 130
            and all(115 < y < 380 for _, y in centers)):
        return None
    points = sum(30*k*c for k, c in counts.items())
    return Board(tuple(counts[k] for k in (1, 2, 3)), centers, points)


class GhostHunt:
    def __init__(self, task):
        self.nav = task.nav
        self.combat = task.combat
        self.vision = self.nav.vision
        self.cfg = task.cfg.get("assembly", {}).get("weekend_events", {})
        self.task = task
        self.notes = []
        self.gifts_checked = set()

    def frame(self, handle_interrupts=True):
        self.nav.check_control()
        return self.nav.capture(handle_interrupts=handle_interrupts, check_drift=False)

    def text(self, img, roi):
        return self.vision.read_text_concat(img, roi=roi) or ""

    def tap(self, xy, wait=1.2):
        self.nav.tap(*xy, wait=wait, check_drift=False)

    def board(self, img):
        return parse_board(self.vision.ocr(img, roi=(0, 130, 1055, 580)))

    def wait_board(self):
        for _ in range(4):
            img = self.frame()
            board = self.board(img)
            if board:
                return board
            self.nav.sleep(.5)
        return None

    def safe_button(self, img, label, roi):
        b = self.vision.find_text(img, [label], roi=roi, exact=True)
        if b is None or re.sub(r"\s+", "", b.text) != label:
            return None
        if not self.vision.is_safe_non_jade_roi(img, roi, strict_no_jade=True):
            return None
        return b.cx, b.cy

    def enter(self):
        img = self.frame()
        board = self.board(img)
        if board:
            return board
        txt = self.text(img, (200, 115, 1275, 704))
        if not (title(txt) or "鬼族一众" in txt) or "活动时间" not in txt:
            return None
        if GameNavigator.looks_like_payment_request_text(txt):
            return None
        if any(k in txt for k in ("活动已结束", "尚未开启", "未到开放时间")):
            self.notes.append("活动未开放")
            return None
        go = self.safe_button(img, "前往活动", (915, 598, 1226, 687))
        if not go:
            return None
        self.tap(go, 2)
        return self.wait_board()

    def room_button(self, img, star):
        # 3星多词条+双奖励图标会把「贡献度+90」右推过 x=1040，覆盖完整顶栏宽度避免裁断。
        top = self.text(img, (80, 0, 1270, 165))
        bot = self.text(img, (240, 535, 1270, 718))
        top_clean = re.sub(r"\s+", "", top)
        bot_clean = re.sub(r"\s+", "", bot)
        star_ok = ("一二三"[star - 1] + "星" in top_clean) or (f"{star}星" in top_clean)
        if not (title(top_clean) and star_ok and f"贡献度+{star * 30}" in top_clean
                and "队长" in bot_clean and "战斗部署" in bot_clean):
            return None
        if self.unsafe(top_clean + bot_clean):
            return None
        return self.safe_button(img, "出发", (954, 605, 1272, 718))

    def _in_team_room(self, img):
        bot = re.sub(r"\s+", "", self.text(img, (240, 535, 1270, 718)))
        return "队长" in bot and "战斗部署" in bot

    def wait_room(self, star, tries=4):
        last_img = None
        for idx in range(tries):
            img = self.frame()
            last_img = img
            start = self.room_button(img, star)
            if start:
                return start, img
            if idx + 1 < tries:
                self.nav.sleep(.6)
        return None, last_img

    @staticmethod
    def unsafe(text):
        return GameNavigator.looks_like_payment_request_text(text) or any(k in text for k in (
            "排位", "四星", "是否消耗", "勾玉", "龙玉", "饭团不足", "体力不足", "次数已满", "购买次数"
        ))

    def leave_room(self):
        self.tap((65, 46), .8)
        img = self.frame(handle_interrupts=False)
        mid = self.text(img, (370, 252, 908, 580))
        if "确定离开队伍" not in mid or self.unsafe(mid):
            return False
        ok = self.safe_button(img, "确定", (690, 472, 938, 586))
        if not ok:
            return False
        self.tap(ok, 2)
        return True

    def fight(self, board, star):
        self.tap(board.centers[star-1], 1.8)
        start, img = self.wait_room(star, tries=4)
        if not start:
            if img is not None:
                top_dbg = self.text(img, (80, 0, 1270, 165))
                bot_dbg = self.text(img, (240, 535, 1270, 718))
                logger.warning("[讨伐鬼族] %d星进房核验失败: top=%r bot=%r", star, top_dbg[:80], bot_dbg[:60])
                if "队长" in bot_dbg and "战斗部署" in bot_dbg:
                    self.leave_room()
            self.notes.append(f"{star}星自开队长房或出发按钮未核验")
            return None
        logger.info("[讨伐鬼族] 已核验%d星、队长及出发按钮，当前奖励次数%s", star, board.kills)
        self.tap(start, 1.2)
        img = self.frame(handle_interrupts=False)
        mid = self.text(img, (240, 145, 1050, 605))
        if self.unsafe(mid):
            cancel = self.safe_button(img, "取消", (300, 420, 660, 630))
            if cancel:
                self.tap(cancel)
            self.leave_room()
            self.notes.append("出现消费、次数或模式限制，停止出发")
            return None
        if any(w in mid for w in ("独自出发", "单人出发", "一个人出发", "是否直接出发", "是否继续出发")):
            ok = self.safe_button(img, "确定", (668, 405, 980, 601))
            if not ok or "取消" not in mid:
                self.notes.append("单人出发确认未核验")
                self.leave_room()
                return None
            self.tap(ok, 1.5)
        self.combat.run_until_settled(mode=self.cfg.get("combat_mode", "auto"), max_seconds=180,
                                      label=f"讨伐鬼族{star}星", bounty_mvp_burst=False)
        img = self.frame()
        if self.room_button(img, star) or self._in_team_room(img):
            if not self.leave_room():
                return None
        after = self.wait_board()
        expected = list(board.kills)
        expected[star-1] += 1
        if after is None or after.kills != tuple(expected):
            self.notes.append(f"{star}星奖励次数未核验增加，停止连打")
            return None
        self.notes.append(f"{star}星击败1次，今日{expected[star-1]}/{LIMITS[star-1]}")
        return after

    def claim(self, board):
        """每一档最多检查一次。普通奖励预览不能当成领取成功。"""
        for tier, x in enumerate(GIFT_X, 1):
            if board.points < tier * 50 or tier in self.gifts_checked:
                continue
            img = self.frame()
            if self.board(img) != board:
                return False
            self.gifts_checked.add(tier)
            self.tap((x, 652), .9)
            # 先关闭中断自动关窗再截弹窗，防止 capture() 提前把「恭喜获得」关掉导致漏记领取！
            pop = self.frame(handle_interrupts=False)
            txt = self.text(pop, (255, 40, 1020, 695))
            if self.unsafe(txt):
                return False
            if "贡献礼包" in txt:
                claim = self.safe_button(pop, "领取", (420, 485, 870, 695))
                if claim:
                    self.tap(claim)
                    pop = self.frame(handle_interrupts=False)
                    txt = self.text(pop, (255, 40, 1020, 695))
                else:
                    self.tap((1004, 539), .7)
                    if self.board(self.frame()) != board:
                        return False
                    continue
            if any(w in txt for w in ("恭喜获得", "获得奖励", "领取成功")):
                logger.info("[讨伐鬼族] 已核验领取%d点贡献礼包！", tier * 50)
                self.notes.append(f"已领取{tier*50}点贡献礼包")
                self.nav.dismiss_reward_popups(2)
            elif self.board(pop) != board:
                return False
        return True

    def run(self, settled=False):
        board = self.enter()
        if not board:
            if self.notes:
                return self.result("skipped")
            self.notes.append("未核验讨伐鬼族活动地图")
            return self.result("partial")
        limit = max(1, min(sum(LIMITS), int(self.cfg.get("max_matches", 4))))
        auto = self.cfg.get("auto_play_matches", False) and not settled
        for attempt in range(limit+1):
            if not self.claim(board):
                self.notes.append("贡献礼包页面未核验，停止后续操作")
                return self.result("partial")
            star = board.next_star()
            if not auto or star is None or attempt >= limit:
                break
            # 本轮可能领过礼包或发生过进场动画，按最新布局定位，禁止沿用缓存坐标。
            latest = self.board(self.frame())
            if latest != board:
                self.notes.append("挑战前活动地图或次数变化，停止出发")
                return self.result("partial")
            board = self.fight(latest, star)
            if not board:
                if not self.notes or "星击败" in self.notes[-1]:
                    self.notes.append("未核验回到活动地图")
                return self.result("partial")
        progress = "、".join(f"{i+1}星{n}/{LIMITS[i]}" for i, n in enumerate(board.kills))
        self.notes.append(f"今日{progress}，累计贡献{board.points}")
        if not auto:
            self.notes.append("仅检查奖励")
        elif star is None:
            self.notes.append("一至三星今日次数已满")
        else:
            self.notes.append(f"达到本轮上限{limit}局")
        return self.result("ok" if star is None else "skipped")

    def result(self, status):
        return TaskResult(self.task.display_name, status, "；".join(self.notes), details=self.notes)
