"""Base task abstraction and real Auto-Combat engine (Ultimate, Weapons, Link, Beast, Cards, Jump/Flip, Relay)."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

import cv2
import numpy as np

from nmd3.core.navigator import GameNavigator

logger = logging.getLogger("nmd3.task")


@dataclass
class TaskResult:
    name: str
    status: str = "ok"  # "ok", "skipped", "partial", "error"
    summary: str = ""
    details: List[str] = field(default_factory=list)
    duration_sec: float = 0.0


class CombatAdapter:
    """Real Ninja Must Die 3 Combat Engine verified on 1280x720 live battle HUD.

    Exact measured HUD coordinates (1280x720):
      - 忍术大招 (Ultimate):        (76, 330)   [top-left (55, 58) during dragon dash]
      - 下翻 / 下滑 (Flip/Slide):   (190, 622)
      - 主武器技能 (Primary):       (380, 622)  [bright white ring when ready]
      - 副武器技能 (Secondary):     (520, 622)
      - 主动技能 / 秘卷 (Active):   (636, 622)  [bright white ring when ready]
      - 通灵宝珠 (Boss Beast):      (745, 622)  [appears in BOSS fights]
      - 连携技能 (Link/Synergy):    (900, 622)
      - 跳跃 (Jump):                (1090, 622)
      - 暂停 (Pause):               (1242, 34)

    Modes:
      - "auto" (default): Actively fires Ultimate whenever charged, triggers ready Primary/Secondary Weapons,
                          Active Scroll, Summon Beast, Link Skill, 3V3 Cards, plus Jump/Flip dodge rhythm!
      - "idle":           Stands idle without pressing combat buttons until settlement.
    """

    # Canonical 1280x720 combat button coordinates (live-verified on exp_hud_live1/2/3.png)
    ULTIMATE_XY = (76, 330)
    FLIP_XY = (190, 622)
    PRIMARY_WEAPON_XY = (380, 622)
    SECONDARY_WEAPON_XY = (520, 622)
    ACTIVE_SKILL_XY = (636, 622)
    SUMMON_BEAST_XY = (745, 622)
    LINK_SKILL_XY = (900, 622)
    JUMP_XY = (1090, 622)

    # Skill/card row to trigger in priority order during active combat (calibrated on exp_hud_live1/2/3.png)
    SKILL_SLOTS = (
        ("主武器", PRIMARY_WEAPON_XY),
        ("副武器", LINK_SKILL_XY),      # Right-most weapon slot (e.g. 赤芒 at 900, 622)
        ("通灵宝珠", SUMMON_BEAST_XY),
        ("流派/秘卷", ACTIVE_SKILL_XY),
        ("充能/主动技", SECONDARY_WEAPON_XY),
    )

    LOBBY_PAGES = ("home", "bounty", "arena", "duel", "mode_3v3", "assembly", "clan", "clan_prep", "clan_boss")

    # Precomputed outer-annulus mask (32 <= r <= 47) to separate luminous ready rings from inner CD numbers (e.g. '68'/'4')
    _YY, _XX = np.ogrid[-48:48, -48:48]
    _RING_MASK = (_XX * _XX + _YY * _YY >= 32 * 32) & (_XX * _XX + _YY * _YY <= 47 * 47)

    def __init__(self, nav: GameNavigator):
        self.nav = nav

    @classmethod
    def is_skill_slot_ready(cls, img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect ready glow halo strictly on the OUTER annulus (32 <= r <= 47) around a circular skill button.
        Calibrated 15/15 on real live battle frames (exp_hud_live1/2/3.png):
        - Ready white ring (主武器/流派技/通灵珠/副武器): ring_white = 798..1431 (>= 350)
        - Ready charge orange ring (充能技 1 charge): ring_sat = 502..581 (>= 360)
        - On cooldown (副武器 '68'/'63'/'55', 流派技 '4'): ring_white = 0..26, ring_sat = 0..184 -> cleanly False!
        """
        h, w = img.shape[:2]
        if cy - 48 < 0 or cy + 48 > h or cx - 48 < 0 or cx + 48 > w:
            return False
        patch = img[cy - 48 : cy + 48, cx - 48 : cx + 48]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        ring_white = int(np.count_nonzero(cls._RING_MASK & (hsv[:, :, 2] >= 215) & (hsv[:, :, 1] <= 70)))
        if ring_white >= 350:
            return True
        ring_sat = int(np.count_nonzero(cls._RING_MASK & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 175)))
        return ring_sat >= 360

    @staticmethod
    def _has_white_ready_ring(img: np.ndarray, cx: int, cy: int, radius: int = 44) -> bool:
        """Backward-compatible wrapper pointing to annulus-calibrated skill readiness detector."""
        return CombatAdapter.is_skill_slot_ready(img, cx, cy)

    @staticmethod
    def has_boss_hp_bar(img: np.ndarray) -> bool:
        """Detect exposed top-center BOSS HP bar (x=440..830, y=60..86) in <0.3ms.
        Calibrated on exp_hud_live1/2/3.png: boss vulnerable = 4424..4465 px; boss intro/dead = 0 px!
        Prevents wasting 忍宗 opening Ult & weapons during the boss intro invulnerability cutscene.
        """
        bar = img[60:86, 440:830]
        if bar.size == 0:
            return False
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        bar_px = int(np.count_nonzero((hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 140)))
        return bar_px >= 500

    @staticmethod
    def _is_ultimate_bright(img: np.ndarray) -> bool:
        """Check if the left Ultimate orb at (76, 330) is brightly lit/charged (high energy saturation)."""
        patch = img[278:382, 24:128]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        bright_px = int(np.count_nonzero((hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 170)))
        return bright_px >= 850

    @classmethod
    def _looks_like_active_combat_hud(cls, img: np.ndarray) -> bool:
        """Fast <1ms visual check that live battle HUD is on screen (avoids 100ms full-screen OCR on every tick)."""
        if cls.has_boss_hp_bar(img) or cls._is_ultimate_bright(img):
            return True
        # Check if any bottom skill button has a visible ready glow
        for _, (sx, sy) in cls.SKILL_SLOTS:
            if cls.is_skill_slot_ready(img, sx, sy):
                return True
        return False

    def _perform_auto_combat_tick(
        self,
        img: np.ndarray,
        tick: int,
        label: str,
        boss_exposed: bool,
        hud_elapsed: float,
        ult_burst_until: float,
        last_slot_tap: Dict[str, float],
    ) -> float:
        """Execute 1 low-latency combat cycle:
        1. Wait for Boss HP bar (skipping boss intro invulnerability) or >=5.5s for non-boss stages,
           then POP 忍宗/full-energy Ultimate IMMEDIATELY and enter a 9s rapid multi-stage Ult pulse window!
        2. Fire any Main/Secondary Weapon, Boss Beast, Scroll, or Active Charge skill the instant its outer ready ring lights up!
        3. Light Jump / Flip dodge rhythm between skill bursts.
        Returns updated `ult_burst_until`.
        """
        now = time.time()
        can_burst_boss = boss_exposed or (hud_elapsed >= 5.5)

        # 0. Opening coin runway BEFORE boss HP bar appears (e.g. 忍宗 opening run):
        #    DO NOT jump or flip! Let the ninja run flat on the track to collect the full opening row of coins/energy!
        if not can_burst_boss:
            return ult_burst_until

        # 1. PRIORITY #1: 忍宗开局秒开大 + 分段忍术高频连点!
        ult_ready = self._is_ultimate_bright(img)
        if ult_ready:
            if now >= ult_burst_until:
                logger.info(
                    "[%s] %s忍术大招就绪，立即开大并进入分段忍术高频连点！",
                    label,
                    "Boss已露血条，" if boss_exposed else "",
                )
                ult_burst_until = now + 9.0
            # Tap Ultimate immediately + quick follow-up pulse for multi-stage ults!
            self.nav.adb.tap(self.ULTIMATE_XY[0], self.ULTIMATE_XY[1], jitter=4, delay_after=0.06)
            self.nav.adb.tap(self.ULTIMATE_XY[0], self.ULTIMATE_XY[1], jitter=4, delay_after=0.04)
        elif now < ult_burst_until:
            # Active multi-stage Ult window: keep tapping Ultimate orb rapidly so stage 2 / stage 3 / finisher fire!
            self.nav.adb.tap(self.ULTIMATE_XY[0], self.ULTIMATE_XY[1], jitter=4, delay_after=0.06)
            self.nav.adb.tap(self.ULTIMATE_XY[0], self.ULTIMATE_XY[1], jitter=4, delay_after=0.04)

        # 2. PRIORITY #2: Fire any weapon / beast / scroll / charge skill the instant cooldown finishes (outer ring glowing!)
        for name, (sx, sy) in self.SKILL_SLOTS:
            if self.is_skill_slot_ready(img, sx, sy):
                # 0.8s per-slot debounce prevents spamming; multi-shot weapons that STAY bright re-fire cleanly next tick!
                if (now - last_slot_tap.get(name, 0.0)) >= 0.8:
                    logger.info("[%s] 检测到「%s」冷却就绪，立即释放！", label, name)
                    self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.04)
                    last_slot_tap[name] = time.time()

        # 3. Survival dodge rhythm (ONLY active once boss/combat has truly started — never during opening coin row!):
        if tick % 6 == 5:
            self.nav.adb.tap(self.FLIP_XY[0], self.FLIP_XY[1], jitter=6, delay_after=0.04)
        elif tick % 2 == 0:
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.10)
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.03)
        else:
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.03)

        return ult_burst_until

    def _clear_settlement_screens(self, label: str, first_img: np.ndarray, save_settlement: bool = True) -> bool:
        """Exit ALL layers of post-combat screens (恭喜获得 / 本局获得宝箱 / 经典模式得分 / 失败不消耗饭团)."""
        logger.info("[%s] 检测到结算画面，正在退出结算...", label)
        if save_settlement:
            self.nav.save_shot(first_img, f"settle_{label}")
        saved_exp = self.nav._expected_pages
        self.nav.clear_expected_pages()
        try:
            for _ in range(12):
                self.nav.sleep(1.0)
                s_img = self.nav.adb.screencap()
                s_txt = self.nav.vision.read_text_concat(s_img)
                cur_page = self.nav.detect_page(s_img)

                if cur_page in self.LOBBY_PAGES:
                    if not any(k in s_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续", "点击任意", "本局获得宝箱", "分享和收藏")):
                        return True

                # Relay modal that popped right at settlement -> tap 跳过 (NEVER pay jade!)
                if "选择忍者接力" in s_txt:
                    self.nav.tap(640, 695, wait=1.2, check_drift=False)
                    continue

                # Arena post-run chest popup ('本局获得宝箱' -> '确定' at 640, 595)
                if "本局获得宝箱" in s_txt:
                    if not self.nav.tap_text(["确定", "确认"], roi=(460, 530, 820, 650), wait=1.3, img=s_img, check_drift=False):
                        self.nav.tap(640, 595, wait=1.3, check_drift=False)
                    continue

                # Arena final score screen ('经典模式 / 最高分 / 分享和收藏' -> bottom-right '确定' at 1038, 655)
                if "分享和收藏" in s_txt and ("最高分" in s_txt or "距离" in s_txt):
                    if not self.nav.tap_text(["确定", "确认"], roi=(820, 580, 1240, 718), wait=1.5, img=s_img, check_drift=False):
                        self.nav.tap(1038, 655, wait=1.5, check_drift=False)
                    continue

                # Failure screen ('失败不消耗饭团 / 返回 / 再来一次' -> STRICTLY tap LEFT '返回', NEVER '再来一次'!)
                if "失败不消耗饭团" in s_txt or "再来一次" in s_txt:
                    if not self.nav.tap_text(["返回", "离开", "退出"], roi=(300, 420, 680, 600), wait=1.3, img=s_img, check_drift=False):
                        self.nav.tap(520, 505, wait=1.3, check_drift=False)
                    continue

                # Bounty / 3V3 drop overlay ('恭喜获得 / 点击空白处关闭')
                if any(k in s_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续", "点击任意")):
                    self.nav.tap(640, 665, wait=1.2, check_drift=False)
                    continue

                if self.nav.tap_text(["返回大厅", "返回", "确定", "离开", "退出", "继续"], roi=(160, 460, 1240, 718), wait=1.3, img=s_img, check_drift=False):
                    continue

                if any(k in s_txt for k in ("伤害排行", "胜利", "失败", "每日悬赏", "召令悬赏", "悬赏成功", "悬赏失败", "分享和收藏")):
                    self.nav.tap(640, 675, wait=1.2, check_drift=False)
                    continue
                break
            return True
        finally:
            if saved_exp is not None:
                self.nav.set_expected_pages(saved_exp)

    def run_until_settled(
        self,
        mode: str = "auto",
        max_seconds: int = 120,
        allow_auto_skill: bool = True,
        allow_free_relay: bool = False,
        allow_paid_relay: bool = False,
        relay_slot: int = 1,
        label: str = "战斗",
        save_settlement: bool = True,
    ) -> bool:
        """Run active auto-combat (or idle) until settlement/result screen appears, then exit cleanly."""
        effective_mode = mode if mode in ("auto", "idle") else "auto"
        logger.info("[%s] 已进入战斗 (模式=%s, 最长等待=%ds)...", label, effective_mode, max_seconds)
        start = time.time()
        tick = 0
        hud_first_seen_ts: float = 0.0
        ult_burst_until: float = 0.0
        last_ocr_ts: float = 0.0
        last_slot_tap: Dict[str, float] = {}

        while time.time() - start < max_seconds:
            self.nav.check_control()
            img = self.nav.adb.screencap_fast()
            now = time.time()

            hud_active = self._looks_like_active_combat_hud(img)
            boss_exposed = self.has_boss_hp_bar(img)
            if hud_active and hud_first_seen_ts == 0.0:
                hud_first_seen_ts = now

            # Fast-path combat loop: when battle HUD is actively rendered, skip 100ms full-screen OCR on most ticks
            # (check settlement/relay OCR every ~1.6s, or immediately whenever HUD disappears!)
            need_ocr = (not hud_active) or (now - last_ocr_ts >= 1.6)
            if need_ocr:
                last_ocr_ts = now
                txt = self.nav.vision.read_text_concat(img)

                # 1. Already returned cleanly to a lobby screen -> done!
                cur_page = self.nav.detect_page(img)
                if cur_page in self.LOBBY_PAGES:
                    if not any(k in txt for k in ("恭喜获得", "点击空白处", "本局获得宝箱", "分享和收藏")):
                        logger.info("[%s] 已自动回到页面 %s，战斗结束。", label, cur_page)
                        return True

                # 2. Relay screen ('选择忍者接力'): use FREE relay when allowed; paid jade relay ONLY if explicitly opted in!
                if "选择忍者接力" in txt:
                    relay_x = 515 if relay_slot == 1 else (765 if relay_slot == 2 else 640)
                    if relay_slot > 0 and allow_free_relay and "每日首次接力免费" in txt:
                        logger.info("[%s] 检测到「每日首次接力免费」，点击位置%d接力继续输出！", label, relay_slot)
                        self.nav.tap(relay_x, 365, wait=2.2)
                    elif relay_slot > 0 and allow_paid_relay:
                        logger.info("[%s] 按用户「允许勾玉接力」配置点击位置%d接力继续输出！", label, relay_slot)
                        self.nav.tap(relay_x, 365, wait=2.2)
                    else:
                        logger.info("[%s] 检测到接力界面，点击「跳过」(0勾玉) 进入结算...", label)
                        self.nav.tap(640, 695, wait=1.4)
                    ult_burst_until = 0.0
                    continue

                # 3. Settlement / end-of-run detection
                if any(
                    k in txt
                    for k in (
                        "点击屏幕继续",
                        "点击任意处继续",
                        "点击任意位置",
                        "点击空白处",
                        "战斗胜利",
                        "挑战成功",
                        "挑战失败",
                        "战斗失败",
                        "失败不消耗饭团",
                        "再来一次",
                        "再次挑战",
                        "本次得分",
                        "本局得分",
                        "本局获得宝箱",
                        "分享和收藏",
                        "伤害排行",
                        "悬赏成功",
                        "悬赏失败",
                        "恭喜获得",
                        "返回大厅",
                    )
                ):
                    return self._clear_settlement_screens(label, img, save_settlement=save_settlement)

                if "载入中" in txt:
                    self.nav.sleep(0.5)
                    continue

            # 4. Active Auto-Combat: Boss-HP-aware 忍宗 opening Ult + multi-stage pulses + ready weapon/skill firing!
            if effective_mode == "auto" and allow_auto_skill and hud_active:
                hud_elapsed = (now - hud_first_seen_ts) if hud_first_seen_ts > 0 else 0.0
                ult_burst_until = self._perform_auto_combat_tick(
                    img, tick, label, boss_exposed, hud_elapsed, ult_burst_until, last_slot_tap
                )
                tick += 1
                # Short responsive cadence during active Ult / boss burst (0.12s); calm 0.30s otherwise
                self.nav.sleep(0.12 if now < ult_burst_until else 0.25)
            else:
                self.nav.sleep(0.45 if effective_mode == "auto" else 2.0)

        logger.warning("[%s] 战斗等待超时 (%ds)，尝试安全退出...", label, max_seconds)
        # Tap pause icon top-right (1242, 34) -> tap 主界面 (270, 110) or 关卡选择 (120, 110)
        self.nav.tap(1242, 34, wait=1.0)
        img = self.nav.adb.screencap()
        if not self.nav.tap_text(["关卡选择", "主界面", "退出", "放弃", "离开"], roi=(40, 40, 1030, 620), wait=1.4, img=img):
            self.nav.tap(270, 110, wait=1.4)
        img = self.nav.adb.screencap()
        if not self.nav.tap_text(["确定", "确认"], roi=(620, 460, 980, 600), wait=2.0, img=img):
            self.nav.tap(810, 528, wait=2.0)
        return False


class BaseTask(ABC):
    task_id: str = "base"
    display_name: str = "基础任务"
    # Shared Home-entry hub identifier ("assembly" / "duel" / "chat" / "") for seamless consecutive handoff
    hub_key: str = ""

    def __init__(self, nav: GameNavigator, cfg: Dict[str, Any]):
        self.nav = nav
        self.cfg = cfg
        self.combat = CombatAdapter(nav)
        # Set True automatically by DailyRunner when the next enabled task shares the same hub_key!
        self.stay_in_hub: bool = False

    def required_squad_slot(self) -> int:
        """Return >0 if this task needs a Home-screen squad preset switch before entering its hub."""
        return 0

    @abstractmethod
    def is_enabled(self) -> bool:
        ...

    @abstractmethod
    def run(self) -> TaskResult:
        ...

    def execute(self, force: bool = False) -> TaskResult:
        if not force and not self.is_enabled():
            return TaskResult(name=self.display_name, status="skipped", summary="配置已关闭")
        from nmd3.core.navigator import KickedOfflineError, PageDriftError, StopRequested

        t0 = time.time()
        max_drift_retries = int(self.cfg.get("safety", {}).get("max_drift_retries", 5))
        max_error_retries = int(self.cfg.get("safety", {}).get("max_error_retries", 2))
        drift_count = 0
        error_count = 0
        logger.info("========== 开始执行模块: %s ==========", self.display_name)

        while True:
            self.nav.clear_expected_pages()
            try:
                res = self.run()
                res.duration_sec = round(time.time() - t0, 1)
                notes = []
                if drift_count > 0:
                    notes.append(f"经{drift_count}次偏离纠偏")
                if error_count > 0:
                    notes.append(f"经{error_count}次异常自愈")
                if notes:
                    res.summary = f"({'、'.join(notes)}后完成) {res.summary}"
                logger.info(
                    "========== 完成模块: %s [%s] (%ss) - %s ==========",
                    self.display_name,
                    res.status,
                    res.duration_sec,
                    res.summary,
                )
                return res
            except PageDriftError as drift:
                self.nav.clear_expected_pages()
                drift_count += 1
                if drift_count <= max_drift_retries:
                    logger.warning(
                        "[页面纠偏 %d/%d] %s -> 正在自动退回主界面并重新进入「%s」断点续做...",
                        drift_count,
                        max_drift_retries,
                        drift,
                        self.display_name,
                    )
                    self.nav.return_home(max_steps=14)
                    continue
                logger.error("[页面纠偏失败] 模块「%s」连续偏离 %d 次，跳出本模块并退回主界面继续后续任务。", self.display_name, max_drift_retries)
                try:
                    self.nav.return_home(max_steps=14)
                except Exception:
                    pass
                return TaskResult(
                    name=self.display_name,
                    status="error",
                    summary=f"连续页面偏离未能恢复(已安全跳出): {drift}",
                    duration_sec=round(time.time() - t0, 1),
                )
            except (StopRequested, KickedOfflineError):
                self.nav.clear_expected_pages()
                raise
            except Exception as e:
                self.nav.clear_expected_pages()
                error_count += 1
                logger.exception("模块 %s 发生意外异常 (%d/%d): %s", self.display_name, error_count, max_error_retries, e)
                try:
                    err_img = self.nav.adb.screencap()
                    self.nav.save_shot(err_img, f"err_{self.task_id}", subfolder="errors")
                except Exception:
                    pass
                # Self-heal: reconnect/re-foreground if needed, escape any stuck screen back to Home, and retry!
                try:
                    if self.nav.adb is not None:
                        self.nav.adb.ensure_connected()
                        if self.nav.safety.get("crash_auto_restart", True) and not self.nav.adb.is_game_foreground():
                            logger.warning("[异常自愈] 检测到游戏不在前台，尝试拉起游戏后恢复...")
                            self.nav.adb.launch_game()
                            self.nav.sleep(4.0)
                    self.nav.return_home(max_steps=14)
                except (StopRequested, KickedOfflineError):
                    raise
                except Exception:
                    pass
                if error_count <= max_error_retries:
                    logger.warning(
                        "[异常自愈 %d/%d] 已退回主界面，正在重新开始「%s」...",
                        error_count,
                        max_error_retries,
                        self.display_name,
                    )
                    continue
                return TaskResult(
                    name=self.display_name,
                    status="error",
                    summary=f"发生意外异常已安全跳出({error_count}次重试均失败): {e}",
                    duration_sec=round(time.time() - t0, 1),
                )
