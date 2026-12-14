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

    # Skill/card row to trigger in priority order during active combat
    SKILL_SLOTS = (
        ("主武器", PRIMARY_WEAPON_XY),
        ("通灵宝珠", SUMMON_BEAST_XY),
        ("秘卷/技能", ACTIVE_SKILL_XY),
        ("副武器", SECONDARY_WEAPON_XY),
        ("连携技", LINK_SKILL_XY),
    )

    LOBBY_PAGES = ("home", "bounty", "arena", "duel", "mode_3v3", "assembly", "clan", "clan_prep", "clan_boss")

    def __init__(self, nav: GameNavigator):
        self.nav = nav

    @staticmethod
    def _has_white_ready_ring(img: np.ndarray, cx: int, cy: int, radius: int = 44) -> bool:
        """Detect bright white ready glow ring around circular skill buttons (Primary/Active/Beast)."""
        h, w = img.shape[:2]
        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(w, cx + radius), min(h, cy + radius)
        patch = img[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # Ready glow ring = very bright white/pale-cyan pixels (V >= 225, S <= 55)
        white_px = int(np.count_nonzero((hsv[:, :, 2] >= 225) & (hsv[:, :, 1] <= 55)))
        return white_px >= 280

    @staticmethod
    def _is_ultimate_bright(img: np.ndarray) -> bool:
        """Check if the left Ultimate orb at (76, 330) is brightly lit/charged (high warm fire/energy saturation)."""
        patch = img[278:382, 24:128]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        bright_px = int(np.count_nonzero((hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 175)))
        return bright_px >= 900

    def _perform_auto_combat_tick(self, img: np.ndarray, tick: int, label: str) -> None:
        """Execute 1 cycle of smart auto-combat: Ultimate -> Ready Weapons/Beast/Scroll/Link -> Jump/Flip dodge."""
        # 1. PRIORITY #1: Fire 忍术大招 IMMEDIATELY whenever charged (and periodically probe in boss/bounty fights!)
        if self._is_ultimate_bright(img) or (tick % 2 == 0):
            if self._is_ultimate_bright(img) and tick % 4 == 0:
                logger.info("[%s] 检测到忍术大招就绪，释放大招！", label)
            self.nav.adb.tap(self.ULTIMATE_XY[0], self.ULTIMATE_XY[1], jitter=4, delay_after=0.08)

        # 2. Fire ready skills (white glow ring) first, and periodically cycle all 5 weapon/scroll/beast/link/card slots
        fired_any = False
        for name, (sx, sy) in self.SKILL_SLOTS:
            if self._has_white_ready_ring(img, sx, sy):
                self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.07)
                fired_any = True

        # Periodic sweep of weapon / link / 3V3 card slots even if a skill uses a colored glow instead of white
        if not fired_any or (tick % 3 == 1):
            slot_idx = tick % len(self.SKILL_SLOTS)
            _, (sx, sy) = self.SKILL_SLOTS[slot_idx]
            self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.07)
            # Also tap Link Skill & Secondary Weapon proactively on alternating ticks
            if tick % 2 == 1:
                self.nav.adb.tap(self.LINK_SKILL_XY[0], self.LINK_SKILL_XY[1], jitter=4, delay_after=0.06)

        # 3. Basic survival movement: Jump / Double-jump to collect energy & dodge ground attacks; occasional Flip!
        if tick % 5 == 4:
            self.nav.adb.tap(self.FLIP_XY[0], self.FLIP_XY[1], jitter=6, delay_after=0.08)
        elif tick % 2 == 0:
            # Double jump
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.14)
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.06)
        else:
            # Single jump
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.06)

    def _clear_settlement_screens(self, label: str, first_img: np.ndarray, save_settlement: bool = True) -> bool:
        """Exit ALL layers of post-combat screens (恭喜获得 / 本局获得宝箱 / 经典模式得分 / 失败不消耗饭团)."""
        logger.info("[%s] 检测到结算画面，正在退出结算...", label)
        if save_settlement:
            self.nav.save_shot(first_img, f"settle_{label}")
        for _ in range(12):
            self.nav.sleep(1.0)
            s_img = self.nav.adb.screencap()
            s_txt = self.nav.vision.read_text_concat(s_img)
            cur_page = self.nav.detect_page(s_img)

            if cur_page in self.LOBBY_PAGES:
                if not any(k in s_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续", "点击任意", "本局获得宝箱")):
                    return True

            # Relay modal that popped right at settlement -> tap 跳过 (NEVER pay jade!)
            if "选择忍者接力" in s_txt:
                self.nav.tap(640, 695, wait=1.2)
                continue

            # Arena post-run chest popup ('本局获得宝箱' -> '确定' at 640, 595)
            if "本局获得宝箱" in s_txt:
                if not self.nav.tap_text(["确定", "确认"], roi=(460, 530, 820, 650), wait=1.3, img=s_img):
                    self.nav.tap(640, 595, wait=1.3)
                continue

            # Arena final score screen ('经典模式 / 最高分 / 分享和收藏' -> bottom-right '确定' at 1038, 655)
            if "分享和收藏" in s_txt and ("最高分" in s_txt or "距离" in s_txt):
                if not self.nav.tap_text(["确定", "确认"], roi=(820, 580, 1240, 718), wait=1.5, img=s_img):
                    self.nav.tap(1038, 655, wait=1.5)
                continue

            # Failure screen ('失败不消耗饭团 / 返回 / 再来一次' -> STRICTLY tap LEFT '返回', NEVER '再来一次'!)
            if "失败不消耗饭团" in s_txt or "再来一次" in s_txt:
                if not self.nav.tap_text(["返回", "离开", "退出"], roi=(300, 420, 680, 600), wait=1.3, img=s_img):
                    self.nav.tap(520, 505, wait=1.3)
                continue

            # Bounty / 3V3 drop overlay ('恭喜获得 / 点击空白处关闭')
            if any(k in s_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续", "点击任意")):
                self.nav.tap(640, 665, wait=1.2)
                continue

            if self.nav.tap_text(["返回大厅", "返回", "确定", "离开", "退出", "继续"], roi=(160, 460, 1240, 718), wait=1.3, img=s_img):
                continue

            if any(k in s_txt for k in ("伤害排行", "胜利", "失败", "每日悬赏", "召令悬赏", "悬赏成功", "悬赏失败", "分享和收藏")):
                self.nav.tap(640, 675, wait=1.2)
                continue
            break
        return True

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

        while time.time() - start < max_seconds:
            self.nav.check_control()
            img = self.nav.adb.screencap_fast()
            txt = self.nav.vision.read_text_concat(img)

            # 1. Already returned cleanly to a lobby screen -> done!
            cur_page = self.nav.detect_page(img)
            if cur_page in self.LOBBY_PAGES:
                if not any(k in txt for k in ("恭喜获得", "点击空白处", "本局获得宝箱")):
                    logger.info("[%s] 已自动回到页面 %s，战斗结束。", label, cur_page)
                    return True

            # 2. Relay screen ('选择忍者接力'): use FREE relay when allowed; paid jade relay ONLY if explicitly opted in!
            if "选择忍者接力" in txt:
                relay_x = 515 if relay_slot == 1 else (765 if relay_slot == 2 else 640)
                if relay_slot > 0 and allow_free_relay and "每日首次接力免费" in txt:
                    logger.info("[%s] 检测到「每日首次接力免费」，点击位置%d接力继续输出！", label, relay_slot)
                    self.nav.tap(relay_x, 365, wait=2.5)
                elif relay_slot > 0 and allow_paid_relay and not self.nav.strict_no_jade:
                    logger.info("[%s] 按用户「允许勾玉接力」配置点击位置%d接力继续输出！", label, relay_slot)
                    self.nav.tap(relay_x, 365, wait=2.5)
                else:
                    logger.info("[%s] 检测到接力界面，点击「跳过」(0勾玉) 进入结算...", label)
                    self.nav.tap(640, 695, wait=1.5)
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

            # 4. Active Auto-Combat: fire Ultimate, Weapons, Scroll, Beast, Link, Cards + Jump/Flip!
            if effective_mode == "auto" and allow_auto_skill and "载入中" not in txt:
                self._perform_auto_combat_tick(img, tick, label)
                tick += 1
                self.nav.sleep(0.85)
            else:
                self.nav.sleep(2.5)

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

    def __init__(self, nav: GameNavigator, cfg: Dict[str, Any]):
        self.nav = nav
        self.cfg = cfg
        self.combat = CombatAdapter(nav)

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
