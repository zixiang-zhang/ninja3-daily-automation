"""Regression tests for shared ninja actions, with no emulator input."""
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from nmd3.tasks import mimic_combat, ninja_combat
from nmd3.tasks.base import CombatAdapter


def image(name):
    return cv2.imread(str(Path(__file__).parent / "fixtures" / f"nt_{name}.png"))


def blank():
    return np.zeros((720, 1280, 3), np.uint8)


def crane(full=True):
    img = blank()
    img[255:420, :160] = image("ult_upper_full" if full else "ult_upper_gap")
    return img


def engine(label="拟态特训"):
    ca = CombatAdapter(Mock())
    clicks, ms, taps = [], {}, {}
    ca.nav.adb.tap.side_effect = lambda x, y, **kw: clicks.append((x, y))
    ca.is_ult_monochrome_active = Mock(return_value=True)
    until = 0.

    def tick(t, img, bar=True):
        nonlocal until
        with patch("nmd3.tasks.base.time.time", return_value=1000 + t):
            if label == "拟态特训":
                until, _, _ = ca._perform_mimic_combat_tick(img, 1, label, bar, t, until, taps, 0, 0, ms)
            else:
                until, _, _ = ca._perform_auto_combat_tick(
                    img, 1, label, bar, t, until, taps, mvp_state=ms, bounty_mvp_burst="悬赏" in label
                )
    return ca, tick, clicks, ms


def test_mimic_crane_card_and_monochrome_cannot_block_a_full_ult():
    ca, tick, clicks, ms = engine()
    ca.detect_mimic_floating_card = Mock(return_value=(720, 275))
    tick(0, crane(), False)
    assert clicks == []
    tick(1, crane())
    assert clicks[0] == (76, 330)
    assert ms["mimic_ult"]["role"] == "伊鹤"
    ca.detect_mimic_floating_card.assert_not_called()
    tick(1.3, crane(), False)
    tick(2, crane(), False)
    assert "mimic_ult" not in ms
    tick(4, crane())
    assert clicks == [(76, 330)] * 2


def test_mimic_unknown_hero_bright_center_and_retry_limit():
    _, tick, clicks, ms = engine()
    charged = crane()
    cv2.circle(charged, (84, 340), 46, (255, 255, 255), -1)
    for t in (0, .2, .8, 1.3, 2.6, 4, 6):
        tick(t, charged)
    assert clicks == [(76, 330)] * 3
    assert ms["mimic_ult"]["kind"] == "忍术"
    tick(7, image("f028_coins_live"))
    tick(8, image("f049_flash_live"))
    assert clicks.count((74, 376)) == 1
    assert ms["mimic_ult"]["kind"] == "双焰"


def test_mimic_no_early_press_after_recharge_or_role_swap():
    _, tick, clicks, ms = engine()
    tick(0, image("f036_boss2_live"))
    tick(1, crane(False))
    assert (76, 330) not in clicks
    assert "ult_opened_ts" not in ms["mimic_ult"]
    tick(1.3, crane())
    tick(2, crane())
    assert clicks.count((76, 330)) == 1
    assert ms["mimic_ult"]["kind"] == "伊鹤"


def test_mimic_full_top_orb_uses_correct_mask_size_and_never_overrides_a_gap():
    i = blank()
    cv2.circle(i, (63, 67), 28, (0, 0, 234), -1)
    cv2.circle(i, (63, 67), 53, (255, 255, 255), 7)
    assert CombatAdapter.mimic_ult_ready_xy(i) == (63, 67)
    i[255:420, :160] = image("ult_upper_gap")
    assert CombatAdapter.mimic_ult_ready_xy(i) is None


def test_mimic_double_flame_takes_both_upper_branches_and_one_finisher():
    _, tick, clicks, ms = engine()
    tick(0, image("f036_boss2_live"))
    fork = blank()
    for x, y in CombatAdapter.ULT_SUB_ORBS:
        cv2.circle(fork, (x, y+41), 32, (20, 190, 248), -1)
    fork = cv2.cvtColor(fork, cv2.COLOR_HSV2BGR)
    for t in (1.7, 1.9, 4.7):
        tick(t, fork)
    third = blank()
    cv2.circle(third, (76, 371), 40, (20, 190, 248), -1)
    third = cv2.cvtColor(third, cv2.COLOR_HSV2BGR)
    for t in (7, 7.4):
        tick(t, third)
    assert [p for p in clicks if p[0] < 300 and p[1] < 500] == [
        (74, 376), (185, 291), (185, 291), (76, 371)
    ]
    assert ms["mimic_ult"]["burst_3rd_logged"]


def purple(dy, button, dots=0, *, ring=True, link=False):
    i = blank()
    i[67:79, 430:808] = (0, 15, 210)
    i[591:645, 494:548] = ninja_combat._template(button)[:, :, None]
    if ring:
        cv2.circle(i, (80, 338+dy), 54, (255, 255, 255), 7)
    for x, y in [(126, 408), (159, 388), (175, 357), (173, 326)][:dots]:
        cv2.circle(i, (x, y+dy), 11, (241, 215, 249), -1)
    if link:
        i[594:646, 610:662] = ninja_combat._template("link")[:, :, None]
    return i


@pytest.mark.parametrize("dy", [0, 41])
@pytest.mark.parametrize("label", ["拟态特训", "召令悬赏(SS+)", "每日悬赏", "家族首领"])
def test_same_purple_combo_across_activities(label, dy):
    _, tick, clicks, _ = engine(label)
    for t in (0, .25, .45):
        tick(t, purple(dy, "attack"))
    assert clicks == [(520, 619)]
    tick(.7, purple(dy, "defend", link=True))
    tick(1, purple(dy, "defend"))
    # 两段实录中最上方两颗先亮，底部两颗约 0.2 秒后才出现。
    growing = purple(dy, "defend", 4)
    growing[375+dy:420+dy, 113:173] = 0
    tick(2.7, growing)
    assert not ninja_combat.charges(growing, dy)
    for t, n in [(3, 4), (4.3, 4), (5, 3), (7, 2), (9, 1), (11, 0)]:
        tick(t, purple(dy, "defend", n))
    for t in (13, 13.4):
        tick(t, purple(dy, "defend", ring=False))
    opening = ((74, 376) if dy else (76, 330)) if label == "拟态特训" else (80, 338+dy)
    skills = [p for p in clicks if p[1] < 500 or 400 < p[0] < 900]
    assert skills == [(520, 619), (636, 620), opening] + [(80, 338+dy)] * 4 + [(520, 619)]


@pytest.mark.parametrize("dy", [0, 41])
def test_mimic_weili_full_ring_is_not_proof_of_an_active_ult(dy):
    _, tick, clicks, _ = engine()
    i = blank()
    cv2.circle(i, (80, 338+dy), 54, (255, 255, 255), 7)
    i[312+dy:364+dy, 54:106] = ninja_combat._template("weili")[:, :, None]
    assert mimic_combat.gauge(i).ready
    tick(0, i)
    s = ninja_combat._template("flying_sword")
    for t, art in [(1.5, s//2), (2, s), (2.1, s), (4, s)]:
        i[324+dy:376+dy, 192:244] = art[:, :, None]
        tick(t, i)
    assert clicks == [((74, 376) if dy else (76, 330)), (218, 350+dy), (218, 350+dy)]


def test_bounty_manual_relay_starts_fresh_even_during_burst():
    _, tick, clicks, _ = engine("每日悬赏")
    tick(0, purple(0, "defend"))
    tick(.5, image("f036_boss2_live"))
    assert clicks[:2] == [(80, 338), (74, 376)]


def test_mimic_purple_follows_the_ring_when_portrait_collapses():
    _, tick, clicks, _ = engine()
    tick(0, purple(41, "defend"))
    for t, n in [(2, 4), (4, 3), (6, 2), (8, 1)]:
        tick(t, purple(0, "defend", n))
    assert clicks == [(74, 376)] + [(80, 338)] * 4


def test_bounty_can_pick_up_a_weili_ult_already_in_progress():
    _, tick, clicks, _ = engine("每日悬赏")
    i = blank()
    cv2.circle(i, (80, 338), 54, (255, 255, 255), 7)
    i[312:364, 54:106] = ninja_combat._template("weili")[:, :, None]
    i[324:376, 192:244] = ninja_combat._template("flying_sword")[:, :, None]
    tick(2, i)
    assert clicks == [(218, 350)]


def test_purple_flash_during_second_strike_cannot_reopen_ult():
    _, tick, clicks, _ = engine()
    tick(0, purple(0, "defend"))
    tick(3, purple(0, "defend", 4))
    partial = purple(0, "defend", 4)
    cv2.ellipse(partial, (80, 338), (54, 54), 0, 30, 68, (0, 0, 0), 10)
    assert not mimic_combat.gauge(partial).ready
    tick(3.5, partial)
    tick(4.5, purple(0, "defend", 3))
    assert clicks == [(76, 330), (80, 338), (80, 338)]


def test_mixed_yellow_white_ult_at_first_boss_needs_no_manual_start():
    _, tick, clicks, ms = engine()
    i = blank()
    i[285:465, :160] = image("ult_mixed_ring")
    g = mimic_combat.gauge(i)
    assert (g.white, g.gold) == (45, 98)
    tick(0, i, False)
    tick(1, i, False)
    assert not clicks
    tick(2, i)
    tick(2.2, i)
    tick(2.4, i)
    assert clicks == [(74, 376)]
    tick(3.6, i)
    assert clicks == [(74, 376)] * 2
    assert ms["mimic_ult"]["retries"] == 1
