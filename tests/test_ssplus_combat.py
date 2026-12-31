"""Offline 1280×720 SS+ HUD and relay regressions. No device or account required."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from nmd3.tasks.base import CombatAdapter
from nmd3.tasks import ssplus


def frame(*, bar=False, offset=0, orb=None, button=None, dots=0):
    img = np.zeros((720, 1280, 3), np.uint8)
    if bar:
        img[67:79, 430:808] = (0, 15, 210)
    if orb:
        xy = (80, 338 + offset)
        if orb == "ready":
            xy = (74, 333 + offset)
        color = (0, 178, 255) if orb == "gold" else (0, 58, 238)
        if orb != "purple":
            cv2.circle(img, xy, 41 if orb == "gold" else 25, color, -1)
        ring = (0, 197, 255) if orb == "ready" else (255, 255, 255)
        cv2.circle(img, xy, 54, ring, 7)
    if button:
        icon = ssplus._template(button)
        assert icon is not None
        img[591:645, 494:548] = icon[:, :, None]
    for x, y in [(126, 408), (159, 388), (175, 357), (173, 326)][:dots]:
        cv2.circle(img, (x, y + offset), 11, (241, 215, 249), -1)
    return img


def engine(*, warning=False):
    clicks = []
    adb = SimpleNamespace(tap=lambda x, y, **kw: clicks.append((x, y)))
    ca = CombatAdapter(SimpleNamespace(adb=adb))
    ca.has_boss_warning_banner = Mock(return_value=warning)
    ms, taps = {}, {}

    def tick(t, img):
        with patch("nmd3.tasks.base.time.time", return_value=1000 + t):
            ca._perform_auto_combat_tick(img, 0, "召令悬赏(SS+)", True, t, 0, taps, mvp_state=ms)
    return tick, clicks


@pytest.mark.parametrize("dy", [0, 41])
def test_ssplus_stays_grounded_until_real_bar_then_11_and_third(dy):
    tick, clicks = engine()
    orange = frame(orb="ready", offset=dy)
    orange[51:94, 430:830] = (0, 68, 247)
    assert CombatAdapter.has_boss_hp_bar(orange)
    assert not ssplus.boss_bar(orange)
    for t in range(22):
        tick(t, orange)
    full = frame(bar=True, orb="ready", offset=dy)
    tick(22, full)
    tick(22.2, orange)
    tick(22.4, full)
    assert clicks == []
    tick(22.6, full)
    assert clicks == [(74, 333 + dy)]
    active = frame(bar=True, orb="active", offset=dy)
    tick(24.3, active)
    tick(25, active)
    tick(27.3, active)
    assert clicks[1:] == [(185, 250 + dy)] * 2
    tick(28, frame(orb="gold", offset=dy))
    assert len(clicks) == 3
    third = frame(bar=True, orb="gold", offset=dy)
    for t in (29, 29.3, 29.6):
        tick(t, third)
    assert clicks[3:] == [(76, 330 + dy)]


def weili_frame(dy, *, middle=None, bar=True):
    img = frame(bar=bar, orb="active", offset=dy)
    img[312+dy:364+dy, 54:106] = ssplus._template("weili")[:, :, None]
    if middle:
        sword = ssplus._template("flying_sword")
        if middle == "dark":
            sword = sword // 2
        img[324+dy:376+dy, 192:244] = sword[:, :, None]
    return img


@pytest.mark.parametrize("dy", [0, 41])
def test_weili_uses_only_lit_middle_swords_until_the_fan_closes(dy):
    tick, clicks = engine()
    full = weili_frame(dy)
    lit = weili_frame(dy, middle="lit")
    dark = weili_frame(dy, middle="dark")
    tick(0, weili_frame(dy, middle="lit", bar=False))
    tick(1, full)
    assert not clicks
    tick(1.3, full)
    tick(3, dark)
    for t in (4, 6, 8, 10):
        tick(t, lit)
        tick(t+.2, lit)
        tick(t+1.4, dark)
    for t in (12, 14, 16):
        tick(t, full)
    assert clicks == [(80, 338+dy)] + [(218, 350+dy)] * 4


def test_orange_cast_corrected_on_reveal_before_double_flame_fallback():
    tick, clicks = engine()
    for t in (0, .3):
        tick(t, frame(bar=True, orb="ready"))
    tick(2, weili_frame(0, middle="lit"))
    tick(4, frame(bar=True, orb="gold"))
    assert clicks == [(74, 333), (218, 350)]


def test_weili_relay_flash_keeps_first_frame_identification():
    tick, clicks = engine()
    tick(0, weili_frame(0))
    tick(.4, frame(bar=True, orb="ready"))
    tick(2, frame(bar=True, orb="active"))
    tick(3, weili_frame(0, middle="lit"))
    assert clicks == [(74, 333), (218, 350)]


@pytest.mark.parametrize("label", ["每日悬赏", "召令悬赏(S)"])
def test_weili_in_regular_bounty_does_not_switch_to_daily_11(label):
    ca = CombatAdapter(SimpleNamespace(adb=Mock()))
    ms, taps = {"ult_opened_ts": 1000.}, {}
    for t, icon in [(2, "lit"), (3.5, "dark"), (4, "lit"), (7, None)]:
        with patch("nmd3.tasks.base.time.time", return_value=1000+t):
            ca._perform_auto_combat_tick(weili_frame(0, middle=icon), 0, label, True,
                                         t, 1014.5, taps, bounty_mvp_burst=True, mvp_state=ms)
    assert [call.args for call in ca.nav.adb.tap.call_args_list] == [(218, 350)] * 2


def test_regular_bounty_weili_opens_from_full_meter_then_only_middle():
    ca = CombatAdapter(SimpleNamespace(adb=Mock()))
    ms, taps = {}, {}
    full = weili_frame(0)
    cv2.circle(full, (80, 338), 54, (0, 197, 255), 9)
    until = 0.
    for t, img in [(0, full), (4, weili_frame(0, middle="lit")), (16, weili_frame(0))]:
        with patch("nmd3.tasks.base.time.time", return_value=1000+t):
            until, _, _ = ca._perform_auto_combat_tick(img, 0, "每日悬赏", True, t,
                                                        until, taps, bounty_mvp_burst=True, mvp_state=ms)
    assert [call.args for call in ca.nav.adb.tap.call_args_list] == [(80, 338), (218, 350)]


def test_bar_without_energy_is_not_a_cast_and_top_meter_is_not_a_button():
    tick, clicks = engine()
    img = frame(bar=True)
    cv2.circle(img, (63, 67), 54, (255, 255, 255), 8)
    for t in (0, 1, 3):
        tick(t, img)
    assert clicks == []
    tick(4, frame(bar=True, orb="ready", offset=41))
    assert clicks == [(74, 374)]


@pytest.mark.parametrize("dy", [0, 41])
def test_purple_switch_before_cast_and_only_strike_visible_charges(dy):
    tick, clicks = engine()
    def purple(t, button=None, dots=0):
        tick(t, frame(bar=True, orb="purple", offset=dy, button=button, dots=dots))
    purple(0, "attack")
    purple(.2, "attack")
    purple(.4)
    purple(.6, "attack")
    assert clicks == [(520, 619)]
    purple(1, "defend")
    purple(2)
    assert clicks[1:] == [(80, 338 + dy)]
    for t, n in ((3, 4), (3.3, 4), (5, 3), (7, 2), (9, 1), (11, 0), (13, 0)):
        purple(t, "defend", n)
    assert clicks[1:] == [(80, 338 + dy)] * 5


def test_already_in_attack_never_toggles_back():
    tick, clicks = engine()
    for t in (0, .2, .5):
        tick(t, frame(bar=True, orb="purple", button="defend"))
    assert clicks == [(80, 338)]


def test_red_moon_cannot_veto_a_verified_bar_on_relay():
    tick, clicks = engine(warning=True)
    tick(0, frame(orb="purple", button="attack"))
    tick(1, frame(bar=True, orb="purple", button="attack"))
    tick(1.3, frame(bar=True, orb="purple", button="attack"))
    tick(2, frame(bar=True, orb="purple", button="defend"))
    assert clicks == [(520, 619), (80, 338)]


def test_purple_guard_after_finisher_holds_until_new_full_charge():
    tick, clicks = engine()
    active = frame(bar=True, orb="purple", button="defend")
    tick(0, active)
    tick(.2, active)
    tick(4, frame(bar=True, orb="purple", button="defend", dots=1))
    # No wisps during the final slash. The ring is still up.
    tick(13, active)
    tick(16, active)
    tick(19, active)
    assert clicks == [(80, 338), (80, 338)]
    end = frame(bar=True, button="defend")
    tick(21, end)
    tick(21.4, end)
    assert clicks[-1] == (520, 619)
    for t in (21.8, 25, 28):
        tick(t, frame(bar=True, button="attack"))
    assert clicks.count((520, 619)) == 1
    tick(51, frame(bar=True, orb="purple", button="attack"))
    assert clicks.count((520, 619)) == 2
    tick(52, active)
    assert clicks[-1] == (80, 338)


def test_pending_weapon_takes_priority_over_switching_to_guard():
    tick, clicks = engine()
    active = frame(bar=True, orb="purple", button="defend")
    tick(0, active)
    tick(.3, active)
    tick(4, frame(bar=True, orb="purple", button="defend", dots=1))
    end = frame(bar=True, button="defend")
    tick(21, end)
    pending = end.copy()
    cv2.circle(pending, (380, 622), 52, (255, 255, 255), 7)
    tick(21.4, pending)
    assert clicks[-1] == (380, 622)
    tick(22, end)
    assert clicks[-1] == (520, 619)


def add_link(img):
    img[594:646, 610:662] = ssplus._template("link")[:, :, None]


@pytest.mark.parametrize("layout", [ssplus._WEAPONS, ssplus._LEFT_WEAPONS])
def test_refreshed_weapons_and_link_during_purple_burst(layout):
    tick, clicks = engine()
    img = frame(bar=True, orb="purple", button="defend")
    for xy in layout:
        cv2.circle(img, xy, 52, (255, 255, 255), 6)
    add_link(img)
    tick(0, img)
    tick(.3, img)
    tick(.6, img)
    assert clicks == [(636, 620), (80, 338)]
    img[584:656, 600:672] = 0
    tick(3, img)
    tick(3.4, img)
    assert clicks[2:] == [layout[1], layout[0]]
    assert (520, 619) not in clicks


def test_link_can_recover_mid_ult_and_main_can_fire_again():
    tick, clicks = engine()
    img = frame(bar=True, orb="purple", button="defend")
    tick(0, img)
    tick(.5, img)
    add_link(img)
    tick(4, img)
    assert clicks == [(80, 338), (636, 620)]
    main = frame(bar=True)
    cv2.circle(main, (380, 622), 52, (255, 255, 255), 6)
    tick(5, main)
    tick(5.3, main)
    tick(12, frame(bar=True))
    tick(37, main)
    assert clicks[2:] == [(380, 622), (380, 622)]


def test_cooldown_digits_veto_a_white_background_and_fake_halo():
    img = frame()
    xy = (380, 622)
    cv2.circle(img, xy, 52, (255, 255, 255), 6)
    assert ssplus.weapon_ready(img, xy)
    for x in (366, 386):
        img[609:635, x:x+10] = 255
    assert ssplus.cooldown_digits(img, xy)
    assert not ssplus.weapon_ready(img, xy)


def test_early_link_charge_reserved_for_relay_when_configured():
    ca = CombatAdapter(Mock())
    ms, taps = {"reserve_second_link": True}, {}
    for now in (0, .3, 3.5, 34):
        img = frame(bar=True)
        if now != 3.5:
            add_link(img)
        ssplus.combat_tick(ca, img, "召令悬赏(SS+)", now, now, ms, taps, 0.)
    assert ca.nav.adb.tap.call_count == 1
    assert ms["link_used"]


def test_mixed_scroll_only_uses_ssplus_for_selected_grade():
    img = frame()
    icon = ssplus._template("grade")
    assert icon is not None
    img[191:242, 88:178] = icon[:, :, None]
    label = "召令悬赏(S/SS+)"
    assert ssplus.card_label(label, img, 390, 306) == "召令悬赏(SS+)"
    assert ssplus.card_label(label, img, 785, 306) == "召令悬赏(S)"
    assert ssplus.is_ssplus("帮打召令(SS+)")
    for ordinary in ("每日悬赏(A)", "召令悬赏(S)", "清理自持S悬赏", label):
        assert not ssplus.is_ssplus(ordinary)


@pytest.mark.parametrize("suffix,jade,free", [
    ("本局还可接力1次", False, False),
    ("5 5 5", False, False),
    ("每日首次接力免费 5 5 5", False, False),
    ("每日首次接力免费", True, False),
    ("每日首次接力免费", False, True),
    ("单人训练接力免费", False, True),
])
def test_relay_needs_positive_free_evidence(suffix, jade, free):
    assert CombatAdapter._confirmed_free_relay("选择忍者接力 " + suffix, jade) is free


def test_paid_or_unreadable_relay_never_taps_a_portrait():
    img = frame()
    for cue in ("选择忍者接力 跳过", "选择忍者接力 5 5 5 跳过"):
        nav = Mock()
        nav.adb.screencap_fast.return_value = img
        nav.adb.screencap.return_value = img
        nav.vision.has_jade_icon.return_value = False
        nav.vision.read_text_zones.return_value = cue
        nav.detect_page.return_value = "combat_relay"
        nav.tap_text.return_value = False
        ca = CombatAdapter(nav)
        assert not ca.run_until_settled(label="召令悬赏(SS+)", max_seconds=3, allow_free_relay=True)
        nav.tap.assert_not_called()
        nav.adb.tap.assert_not_called()
        assert nav.tap_text.call_args.args[0] == ["跳过"]
