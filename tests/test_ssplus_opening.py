"""Runway decisions on synthetic 1280×720 scenes, without a game connection."""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from nmd3.tasks.base import CombatAdapter
from nmd3.tasks.ssplus import combat_tick
from nmd3.tasks.ssplus_opening import has_binary_wave, has_coin_row, opening_move


def scene(*, rope=True, under=False):
    img = np.full((720, 1280, 3), (140, 205, 185), dtype=np.uint8)
    if rope and not under:
        img[592:648, 178:204] = 255
    if under:
        img[592:650, 1078:1104] = 255
        img[596:622, 1062:1078] = 255
    return img


def binary(img, count):
    for i in range(count):
        x, y = 930 + i*62, 300 + i*90
        img[y:y+35, x:x+35] = 8
        img[y+6:y+29, x+12:x+22] = (0, 0, 190)
    return img


def test_first_two_rows_no_jump_no_probe_even_with_orange_background():
    img = scene(rope=False)
    img[50:93, :] = (0, 89, 246)
    for y in (420, 461):
        for x in range(345, 1150, 42):
            cv2.circle(img, (x, y), 19, (194, 219, 238), -1)
    nav = Mock()
    ca = CombatAdapter(nav)
    ms = {}
    for now in (0, 3, 5, 9, 15, 23):
        combat_tick(ca, img, "召令悬赏(SS+)", now, now, ms, {}, 0.)
    nav.adb.tap.assert_not_called()


def test_binary_needs_multiple_glyphs_and_the_actual_down_arrow():
    assert not has_binary_wave(binary(scene(), 1))
    assert has_binary_wave(binary(scene(), 2))
    assert opening_move(CombatAdapter, binary(scene(rope=False), 2), {}, 12, False) is None


@pytest.mark.parametrize("dt", [0, 10, 35])
def test_binary_uses_wave_clock_for_exactly_down_up_down_up(dt):
    state = {}
    down = binary(scene(), 2)
    under = scene(under=True)
    assert opening_move(CombatAdapter, down, state, dt, False) is None
    assert opening_move(CombatAdapter, down, state, dt+.85, False) is None
    assert opening_move(CombatAdapter, down, state, dt+1.25, False).xy == CombatAdapter.FLIP_XY
    assert opening_move(CombatAdapter, down, state, dt+1.6, False) is None
    assert opening_move(CombatAdapter, under, state, dt+2, False) is None
    assert opening_move(CombatAdapter, under, state, dt+3, False).xy == CombatAdapter.JUMP_XY
    assert opening_move(CombatAdapter, under, state, dt+3.2, False) is None
    assert opening_move(CombatAdapter, under, state, dt+3.7, False) is None
    assert opening_move(CombatAdapter, scene(), state, dt+4, False).xy == CombatAdapter.FLIP_XY
    assert opening_move(CombatAdapter, scene(), state, dt+5.5, False) is None
    assert opening_move(CombatAdapter, under, state, dt+5.6, False).xy == CombatAdapter.JUMP_XY
    assert opening_move(CombatAdapter, down, state, dt+6, False) is None


def test_skipped_binary_window_does_not_flip_late():
    state = {}
    wave = binary(scene(), 2)
    for now in [6, 9.2, 10.6]:
        assert opening_move(CombatAdapter, wave, state, now, False) is None


def test_no_opening_actions_on_relay_or_after_boss():
    for state, bar in [({}, True), ({"boss_seen": True}, False), ({"relay": True}, False)]:
        for img in (binary(scene(), 2), laser(), sparks()):
            assert opening_move(CombatAdapter, img, state, 10, bar) is None
        assert "binary_due" not in state


def sparks():
    img = scene()
    img[135:526, :] = 0
    for x in (79, 1180):
        cv2.circle(img, (x, 451), 24, (232, 155, 88), -1)
    return img


def test_dragon_requires_both_sparks_against_the_dark_sky():
    img = sparks()
    img[140:349] = 170
    assert opening_move(CombatAdapter, img, {}, 10, False) is None
    img = sparks()
    img[390:505, 0:160] = 0
    assert opening_move(CombatAdapter, img, {}, 10, False) is None


def test_dragon_holds_below_the_second_flash_and_checks_up_arrow():
    state = {}
    assert opening_move(CombatAdapter, sparks(), state, 10, False).xy == CombatAdapter.FLIP_XY
    below = scene(under=True)
    assert opening_move(CombatAdapter, below, state, 14.4, False) is None
    assert opening_move(CombatAdapter, scene(), state, 15.5, False) is None
    assert opening_move(CombatAdapter, below, state, 15.6, False).xy == CombatAdapter.JUMP_XY
    assert opening_move(CombatAdapter, below, state, 16.5, False).xy == CombatAdapter.JUMP_XY
    assert opening_move(CombatAdapter, below, state, 18, False) is None


def test_petal_flash_requires_a_large_area_and_triggers_once():
    state = {}
    img = scene()
    img[120:240, 260:580] = (200, 111, 242)
    assert opening_move(CombatAdapter, img, state, 6, False) is None
    img[120:400, 260:1150] = (200, 111, 242)
    assert opening_move(CombatAdapter, img, state, 6.7, False).xy == CombatAdapter.FLIP_XY
    assert opening_move(CombatAdapter, img, state, 7.2, False) is None
    below = scene(under=True)
    assert opening_move(CombatAdapter, below, state, 8.5, False) is None
    assert opening_move(CombatAdapter, below, state, 10.1, False).xy == CombatAdapter.JUMP_XY


def silver_coins(img, start=450, pitch=30):
    img[403:462, 370:] = 38
    for x in range(start, 1266, pitch):
        img[412:450, x:x+15] = 215
    return img


def laser():
    img = scene(rope=False)
    img[393:398, 16:1250] = (250, 95, 180)
    return silver_coins(img)


def test_dog_laser_slides_only_on_the_ground_once_no_jump_or_drift():
    state = {}
    img = laser()
    move = opening_move(CombatAdapter, img, state, 2.9, False)
    adb = Mock()
    move.perform(adb)
    adb.tap.assert_called_once_with(*CombatAdapter.FLIP_XY, jitter=0, delay_after=.02)
    adb.swipe.assert_not_called()
    adb.tap_burst.assert_not_called()
    assert opening_move(CombatAdapter, img, state, 3.5, False) is None
    for y in (scene(), scene(under=True)):
        y[393:398] = img[393:398]
        assert opening_move(CombatAdapter, y, {}, 4, False) is None


def test_purple_background_or_short_ray_is_not_the_laser():
    img = laser()
    img[:, 700:] = 0
    assert opening_move(CombatAdapter, img, {}, 3, False) is None
    img[222:438] = (250, 95, 180)
    assert opening_move(CombatAdapter, img, {}, 3, False) is None


def cave():
    img = scene()
    img[84:465] = (167, 125, 43)
    img[370:460] = (168, 159, 36)
    return img


def test_phoenix_triple_jump_precedes_feathers_and_needs_a_continuous_cave():
    state = {}
    img = cave()
    assert opening_move(CombatAdapter, img, state, 5.4, False) is None
    assert opening_move(CombatAdapter, img, state, 5.8, False) is None
    assert opening_move(CombatAdapter, img, state, 6.3, False) is None
    move = opening_move(CombatAdapter, img, state, 6.5, False)
    assert move.delay == pytest.approx(.25)
    adb = Mock()
    move.perform(adb)
    adb.tap_burst.assert_called_once_with([CombatAdapter.JUMP_XY] * 3, jitter=0, gap_sec=.18)
    assert opening_move(CombatAdapter, img, state, 6.65, False) is None


def test_year_beast_warning_or_lag_does_not_trigger_phoenix_jump():
    state = {}
    assert opening_move(CombatAdapter, cave(), state, 5.4, False) is None
    warning = scene()
    warning[85:462] = (0, 10, 255)
    assert opening_move(CombatAdapter, warning, state, 5.8, False) is None
    assert opening_move(CombatAdapter, cave(), state, 6.4, False) is None
    assert opening_move(CombatAdapter, cave(), {"rope_since": 5.4}, 8.2, False) is None


def test_dog_does_not_slide_after_rope_was_seen():
    state = {}
    assert opening_move(CombatAdapter, scene(), state, 5, False) is None
    assert opening_move(CombatAdapter, laser(), state, 8, False) is None


def test_cherry_grove_precedes_flash_and_requires_blue_sky():
    img = scene()
    img[130:203, 364:825] = (209, 142, 238)
    assert opening_move(CombatAdapter, img, {}, 5.4, False) is None
    img[214:391, 131:865] = (235, 195, 134)
    state = {}
    assert opening_move(CombatAdapter, img, state, 5.4, False).xy == CombatAdapter.FLIP_XY
    below = scene(under=True)
    assert opening_move(CombatAdapter, below, state, 8.8, False) is None
    assert opening_move(CombatAdapter, below, state, 9.5, False).xy == CombatAdapter.JUMP_XY


def test_opening_action_breaks_bar_streak_and_does_not_spend_skills():
    nav = Mock()
    ca = CombatAdapter(nav)
    state = {"bar_frames": 1}
    taps = {}
    assert combat_tick(ca, sparks(), "召令悬赏(SS+)", 50, 10, state, taps, 9.0) == 9.0
    assert not taps and state["bar_frames"] == 0
    nav.adb.tap.assert_called_once_with(*ca.FLIP_XY, jitter=0, delay_after=.02)


@pytest.mark.parametrize("front,delay", [(488, 0), (787, .2), (1090, .45)])
def test_laser_slide_aligns_to_second_coin_row(front, delay):
    img = laser()
    silver_coins(img, front)
    move = opening_move(CombatAdapter, img, {}, 3.1, False)
    assert move.delay == pytest.approx(delay)


def test_slow_frame_shortens_phoenix_wait():
    state = {}
    assert opening_move(CombatAdapter, scene(rope=False), state, 4.8, False) is None
    assert opening_move(CombatAdapter, cave(), state, 5.45, False) is None
    move = opening_move(CombatAdapter, cave(), state, 6.55, False)
    assert move.taps == 3
    assert move.delay == 0.


@pytest.mark.parametrize("pitch", [29, 30, 40])
def test_two_coin_rows_block_fake_boss_and_hazards_even_with_rope_arrow(pitch):
    nav, state, taps = Mock(), {}, {}
    ca = CombatAdapter(nav)
    for t in (1, 1.4, 1.8, 2.2, 2.6, 3, 3.4, 3.8, 4.2):
        img = silver_coins(sparks(), pitch=pitch)
        assert has_coin_row(img)
        img[62:85] = 0
        img[67:79, 430:808] = (0, 15, 210)
        combat_tick(ca, img, "召令悬赏(SS+)", t, t, state, taps, 0.)
    assert not nav.adb.method_calls
    assert not state.get("boss_seen") and not state.get("under_rope")
    assert opening_move(ca, sparks(), state, 4.5, False) is None
    assert opening_move(ca, sparks(), state, 5.3, False).xy == ca.FLIP_XY


def test_dog_laser_without_coins_cannot_trigger_a_slide():
    img = laser()
    img[404:470] = 0
    assert opening_move(CombatAdapter, img, {}, 3.1, False) is None
