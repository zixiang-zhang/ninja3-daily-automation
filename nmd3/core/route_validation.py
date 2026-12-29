"""Training evidence and eligibility shared by replay, selection and the GUI."""

import hashlib
import json


def _training_identity(route):
    """Bind a verification result to the inputs and playback settings tested."""
    payload = [route.map_name, route.difficulty, route.segment, route.battle_effect,
               route.season_effect, route.clock_mode, route.clock_source, route.preserve_key_holds,
               route.recording_video, route.visual_trace, route.video_alignment_offset, route.end_marker_t,
               route.host_key_curves, route.spatial_anchors, route.rope_entry_t, route.slide_transitions,
               [[f.t, f.events] for f in route.touch_frames]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def training_streak(route, endpoint_ok, timing):
    """Only count repeatable runs of the same captured input and map setup."""
    identity = _training_identity(route)
    previous = route.comparison.get("repeatability", {})
    count = (previous.get("passes", 0) if previous.get("identity") == identity
             and previous.get("timing_ok") else 0)
    accurate = bool(timing.get("expected") and timing.get("sent") == timing["expected"]
                    and not timing.get("collapsed_presses")
                    and timing.get("scheduled_max_error_ms") is not None
                    and timing["scheduled_max_error_ms"] <= 40.
                    and timing.get("hold_max_abs_error_ms") is not None
                    and timing["hold_max_abs_error_ms"] <= 20.)
    return {"identity":identity, "timing_ok":accurate,
            "passes":min(2, count + 1) if endpoint_ok and accurate else 0}


def spatial_passed(report):
    return bool(isinstance(report, dict) and report.get("anchors_ok") is True
                and report.get("branch_ok") is True and not report.get("rescue_flashes"))


def eligible_match_route(route, difficulty, map_name, segment):
    repeat = route.comparison.get("repeatability")
    if route.preserve_key_holds and repeat is None:
        return False
    if repeat is not None and current_passes(route) != 2:
        return False
    spatial=route.comparison.get("spatial")
    spatial_required=bool(route.spatial_anchors or route.rope_entry_t is not None or spatial is not None)
    if spatial_required and (not spatial_passed(spatial) or route.comparison.get("spatial_quality_pending")):
        return False
    return bool(difficulty and map_name and not route.is_template and not route.capture_error
        and route.validation_state=="verified" and not route.legacy_menu_preamble()
        and bool(route.comparison.get("endpoint_ok"))
        and route.difficulty==difficulty and route.map_name==map_name and route.segment==segment
        and segment in ("first","second") and route.end_marker=="shop")


def apply_verification(route, outcome, result, root, log):
    """Update one in-memory route. The UI owns cancellation and persistence."""
    from nmd3.core.route_sync import compare_route_videos

    endpoint_ok = (route.segment in ("first", "second") and outcome == "shop"
                   and not route.capture_error)
    spatial = result.get("spatial")
    if route.spatial_anchors or route.rope_entry_t is not None or spatial is not None:
        endpoint_ok = endpoint_ok and spatial_passed(spatial)

    comparison = None
    if result:
        log("正在对比原录像与验证录像…")
        comparison = compare_route_videos(
            route, result.get("video", ""), result.get("offset", 0.), root,
            endpoint_ok, replay_trace=result.get("trace", ""))
    if not comparison:
        comparison = dict(green=False, percent=0., matched=0, total=0, first_mismatch=None)
    comparison["endpoint_ok"] = endpoint_ok
    if spatial is not None:
        comparison["spatial"] = spatial
    route.last_verification_video = result.get("video", "")
    route.last_verification_trace = result.get("trace", "")
    route.last_verification_offset = result.get("offset", 0.)
    route.last_verification_result = outcome or "未完成"
    route.last_input_timing = result.get("input_timing", {})
    route.last_verification_input_timing = result.get("input_timing_path", "")

    # Capture the prior streak before replacing its comparison.
    ready = endpoint_ok
    if route.touch_frames:
        repeat = training_streak(route, endpoint_ok, route.last_input_timing)
        comparison["repeatability"] = repeat
        ready = repeat["passes"] == 2
    route.comparison = comparison
    route.validation_state = "verified" if ready else "draft"
    if ready:
        route.end_marker = "shop"
    log(verification_summary(route)[0])


def review_point(route):
    """Prioritize measured deviations over missing samples and visual noise."""
    result = route.comparison
    report = result.get("spatial") or {}
    missed = [row for row in report.get("applied", [])
              if not row.get("position_verified") and "t" in row]
    times = [row["t"] for row in missed if row.get("observed_px") is not None]
    times.extend(report.get("rescue_flashes") or [])
    if not report.get("branch_ok", True) and report.get("expected_rope") is not None:
        times.append(report["expected_rope"])
    if times:
        return min(times), "landing"
    if missed:
        return missed[0]["t"], "unobserved"
    if route.last_input_timing.get("first_timing_error_s") is not None:
        return route.last_input_timing["first_timing_error_s"], "timing"
    return result.get("first_mismatch"), "visual"


def current_passes(route):
    repeat = route.comparison.get("repeatability")
    if (not repeat or not repeat.get("timing_ok")
            or repeat.get("identity") != _training_identity(route)):
        return 0
    return repeat.get("passes", 0)


def verification_summary(route):
    """Status message and theme color, shared by the list and the result pane."""
    if route is None:
        return "还没有跑法，先在单人训练录一段。", "text_sub"
    if route.capture_error:
        return "录制条件未核验，请重新录制。", "danger"
    result = route.comparison
    repeat = result.get("repeatability", {})
    if repeat and repeat.get("identity") != _training_identity(route):
        return "跑法或战场条件已变，请重新验证。", "warn"
    if result.get("spatial_quality_pending"):
        return "上次落板位置有偏差，请重新验证。", "warn"
    if eligible_match_route(route, route.difficulty, route.map_name, route.segment):
        return "已通过验证，可在下方选择这条跑法。", "success_hover"
    if repeat.get("passes") == 1:
        return "单人训练通过 1/2，回到选图页再验证一次。", "warn"
    if result.get("endpoint_ok") and repeat.get("timing_ok") is False:
        return "已到店，触控有漏帧或错拍。请查看按键明细。", "danger"
    spatial = result.get("spatial") or {}
    if route.last_verification_result == "relay":
        return "途中进入接力，保留草稿。", "danger"
    point, issue = review_point(route)
    if issue == "landing":
        return f"第 {point:.2f} 秒附近落点或分支异常，保留草稿。", "danger"
    if issue == "unobserved":
        return f"第 {point:.2f} 秒的起跳位置缺少证据，请对照录像。", "warn"
    if spatial and not spatial.get("branch_ok"):
        return "落板分支不同或出现额外救场，保留草稿。", "danger"
    if result or route.last_verification_result:
        return "未通过训练验证，保留草稿。", "danger"
    return "待验证，连续通过两次单人训练后可用于匹配。", "text_sub"
