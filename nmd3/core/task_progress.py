"""Status shown to the player; never confuse a checkpoint with disabled or time-gated work."""


def progress_state(task_id, status, summary):
    text = summary or ""
    # 余量未达到底价仍需调度复查。每日奖励已核验时单独显示等待状态。
    if (task_id == "mimic_training" and status == "partial"
            and "每日目标已全领(已核验)" in text and "已核验保留核心待复查价格" in text):
        return "waiting"
    if status not in ("ok", "skipped"):
        return status
    if status == "skipped" and "配置已关闭" in text:
        return "skipped"
    if task_id == "mimic_training":
        if "活动已结束" in text:
            if "任务奖励已核验无待领" in text:
                return "completed"
            if status == "ok" or "今日已完成(checkpoint" in text:
                return "checked"
        if "特训点已清零" in text or "特训点复查倒计时" in text:
            return "waiting"
        if status == "ok" or "今日已完成(checkpoint" in text:
            return "checked"
    if task_id in ("ninja_cabin_training", "beast_patrol"):
        if status == "ok" or "今日已完成(checkpoint" in text or "倒计时未到" in text:
            return "waiting"
    if task_id == "weekend_event" and "一至三星今日次数已满" in text:
        return "completed"
    if task_id in ("mail_claim", "red_dot_sweep", "redeem_codes", "clan_league", "juesheng_xialu", "village_trial") or (task_id == "weekend_event" and "非周末时段" not in text):
        if status == "ok" or "今日已完成(checkpoint" in text:
            return "checked"
    if task_id == "region_hangup" and status == "ok" and "已核验全部启用目标达到次数上限" not in text:
        return "checked"
    if task_id == "call_bounty_camp" and status == "ok" and not any(k in text for k in ("SS+ 悬赏次数已满", "SS+专蹲完成")):
        return "checked"
    if task_id == "arena_daily" and not any(k in text for k in ("已领排行榜奖励", "排行榜奖励今日已领(已核验)")):
        if "昨日排行榜奖励已补领" in text or "等待北京时间21:00排行榜奖励" in text:
            return "waiting"
    if task_id == "battlepass_claim":
        import re
        m = re.search(r"今日试炼进度\s*[:：]?\s*(\d+)", text)
        if m and int(m[1]) < 150:
            return "waiting"
    if task_id == "wudao_dahui" and "今日无进行中的武道大会淘汰赛" in text:
        return "checked"
    if any(s in text for s in ("未到北京时间21:00", "待开放后定时补做", "待后续赛事阶段", "当前非家族战开放窗口(before_start")):
        return "waiting"
    if status == "skipped" and "今日已完成(checkpoint" in text:
        return "completed"
    if status == "ok":
        return "completed"
    return status
