"""Configuration loader, schema, and defaults for NMD3 Daily Assistant."""

from __future__ import annotations

import copy
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger("nmd3.config")

DEFAULT_CONFIG: Dict[str, Any] = {
    "emulator": {
        "ldplayer_dir": "",  # 留空 = 自动搜索本机雷电/MuMu/夜神/BlueStacks/系统ADB
        "instance_index": -1,  # -1 = 自动锁定正在运行的模拟器实例
        "serial": "",  # 留空 = 自动连接对应端口
        "auto_launch_emulator": False,
        "auto_launch_game": True,
        "game_package": "",  # 留空 = 自动识别官服/小米/B站/TapTap/华为等渠道包名
        "game_activity": "",  # 留空 = 自动解析启动入口
    },
    "parity": {
        # 鹦鹉脚本对照补齐项（默认关，未实机验证入口时只巡检免费领取）
        "juesheng_xialu": {"enabled": False, "auto_combat": False, "max_matches": 1, "max_run_seconds": 180},
        "snow_realm_daily": {"enabled": False, "auto_combat": False, "modes": ["single", "multi"], "max_matches_per_mode": 10, "max_run_seconds": 360, "max_total_minutes": 30},
        "abyss_card_timing": {"enabled": False, "timing": "boss", "delay_seconds": 0},
    },
    "parrot": {
        # 鹦鹉脚本(动物V6.1.314)UI 全量复现补齐项。标 TODO 的仅保存配置、任务逻辑未实现，
        # 勾选不会触发任何游戏操作；默认值与鹦鹉界面当前值一致，高风险项默认关。
        "verify": {
            "card_key": "",  # TODO(未实现): 鹦鹉卡号1输入框，本项目免费开源无需卡密，仅复现 UI
            "uninstall_hms": False,  # TODO(未实现): 卸载华为登录插件(HMS)
            "uninstall_oppo": False,  # TODO(未实现): 卸载OPPO登录插件(移动服务)
            "uninstall_honor": False,  # TODO(未实现): 卸载荣耀登录插件(荣耀基础服务)
            "clear_storage_cloud": False,  # TODO(未实现): 清理存储空间数据(云手机)
            "authorize_channel_install": False,  # TODO(未实现): 给渠道服游戏中心授权安装未知应用权限
            "clear_screenshots": False,  # TODO(未实现): 清理所有脚本功能截图
        },
        "daily": {
            # 定时/单次总开关仅保留配置兼容(无功能语义)，GUI 已按用户要求去掉控件，
            # 各细项开关在常规日常/商店召唤页各自生效。
        },
        "assembly_rotating": {
            # 集会炒冷饭轮换活动总开关。鹦鹉「(禁止勾选)」只是文案标签，实机可勾选展开
            # (2026-12-21 勾选展开探索)，细项见 rotating_detail；全部 TODO 未实现，默认关。
            "谁是大萌家": False,
            "棋道争锋": False,
            "桌球忍者": False,
            "骑乐无穷": False,
            "万川修行": False,
            "乐斗超级忍": False,
            "寻宝大冒险": False,
            "情报模拟战": False,
            "须弥幻境": False,
        },
        "rotating_detail": {
            # 上列 9 个炒冷饭模块的勾选展开细项(下拉选项/默认值与鹦鹉实机一致)，TODO 未实现。
            # 桌球忍者无子控件(仅注文)，故无细项键。
            "谁是大萌家": {"daily_task": True, "infinite": False},  # 无限打只限做成就任务
            "棋道争锋": {"daily_task": True, "infinite": False},
            "骑乐无穷": {"daily_task": True, "infinite_duel": False},  # 无限对决模式(成就任务)
            "万川修行": {"daily_task": True, "infinite": False},
            "乐斗超级忍": {"daily_task": True, "daily_limit": "限时90分钟", "infinite": False},
            "寻宝大冒险": {
                "hangup_mode": "速刷5层（低配装备+快速进门+跳过BOSS）",
                "daily_task": True,
                "infinite": False,
                "discard_enabled": False,  # 丢弃战利品
                "discard_quality": "绿",
            },
            "情报模拟战": {"daily_task": True, "infinite": False},
            "须弥幻境": {"daily_task": True, "daily_mode": "完成所有任务"},
        },
        "seasonal_detail": {
            # 深渊军团/藏宝图/逆袭悬赏勾选展开细项；总开关沿用 region.seasonal_events 同名键
            # (地区活动页原季节模块内补细项，不平行新增)，TODO 未实现。
            "深渊军团": {
                "interval_minutes": 30,  # 每隔N分钟执行1次
                "use_cards": False,
                "card_count": "3张",
                "card_swipe": "卡牌列表往右滑动4次",
            },
            "藏宝图": {
                "hangup_mode": "2.在其他日常做完后去寻宝界面抢藏宝图",
                "chase_chuansong": True,  # 追传颂
                "chase_shenpin": True,  # 追神品碎片
                "chase_shenpin_grade": "打绝品及以上追碎片",
                "click_interval_ms": 100,
                "infinite_invited": False,  # 无限打被邀请的凡品珍品
                "claim_event_reward": False,
                "shop_jade_refresh": "0次",  # 商店勾玉刷新次数
                "claim_treasure_coin": False,  # 领取寻宝币
                "ninbi_buy": False,  # 忍币购买商品
                "clear_enabled": False,  # 清理藏宝图
                "clear_quality": "珍",
                "clear_mode": "清完指定品质",
                "shenpin_screenshot": False,
                "merge_fragments": False,  # 合成藏宝图碎片(慎用)
                "wheel_dice": False,  # 轮盘扔骰子(独立功能，勾选后其他模块不执行)
                # 品质×属性矩阵 16 格(凡/珍/绝/神 × 云之国/雷王山/海之国/神炎国)，鹦鹉全勾
                **{f"matrix_{q}_{r}": True
                   for q in ("凡品", "珍品", "绝品", "神品")
                   for r in ("云之国", "雷王山", "海之国", "神炎国")},
            },
            "逆袭悬赏": {
                "grade_a": True,  # 逆A
                "grade_s": True,  # 逆S
                "chase": True,  # 追逆袭
                "screenshot_s_plus": False,  # 逆袭S级以上奖励截图
                "click_interval_ms": 20,
                "clear_enabled": True,  # 清理逆袭悬赏(不支持金密令)
                "clear_target": "逆袭A",
            },
        },
        "weekend_detail": {
            # 周末活动细项(鹦鹉集会页)，目标下拉文字与鹦鹉逐项一致；任务侧 TODO 未按细项执行
            "luandou_enabled": True,
            "luandou_goal": "获取3个普通积分箱子后结束任务",
            "tongping_enabled": True,
            "tongping_goal": "完成4个任务后结束任务",
            "duoren_enabled": True,
            "duoren_goal": "完成4个任务后结束任务",
            "guangying_enabled": True,
            "guangying_goal": "完成5个每日任务后结束任务",
            "weituo_enabled": True,  # 忍者委托(只领取奖励，对应任务需要自己勾选)
            "taofa_guizu_enabled": True,  # 讨伐鬼族(自己开房间打，不支持低配小号)
        },
        "workshop": {
            "challenge_10_enabled": False,  # 工坊挑战-跑10局(本期已结束，鹦鹉灰显真禁用) TODO
            # 工坊赏金限时保留兼容；GUI 唯一控件为 assembly.workshop_daily.bounty_challenge_minutes
        },
        "snow_detail": {
            # mode_multi/mode_single(雪落忍界模块区块内)，此处只留两个下拉细项。
            "multi_limit": "限时90分钟",
            "single_mode": "完成每日任务",
        },
        "duel": {
            "jump_interval_1": 400,
            "jump_interval_2": 400,
            "jump_interval_3": 2300,
            "jump_interval_4": 0,
            "relay_second": "无",  # 免费接力第二槽: 无/位置1/位置2
            "wudao_dahui": False,  # 武道大会(开放组别积分赛、冠军竞猜投票与免费奖励)
            # 武道大会细项：积分赛、冠军竞猜与领奖均已实机核验；竞猜奖励弹窗截图待决赛结算实机复核
            "wudao_points": False,  # 武道会真人积分赛独立启用（积分随胜负变动）
            "wudao_guess": True,  # 武道会冠军竞猜（优先投配置名单如秀一，未入围自动投头号种子）
            "wudao_guess_preferred": ["秀一", "无敌小婷婷", "左撇子", "Joe"],  # 冠军竞猜优先投票名单（按顺序匹配）
            "wudao_claim_rewards": True,  # 领取参赛奖励和头像
            "wudao_guess_screenshot": False,  # 竞猜奖励截图
        },
        "clan": {
            "card_pct_enabled": True,
            "card_pct_time": "20:35后",
            "card_normal_enabled": True,
            "card_normal_time": "20:15后",
            "boss_hp_timing": "满血才装备",
            "throw_timing": "开局就扔",
            "equip_method": "逐张卡牌装备(装备过程耗费6秒)",
            "chest_screenshot": True,  # 家族对战箱子奖励截图
            # 混团本参战箱子保留兼容；GUI 唯一开关为 clan.clan_war_auto_join_team(家族战自动参加一场团队战)
            "prep_sss": False,  # TODO(未实现): 备战SSS(忍阶任务，高配云手机/电脑)，独立功能
            "prep_sss_task": "拯救神木[三段跳忍者]",  # 备战SSS单选任务(5选1)
            "prep_sss_limit_minutes": 240,  # 备战SSS任务限时(分钟)
            "clan_league": False,  # 家族联赛巡检(2026-12-21实机家族大厅无入口，防御式按文字找)
            "league_chest_screenshot": True,  # 家族联赛箱子奖励截图 TODO
            "league_team_chest": True,  # 家族联赛混团本参战箱子 TODO
        },
        "settings": {
            "pause_key": "音量-键",  # TODO(未实现): 游戏内暂停快捷键(桌面端暂停已实现)
            "resume_key": "音量+键",  # TODO(未实现): 游戏内继续快捷键
            "version_rollback": "",  # TODO(未实现): 版本回退(鹦鹉版本号列表)
            "data_stats_overlay": True,  # TODO(未实现): 数据统计悬浮窗(桌面端日志/战果已实现)
            "execution_order_enabled": False,  # 自定义执行顺序总开关(runner按execution_order重排)
            "execution_order": [],  # task_id列表，如["clan_daily","mode_3v3","region_hangup"]；未列出的按内置序排在后面
            "region_hangup_duration": "30分钟",
        },
        "squad_extra": {
            # 设置页小队更换补齐项(现有 squad 组只覆盖6项)，TODO 未接线
            "逆袭悬赏位置": {"enabled": False, "slot": 1},
            "武道会位置": {"enabled": False, "slot": 7},
            "深渊军团位置": {"enabled": False, "slot": 9},
            "雪落忍界位置": {"enabled": False, "slot": 2},
            "藏宝图位置": {"enabled": False, "slot": 1},
            "决胜狭路位置": {"enabled": False, "slot": 1},
        },
        "relay_extra": {
            # 设置页忍者接力补齐项，TODO 未接线；slot2="无"表示无第二接力
            "深渊挑战接力": {"enabled": False, "slot1": "位置1", "slot2": "位置1"},
            "异鬼活动接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "逆袭悬赏接力": {"enabled": True, "slot1": "位置1", "slot2": "无"},
            "首领BOSS接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "家族BOSS接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "师徒BOSS接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "深渊军团接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "幽狱永镇接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "拟态特训接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "天权演武接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "海音长鸣接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "镜界百器暗镜接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "藏宝图接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
            "雪落忍界接力": {"enabled": False, "slot1": "位置1", "slot2": "无"},
        },
    },
    "safety": {
        "strict_no_rmb": True,  # Hard-block any real-money ¥ / recharge popup (opt-in 勾玉/龙玉 items work directly when checked!)
        "auto_accept_clan_bounty_invite": True,  # 优先自动接受好友/族员的家族首领与悬赏邀请并进房准备参战(需在游戏设置关闭屏蔽组队邀请)
        "auto_reject_invite": True,  # 自动拒绝其余未允许的无关组队邀请(如3V3/陌生组队，与自动接受互不冲突)
        "crash_auto_restart": True,  # Auto-relaunch game if crashed
        "kicked_relogin_minutes": 60,  # Cooldown minutes after 顶号重登
        "freeze_auto_restart": False,  # 卡屏自动重启游戏 (默认关，适合无人值守挂机时按需开启)
        "freeze_restart_seconds": 180,  # Restart if screen unchanged while running
        "max_drift_retries": 5,  # Auto-escape & resume task if page drifts away mid-task
        "max_error_retries": 2,  # 模块意外异常后最多重试次数 (0~2, base.py 读取)
        "resume_skip_completed": True,  # 抗干扰断点续做：今日(游戏日)已ok完成的模块重跑时跳过，force单模块调试不受影响
        "checkpoint_path": "logs/checkpoint.json",  # 完成记录文件（默认随 logging.log_dir；改成其他路径则按所填路径）
        "task_timeout_sec": 1800,  # 全局看门狗：连续无已核验进展秒数，超时退回主界面记partial下次续做；0=关闭；地区/召令蹲守/家族巡逻自动豁免
        "speed_profile": "normal",  # "fast" (极速) / "normal" (标准流畅, 默认) / "safe" (稳健/云手机)
        "ocr_backend": "auto",  # "auto"(优先RapidOCR离线高精度，未装回退WinRT) / "rapidocr" / "winrt"
        "action_delay_ms": 120,  # Base delay jitter for human-like pacing
    },
    "squad": {
        # Per-mode squad preset slot (0 = 不切换/保持当前小队, 1~9 = 方案列表从左到右逐行编号（不计当前装备）)
        "enabled": False,
        "default_slot": 0,
        "bounty_slot": 0,
        "arena_slot": 0,
        "clan_prep_slot": 0,
        "clan_abyss_slot": 0,
        "weekend_slot": 0,
    },
    "schedule": {
        "mode": "once",  # "once" or "daemon"
        "daemon_poll_minutes": 15,  # Re-check patrol/cabin/reset timers in daemon mode
        "daily_reset_hour": 5,  # Game resets daily at 05:00
        "daily_reset_minute": 5,
    },
    "daily": {
        # Basic claims & social
        "mail_claim": True,
        "daily_signin": True,
        "friend_rice_ball": True,  # 饭团回赠领取 + 好友列表补送
        "friend_list_extra_send": True,
        "rank_prestige_claim": True,
        "rank_auto_do_daily_quests": True,  # 自动前往完成忍阶每日任务(如竞技场跑酷/3V3开放时段)后再领声望与宝箱  # 忍阶声望 & 忍阶宝箱
        "battlepass_claim": True,  # 战令每日试炼进度奖励 + 试炼奖励一键领取
        "battlepass_mode": "all",  # "all" or "daily_only"
        "limited_event_claim": True,  # 顶部限时活动领奖
        "red_dot_sweep": True,  # 私聊祝福钱袋(支持向上翻页全领) + 家族红包 + 路过家族顺手进S/SS+/BOSS(绝不蹲守)
        "redeem_auto_fetch": True,  # 自动联网从官方 BWIKI 拉取每周/活动/长期有效兑换码并本地去重
        "redeem_include_permanent": True,  # 首次顺带尝试经典长期通用兑换码 (每码只试一次)
        "redeem_auto_claim_mail": True,  # 只要有兑换码兑换成功，自动叉掉设置去邮箱一键领取
        "redeem_custom_url": "",  # 可选：自定义兑换码在线接口/文本 URL
        "redeem_codes": [],  # 可选：手动填写的兑换码列表
        "shenlong_contract": True,  # 商店→超值特惠「神龙契约」每日领取 (未购买自动跳过)
        "limit_shop_free_claim": True,  # 商店→限购商店→每周特惠「每周免费福利」(1万忍币袋：未领时亮在最左，领完移到最右变暗)
        "limit_shop_ss_scroll_blood": False,  # 商店→限购商店→宝物养成 2000神龙之血换随机SS未鉴定图卷 (默认关)
        "limit_shop_ss_scroll_count": 2,  # 每周兑换上限：1=仅换1次(开神龙也保留第2次)，2=全部换完(未开神龙1次/开神龙2次)
        "maotai_daily_gift": False,  # 顶部限时活动·猫太酬宾礼（默认关，只领免费每周惊喜，绝不购买）
        "cum_recharge_daily": True,  # 累充每日奖励(免费领取)
        # Summon & Shop
        "summon_free_silver": True,  # 白银武库每日免费+清银钥匙+忍币抽 (免费|4000|8000)
        "summon_free_seal_refine": True,  # 金钥宝库 → 咒印炼化每日免费1次 (严格跳过60勾玉)
        "summon_10day_signin": False,  # 返场活动十日签到 (仅返场活动开启时按需勾选，未勾不执行)
        "daily_silver_key_policy": "free_4000_8000",  # "free_only"(仅免费不动钥匙), "free_4000"(清钥匙+4000), "free_4000_8000"(清钥匙+4000+8000)
        "mystery_shop": {
            "enabled": True,
            "jade_refresh_count": 0,  # 0 = 不勾玉刷新; 1~5 = 每日勾玉刷新上限 (对应 剩余10次 -> 剩余10-N次)
            "max_buy_per_slot": 0,  # 0 = 默认全买(如3/3买满3个); >0 = 单格最多购买个数
            # 忍币 / 饭团购买开关（第一区11项为忍币价开关，第二区5项为饭团价开关）
            "buy_items": {
                "属性石": True,
                "悬赏令": True,
                "悬赏奖册": True,
                "宝物": True,
                "锤子": True,
                "外观券": True,
                "银钥匙": True,
                "金钥匙": True,
                "复活人偶": True,
                "神龙之血": True,
                "图卷": True,
                "经验点": False,
                "鱼子酱": False,
                "肥美羊腿": False,
                "炭烧牛排": False,
                "牛奶": False,
            },
            # 11类常规道具独立勾玉开关 (默认全关；可逐件自由组合「仅忍币 / 忍币+勾玉 / 仅勾玉 / 不买」)
            "jade_buy_items": {
                "属性石": False,
                "悬赏令": False,
                "悬赏奖册": False,
                "宝物": False,
                "锤子": False,
                "外观券": False,
                "银钥匙": False,
                "金钥匙": False,
                "复活人偶": False,
                "神龙之血": False,
                "图卷": False,
            },
            # 指定忍者碎片按需勾玉购买列表 (默认全关；勾选哪位就只用勾玉买哪位碎片，无需额外解锁)
            "jade_ninja_fragments": {
                "龙焰小黑": False,
                "雷兽阿力": False,
                "超威阿力": False,
                "神乐琳": False,
                "雪舞琳": False,
                "鬼狩苍牙": False,
                "绯斩苍牙": False,
                "神炎小椒": False,
                "星闪小椒": False,
                "双焰小椒": False,
                "瞬翎伊鹤": False,
                "霜刃伊鹤": False,
                "龙吟洛青": False,
                "奔雷银枭": False,
                "雷羿银枭": False,
                "猫太老板娘": False,
                "剑心卫鲤": False,
                "冰羽兮兰": False,
                "寒绡兮兰": False,
                "鬼斩紫原": False,
                "夜叉隼白": False,
                "风铭戌时": False,
                "乘霄戌时": False,
                "樱火荧": False,
                "月晖小夜": False,
                "极刃血影": False,
            },
            # 后续游戏新出的忍者碎片可在此直接补充名称（如 ["新忍者名"]），自动按勾玉匹配购买
            "custom_jade_fragments": [],
        },
        # Cabin & Beast Patrol
        "ninja_cabin_training": True,  # 小屋忍者修炼: 倒计时中绝不取消, 完成后领取并沿用原角色继续修炼
        "ninja_cabin_training_target": "",  # 可选锁定角色碎片名称，空=沿用上次实际核验角色
        "beast_patrol": {
            "enabled": True,
            "location": "忍村",  # 各地点固定时长与普通兽粮消耗: 忍村(2h·x2)/忍之谷(4h·x4)/竹叶寨(8h夜间·x8)/雷王山(4h·x4)/雾之湖(2h·x2)/云之国(需云狐)
            "extra_food": False,
        },
        # Village Trial (忍村试炼)
        "village_trial": {
            "enabled": True,
            # Priority list of 6 resource slots, matching highest BOSS floor with remaining attempts
            "resource_priority": ["忍币", "随机纹石", "忍币", "随机纹石", "锤子", "锤子"],
        },
    },
    "assembly": {
        "bounty": {
            "enabled": True,
            "buy_cd_books_ninbi": True,  # 悬赏商店忍币购买 C/D 级悬赏奖册
            "claim_free_reward_count": True,  # 领取每日悬赏首次免费奖励次数 (0勾玉)
            "claim_daily_200_blood": True,  # 悬赏令左下角每日任务 200 龙血
            "auto_join_daily": True,  # 勾选 D/C/B/A 时持续打完每日悬赏次数至 0
            "join_call_bounty": True,  # 勾选 S 时持续抢完每日 S 召令次数至 0
            "call_bounty_timeout_sec": 0,  # 0=不限时一直蹲到 S 次数归 0；>0 可手动限时
            "camp_ss_plus_after_daily": True,  # 所有快捷日常结束后回头无限专蹲每周 SS+ 悬赏 (期间定时穿插维护任务)
            "camp_ss_plus_minutes": 0,  # 0=不限时一直蹲到本周 SS+ 归 0；>0 可手动限时(分钟)
            "max_daily_runs": 0,  # 0=不设人工上限，打到当日剩余次数归 0 为止
            "target_grades": ["A", "S", "SS+"],
            "ss_plus_min_star": 1,
            "ss_plus_max_star": 5,
            "team_mode": "quick_join",  # quick_join (快捷加入陌生人队伍) / create_room (自己创建队伍邀请族员好友)
            "helper_enabled": False,  # 悬赏帮打工具人开关 (尾置无限帮打，期间定时穿插日常巡检)
            "helper_grades": ["A"],  # 自由勾选要无限帮打的悬赏难度: D / C / B / A / S / SS+
            "helper_max_runs": 0,  # 0=无限帮打直至手动停止或次日重置
            "clear_own_s_bounty": False,  # 清理自己背包里的普通S召令悬赏
            "own_s_wait_team_sec": 240,  # 清理自持普通S开房后等待队友的秒数上限
            "save_settlement_screenshots": True,  # 保存悬赏结算截图至 logs/rewards
            "relay_slot": 1,  # 悬赏接力槽位 (0=不接力, 1=位置1, 2=位置2)
            "combat_mode": "auto",  # "auto" (自动开大招/主副武器/连携/通灵兽/跳翻), "idle" (纯挂机)
        },
        "weekend_events": {
            "enabled": True,  # 集会所周末轮换活动自动领奖/结算 (同屏竞速/多人竞速/忍界乱斗/光影忍法帖/忍者委托/讨伐鬼族)
            "auto_play_matches": False,  # False = 仅领活动/结算奖励; True = 活动开放时自动打局完成任务
            "max_matches": 4,
            "combat_mode": "auto",
        },
        "workshop_daily": {
            "enabled": False,  # 游玩工坊地图 (+10试炼点)
            "bounty_challenge_minutes": 0,  # 工坊赏金通关挑战限时(分钟, 0=关闭)
            "combat_mode": "auto",
            "max_run_seconds": 90,
        },
        "snow_realm_event": {
            "enabled": False,  # 限时活动 雪落忍界 每日/单人
            "combat_mode": "auto",
        },
    },
    "duel": {
        "route_3v3": "",  # routes/ 下的跑法文件名，空=不用跑法纯自动战斗
        "route_3v3_style": "",  # 3V3跑法风格: ""(默认)/无伤/一速/金币 (或 no_damage/speed/coins)
        "route_map_segments": {},  # 每张地图的前/后/全程：自动选择、不使用、已验证跑法名
        "route_map_styles": {},  # 按图覆盖风格: {"难度-地图名": "默认跑法"/无伤/一速/金币}
        "arena": {
            "enabled": True,
            "claim_daily_rank_reward": True,  # 每日排行榜奖励 / 竞技场结算
            "claim_weekly_challenge": True,  # 周常挑战已完成的奖励
            "boss_lady_quiz": True,  # 老板娘问答自动答题 (内置题库 + 10题全答完核验 + 领箱)
            "cat_lottery_enabled": False,  # 竞技场商店猫猫抽奖 (默认关闭，不花竞技币)
            "cat_lottery_claim_chests": False,
            "first_group_entry": True,  # 首次进组 (本周未进组时跑1局拿每日排行资格，已进组跳过)
            "run_until_weekly_done": True,  # 清完周常挑战 (循环跑满3/3为止；饭团不足暂退做其他事，恢复后续跑)
            "difficulty": "经典模式",  # 经典模式 / 疾风模式
            "free_blessing": True,
            "use_opening_sprint": False,  # 竞技场开场冲刺(消耗道具/忍币，默认关)
            "use_substitute_scroll": False,  # 竞技场替身卷轴(消耗道具/忍币，默认关)
            "use_resurrection_doll": False,  # 竞技场复活人偶(默认关)
            "free_relay": True,
            "relay_slot": 1,  # 接力位置 (1=位置1, 2=位置2)
            "allow_paid_relay": False,  # False = 仅用每日免费接力; True = 允许勾玉接力 (勾选即直接生效)
            "combat_mode": "auto",  # "auto" (自动开大/武器/连携/通灵兽/跳翻), "idle" (纯挂机)
        },
        "mode_3v3": {
            "enabled": False,
            "claim_rewards_only": False,  # 仅领奖模式：开启后即使勾了自动匹配也只领奖不匹配(GUI可调)
            "difficulty": "困难",  # 自动匹配时选择的战场难度
            "device_profile": "高配电脑",  # 跑图设备档位
            "card_group": "卡组4",  # 3V3及武道大会共用战斗卡组
            "ban_cards": ["群体诅咒盾", "四象封印", "群体虚弱"],  # 仅出现禁卡时间才执行；空列表不禁卡
            "task_count": "5",  # 每日任务数量
            "time_limit": "90分钟",  # 任务限时
            "claim_limited": True,  # 限定活动奖励领取
            "claim_charging": True,  # 赛季充电站奖励领取
            "auto_match_enabled": False,  # 自动打匹配模式(绝不排位)直到每日任务全满
            "relay_enabled": False,  # 3V3阵亡自动接力(默认关闭，未勾选绝不接力)
            "auto_like_teammates": False,  # 3V3结算页自动给队友点小手赞(默认关闭，勾选才点)
            "max_matches": 8,  # 单次最多打几场(防死循环)
        },
    },
    "clan": {
        "enabled": True,
        "pray_free": True,  # 家族祈福 (默认仅 0/5 免费时抽 1 次, 遇 30 勾玉立即跳过)
        "pray_jade_count": 0,  # 0 = 仅免费; 1~4 = 额外勾玉祈福次数 (设>0即直接生效)
        "boss_claim_and_run": True,  # 家族首领奖励领取 / 创建队伍邀请族员+发家族聊天开打
        "boss_wait_seconds": 90,  # 家族首领创建队伍后邀请族员+发家族聊天等待凑齐人数超时(秒)
        "boss_recruit_attempts": 3,  # 家族首领尝试拉人遍数(1~10遍，拉完仍无人凑齐即安全退房执行下个模块)
        "prep_dungeon": True,  # 备战副本奖励领取 / 进图(idle占位)
        "prep_no_progress_rounds": 2,  # 连续贡献无进展才停止，不限制正常推进的总场数
        "prep_bats_timed_route": True,  # 仅匹配已实测蝙蝠阵容和1280x720时使用固定时间轴
        "clan_war": True,  # 家族战奖励领取 / 混团本参战箱子(到点开启时)
        "clan_war_patrol_minutes": 120,  # 家族战巡逻等待上限(分钟, 0=只查一轮; 默认120覆盖20:00~全部结束约21:30, 全部结束提前退出)
        "clan_war_patrol_interval_sec": 20,  # 家族战巡逻轮间隔(秒)
        "clan_war_auto_join_team": True,  # 自动参加一场团队战解锁总结区参与奖励宝箱(仅团队战,只打一场)
        "abyss_enabled": False,  # 深渊挑战 (周五 20:00-21:00，2026-12-21实机确认时段文案)
        "abyss_card_equip_enabled": True,  # 深渊流程内按鹦鹉卡牌细项判定一键装配(逐张方式仍TODO)
        "abyss_auto_leave_if_leader": True,
        "abyss_auto_leave_timeout_sec": 90,
    },
    "region": {
        # 聊天 -> 地区频道(自动适配任意省市，位于顶部第4标签) + 筛选(自动关闭3V3/保留活动玩法)
        "enabled": True,
        "duration_minutes": 10,  # 无车兜底超时(分钟, 0=不限时一直蹲到全部打满, 1~120)
        "max_runs": 0,  # 0=不限全局总场次(每类BOSS/活动各自打满游戏上限自动停!); >0兼容手动总场上限
        "clan_boss": True,  # 蹲守 家族BOSS / 家族首领 招募卡片
        "mentor_boss": True,  # 蹲守 师徒BOSS / 师徒首领 招募卡片
        "story_boss": True,  # 蹲守 首领BOSS (按等级区间过滤)
        "story_boss_min_level": 90,  # 首领BOSS最低等级 (默认 90)
        "story_boss_max_level": 130,  # 首领BOSS最高等级 (默认 130)
        "weekend_ghost_hunt": True,  # 蹲守 讨伐鬼族(周末活动) 招募卡片
        "watch_clan_chat": True,  # 顺带轮询「家族」聊天频道里的家族BOSS招募
        "room_wait_timeout_sec": 45,  # 进房准备后房主长时间不开战则自动退房(最低25秒)
        "combat_mode": "auto",  # "auto" (自动开大/武器/连携/通灵兽/跳翻), "idle"
        "relay_slot": 1,  # 接力位置 (0=不接力, 1=位置1, 2=位置2)
        "auto_shout_enabled": False,  # 地区频道定时自动喊话 (默认关)
        "auto_shout_text": "",  # 自动喊话内容 (最多50字)
        "auto_shout_interval_sec": 120,  # 喊话间隔(秒, 最低30；鹦鹉默认120)
        # 限时轮换活动招募 (默认全关，轮到对应活动时在GUI勾选启用即可)
        "seasonal_events": {
            "镜界百器": False,
            "异鬼活动": False,
            "拟态特训": False,
            "天权演武": False,
            "幽狱永镇": False,
            "海音长鸣": False,
            "逆袭悬赏": False,
            "藏宝图": False,
            "深渊军团": False,
        },
        # 6 大周期复刻活动完整精细配置 (对应「地区」页签独立板块，默认均关闭)
        "seasonal_configs": {
            "镜界百器": {
                "enabled": False,
                "difficulties": ["炼狱"],
                "skip_exhausted": True,
                "fallback_policy": "无难度可打时添加难度[简单普通困难]",
                "accept_invite": True,
                "rank_limit": "影忍及以上",
                "solo_mode_enabled": False,
                "solo_mode_policy": "完成1局每日任务",
            },
            "异鬼活动": {
                "enabled": False,
                "min_level": 20,
                "max_level": 135,
                "use_cards_enabled": False,
                "card_count": "5张",
                "card_swipe": "卡牌列表往右滑动1次",
                "special_boss": True,
                "reward_screenshot": False,
                "clear_own_yigui": False,
                "clear_difficulty": "普通",
                "clear_rank_limit": "最高忍阶限制",
                "clear_card_policy": "不用卡牌",
            },
            "拟态特训": {
                "enabled": False,
                "difficulty": "精英",
                "do_daily_tasks": False,
                "auto_sell_highest": False,
                "min_sell_price": 400,
            },
            "天权演武": {
                "enabled": False,
                "difficulties": ["炼狱"],
                "skip_exhausted": True,
                "rank_limit": "上忍及以上",
                "accept_invite": False,
                "claim_free_supply": True,
            },
            "幽狱永镇": {
                "enabled": False,
                "difficulty": "困难",
                "accept_invite": False,
                "deck": "鬼",
                "rank_limit": "上忍及以上",
            },
            "海音长鸣": {
                "enabled": False,
                "difficulties": ["简单", "普通"],
                "skip_exhausted": True,
                "fallback_policy": "无难度可打时自动添加难度[简单普通]",
                "rescue_mode": False,
                "rank_limit": "影忍及以上",
                "reward_screenshot": False,
                "card_throw_timing": "开局就扔",
                "accept_invite": False,
                "tower_climb": False,
                "tower_daily": False,
                "tower_target_floor": "打第19层",
                "tower_drop_on_fail": "每次失败降2层",
                "relay_slot": 1,
            },
        },
    },
    "ui": {
        "theme": "雪月青岚",  # "雪月青岚" (唯美青瓷浅色) / "绯樱暮雪" (樱粉唯美) / "幽夜水墨" (深色水墨)
    },
    "logging": {
        "level": "INFO",
        "save_reward_screenshots": True,
        "save_error_screenshots": True,
        "log_dir": "logs",
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into a copy of base."""
    result = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _coerce_like(default: Any, value: Any, dotted: str) -> Any:
    """Coerce a user-edited YAML value to the default's type.

    Hand-edited configs commonly contain ``"false"`` / ``"15"`` strings; in
    Python ``bool("false")`` is True, which silently flips a switch ON.
    Unconvertible values fall back to the default instead of crashing later
    at some distant ``int(...)`` / ``bool(...)`` call site.
    """
    if value is None:
        # YAML `key:` / `key: null` -> default. In particular a string field
        # must never become the literal "None" (e.g. as a route filename).
        return copy.deepcopy(default)
    if isinstance(default, dict):
        if not isinstance(value, dict):
            logger.warning("[配置] %s 应为映射，收到 %r，已用默认值", dotted, value)
            return copy.deepcopy(default)
        return {k: _coerce_like(default[k], value[k], f"{dotted}.{k}") if k in value else copy.deepcopy(default[k])
                for k in default} | {k: copy.deepcopy(v) for k, v in value.items() if k not in default}
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no", "on", "off", "1", "0"):
            return value.strip().lower() in ("true", "yes", "on", "1")
        if isinstance(value, (int, float)):
            return bool(value)
        logger.warning("[配置] %s 应为布尔，收到 %r，已用默认值 %r", dotted, value, default)
        return default
    if isinstance(default, int):
        if isinstance(value, bool):
            return int(value)
        try:
            return int(value)
        except (TypeError, ValueError):
            logger.warning("[配置] %s 应为整数，收到 %r，已用默认值 %r", dotted, value, default)
            return default
    if isinstance(default, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            logger.warning("[配置] %s 应为数字，收到 %r，已用默认值 %r", dotted, value, default)
            return default
    if isinstance(default, str):
        if isinstance(value, str):
            # Hand-edited YAML `key: None` parses as the string "None", not
            # null; treat it (and null/~) as unset rather than a real value.
            if value.strip().lower() in ("none", "null", "~"):
                logger.warning("[配置] %s 为 %r，已用默认值 %r", dotted, value, default)
                return default
            return value
        return str(value)
    if isinstance(default, list):
        if isinstance(value, list):
            return copy.deepcopy(value)
        logger.warning("[配置] %s 应为列表，收到 %r，已用默认值", dotted, value)
        return copy.deepcopy(default)
    return copy.deepcopy(value)


def load_config(path: str | Path) -> Dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        save_config(DEFAULT_CONFIG, cfg_path)
        return copy.deepcopy(DEFAULT_CONFIG)
    with cfg_path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    if not isinstance(user_cfg, dict):
        raise ValueError(f"配置文件格式错误（顶层应为映射）: {cfg_path}")
    # 兼容旧版竞技场配置迁移: run_arena_enabled -> 目标驱动开关 (first_group_entry / run_until_weekly_done)
    old_arena = (user_cfg.get("duel") or {}).get("arena") if isinstance(user_cfg.get("duel"), dict) else None
    if isinstance(old_arena, dict) and old_arena.get("run_arena_enabled") is False:
        old_arena.setdefault("first_group_entry", False)
        old_arena.setdefault("run_until_weekly_done", False)
    # 兼容旧版通灵兽配置迁移: 各地点固定时长，不再单独拆分 duration_hours
    old_patrol = (user_cfg.get("daily") or {}).get("beast_patrol") if isinstance(user_cfg.get("daily"), dict) else None
    if isinstance(old_patrol, dict) and "duration_hours" in old_patrol:
        try:
            old_dh = int(old_patrol.get("duration_hours", 2))
        except (TypeError, ValueError):
            old_dh = 2
        cur_loc = str(old_patrol.get("location", "忍村") or "忍村").strip()
        if cur_loc == "忍村":
            if old_dh >= 8:
                old_patrol["location"] = "竹叶寨"
            elif old_dh >= 4:
                old_patrol["location"] = "忍之谷"
    # 已删除任务/死键：旧 config/预设里残留的直接清掉，避免误导排查。
    for dotted in ("parity.daily_yulingfu", "parity.ninshu_qiwen",
                   "parrot.daily.jiren_xueying_signin", "parrot.region_shout",
                   "parrot.daily.timed_enabled", "parrot.daily.single_enabled",
                   "parrot.workshop.bounty_limit", "parrot.clan.team_chest",
                   "daily.summon_free_shrine", "emulator.expected_width",
                   "emulator.expected_height", "parrot.duel.quiz_mode",
                   "daily.mystery_shop.buy_items.碎片",
                   "daily.mystery_shop.jade_buy_items.碎片",
                   "daily.beast_patrol.duration_hours",
                   "duel.arena.run_arena_enabled",
                   "duel.arena.run_count",
                   "duel.arena.max_weekly_runs",
                   "duel.arena.extra_runs",
                   "duel.arena.rank_prestige_arena"):
        node = user_cfg
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    merged = deep_merge(DEFAULT_CONFIG, user_cfg)
    return _coerce_like(DEFAULT_CONFIG, merged, "config")


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Atomically write config (tmp file + replace) so a crash mid-write
    cannot truncate config.yaml into an unparseable state."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(cfg_path.parent), prefix=cfg_path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
        os.replace(tmp_name, cfg_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def list_presets(presets_dir: str | Path) -> list[str]:
    pdir = Path(presets_dir)
    if not pdir.exists():
        return []
    return sorted(p.stem for p in pdir.glob("*.yaml") if p.is_file())


def sanitize_preset_name(name: str) -> str:
    """Strip path separators / traversal so a preset name can never escape presets_dir."""
    safe = "".join(ch for ch in str(name).strip() if ch not in r'\/:*?"<>|').strip(". ")
    return safe


def _preset_path(presets_dir: str | Path, name: str) -> Optional[Path]:
    safe = sanitize_preset_name(name)
    if not safe:
        return None
    pdir = Path(presets_dir).resolve()
    target = (pdir / f"{safe}.yaml").resolve()
    if target.parent != pdir:
        return None
    return target


def save_preset(cfg: Dict[str, Any], presets_dir: str | Path, name: str) -> Path:
    target = _preset_path(presets_dir, name) or (Path(presets_dir) / "默认配置.yaml")
    save_config(cfg, target)
    return target


def load_preset(presets_dir: str | Path, name: str) -> Dict[str, Any]:
    target = _preset_path(presets_dir, name)
    if target is None or not target.exists():
        raise FileNotFoundError(f"配置模板不存在: {name}")
    return load_config(target)


def delete_preset(presets_dir: str | Path, name: str) -> bool:
    target = _preset_path(presets_dir, name)
    if target is not None and target.exists():
        target.unlink()
        return True
    return False


def rename_preset(presets_dir: str | Path, old_name: str, new_name: str) -> Optional[str]:
    safe_new = sanitize_preset_name(new_name)
    if not safe_new:
        return None
    src = _preset_path(presets_dir, old_name)
    dst = _preset_path(presets_dir, safe_new)
    if src is None or dst is None or not src.exists():
        return None
    if dst.exists() and dst != src:
        # Never silently destroy another account's preset on a name collision.
        logger.warning("[配置] 模板「%s」已存在，拒绝覆盖重命名", safe_new)
        return None
    src.rename(dst)
    return safe_new
