using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Notifications;
using Avalonia.Controls.Primitives;
using Avalonia.Controls.Shapes;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.LogicalTree;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using SukiUI;
using SukiUI.Controls;
using SukiUI.Dialogs;
using SukiUI.Toasts;

namespace Nmd3SukiUI;

public partial class MainWindow : SukiWindow
{
    public BackendClient Api { get; }
    public ISukiToastManager ToastManager { get; } = new SukiToastManager();
    public ISukiDialogManager DialogManager { get; } = new SukiDialogManager();

    private readonly Dictionary<string, Button> _navButtons = new();
    private readonly Dictionary<string, TextBlock> _navLabels = new();
    private readonly Dictionary<string, Avalonia.Controls.Shapes.Path> _navIcons = new();
    private readonly Dictionary<string, (Ellipse dot, TextBlock status, TextBlock summary, Button skipBtn)> _progressRows = new();
    private readonly Dictionary<string, string> _taskStates = new();
    private readonly List<(string Tag, string Text)> _logBuffer = new();
    private readonly DispatcherTimer _clockTimer;
    private readonly DispatcherTimer _autoSaveTimer;
    private Task? _inFlightSave;

    private PageFactory _pages = null!;
    private string _activePage = "dashboard";
    private bool _sidebarCollapsed;
    private bool _rightDockVisible = true;
    private bool _dirty;
    private bool _isRunning;
    private bool _isPaused;
    public bool IsRunning => _isRunning;
    public bool IsPaused => _isPaused;
    public string ActiveMode { get; private set; } = "";
    public string RunningTaskId { get; private set; } = "";
    public string RunningTaskName { get; private set; } = "";
    public string RunningTaskSummary { get; private set; } = "";
    public double? RunStartedAt { get; private set; }
    public double? TaskStartedAt { get; private set; }
    public int ProgressDoneCount { get; private set; }
    public int ProgressTotalCount { get; private set; }
    public string LatestLogLine { get; private set; } = "";
    private Action? _dashboardClockTick;
    public void BindDashboardClockTick(Action? tick) => _dashboardClockTick = tick;
    private bool _expiryPromptOpen;
    private string _logFilter = "all";
    private Bitmap? _currentPreview;

    // Page-local UI states
    public string DashboardGroupFilter { get; set; } = "all";
    public string CombatSubTab { get; set; } = "bounty";
    public string ConnState { get; private set; } = "idle";
    public string ConnText { get; private set; } = "待连接";
    public string SelectedSeasonal { get; set; } = "拟态特训";
    public bool SeasonalExpanded { get; set; }
    public string BannerStatus { get; set; } = "idle";
    public string BannerTitle { get; set; } = "就绪 · 点击上方「一键日常」或任一快捷作战卡启动";
    public string BannerDetail { get; set; } = "按游戏大厅同入口自动串联，已完成项秒退，运行中可点击右侧进度随时跳过单项。";
    public Dictionary<string, string> QuickStates { get; } = new();
    public List<JsonObject> HistoryRecords { get; set; } = new();
    public int SelectedHistoryIdx { get; set; }
    public List<JsonObject> TestSpecs { get; set; } = new();
    public JsonObject TestHistory { get; set; } = new();
    public string SelectedTestId { get; set; } = "";
    public string TestSearch { get; set; } = "";
    public string TestExpectation { get; set; } = "";
    public string TestJudgeNote { get; set; } = "";
    public Dictionary<string, Dictionary<string, JsonNode?>> TestOverrides { get; } = new();
    public Dictionary<string, bool> TestSubpanelExpanded { get; } = new();
    public string TestOutputText { get; set; } = "选择左侧模块后，右侧即刻展开其临时参数面板，点击「离线检查 / 演练 / 实机单跑」查看黑盒测试报告。";
    public bool TestRunning { get; set; }
    private Action<string>? _devTestLogSink;
    public void BindDevTestLogSink(Action<string>? sink) => _devTestLogSink = sink;

    private static readonly (string Key, string Label, string IconData, bool DevOnly)[] NavSpecs =
    {
        ("dashboard", "作战台", "M3,13H11V3H3V13M3,21H11V15H3V21M13,21H21V11H13V21M13,3V9H21V3H13Z", false),
        ("daily", "常规日常", "M19,3H14.82C14.4,1.84 13.3,1 12,1C10.7,1 9.6,1.84 9.18,3H5A2,2 0 0,0 3,5V19A2,2 0 0,0 5,21H19A2,2 0 0,0 21,19V5A2,2 0 0,0 19,3M12,3A1,1 0 0,1 13,4A1,1 0 0,1 12,5A1,1 0 0,1 11,4A1,1 0 0,1 12,3M10,17L6,13L7.41,11.59L10,14.17L16.59,7.58L18,9L10,17Z", false),
        ("shop", "商店召唤", "M18,6H16A4,4 0 0,0 8,6H6A2,2 0 0,0 4,8V20A2,2 0 0,0 6,22H18A2,2 0 0,0 20,20V8A2,2 0 0,0 18,6M12,4A2,2 0 0,1 14,6H10A2,2 0 0,1 12,4M12,13A4,4 0 0,1 8,9H10A2,2 0 0,0 12,11A2,2 0 0,0 14,9H16A4,4 0 0,1 12,13Z", false),
        ("combat", "悬赏竞技", "M6.92,5H5L14,14L15,13.06M19.96,19.12L19.12,19.96C18.73,20.35 18.1,20.35 17.71,19.96L14.59,16.84L11.91,19.5L10.5,18.09L11.92,16.67L3,7.75V3H7.75L16.67,11.92L18.09,10.5L19.5,11.91L16.83,14.58L19.95,17.7C20.35,18.1 20.35,18.73 19.96,19.12Z", false),
        ("events", "活动地区", "M12,2A10,10 0 0,0 2,12A10,10 0 0,0 12,22A10,10 0 0,0 22,12A10,10 0 0,0 12,2M11,19.93C7.05,19.44 4,16.08 4,12C4,11.38 4.08,10.79 4.21,10.21L9,15V16A2,2 0 0,0 11,18M17.9,17.39C17.64,16.58 16.9,16 16,16H15V13A1,1 0 0,0 14,12H8V10H10A1,1 0 0,0 11,9V7H13A2,2 0 0,0 15,5V4.59C17.93,5.78 20,8.65 20,12C20,14.08 19.2,15.97 17.9,17.39Z", false),
        ("history", "战果历史", "M13.5,8H12V13L16.28,15.54L17,14.33L13.5,12.25V8M13,3A9,9 0 0,0 4,12H1L4.96,16.03L9,12H6A7,7 0 0,1 13,5A7,7 0 0,1 20,12A7,7 0 0,1 13,19C11.07,19 9.32,18.21 8.06,16.94L6.64,18.36C8.27,20 10.5,21 13,21A9,9 0 0,0 22,12A9,9 0 0,0 13,3", false),
        ("settings", "引擎授权", "M12,15.5A3.5,3.5 0 0,1 8.5,12A3.5,3.5 0 0,1 12,8.5A3.5,3.5 0 0,1 15.5,12A3.5,3.5 0 0,1 12,15.5M19.43,12.97C19.47,12.65 19.5,12.33 19.5,12C19.5,11.67 19.47,11.34 19.43,11L21.54,9.37C21.73,9.22 21.78,8.95 21.66,8.73L19.66,5.27C19.54,5.05 19.27,4.96 19.05,5.05L16.56,6.05C16.04,5.66 15.5,5.32 14.87,5.07L14.5,2.42C14.46,2.18 14.25,2 14,2H10C9.75,2 9.54,2.18 9.5,2.42L9.13,5.07C8.5,5.32 7.96,5.66 7.44,6.05L4.95,5.05C4.73,4.96 4.46,5.05 4.34,5.27L2.34,8.73C2.21,8.95 2.27,9.22 2.46,9.37L4.57,11C4.53,11.34 4.5,11.67 4.5,12C4.5,12.33 4.53,12.65 4.57,12.97L2.46,14.63C2.27,14.78 2.21,15.05 2.34,15.27L4.34,18.73C4.46,18.95 4.73,19.03 4.95,18.95L7.44,17.94C7.96,18.34 8.5,18.68 9.13,18.93L9.5,21.58C9.54,21.82 9.75,22 10,22H14C14.25,22 14.46,21.82 14.5,21.58L14.87,18.93C15.5,18.67 16.04,18.34 16.56,17.94L19.05,18.95C19.27,19.03 19.54,18.95 19.66,18.73L21.66,15.27C21.78,15.05 21.73,14.78 21.54,14.63L19.43,12.97Z", false),
        ("dev_test", "单模块调试", "M7,2V4H8V18A4,4 0 0,0 12,22A4,4 0 0,0 16,18V4H17V2H7M11,16C10.4,16 10,15.6 10,15C10,14.4 10.4,14 11,14C11.6,14 12,14.4 12,15C12,15.6 11.6,16 11,16M13,12C12.4,12 12,11.6 12,11C12,10.4 12.4,10 13,10C13.6,10 14,10.4 14,11C14,11.6 13.6,12 13,12M14,7H10V4H14V7Z", true),
    };

    private static readonly (string Label, string Loc, string Keywords, string View, string? SubTab, string? Seasonal)[] SearchIndex =
    {
        ("讨伐鬼族 (周末活动)", "活动地区", "讨伐鬼族 周末 贡献袋 3星 鬼族", "events", null, null),
        ("忍界乱斗 / 同屏竞速 / 多人竞速 / 光影忍法帖 / 忍者委托", "活动地区", "周末 忍界乱斗 同屏竞速 多人竞速 光影忍法帖 忍者委托", "events", null, null),
        ("拟态特训 (β核心出售 / 凌晨预留特训点)", "活动地区 · 复刻轮播", "拟态特训 β核心 凌晨 预留 特训点 出售", "events", null, "拟态特训"),
        ("镜界百器 (明镜单人 / 炼狱不打枯竭)", "活动地区 · 复刻轮播", "镜界百器 明镜 枯竭", "events", null, "镜界百器"),
        ("异鬼活动 / 天权演武 / 幽狱永镇 / 海音长鸣", "活动地区 · 复刻轮播", "异鬼 天权演武 幽狱永镇 海音长鸣 幻音塔", "events", null, "异鬼活动"),
        ("深渊军团 / 藏宝图 / 逆袭悬赏", "活动地区 · 复刻轮播", "深渊军团 藏宝图 逆袭悬赏", "events", null, "深渊军团"),
        ("地区频道智能蹭车 & 自动喊话", "活动地区", "地区 蹭车 家族boss 首领boss 师徒boss 喊话", "events", null, null),
        ("神秘商店精细清单 (忍币 / 勾玉 / 忍者碎片)", "商店召唤", "神秘商店 勾玉 忍币 忍者碎片 属性石 锤子 钥匙 龙血 图卷", "shop", null, null),
        ("神龙契约 / 每周免费1万忍币 / 2000龙血换SS图卷", "商店召唤", "商店 神龙契约 限购 每周特惠 ss图卷 龙血", "shop", null, null),
        ("召唤一站式 (白银武库 / 咒印免费炼化 / 十日签到)", "商店召唤", "召唤 白银武库 银钥匙 咒印 十日签到", "shop", null, null),
        ("悬赏令 & 尾置专蹲 SS+ & 帮打工具人", "悬赏竞技 · 悬赏令", "悬赏 ss+ 召令 200龙血 帮打 工具人 奖册", "combat", "bounty", null),
        ("竞技场一站式 (老板娘问答 / 猫猫抽奖 / 周常3/3)", "悬赏竞技 · 竞技场/3V3", "竞技场 老板娘 问答 猫猫抽奖 周常 接力 祝福", "combat", "duel", null),
        ("3V3 滑步匹配 & 武道大会 & 决胜狭路", "悬赏竞技 · 竞技场/3V3", "3v3 滑步 匹配 卡组 武道大会 冠军竞猜 决胜狭路", "combat", "duel", null),
        ("家族祈福 / 首领 / 备战副本 / 家族战 / 深渊挑战", "悬赏竞技 · 家族/深渊", "家族 祈福 首领 备战副本 家族战 深渊 卡牌", "combat", "clan", null),
        ("创意工坊 & 雪落忍界 (狂雪头像)", "悬赏竞技 · 工坊/雪落", "工坊 创意工坊 雪落忍界 狂雪 头像", "combat", "workshop", null),
        ("邮件 / 签到 / 好友饭团 / 私聊钱袋红包", "常规日常", "邮件 签到 好友 饭团 钱袋 红包", "daily", null, null),
        ("战令 / 忍阶声望 / 自动兑换码 (BWIKI)", "常规日常", "战令 忍阶 声望 兑换码 bwiki", "daily", null, null),
        ("忍者小屋修炼 / 通灵兽巡逻 / 忍村试炼扫荡", "常规日常", "小屋 修炼 通灵兽 巡逻 竹叶寨 忍村试炼 扫荡", "daily", null, null),
        ("授权与邀请码续费 / 自助换绑 / 检查更新", "引擎授权", "授权 邀请码 续费 换绑 试用 更新 版本 设备码", "settings", null, null),
        ("速度护栏 / 小队预设 / 接力槽位 / 多方案模板 / 执行顺序", "引擎授权", "速度 ocr 拟人 闪退 卡屏 小队 预设 接力 模板 执行顺序 模拟器", "settings", null, null),
        ("战果历史与资源对比快照", "战果历史", "历史 战果 战报 日志 截图", "history", null, null),
    };

    public MainWindow() : this("", "") { }

    public MainWindow(string serverUrl, string token)
    {
        InitializeComponent();
        ToastHost.Manager = ToastManager;
        DialogHost.Manager = DialogManager;
        Api = new BackendClient(serverUrl, token);
        Api.OnSseEvent += HandleSseEvent;
        _pages = new PageFactory(this);

        KeyDown += OnWindowKeyDown;
        Closing += (_, _) =>
        {
            _clockTimer?.Stop();
            _autoSaveTimer?.Stop();
            if (_dirty && Api.Connected)
            {
                try { Task.Run(() => Api.SaveConfigAsync()).Wait(1200); } catch { }
            }
            try { Task.Run(() => Api.NotifyShutdownAsync()).Wait(600); } catch { }
            Api.Dispose();
        };

        _autoSaveTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(700) };
        _autoSaveTimer.Tick += async (_, _) =>
        {
            _autoSaveTimer.Stop();
            if (_dirty && Api.Connected)
                await SaveConfigAsync(silent: true);
        };

        _clockTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
        _clockTimer.Tick += (_, _) =>
        {
            UpdateLicenseWidgets();
            CheckMidSessionLicenseExpiry();
            if (_activePage == "dashboard") _dashboardClockTick?.Invoke();
        };
        _clockTimer.Start();

        Opened += async (_, _) => await InitializeFromBackendAsync();
    }

    private async Task InitializeFromBackendAsync()
    {
        if (!Api.Connected)
        {
            ShowToast("未连接后端", "请使用 python run_app.py 启动完整版桌面应用。", NotificationType.Warning);
            BuildSidebar();
            Navigate("dashboard");
            return;
        }
        try
        {
            var boot = await Api.BootstrapAsync();
            Title = $"忍卷 · 忍者必须死3 每日清日常助手 v{Api.AppVersion}";
            SideVerText.Text = $"v{Api.AppVersion} · 拟人零侵入";

            if (boot["runtime"] is JsonObject rt)
            {
                _isRunning = rt["running"]?.GetValue<bool>() ?? false;
                _isPaused = rt["paused"]?.GetValue<bool>() ?? false;
                ActiveMode = rt["mode"]?.GetValue<string>() ?? "";
                RunningTaskId = rt["running_task_id"]?.GetValue<string>() ?? "";
                RunningTaskName = rt["running_task_name"]?.GetValue<string>() ?? "";
                RunningTaskSummary = rt["running_task_summary"]?.GetValue<string>() ?? "";
                RunStartedAt = rt["run_started_at"]?.GetValue<double>();
                TaskStartedAt = rt["task_started_at"]?.GetValue<double>();
                if (rt["banner"] is JsonObject bn)
                {
                    BannerStatus = bn["status"]?.GetValue<string>() ?? "idle";
                    BannerTitle = bn["title"]?.GetValue<string>() ?? BannerTitle;
                    BannerDetail = bn["detail"]?.GetValue<string>() ?? BannerDetail;
                }
                if (rt["conn_badge"] is JsonObject cb)
                    SetConnBadge(cb["state"]?.GetValue<string>() ?? "idle", cb["text"]?.GetValue<string>() ?? "待连接");
                if (rt["task_states"] is JsonObject ts)
                {
                    foreach (var kv in ts)
                        _taskStates[kv.Key] = kv.Value?["state"]?.GetValue<string>() ?? "idle";
                }
                if (rt["quick_states"] is JsonObject qs)
                {
                    foreach (var kv in qs)
                        QuickStates[kv.Key] = kv.Value?.GetValue<string>() ?? "";
                }
            }

            if (boot["logs"] is JsonArray logs)
            {
                foreach (var item in logs)
                {
                    if (item is JsonObject o)
                    {
                        var lt = o["text"]?.GetValue<string>() ?? "";
                        LatestLogLine = lt;
                        PushLogInternal(o["tag"]?.GetValue<string>() ?? "INFO", lt, false);
                    }
                }
                RerenderLogs();
            }

            BuildSidebar();
            BuildProgressRows();
            if (boot["runtime"]?["task_states"] is JsonObject tsSync)
            {
                foreach (var kv in tsSync)
                {
                    var st = kv.Value?["state"]?.GetValue<string>() ?? "idle";
                    var lbl = kv.Value?["label"]?.GetValue<string>() ?? "待运行";
                    var sum = kv.Value?["summary"]?.GetValue<string>() ?? "";
                    if (st != "idle") UpdateProgressRow(kv.Key, st, lbl, sum);
                }
            }
            SyncRunButtons();
            UpdateLicenseWidgets();
            UpdateSpendGuardBadge();
            Navigate("dashboard");

            if ((boot["runtime"]?["preview_seq"]?.GetValue<int>() ?? 0) > 0)
                _ = RefreshPreviewAsync();

            Api.StartSse();
            if (!string.IsNullOrEmpty(Program.AuditOutDir))
                _ = RunUiSelfAuditAsync(Program.AuditOutDir);
        }
        catch (Exception ex)
        {
            ShowToast("连接后端失败", ex.Message, NotificationType.Error);
        }
    }

    private async Task RunUiSelfAuditAsync(string outDir)
    {
        var errors = new List<string>();
        try
        {
            System.IO.Directory.CreateDirectory(outDir);
            async Task Settle(int ms = 120)
            {
                await Task.Delay(ms);
                await Dispatcher.UIThread.InvokeAsync(() => UpdateLayout(), DispatcherPriority.Render);
            }
            void RenderShot(string name)
            {
                try
                {
                    int w = Math.Max(1, (int)Bounds.Width), h = Math.Max(1, (int)Bounds.Height);
                    using var rtb = new RenderTargetBitmap(new PixelSize(w, h), new Vector(96, 96));
                    rtb.Render(this);
                    rtb.Save(System.IO.Path.Combine(outDir, name + ".png"));
                }
                catch (Exception ex) { errors.Add($"shot({name}): {ex.Message}"); }
            }
            void AuditCombos(string tag)
            {
                if (PageHost.Content is not ILogical root) return;
                int total = 0;
                foreach (var cb in root.GetLogicalDescendants().OfType<ComboBox>())
                {
                    total++;
                    if (cb.Items.Count == 0 || cb.SelectedIndex < 0 || cb.SelectedItem == null)
                        errors.Add($"BLANK_COMBO[{tag}] count={cb.Items.Count} idx={cb.SelectedIndex}");
                }
                Console.WriteLine($"AUDIT_PAGE {tag}: combos={total}");
            }

            // 1. Traverse every page, sub-tab & seasonal event and assert zero blank combos
            var routes = new (string Page, string? Sub, string? Sea, string Tag, bool Shot)[]
            {
                ("dashboard", null, null, "dashboard", true),
                ("daily", null, null, "daily", true),
                ("shop", null, null, "shop", true),
                ("combat", "bounty", null, "combat_bounty", true),
                ("combat", "duel", null, "combat_duel", true),
                ("combat", "clan", null, "combat_clan", false),
                ("combat", "workshop", null, "combat_workshop", true),
                ("events", null, "拟态特训", "events_mimic", true),
                ("events", null, "镜界百器", "events_mirror", false),
                ("events", null, "异鬼活动", "events_yigui", false),
                ("events", null, "天权演武", "events_tianquan", false),
                ("events", null, "幽狱永镇", "events_youyu", false),
                ("events", null, "海音长鸣", "events_haiyin", false),
                ("events", null, "深渊军团", "events_legion", false),
                ("events", null, "藏宝图", "events_treasure", false),
                ("events", null, "逆袭悬赏", "events_counter", false),
                ("history", null, null, "history", false),
                ("settings", null, null, "settings", true),
                ("dev_test", null, null, "dev_test", true),
            };
            foreach (var r in routes)
            {
                Navigate(r.Page, r.Sub, r.Sea);
                await Settle(140);
                if (r.Page == "dev_test")
                {
                    await Settle(160);
                    SelectedTestId = "bounty_daily";
                    RefreshPage();
                    await Settle(140);
                }
                AuditCombos(r.Tag);
                if (_dirty) errors.Add($"SPURIOUS_DIRTY[{r.Tag}]");
                if (r.Shot) RenderShot(r.Tag);
            }

            // 2. Round-trip persistence check: mutate controls on Daily -> navigate away -> navigate back -> verify controls kept exact new values!
            Navigate("daily");
            await Settle(120);
            var dailyRoot = (ILogical)PageHost.Content!;
            var dailyCombos = dailyRoot.GetLogicalDescendants().OfType<ComboBox>().ToList();
            // Change battlepass_mode (index 0 -> 1) and beast_patrol.location (index 0 -> 2 = 竹叶寨)
            dailyCombos[0].SelectedIndex = 1;
            dailyCombos[1].SelectedIndex = 2;
            var dailyChecks = dailyRoot.GetLogicalDescendants().OfType<CheckBox>().ToList();
            bool origMail = dailyChecks[0].IsChecked == true;
            dailyChecks[0].IsChecked = !origMail;

            // Navigate to Combat -> Duel, mutate 3V3 & Arena ComboBoxes
            Navigate("combat", "duel");
            await Settle(120);
            var duelRoot = (ILogical)PageHost.Content!;
            var duelCombos = duelRoot.GetLogicalDescendants().OfType<ComboBox>().ToList();
            // duelCombos[0] = arena.difficulty (0 -> 1 = 疾风模式), duelCombos[2] = mode_3v3.card_group (3 -> 1 = 卡组2)
            duelCombos[0].SelectedIndex = 1;
            duelCombos[2].SelectedIndex = 1;

            // Navigate to Events -> 拟态特训, mutate difficulty combo & typed NumericUpDown Text
            Navigate("events", null, "拟态特训");
            await Settle(120);
            var evRoot = (ILogical)PageHost.Content!;
            var mimicCombo = evRoot.GetLogicalDescendants().OfType<ComboBox>().Last();
            mimicCombo.SelectedIndex = 1; // 标准
            var mimicNud = evRoot.GetLogicalDescendants().OfType<NumericUpDown>().First();
            mimicNud.Text = "450";

            // Navigate to Settings (flushes auto-save!) and wait for save
            Navigate("settings");
            await Settle(900);

            // Re-visit Daily and assert all 3 edits survived!
            Navigate("daily");
            await Settle(120);
            var dailyCombos2 = ((ILogical)PageHost.Content!).GetLogicalDescendants().OfType<ComboBox>().ToList();
            var dailyChecks2 = ((ILogical)PageHost.Content!).GetLogicalDescendants().OfType<CheckBox>().ToList();
            if (dailyCombos2[0].SelectedIndex != 1) errors.Add($"DAILY_COMBO0_LOST got={dailyCombos2[0].SelectedIndex}");
            if (dailyCombos2[1].SelectedIndex != 2) errors.Add($"DAILY_COMBO1_LOST got={dailyCombos2[1].SelectedIndex}");
            if ((dailyChecks2[0].IsChecked == true) != !origMail) errors.Add("DAILY_CHK0_LOST");

            // Re-visit Combat -> Duel and assert all edits survived!
            Navigate("combat", "duel");
            await Settle(120);
            var duelCombos2 = ((ILogical)PageHost.Content!).GetLogicalDescendants().OfType<ComboBox>().ToList();
            if (duelCombos2[0].SelectedIndex != 1) errors.Add($"DUEL_COMBO0_LOST got={duelCombos2[0].SelectedIndex}");
            if (duelCombos2[2].SelectedIndex != 1) errors.Add($"DUEL_COMBO2_LOST got={duelCombos2[2].SelectedIndex}");

            // Re-visit Events -> 拟态特训 and assert edits survived!
            Navigate("events", null, "拟态特训");
            await Settle(120);
            var evRoot2 = (ILogical)PageHost.Content!;
            var mimicCombo2 = evRoot2.GetLogicalDescendants().OfType<ComboBox>().Last();
            var mimicNud2 = evRoot2.GetLogicalDescendants().OfType<NumericUpDown>().First();
            if (mimicCombo2.SelectedIndex != 1) errors.Add($"MIMIC_COMBO_LOST got={mimicCombo2.SelectedIndex}");
            if ((int)(mimicNud2.Value ?? 0) != 450) errors.Add($"MIMIC_NUD_LOST got={mimicNud2.Value}");

            // 3. Test theme switch (Light -> Dark -> Light) & right dock toggle
            // Verify zero spurious dirty flags on clean navigation before mutations were made
            OnSwitchBaseThemeClick(null, new RoutedEventArgs());
            await Settle(500);
            RenderShot("events_dark");
            OnSwitchBaseThemeClick(null, new RoutedEventArgs());
            await Settle(350);
            OnToggleRightDockClick(null, new RoutedEventArgs());
            await Settle(80);
            OnToggleRightDockClick(null, new RoutedEventArgs());
            await Settle(80);
        }
        catch (Exception ex)
        {
            errors.Add($"AUDIT_EXCEPTION: {ex}");
        }

        var reportPath = System.IO.Path.Combine(outDir, "audit_result.txt");
        System.IO.File.WriteAllText(reportPath, errors.Count == 0 ? "PASS" : string.Join(Environment.NewLine, errors));
        Console.WriteLine(errors.Count == 0 ? "AUDIT_PASS" : "AUDIT_FAIL:\n" + string.Join(Environment.NewLine, errors));
        Close();
    }

    /* ==================== SSE Real-Time Event Dispatch ==================== */

    private void HandleSseEvent(string evt, JsonNode? data)
    {
        Dispatcher.UIThread.Post(() =>
        {
            switch (evt)
            {
                case "log":
                    if (data is JsonObject lo)
                    {
                        var ltxt = lo["text"]?.GetValue<string>() ?? "";
                        LatestLogLine = ltxt;
                        PushLogInternal(lo["tag"]?.GetValue<string>() ?? "INFO", ltxt, true);
                        if (_activePage == "dashboard" && _isRunning) _dashboardClockTick?.Invoke();
                    }
                    break;
                case "preview":
                    _ = RefreshPreviewAsync();
                    break;
                case "task_update":
                    if (data is JsonObject tu)
                    {
                        var tid = tu["task_id"]?.GetValue<string>() ?? "";
                        var st = tu["state"]?.GetValue<string>() ?? "idle";
                        var raw = tu["raw_status"]?.GetValue<string>() ?? st;
                        var lbl = tu["label"]?.GetValue<string>() ?? "待运行";
                        var sum = tu["summary"]?.GetValue<string>() ?? "";
                        _taskStates[tid] = st;
                        if (tu.ContainsKey("running_task_id"))
                            RunningTaskId = tu["running_task_id"]?.GetValue<string>() ?? "";
                        if (tu.ContainsKey("running_task_name"))
                            RunningTaskName = tu["running_task_name"]?.GetValue<string>() ?? "";
                        if (tu.ContainsKey("task_started_at"))
                            TaskStartedAt = tu["task_started_at"]?.GetValue<double>();
                        if (raw == "running")
                            RunningTaskSummary = sum;
                        UpdateProgressRow(tid, st, lbl, sum);
                        if (Api.QuickTasks.Any(q => q.Id == tid))
                            QuickStates[tid] = raw;
                        if (_activePage == "dashboard") RefreshPage();
                    }
                    break;
                case "banner":
                    if (data is JsonObject bn)
                    {
                        BannerStatus = bn["status"]?.GetValue<string>() ?? "idle";
                        BannerTitle = bn["title"]?.GetValue<string>() ?? "";
                        BannerDetail = bn["detail"]?.GetValue<string>() ?? "";
                        if (_activePage == "dashboard") RefreshPage();
                    }
                    break;
                case "conn_badge":
                    if (data is JsonObject cb)
                        SetConnBadge(cb["state"]?.GetValue<string>() ?? "idle", cb["text"]?.GetValue<string>() ?? "待连接");
                    break;
                case "run_started":
                    _isRunning = true;
                    _isPaused = false;
                    ActiveMode = data?["mode"]?.GetValue<string>() ?? "";
                    RunStartedAt = data?["run_started_at"]?.GetValue<double>() ?? DateTimeOffset.UtcNow.ToUnixTimeSeconds();
                    TaskStartedAt = null;
                    RunningTaskId = "";
                    RunningTaskName = "";
                    RunningTaskSummary = "";
                    if (data?["task_states"] is JsonObject ts)
                    {
                        foreach (var kv in ts)
                        {
                            var st = kv.Value?["state"]?.GetValue<string>() ?? "pending";
                            var lbl = kv.Value?["label"]?.GetValue<string>() ?? "待运行";
                            _taskStates[kv.Key] = st;
                            UpdateProgressRow(kv.Key, st, lbl, "");
                        }
                    }
                    SyncRunButtons();
                    if (_activePage == "dashboard") RefreshPage();
                    break;
                case "pause_changed":
                    _isPaused = data?["paused"]?.GetValue<bool>() ?? false;
                    SyncRunButtons();
                    if (_activePage == "dashboard") RefreshPage();
                    break;
                case "run_finished":
                    _isRunning = false;
                    _isPaused = false;
                    ActiveMode = "";
                    RunningTaskId = "";
                    RunningTaskName = "";
                    RunningTaskSummary = "";
                    RunStartedAt = null;
                    TaskStartedAt = null;
                    SyncRunButtons();
                    RefreshSkipButtonsVisibility();
                    var title = data?["title"]?.GetValue<string>() ?? "";
                    var detail = data?["detail"]?.GetValue<string>() ?? "";
                    var status = data?["status"]?.GetValue<string>() ?? "ok";
                    if (!string.IsNullOrEmpty(title))
                    {
                        var ntype = status == "ok" ? NotificationType.Success : (status == "error" ? NotificationType.Error : NotificationType.Warning);
                        ShowToast(title, detail, ntype);
                    }
                    if (_activePage == "dashboard") RefreshPage();
                    break;
                case "history_saved":
                    _ = LoadHistoryAsync();
                    _ = RefreshDashboardStatsAsync();
                    break;
                case "dashboard_stats":
                    if (data is JsonObject ds)
                    {
                        Api.StatsSummary = ds.DeepClone().AsObject();
                        if (_activePage == "dashboard") RefreshPage();
                    }
                    break;
                case "license_updated":
                    if (data is JsonObject lic)
                    {
                        Api.License = lic.DeepClone().AsObject();
                        UpdateLicenseWidgets();
                        if (_activePage == "settings") RefreshPage();
                    }
                    break;
                case "test_log":
                    TestOutputText += (data?["line"]?.GetValue<string>() ?? "") + Environment.NewLine;
                    if (_activePage == "dev_test")
                    {
                        if (_devTestLogSink != null) _devTestLogSink(TestOutputText);
                        else RefreshPage();
                    }
                    break;
                case "test_finished":
                    TestRunning = false;
                    if (data?["ok"]?.GetValue<bool>() == true && data["report"] is JsonObject rep)
                    {
                        TestOutputText = rep["formatted_text"]?.GetValue<string>() ?? rep.ToJsonString();
                        if (data["history"] is JsonObject h) TestHistory = h.DeepClone().AsObject();
                        ShowToast($"单测完成：{rep["verdict_label"]?.GetValue<string>()}", rep["summary"]?.GetValue<string>() ?? "", NotificationType.Information);
                    }
                    else
                    {
                        TestOutputText += "\n测试异常：" + (data?["error"]?.GetValue<string>() ?? "未知错误");
                        ShowToast("单测异常", data?["error"]?.GetValue<string>() ?? "", NotificationType.Error);
                    }
                    if (_activePage == "dev_test") RefreshPage();
                    break;
                case "update_progress":
                    if (data is JsonObject up)
                    {
                        var stage = up["stage"]?.GetValue<string>() ?? "";
                        int pct = up["percent"]?.GetValue<int>() ?? 0;
                        if (stage == "applying")
                            ShowToast("校验通过", "正在准备覆盖更新并重启程序...", NotificationType.Information);
                        else if (pct == 50)
                            ShowToast("正在下载更新", "下载进度 50%，请稍候...", NotificationType.Information);
                    }
                    break;
                case "update_ready":
                    ShowToast("更新就绪", "即将自动退出并完成覆盖更新。", NotificationType.Success);
                    break;
                case "update_error":
                    ShowToast("在线更新失败", data?["error"]?.GetValue<string>() ?? "未知错误", NotificationType.Error);
                    break;
            }
        });
    }

    private async Task RefreshPreviewAsync()
    {
        var bmp = await Api.FetchPreviewBitmapAsync();
        if (bmp == null) return;
        Dispatcher.UIThread.Post(() =>
        {
            var old = _currentPreview;
            _currentPreview = bmp;
            PreviewImg.Source = bmp;
            PreviewImg.IsVisible = true;
            PreviewPlaceholder.IsVisible = false;
            old?.Dispose();
        });
    }

    /* ==================== Sidebar & Collapsible Right Dock ==================== */

    private static readonly IBrush LightNavBrush = new SolidColorBrush(Color.Parse("#1E293B"));
    private static readonly IBrush DarkNavBrush = new SolidColorBrush(Color.Parse("#F1F5F9"));

    private static IBrush CurrentThemeTextBrush()
    {
        bool isDark = Application.Current?.ActualThemeVariant == Avalonia.Styling.ThemeVariant.Dark;
        return isDark ? DarkNavBrush : LightNavBrush;
    }

    private void BuildSidebar()
    {
        NavStack.Children.Clear();
        _navButtons.Clear();
        _navLabels.Clear();
        _navIcons.Clear();

        foreach (var (key, label, iconData, devOnly) in NavSpecs)
        {
            if (devOnly && Api.HideDevTabs) continue;
            var iconPath = new Avalonia.Controls.Shapes.Path
            {
                Data = Geometry.Parse(iconData),
                Stretch = Stretch.Uniform
            };
            var iconBox = new Viewbox
            {
                Width = 16,
                Height = 16,
                VerticalAlignment = VerticalAlignment.Center,
                Child = iconPath
            };
            var txt = new TextBlock { Text = label, FontSize = 13, VerticalAlignment = VerticalAlignment.Center, IsVisible = !_sidebarCollapsed };
            var btn = new Button
            {
                Content = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 10, Children = { iconBox, txt } },
                HorizontalAlignment = HorizontalAlignment.Stretch,
                HorizontalContentAlignment = _sidebarCollapsed ? HorizontalAlignment.Center : HorizontalAlignment.Left,
                Padding = new Thickness(12, 9),
                CornerRadius = new CornerRadius(10),
                Classes = { "Basic" }
            };
            ToolTip.SetTip(btn, label);
            var k = key;
            btn.Click += (_, _) => Navigate(k);
            _navButtons[key] = btn;
            _navLabels[key] = txt;
            _navIcons[key] = iconPath;
            NavStack.Children.Add(btn);
        }
        UpdateNavVisuals();
    }

    private void UpdateNavVisuals()
    {
        var inactiveBrush = CurrentThemeTextBrush();
        foreach (var kv in _navButtons)
        {
            bool active = kv.Key == _activePage;
            kv.Value.Classes.Clear();
            kv.Value.Classes.Add(active ? "Flat" : "Basic");
            var fg = active ? Brushes.White : inactiveBrush;
            if (_navIcons.TryGetValue(kv.Key, out var ico)) ico.Fill = fg;
            if (_navLabels.TryGetValue(kv.Key, out var lbl)) lbl.Foreground = fg;
        }
    }

    public void Navigate(string key, string? subTab = null, string? seasonal = null)
    {
        SearchPopup.IsOpen = false;
        if (_dirty && Api.Connected)
        {
            _autoSaveTimer.Stop();
            _ = SaveConfigAsync(silent: true);
        }
        _activePage = key;
        if (!string.IsNullOrEmpty(subTab) && key == "combat") CombatSubTab = subTab;
        if (!string.IsNullOrEmpty(seasonal) && key == "events") SelectedSeasonal = seasonal;

        UpdateNavVisuals();
        PageScroll.ScrollToHome();
        if (key == "history") _ = LoadHistoryAsync();
        else if (key == "dev_test") _ = LoadTestSpecsAsync();
        else
        {
            RefreshPage();
            if (key == "dashboard" && Api.Connected) _ = RefreshDashboardStatsAsync();
        }
    }

    public async Task RefreshDashboardStatsAsync()
    {
        try
        {
            var fresh = await Api.GetAsync("/api/dashboard/stats");
            Api.StatsSummary = fresh.DeepClone().AsObject();
            if (_activePage == "dashboard") RefreshPage();
        }
        catch { }
    }

    public async Task CleanStorageAsync()
    {
        try
        {
            var r = await Api.PostAsync("/api/tools/clean_screenshots");
            if (r["stats_summary"] is JsonObject st)
                Api.StatsSummary = st.DeepClone().AsObject();
            int removed = r["removed"]?.GetValue<int>() ?? 0;
            double freedMb = r["freed_mb"]?.GetValue<double>() ?? 0.0;
            string sizeStr = freedMb >= 1024 ? $"{freedMb / 1024.0:F2} GB" : $"{freedMb:F1} MB";
            ShowToast("瘦身清理完成", removed > 0 ? $"已清理 {removed} 个无用截图/缓存文件，释放 {sizeStr} 空间。" : "当前没有可清理的冗余截图或缓存。", NotificationType.Success);
            if (_activePage == "dashboard") RefreshPage();
        }
        catch (Exception ex)
        {
            ShowToast("清理失败", ex.Message, NotificationType.Error);
        }
    }

    public async Task ResetTodayCheckpointAsync()
    {
        try
        {
            var r = await Api.PostAsync("/api/tools/reset_checkpoint");
            if (r["stats_summary"] is JsonObject st)
                Api.StatsSummary = st.DeepClone().AsObject();
            int cleared = r["cleared"]?.GetValue<int>() ?? 0;
            ShowToast("已重置今日打卡记录", cleared > 0 ? $"已重置 {cleared} 项已完成记录，下次运行将重新巡检。" : "今日暂无已完成打卡记录。", NotificationType.Information);
            if (_activePage == "dashboard") RefreshPage();
        }
        catch (Exception ex)
        {
            ShowToast("重置失败", ex.Message, NotificationType.Error);
        }
    }

    public void RefreshPage()
    {
        _dashboardClockTick = null;
        _devTestLogSink = null;
        PageHost.Content = _activePage switch
        {
            "dashboard" => _pages.BuildDashboard(),
            "daily" => _pages.BuildDaily(),
            "shop" => _pages.BuildShop(),
            "combat" => _pages.BuildCombat(),
            "events" => _pages.BuildEvents(),
            "history" => _pages.BuildHistory(),
            "settings" => _pages.BuildSettings(),
            "dev_test" => _pages.BuildDevTest(),
            _ => _pages.BuildDashboard()
        };
    }

    private void OnToggleSidebarClick(object? sender, RoutedEventArgs e)
    {
        _sidebarCollapsed = !_sidebarCollapsed;
        SideRailCard.Width = _sidebarCollapsed ? 64 : 206;
        SideBrandText.IsVisible = !_sidebarCollapsed;
        SideLicenseBtn.IsVisible = !_sidebarCollapsed;
        foreach (var lbl in _navLabels.Values)
            lbl.IsVisible = !_sidebarCollapsed;
        foreach (var btn in _navButtons.Values)
            btn.HorizontalContentAlignment = _sidebarCollapsed ? HorizontalAlignment.Center : HorizontalAlignment.Left;
    }

    private void OnToggleRightDockClick(object? sender, RoutedEventArgs e)
    {
        _rightDockVisible = !_rightDockVisible;
        RightDockPanel.IsVisible = _rightDockVisible;
        WorkspaceSplitGrid.ColumnDefinitions[1].Width = _rightDockVisible ? new GridLength(348) : new GridLength(0);
        PageScroll.Margin = _rightDockVisible ? new Thickness(0, 0, 12, 0) : new Thickness(0);
    }

    /* ==================== Right Dock: Progress & Logs ==================== */

    private void BuildProgressRows()
    {
        ProgressStack.Children.Clear();
        _progressRows.Clear();
        foreach (var (id, name) in Api.Tasks)
        {
            var dot = new Ellipse { Width = 7, Height = 7, Fill = new SolidColorBrush(Color.Parse("#94A3B8")), VerticalAlignment = VerticalAlignment.Center };
            var lbl = new TextBlock { Text = name, FontSize = 11.8, TextTrimming = TextTrimming.CharacterEllipsis, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(7, 0, 4, 0) };
            var st = new TextBlock { Text = "待运行", FontSize = 10.8, Opacity = 0.62, VerticalAlignment = VerticalAlignment.Center };
            var skip = new Button { Content = "跳过", FontSize = 10.2, Padding = new Thickness(6, 2), CornerRadius = new CornerRadius(7), Classes = { "Basic" }, IsVisible = false, Margin = new Thickness(4, 0, 0, 0) };
            var summary = new TextBlock { FontSize = 10.8, Opacity = 0.65, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(14, 1, 0, 2), IsVisible = false };

            var tid = id;
            skip.Click += async (_, _) =>
            {
                try { await Api.PostAsync("/api/run/skip", new { task_id = tid }); }
                catch (Exception ex) { ShowToast("跳过失败", ex.Message, NotificationType.Warning); }
            };

            var top = new Grid { ColumnDefinitions = new ColumnDefinitions("Auto,*,Auto,Auto") };
            Grid.SetColumn(dot, 0); Grid.SetColumn(lbl, 1); Grid.SetColumn(st, 2); Grid.SetColumn(skip, 3);
            top.Children.Add(dot); top.Children.Add(lbl); top.Children.Add(st); top.Children.Add(skip);

            var wrap = new StackPanel { Margin = new Thickness(3, 1.5), Children = { top, summary } };
            ProgressStack.Children.Add(wrap);
            _progressRows[id] = (dot, st, summary, skip);
        }
        UpdateProgressCounter();
    }

    private void UpdateProgressRow(string taskId, string state, string label, string summaryText)
    {
        if (!_progressRows.TryGetValue(taskId, out var r)) return;
        r.dot.Fill = new SolidColorBrush(Color.Parse(state switch
        {
            "running" => "#2563EB",
            "ok" or "completed" => "#10B981",
            "checked" => "#0EA5E9",
            "partial" or "waiting" or "preskipped" or "skipping" => "#F59E0B",
            "error" => "#EF4444",
            _ => "#94A3B8"
        }));
        r.status.Text = label;
        r.summary.Text = summaryText;
        r.summary.IsVisible = !string.IsNullOrWhiteSpace(summaryText) && summaryText != label;
        r.skipBtn.Content = state == "preskipped" ? "撤销" : "跳过";
        r.skipBtn.IsVisible = _isRunning && (state is "running" or "pending" or "preskipped");
        UpdateProgressCounter();
    }

    private void RefreshSkipButtonsVisibility()
    {
        foreach (var kv in _progressRows)
        {
            var st = _taskStates.TryGetValue(kv.Key, out var s) ? s : "idle";
            kv.Value.skipBtn.IsVisible = _isRunning && (st is "running" or "pending" or "preskipped");
        }
        UpdateProgressCounter();
    }

    private void UpdateProgressCounter()
    {
        int total = 0, done = 0;
        foreach (var t in Api.Tasks)
        {
            var st = _taskStates.TryGetValue(t.Id, out var s) ? s : "idle";
            if (st == "disabled") continue;
            total++;
            if (st is "ok" or "completed" or "checked" or "partial" or "skipped" or "error") done++;
        }
        ProgressDoneCount = done;
        ProgressTotalCount = total;
        ProgressCounterText.Text = $"{done} / {total}";
        RunProgressBar.Value = total > 0 ? (done * 100.0 / total) : 0;
    }

    public async Task SkipRunningTaskAsync()
    {
        if (!_isRunning || string.IsNullOrEmpty(RunningTaskId)) return;
        try { await Api.PostAsync("/api/run/skip", new { task_id = RunningTaskId }); }
        catch (Exception ex) { ShowToast("跳过失败", ex.Message, NotificationType.Warning); }
    }

    public async Task TogglePauseAsync()
    {
        try { await Api.PostAsync("/api/run/pause"); }
        catch (Exception ex) { ShowToast("操作失败", ex.Message, NotificationType.Error); }
    }

    public async Task StopRunAsync()
    {
        BtnStop.IsEnabled = false;
        BtnStop.Content = "停止中...";
        try { await Api.PostAsync("/api/run/stop"); }
        catch (Exception ex) { ShowToast("停止失败", ex.Message, NotificationType.Error); }
    }

    private void SetConnBadge(string state, string text)
    {
        ConnState = state;
        ConnText = text;
        ConnBadgeText.Text = text;
        ConnDot.Fill = new SolidColorBrush(Color.Parse(state switch
        {
            "ok" or "running" => "#10B981",
            "warn" => "#F59E0B",
            "error" => "#EF4444",
            _ => "#94A3B8"
        }));
    }

    private void PushLogInternal(string tag, string text, bool render)
    {
        _logBuffer.Add((tag, text));
        if (_logBuffer.Count > 800) _logBuffer.RemoveRange(0, 200);
        if (render && MatchesLogFilter(tag))
        {
            AppendLogRow(tag, text);
            LogScroll.ScrollToEnd();
        }
    }

    private bool MatchesLogFilter(string tag) => _logFilter switch
    {
        "warn" => tag is "WARNING" or "ERROR",
        "key" => tag != "INFO",
        _ => true
    };

    private void RerenderLogs()
    {
        LogStack.Children.Clear();
        foreach (var (tag, text) in _logBuffer)
        {
            if (MatchesLogFilter(tag)) AppendLogRow(tag, text);
        }
        LogScroll.ScrollToEnd();
    }

    private void AppendLogRow(string tag, string fullText)
    {
        string ts = "";
        string msg = fullText;
        if (fullText.Length > 9 && fullText[2] == ':' && fullText[5] == ':' && fullText[8] == ' ')
        {
            ts = fullText.Substring(0, 8);
            msg = fullText.Substring(9);
        }

        var row = new Grid { ColumnDefinitions = new ColumnDefinitions("Auto,*"), Margin = new Thickness(0, 1) };
        if (!string.IsNullOrEmpty(ts))
        {
            var tsTxt = new TextBlock { Text = ts, FontSize = 11.2, Opacity = 0.5, Margin = new Thickness(0, 0, 8, 0), VerticalAlignment = VerticalAlignment.Top };
            Grid.SetColumn(tsTxt, 0);
            row.Children.Add(tsTxt);
        }
        var msgTxt = new TextBlock { Text = msg, FontSize = 11.8, TextWrapping = TextWrapping.Wrap };
        if (tag == "SUCCESS") msgTxt.Foreground = new SolidColorBrush(Color.Parse("#059669"));
        else if (tag == "STEP") msgTxt.Foreground = new SolidColorBrush(Color.Parse("#2563EB"));
        else if (tag == "WARNING") msgTxt.Foreground = new SolidColorBrush(Color.Parse("#D97706"));
        else if (tag == "ERROR") msgTxt.Foreground = new SolidColorBrush(Color.Parse("#DC2626"));
        Grid.SetColumn(msgTxt, 1);
        row.Children.Add(msgTxt);
        LogStack.Children.Add(row);
        while (LogStack.Children.Count > 350) LogStack.Children.RemoveAt(0);
    }

    /* ==================== Search, Spend Guard & License Live Widgets ==================== */

    private void OnSearchTextChanged(object? sender, TextChangedEventArgs e) => UpdateSearchPopup();
    private void OnSearchGotFocus(object? sender, GotFocusEventArgs e) => UpdateSearchPopup();
    private async void OnSearchLostFocus(object? sender, RoutedEventArgs e)
    {
        await Task.Delay(180);
        if (!SearchBox.IsFocused)
            SearchPopup.IsOpen = false;
    }

    private void UpdateSearchPopup()
    {
        var q = (SearchBox.Text ?? "").Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(q))
        {
            SearchPopup.IsOpen = false;
            return;
        }
        SearchResultStack.Children.Clear();
        var hits = SearchIndex.Where(x =>
            x.Label.ToLowerInvariant().Contains(q) ||
            x.Keywords.ToLowerInvariant().Contains(q) ||
            x.Loc.ToLowerInvariant().Contains(q)).Take(8).ToList();

        if (hits.Count == 0)
        {
            SearchResultStack.Children.Add(new TextBlock { Text = "未找到匹配的活动或设置", FontSize = 12, Opacity = 0.6, Margin = new Thickness(8, 6) });
        }
        else
        {
            foreach (var h in hits)
            {
                var btn = new Button
                {
                    Classes = { "Basic" },
                    HorizontalAlignment = HorizontalAlignment.Stretch,
                    HorizontalContentAlignment = HorizontalAlignment.Left,
                    Padding = new Thickness(10, 7),
                    CornerRadius = new CornerRadius(8),
                    Content = new StackPanel
                    {
                        Spacing = 1,
                        Children =
                        {
                            new TextBlock { Text = h.Label, FontSize = 12.2, FontWeight = FontWeight.SemiBold },
                            new TextBlock { Text = h.Loc, FontSize = 10.8, Opacity = 0.6 }
                        }
                    }
                };
                var cap = h;
                btn.Click += (_, _) =>
                {
                    SearchPopup.IsOpen = false;
                    SearchBox.Text = "";
                    Navigate(cap.View, cap.SubTab, cap.Seasonal);
                };
                SearchResultStack.Children.Add(btn);
            }
        }
        SearchPopup.IsOpen = true;
    }

    public List<(string Label, string Path, JsonNode OffVal)> AuditSpendingItems()
    {
        var items = new List<(string, string, JsonNode)>();
        if (Api.GetBool("daily.mystery_shop.enabled", true))
        {
            int refCnt = Api.GetInt("daily.mystery_shop.jade_refresh_count", 0);
            if (refCnt > 0) items.Add(($"神秘商店勾玉刷新 ({refCnt}次)", "daily.mystery_shop.jade_refresh_count", JsonValue.Create(0)!));
            if (Api.GetNode("daily.mystery_shop.jade_buy_items") is JsonObject jb)
                foreach (var kv in jb)
                    if (kv.Value?.GetValue<bool>() == true)
                        items.Add(($"神秘商店勾玉购买 · {kv.Key}", $"daily.mystery_shop.jade_buy_items.{kv.Key}", JsonValue.Create(false)!));
            if (Api.GetNode("daily.mystery_shop.jade_ninja_fragments") is JsonObject jf)
                foreach (var kv in jf)
                    if (kv.Value?.GetValue<bool>() == true)
                        items.Add(($"勾玉购忍者碎片 · {kv.Key}", $"daily.mystery_shop.jade_ninja_fragments.{kv.Key}", JsonValue.Create(false)!));
        }
        if (Api.GetBool("daily.limit_shop_ss_scroll_blood", false))
            items.Add(("限购商店 2000龙血换SS图卷", "daily.limit_shop_ss_scroll_blood", JsonValue.Create(false)!));
        int prayJade = Api.GetInt("clan.pray_jade_count", 0);
        if (prayJade > 0)
            items.Add(($"家族额外勾玉祈福 ({prayJade}次)", "clan.pray_jade_count", JsonValue.Create(0)!));
        if (Api.GetBool("duel.arena.allow_paid_relay", false))
            items.Add(("竞技场允许勾玉接力", "duel.arena.allow_paid_relay", JsonValue.Create(false)!));
        if (Api.GetBool("duel.arena.cat_lottery_enabled", false))
            items.Add(("竞技场猫猫抽奖 (消耗竞技币)", "duel.arena.cat_lottery_enabled", JsonValue.Create(false)!));
        return items;
    }

    public void UpdateSpendGuardBadge()
    {
        var items = AuditSpendingItems();
        if (items.Count == 0)
        {
            SpendDot.Fill = new SolidColorBrush(Color.Parse("#10B981"));
            SpendText.Text = "零勾玉护盾";
        }
        else
        {
            SpendDot.Fill = new SolidColorBrush(Color.Parse("#F59E0B"));
            SpendText.Text = $"已开 {items.Count} 项消费 · 核对";
        }
    }

    public string FormatLiveExpiry()
    {
        var lic = Api.License;
        bool enforced = lic["enforced"]?.GetValue<bool>() ?? false;
        if (!enforced) return "开发源码版 · 免激活";
        bool valid = lic["valid"]?.GetValue<bool>() ?? false;
        if (!valid) return lic["reason"]?.GetValue<string>() ?? "未激活";
        var expNode = lic["expires_at"];
        if (expNode == null) return "永久有效";
        long exp = expNode.GetValue<long>();
        long rem = Math.Max(0, exp - DateTimeOffset.UtcNow.ToUnixTimeSeconds());
        if (rem <= 0) return "已到期";
        bool isTrial = lic["is_trial"]?.GetValue<bool>() ?? false;
        string pfx = isTrial ? "试用剩余 " : "剩余 ";
        long d = rem / 86400, h = (rem % 86400) / 3600, m = (rem % 3600) / 60, s = rem % 60;
        if (d >= 1) return $"{pfx}{d}天 {h}小时";
        if (h >= 1) return $"{pfx}{h}小时 {m}分";
        return $"{pfx}{m}分 {s:00}秒";
    }

    public void UpdateLicenseWidgets()
    {
        bool valid = Api.License["valid"]?.GetValue<bool>() ?? true;
        bool trial = Api.License["is_trial"]?.GetValue<bool>() ?? false;
        var code = Api.License["code"]?.GetValue<string>() ?? "";
        SideLicDot.Fill = new SolidColorBrush(Color.Parse(!valid ? "#EF4444" : (trial ? "#F59E0B" : "#10B981")));
        SideLicTitle.Text = FormatLiveExpiry();
        SideLicSub.Text = !string.IsNullOrEmpty(code) ? $"邀请码 {code}" : $"v{Api.AppVersion} · 点击管理授权";
    }

    private async void CheckMidSessionLicenseExpiry()
    {
        if (_expiryPromptOpen || !Api.Connected) return;
        bool enforced = Api.License["enforced"]?.GetValue<bool>() ?? false;
        if (!enforced) return;
        var expNode = Api.License["expires_at"];
        bool expired = expNode != null && DateTimeOffset.UtcNow.ToUnixTimeSeconds() >= expNode.GetValue<long>();
        bool valid = Api.License["valid"]?.GetValue<bool>() ?? false;
        if (!valid || expired)
        {
            _expiryPromptOpen = true;
            try
            {
                if (_isRunning) await Api.PostAsync("/api/run/stop");
                Api.License = await Api.GetAsync("/api/license/status");
                UpdateLicenseWidgets();
                if (Api.License["valid"]?.GetValue<bool>() != true)
                {
                    ShowToast("授权已到期", "请续费或更换有效邀请码后继续使用。", NotificationType.Warning);
                    OpenLicenseDialog("activate");
                }
            }
            catch { }
            finally
            {
                _expiryPromptOpen = false;
            }
        }
    }

    /* ==================== Commands & Native SukiUI Dialogs ==================== */

    public void ClearDirtyState()
    {
        _autoSaveTimer.Stop();
        _dirty = false;
        DirtyBadge.IsVisible = false;
        UpdateSpendGuardBadge();
    }

    public void MarkDirty()
    {
        _dirty = true;
        DirtyBadge.IsVisible = true;
        UpdateSpendGuardBadge();
        if (Api.Connected)
        {
            _autoSaveTimer.Stop();
            _autoSaveTimer.Start();
        }
    }

    public void ShowToast(string title, string message, NotificationType type = NotificationType.Information)
    {
        ToastManager.CreateToast()
            .WithTitle(title)
            .WithContent(message)
            .OfType(type)
            .Dismiss().After(TimeSpan.FromSeconds(4))
            .Dismiss().ByClicking()
            .Queue();
    }

    public async Task SaveConfigAsync(bool silent = false)
    {
        if (_inFlightSave != null)
        {
            if (silent) return;
            try { await _inFlightSave; } catch { }
            if (!_dirty)
            {
                ShowToast("保存成功", "配置已写入 config.yaml 并立即生效。", NotificationType.Success);
                return;
            }
        }
        _autoSaveTimer.Stop();
        async Task DoSave()
        {
            bool syncedLatest = await Api.SaveConfigAsync();
            if (syncedLatest)
            {
                _dirty = false;
                DirtyBadge.IsVisible = false;
            }
            else if (Api.Connected)
            {
                _autoSaveTimer.Start();
            }
            UpdateSpendGuardBadge();
        }
        try
        {
            _inFlightSave = DoSave();
            await _inFlightSave;
            if (!silent) ShowToast("保存成功", "配置已写入 config.yaml 并立即生效。", NotificationType.Success);
        }
        catch (Exception ex)
        {
            if (!silent) ShowToast("保存失败", ex.Message, NotificationType.Error);
        }
        finally
        {
            _inFlightSave = null;
        }
    }

    public async Task StartRunAsync(bool daemon, string[]? onlyTaskIds = null)
    {
        try
        {
            var payload = new JsonObject
            {
                ["daemon"] = daemon,
                ["only_task_ids"] = onlyTaskIds != null ? new JsonArray(onlyTaskIds.Select(x => (JsonNode)JsonValue.Create(x)!).ToArray()) : null,
                ["cfg"] = _dirty ? Api.Cfg.DeepClone() : null
            };
            await Api.PostAsync("/api/run/start", payload);
            _dirty = false;
            DirtyBadge.IsVisible = false;
        }
        catch (Exception ex)
        {
            ShowToast("无法启动任务", ex.Message, NotificationType.Error);
        }
    }

    public async Task LoadHistoryAsync()
    {
        try
        {
            var res = await Api.GetAsync("/api/history");
            HistoryRecords = res["records"] is JsonArray arr
                ? arr.OfType<JsonObject>().Select(o => o.DeepClone().AsObject()).ToList()
                : new List<JsonObject>();
            if (_activePage == "history") RefreshPage();
        }
        catch (Exception ex)
        {
            ShowToast("读取战果失败", ex.Message, NotificationType.Error);
        }
    }

    public async Task LoadTestSpecsAsync()
    {
        try
        {
            var res = await Api.GetAsync("/api/tests/specs");
            TestSpecs = res["specs"] is JsonArray arr ? arr.OfType<JsonObject>().Select(o => o.DeepClone().AsObject()).ToList() : new();
            TestHistory = res["history"] as JsonObject ?? new JsonObject();
            if (string.IsNullOrEmpty(SelectedTestId) && TestSpecs.Count > 0)
                SelectedTestId = TestSpecs[0]["task_id"]?.GetValue<string>() ?? "";
            if (_activePage == "dev_test") RefreshPage();
        }
        catch (Exception ex)
        {
            ShowToast("加载单测列表失败", ex.Message, NotificationType.Error);
        }
    }

    public void OpenSpendAuditDialog()
    {
        var items = AuditSpendingItems();
        if (items.Count == 0)
        {
            DialogManager.CreateDialog()
                .WithTitle("零勾玉护盾 · 当前无任何付费消耗项")
                .WithContent(new TextBlock
                {
                    Text = "当前所有勾玉、龙血、竞技币消耗项均处于关闭状态！脚本仅执行免费领取与忍币购买，真钱充值弹窗全程独立拦截。",
                    TextWrapping = TextWrapping.Wrap, MaxWidth = 420
                })
                .WithActionButton("知道了", _ => { }, true, "Flat")
                .Dismiss().ByClickingBackground()
                .TryShow();
            return;
        }

        var list = new StackPanel { Spacing = 6, MinWidth = 400 };
        foreach (var (lbl, path, offVal) in items)
        {
            var row = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
            row.Children.Add(new TextBlock { Text = lbl, VerticalAlignment = VerticalAlignment.Center });
            var btn = new Button { Content = "关闭", Classes = { "Basic" }, Padding = new Thickness(10, 4) };
            var p = path; var ov = offVal; var r = row;
            btn.Click += (_, _) =>
            {
                Api.SetNode(p, ov.DeepClone());
                MarkDirty();
                list.Children.Remove(r);
                RefreshPage();
            };
            Grid.SetColumn(btn, 1);
            row.Children.Add(btn);
            list.Children.Add(row);
        }

        DialogManager.CreateDialog()
            .WithTitle($"当前已开启 {items.Count} 项消耗配置")
            .WithContent(new ScrollViewer { MaxHeight = 320, Content = list })
            .WithActionButton("一键全部关闭", _ =>
            {
                foreach (var (_, path, offVal) in items) Api.SetNode(path, offVal.DeepClone());
                MarkDirty();
                RefreshPage();
                ShowToast("已开启零勾玉护盾", "全部勾玉/龙血消耗项已关闭，请点「保存」生效。", NotificationType.Success);
            }, true, "Danger")
            .WithActionButton("关闭", _ => { }, true)
            .Dismiss().ByClickingBackground()
            .TryShow();
    }

    public async void OpenLicenseDialog(string initialTab = "activate")
    {
        try
        {
            var fresh = await Api.GetAsync("/api/license/status?public=1");
            Api.License = fresh;
            UpdateLicenseWidgets();
        }
        catch { }

        string mode = initialTab;
        var devCode = Api.License["device_code"]?.GetValue<string>() ?? "—";
        var notice = Api.License["release"]?["notice_text"]?.GetValue<string>() ?? "";
        int trialMins = Api.License["release"]?["trial_minutes"]?.GetValue<int>() ?? 0;

        var inpCode = new TextBox { Watermark = "请输入邀请码，如 NMD3-XXXX-XXXX" };
        var inpPrimary = new TextBox { Watermark = "当前主邀请码（留空自动读取本机）", IsVisible = mode == "recharge" };
        var statusTxt = new TextBlock
        {
            Text = string.IsNullOrEmpty(notice) ? $"当前状态：{FormatLiveExpiry()}    |    本机设备码：{devCode}" : notice,
            FontSize = 12, Opacity = 0.78, TextWrapping = TextWrapping.Wrap
        };

        var tabBar = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        var bAct = new Button { Content = "激活 / 更换", Classes = { mode == "activate" ? "Flat" : "Basic" }, Padding = new Thickness(12, 5) };
        var bRec = new Button { Content = "邀请码续费", Classes = { mode == "recharge" ? "Flat" : "Basic" }, Padding = new Thickness(12, 5) };
        var bReb = new Button { Content = "自助换绑", Classes = { mode == "rebind" ? "Flat" : "Basic" }, Padding = new Thickness(12, 5) };

        void SwitchMode(string m)
        {
            mode = m;
            bAct.Classes.Clear(); bAct.Classes.Add(m == "activate" ? "Flat" : "Basic");
            bRec.Classes.Clear(); bRec.Classes.Add(m == "recharge" ? "Flat" : "Basic");
            bReb.Classes.Clear(); bReb.Classes.Add(m == "rebind" ? "Flat" : "Basic");
            inpPrimary.IsVisible = m == "recharge";
            inpCode.Watermark = m == "recharge" ? "请输入未使用的续费邀请码（叠加时长）" : "请输入邀请码，如 NMD3-XXXX-XXXX";
        }
        bAct.Click += (_, _) => SwitchMode("activate");
        bRec.Click += (_, _) => SwitchMode("recharge");
        bReb.Click += (_, _) => SwitchMode("rebind");
        tabBar.Children.Add(bAct); tabBar.Children.Add(bRec); tabBar.Children.Add(bReb);

        var copyBtn = new Button { Content = $"复制设备码 ({devCode})", Classes = { "Basic" }, Padding = new Thickness(10, 4) };
        copyBtn.Click += async (_, _) =>
        {
            if (Clipboard != null) await Clipboard.SetTextAsync(devCode);
            ShowToast("已复制", "本机设备码已复制到剪贴板。", NotificationType.Success);
        };

        var body = new StackPanel { Spacing = 10, MinWidth = 430, Children = { tabBar, inpPrimary, inpCode, copyBtn, statusTxt } };

        var dlg = DialogManager.CreateDialog()
            .WithTitle("邀请码授权与续费管理")
            .WithContent(body)
            .WithActionButton("确认提交", async d =>
            {
                var code = (inpCode.Text ?? "").Trim();
                if (string.IsNullOrEmpty(code)) { ShowToast("请输入邀请码", "", NotificationType.Warning); return; }
                try
                {
                    JsonObject res = mode switch
                    {
                        "recharge" => await Api.PostAsync("/api/license/recharge", new { recharge_code = code, primary_code = (inpPrimary.Text ?? "").Trim() }),
                        "rebind" => await Api.PostAsync("/api/license/rebind", new { code }),
                        _ => await Api.PostAsync("/api/license/activate", new { code })
                    };
                    Api.License = res;
                    UpdateLicenseWidgets();
                    if (res["valid"]?.GetValue<bool>() == true)
                    {
                        ShowToast("操作成功", res["message"]?.GetValue<string>() ?? FormatLiveExpiry(), NotificationType.Success);
                        d.Dismiss();
                        RefreshPage();
                    }
                    else
                    {
                        statusTxt.Text = res["reason"]?.GetValue<string>() ?? "验证未通过";
                        statusTxt.Foreground = new SolidColorBrush(Color.Parse("#DC2626"));
                    }
                }
                catch (Exception ex) { statusTxt.Text = ex.Message; }
            }, false, "Flat");

        if (trialMins > 0)
        {
            dlg.WithActionButton($"免费试用({trialMins}分)", async d =>
            {
                try
                {
                    var res = await Api.PostAsync("/api/license/trial");
                    Api.License = res; UpdateLicenseWidgets();
                    if (res["valid"]?.GetValue<bool>() == true) { ShowToast("免费试用已开启", FormatLiveExpiry(), NotificationType.Success); d.Dismiss(); }
                    else statusTxt.Text = res["reason"]?.GetValue<string>() ?? "试用开启失败";
                }
                catch (Exception ex) { statusTxt.Text = ex.Message; }
            }, false);
        }
        dlg.WithActionButton("关闭", _ => { }, true).Dismiss().ByClickingBackground().TryShow();
    }

    public async void CheckOnlineUpdate()
    {
        try
        {
            var upd = await Api.PostAsync("/api/update/check");
            bool avail = upd["update_available"]?.GetValue<bool>() ?? false;
            var cur = upd["current_version"]?.GetValue<string>() ?? Api.AppVersion;
            var latest = upd["latest_version"]?.GetValue<string>() ?? cur;
            var err = upd["error"]?.GetValue<string>() ?? "";
            if (!avail)
            {
                ShowToast("检查更新", string.IsNullOrEmpty(err) ? $"当前 v{cur} 已是最新版本。" : err, NotificationType.Information);
                return;
            }
            var notes = upd["release_notes"]?.GetValue<string>() ?? "修复与适配最新游戏版本逻辑。";
            bool hasPkg = upd["has_package"]?.GetValue<bool>() ?? false;
            DialogManager.CreateDialog()
                .WithTitle($"发现新版本 v{latest}（当前 v{cur}）")
                .WithContent(new TextBlock { Text = notes, TextWrapping = TextWrapping.Wrap, MaxWidth = 420 })
                .WithActionButton(hasPkg ? "立即下载并更新" : "暂未上传更新包", async _ =>
                {
                    if (!hasPkg) return;
                    try { await Api.PostAsync("/api/update/apply"); ShowToast("正在更新", "正在后台下载并校验更新包...", NotificationType.Information); }
                    catch (Exception ex) { ShowToast("更新失败", ex.Message, NotificationType.Error); }
                }, true, "Flat")
                .WithActionButton("稍后再说", _ => { }, true)
                .Dismiss().ByClickingBackground()
                .TryShow();
        }
        catch (Exception ex) { ShowToast("检查更新失败", ex.Message, NotificationType.Error); }
    }

    public void PromptTextDialog(string title, string watermark, string initial, Func<string, Task> onConfirm)
    {
        var tb = new TextBox { Text = initial, Watermark = watermark, MinWidth = 340 };
        DialogManager.CreateDialog()
            .WithTitle(title)
            .WithContent(tb)
            .WithActionButton("确认", async _ =>
            {
                var v = (tb.Text ?? "").Trim();
                if (!string.IsNullOrEmpty(v)) await onConfirm(v);
            }, true, "Flat")
            .WithActionButton("取消", _ => { }, true)
            .Dismiss().ByClickingBackground()
            .TryShow();
    }

    private void SyncRunButtons()
    {
        BtnStartOnce.IsEnabled = !_isRunning;
        BtnStartDaemon.IsEnabled = !_isRunning;
        BtnPause.IsVisible = _isRunning;
        BtnStop.IsVisible = _isRunning;
        BtnPause.Content = _isPaused ? "继续" : "暂停";
        BtnStop.IsEnabled = true;
        BtnStop.Content = "停止";
    }

    private void OnWindowKeyDown(object? sender, KeyEventArgs e)
    {
        if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.S)
        {
            e.Handled = true;
            _ = SaveConfigAsync(false);
        }
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.K)
        {
            e.Handled = true;
            SearchBox.Focus();
            SearchBox.SelectAll();
        }
        else if (e.Key == Key.Escape && SearchPopup.IsOpen)
        {
            e.Handled = true;
            SearchPopup.IsOpen = false;
        }
    }

    /* ==================== Event Handlers ==================== */

    private void OnSwitchBaseThemeClick(object? sender, RoutedEventArgs e)
    {
        SukiTheme.GetInstance().SwitchBaseTheme();
        Dispatcher.UIThread.Post(() =>
        {
            UpdateNavVisuals();
            InvalidateVisual();
            RefreshPage();
        }, DispatcherPriority.Loaded);
    }

    private void OnSwitchColorThemeClick(object? sender, RoutedEventArgs e)
    {
        SukiTheme.GetInstance().SwitchColorTheme();
        Dispatcher.UIThread.Post(() =>
        {
            UpdateNavVisuals();
            RefreshPage();
        }, DispatcherPriority.Loaded);
    }
    private void OnOpenLicenseClick(object? sender, RoutedEventArgs e) => OpenLicenseDialog("activate");
    private void OnSpendGuardClick(object? sender, RoutedEventArgs e) => OpenSpendAuditDialog();
    private async void OnSaveClick(object? sender, RoutedEventArgs e) => await SaveConfigAsync(false);
    private async void OnStartOnceClick(object? sender, RoutedEventArgs e) => await StartRunAsync(false);
    private async void OnStartDaemonClick(object? sender, RoutedEventArgs e) => await StartRunAsync(true);

    private async void OnPauseClick(object? sender, RoutedEventArgs e)
    {
        try { await Api.PostAsync("/api/run/pause"); } catch (Exception ex) { ShowToast("操作失败", ex.Message, NotificationType.Error); }
    }

    private async void OnStopClick(object? sender, RoutedEventArgs e)
    {
        BtnStop.IsEnabled = false; BtnStop.Content = "停止中...";
        try { await Api.PostAsync("/api/run/stop"); } catch (Exception ex) { ShowToast("停止失败", ex.Message, NotificationType.Error); }
    }

    public async void OnProbeClick(object? sender, RoutedEventArgs e)
    {
        BtnProbeTop.IsEnabled = false;
        try
        {
            var res = await Api.PostAsync("/api/tools/probe_emulator");
            ShowToast("模拟器连接成功", $"端口 {res["serial"]} · {res["width"]}×{res["height"]} · {res["game_package"]}", NotificationType.Success);
            await RefreshPreviewAsync();
        }
        catch (Exception ex)
        {
            ShowToast("模拟器连接失败", ex.Message, NotificationType.Error);
        }
        finally
        {
            BtnProbeTop.IsEnabled = true;
        }
    }

    private async void OnOpenLogFolderClick(object? sender, RoutedEventArgs e)
    {
        try { await Api.PostAsync("/api/tools/open_folder", new { kind = "logs" }); } catch { }
    }

    private async void OnCopyLogClick(object? sender, RoutedEventArgs e)
    {
        if (Clipboard != null)
            await Clipboard.SetTextAsync(string.Join(Environment.NewLine, _logBuffer.Select(x => x.Text)));
        ShowToast("已复制日志", $"共复制 {_logBuffer.Count} 行日志。", NotificationType.Success);
    }

    private void OnClearLogClick(object? sender, RoutedEventArgs e)
    {
        _logBuffer.Clear();
        LogStack.Children.Clear();
    }

    private void OnLogFilterClick(object? sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Tag is string f)
        {
            _logFilter = f;
            foreach (var btn in new[] { LogFilterAll, LogFilterKey, LogFilterWarn })
            {
                btn.Classes.Clear();
                btn.Classes.Add((btn.Tag as string) == f ? "Flat" : "Basic");
            }
            RerenderLogs();
        }
    }
}
