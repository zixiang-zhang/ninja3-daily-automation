using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Notifications;
using Avalonia.Controls.Primitives;
using Avalonia.Controls.Shapes;
using Avalonia.Layout;
using Avalonia.Media;
using SukiUI.Controls;

namespace Nmd3SukiUI;

/// <summary>
/// Renders all 8 pages in native SukiUI GlassCard style (matching MR3A aesthetics)
/// while preserving NMD3's clean layout and wiring every control to the real Python backend.
/// </summary>
public sealed class PageFactory
{
    private readonly MainWindow _win;
    private BackendClient Api => _win.Api;
    private string _ninjaFilter = "";
    private string _selectedPreset = "";

    private static readonly Dictionary<string, (string View, string? SubTab)> QuickConfigDest = new()
    {
        ["redeem_codes"] = ("daily", null),
        ["shop_all"] = ("shop", null),
        ["summon_free"] = ("shop", null),
        ["bounty_daily"] = ("combat", "bounty"),
        ["call_bounty_camp"] = ("combat", "bounty"),
        ["arena_daily"] = ("combat", "duel"),
        ["clan_daily"] = ("combat", "clan"),
        ["village_trial"] = ("daily", null),
        ["region_hangup"] = ("events", null),
        ["weekend_event"] = ("events", null),
        ["mail_claim"] = ("daily", null),
        ["red_dot_sweep"] = ("daily", null),
    };

    public PageFactory(MainWindow win) => _win = win;

    /* ==================== Shared SukiUI Helpers ==================== */

    private static Border TouchBox(Control child, Thickness padding, Thickness margin = default, double radius = 10)
    {
        var b = new Border
        {
            Padding = padding,
            Margin = margin,
            CornerRadius = new CornerRadius(radius),
            Child = child
        };
        b.Bind(Border.BackgroundProperty, b.GetResourceObservable("SukiControlTouchBackground"));
        return b;
    }

    private GlassCard Card(string title, string? subtitle, Control body, string? masterPath = null, string? locTag = null, Action<bool>? onMasterToggle = null)
    {
        var header = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
        var titleRow = new WrapPanel { Orientation = Orientation.Horizontal };
        titleRow.Children.Add(new TextBlock { Text = title, FontSize = 14, FontWeight = FontWeight.Bold, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) });
        if (!string.IsNullOrEmpty(locTag))
            titleRow.Children.Add(Badge(locTag, "#2563EB", "#162563EB"));

        var titleStack = new StackPanel { Spacing = 2, Children = { titleRow } };
        if (!string.IsNullOrWhiteSpace(subtitle))
            titleStack.Children.Add(new TextBlock { Text = subtitle, FontSize = 11.4, Opacity = 0.62, TextWrapping = TextWrapping.Wrap });
        Grid.SetColumn(titleStack, 0);
        header.Children.Add(titleStack);

        if (masterPath != null)
        {
            var initial = Api.GetBool(masterPath, true);
            body.Opacity = initial ? 1.0 : 0.45;
            var sw = new ToggleSwitch { IsChecked = initial, VerticalAlignment = VerticalAlignment.Center };
            sw.IsCheckedChanged += (_, _) =>
            {
                var v = sw.IsChecked == true;
                if (Api.GetBool(masterPath, initial) == v && Api.GetNode(masterPath) != null) return;
                Api.SetBool(masterPath, v);
                body.Opacity = v ? 1.0 : 0.45;
                _win.MarkDirty();
                onMasterToggle?.Invoke(v);
            };
            Grid.SetColumn(sw, 1);
            header.Children.Add(sw);
        }

        return new GlassCard
        {
            Padding = new Thickness(16, 13),
            Margin = new Thickness(0, 0, 0, 12),
            CornerRadius = new CornerRadius(14),
            Content = new StackPanel
            {
                Spacing = 10,
                Children = { header, new Separator { Margin = new Thickness(0), Opacity = 0.42 }, body }
            }
        };
    }

    private CheckBox Chk(string label, string path, bool fallback = false, string? badge = null, string? badgeHex = null)
    {
        object content = label;
        if (!string.IsNullOrEmpty(badge))
        {
            var fg = badgeHex ?? "#D97706";
            var bg = badgeHex == "#059669" ? "#1C10B981" : "#1FF59E0B";
            content = new StackPanel
            {
                Orientation = Orientation.Horizontal, Spacing = 6,
                Children = { new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center }, Badge(badge, fg, bg) }
            };
        }
        var initVal = Api.GetBool(path, fallback);
        var cb = new CheckBox { Content = content, IsChecked = initVal, Margin = new Thickness(0, 2, 12, 2) };
        cb.IsCheckedChanged += (_, _) =>
        {
            var v = cb.IsChecked == true;
            if (Api.GetBool(path, fallback) == v && Api.GetNode(path) != null) return;
            Api.SetBool(path, v);
            _win.MarkDirty();
        };
        return cb;
    }

    private static Border Badge(string text, string fgHex, string bgHex) => new()
    {
        Padding = new Thickness(7, 2),
        CornerRadius = new CornerRadius(10),
        VerticalAlignment = VerticalAlignment.Center,
        Background = new SolidColorBrush(Color.Parse(bgHex)),
        Child = new TextBlock { Text = text, FontSize = 10.5, FontWeight = FontWeight.SemiBold, Foreground = new SolidColorBrush(Color.Parse(fgHex)) }
    };

    private static TextBlock SubDivider(string text) => new()
    {
        Text = text, FontSize = 12, FontWeight = FontWeight.SemiBold, Opacity = 0.65, Margin = new Thickness(0, 5, 0, 2)
    };

    private static Border NoteBox(string text, string kind = "info")
    {
        var tb = new TextBlock { Text = text, FontSize = 11.6, TextWrapping = TextWrapping.Wrap, Opacity = kind == "info" ? 0.84 : 0.96 };
        if (kind == "danger") tb.Foreground = new SolidColorBrush(Color.Parse("#DC2626"));
        else if (kind == "ok") tb.Foreground = new SolidColorBrush(Color.Parse("#059669"));
        else if (kind == "warn") tb.Foreground = new SolidColorBrush(Color.Parse("#D97706"));

        var bg = kind switch
        {
            "danger" => "#18DC2626",
            "ok" => "#1810B981",
            "warn" => "#1CF59E0B",
            _ => "#122563EB"
        };
        return new Border { Padding = new Thickness(12, 8), CornerRadius = new CornerRadius(10), Background = new SolidColorBrush(Color.Parse(bg)), Child = tb };
    }

    private StackPanel ComboField(string label, string path, string[] items, string fallback, Func<string, string>? toDisp = null, Func<string, JsonNode>? fromDisp = null)
    {
        var raw = Api.GetString(path, fallback);
        var disp = toDisp != null ? toDisp(raw) : raw;
        int idx = Array.IndexOf(items, disp);
        if (idx < 0) idx = 0;

        var cb = new ComboBox { MinWidth = 112 };
        foreach (var it in items) cb.Items.Add(it);
        cb.SelectedIndex = idx;
        int lastIdx = idx;
        cb.SelectionChanged += (_, _) =>
        {
            if (cb.SelectedIndex >= 0 && cb.SelectedIndex != lastIdx && cb.SelectedItem is string s)
            {
                lastIdx = cb.SelectedIndex;
                Api.SetNode(path, fromDisp != null ? fromDisp(s) : JsonValue.Create(s));
                _win.MarkDirty();
            }
        };

        var sp = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, Margin = new Thickness(0, 2, 12, 2), VerticalAlignment = VerticalAlignment.Center };
        if (!string.IsNullOrEmpty(label))
            sp.Children.Add(new TextBlock { Text = label, FontSize = 12.2, Opacity = 0.78, VerticalAlignment = VerticalAlignment.Center });
        sp.Children.Add(cb);
        return sp;
    }

    private StackPanel NumField(string label, string path, int min, int max, int fallback, string? suffix = null, int step = 1)
    {
        var nud = new NumericUpDown
        {
            Minimum = min, Maximum = max, Increment = step, FormatString = "0",
            Value = Math.Clamp(Api.GetInt(path, fallback), min, max), Width = 102
        };
        nud.ValueChanged += (_, _) =>
        {
            var v = Math.Clamp((int)(nud.Value ?? fallback), min, max);
            if (Api.GetInt(path, fallback) != v || Api.GetNode(path) == null)
            {
                Api.SetInt(path, v);
                _win.MarkDirty();
            }
        };
        nud.PropertyChanged += (_, ev) =>
        {
            if (ev.Property == NumericUpDown.TextProperty &&
                int.TryParse((nud.Text ?? "").Trim(), out int typed))
            {
                var clamped = Math.Clamp(typed, min, max);
                if (Api.GetInt(path, fallback) != clamped)
                {
                    Api.SetInt(path, clamped);
                    _win.MarkDirty();
                }
            }
        };

        var sp = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, Margin = new Thickness(0, 2, 12, 2), VerticalAlignment = VerticalAlignment.Center };
        sp.Children.Add(new TextBlock { Text = label, FontSize = 12.2, Opacity = 0.78, VerticalAlignment = VerticalAlignment.Center });
        sp.Children.Add(nud);
        if (!string.IsNullOrEmpty(suffix))
            sp.Children.Add(new TextBlock { Text = suffix, FontSize = 11.8, Opacity = 0.68, VerticalAlignment = VerticalAlignment.Center });
        return sp;
    }

    private DockPanel TextField(string label, string path, string placeholder = "", bool isCsv = false)
    {
        string initial = isCsv ? string.Join(", ", Api.GetStringList(path)) : Api.GetString(path, "");
        string lastVal = initial;
        var tb = new TextBox { Text = initial, Watermark = placeholder };
        tb.TextChanged += (_, _) =>
        {
            var txt = tb.Text ?? "";
            if (txt == lastVal) return;
            lastVal = txt;
            if (isCsv)
                Api.SetStringList(path, txt.Replace('，', ',').Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
            else
                Api.SetString(path, txt);
            _win.MarkDirty();
        };
        var dp = new DockPanel { LastChildFill = true, Margin = new Thickness(0, 2) };
        var lbl = new TextBlock { Text = label, FontSize = 12.2, Opacity = 0.78, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) };
        DockPanel.SetDock(lbl, Dock.Left);
        dp.Children.Add(lbl);
        dp.Children.Add(tb);
        return dp;
    }

    private Grid GridCols(int cols, params Control[] items)
    {
        var g = new Grid();
        for (int c = 0; c < cols; c++) g.ColumnDefinitions.Add(new ColumnDefinition(GridLength.Star));
        int rows = (items.Length + cols - 1) / cols;
        for (int r = 0; r < rows; r++) g.RowDefinitions.Add(new RowDefinition(GridLength.Auto));
        for (int i = 0; i < items.Length; i++)
        {
            Grid.SetRow(items[i], i / cols);
            Grid.SetColumn(items[i], i % cols);
            g.Children.Add(items[i]);
        }
        return g;
    }

    private WrapPanel ChipMulti((string Value, string Label)[] all, string path, IEnumerable<string> fallback)
    {
        var selected = new HashSet<string>(Api.GetStringList(path, fallback), StringComparer.OrdinalIgnoreCase);
        bool isDark = Application.Current?.ActualThemeVariant == Avalonia.Styling.ThemeVariant.Dark;
        var onBg = new SolidColorBrush(Color.Parse("#2563EB"));
        var onBorder = new SolidColorBrush(Color.Parse("#2563EB"));
        var offBg = new SolidColorBrush(Color.Parse(isDark ? "#1E293B" : "#F1F5F9"));
        var offBorder = new SolidColorBrush(Color.Parse(isDark ? "#475569" : "#CBD5E1"));
        var offHoverBorder = new SolidColorBrush(Color.Parse(isDark ? "#94A3B8" : "#94A3B8"));
        var offFg = new SolidColorBrush(Color.Parse(isDark ? "#CBD5E1" : "#475569"));

        var wrap = new WrapPanel { Orientation = Orientation.Horizontal };
        foreach (var (val, lbl) in all)
        {
            var v = val;
            var checkTb = new TextBlock
            {
                Text = "✓",
                FontSize = 11.2,
                FontWeight = FontWeight.Bold,
                Foreground = Brushes.White,
                VerticalAlignment = VerticalAlignment.Center
            };
            var lblTb = new TextBlock
            {
                Text = lbl,
                FontSize = 12,
                VerticalAlignment = VerticalAlignment.Center
            };
            var pill = new Border
            {
                Margin = new Thickness(0, 2, 6, 2),
                Padding = new Thickness(11, 5),
                CornerRadius = new CornerRadius(14),
                BorderThickness = new Thickness(1),
                Cursor = new Avalonia.Input.Cursor(Avalonia.Input.StandardCursorType.Hand),
                Child = new StackPanel
                {
                    Orientation = Orientation.Horizontal,
                    Spacing = 4,
                    Children = { checkTb, lblTb }
                }
            };

            void SyncVisual(bool hovered = false)
            {
                bool on = selected.Contains(v);
                pill.Background = on ? onBg : offBg;
                pill.BorderBrush = on ? onBorder : (hovered ? offHoverBorder : offBorder);
                checkTb.IsVisible = on;
                lblTb.Foreground = on ? Brushes.White : offFg;
                lblTb.FontWeight = on ? FontWeight.SemiBold : FontWeight.Normal;
            }

            SyncVisual();
            pill.PointerEntered += (_, _) => SyncVisual(hovered: true);
            pill.PointerExited += (_, _) => SyncVisual(hovered: false);
            pill.PointerPressed += (_, ev) =>
            {
                if (!ev.GetCurrentPoint(pill).Properties.IsLeftButtonPressed) return;
                if (selected.Contains(v)) selected.Remove(v); else selected.Add(v);
                SyncVisual(hovered: true);
                Api.SetStringList(path, all.Where(x => selected.Contains(x.Value)).Select(x => x.Value));
                _win.MarkDirty();
                ev.Handled = true;
            };
            wrap.Children.Add(pill);
        }
        return wrap;
    }

    private WrapPanel SubTabBar((string Key, string Label)[] tabs, string current, Action<string> onPick)
    {
        var wp = new WrapPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 12) };
        foreach (var (k, l) in tabs)
        {
            var b = new Button
            {
                Content = l, Padding = new Thickness(14, 6), Margin = new Thickness(0, 0, 6, 4),
                CornerRadius = new CornerRadius(16), Classes = { k == current ? "Flat" : "Basic" }
            };
            var key = k;
            b.Click += (_, _) => onPick(key);
            wp.Children.Add(b);
        }
        return wp;
    }

    /* ==================== PAGE 1: 作战台 (Dashboard) ==================== */

    private bool IsQuickTaskEnabled(string taskId) => taskId switch
    {
        "redeem_codes" => Api.GetBool("daily.redeem_auto_fetch", true),
        "shop_all" => Api.GetBool("daily.shenlong_contract", true) || Api.GetBool("daily.limit_shop_free_claim", true) || Api.GetBool("daily.mystery_shop.enabled", true),
        "summon_free" => Api.GetBool("daily.summon_free_silver", true) || Api.GetBool("daily.summon_free_seal_refine", true) || Api.GetBool("daily.summon_10day_signin", false),
        "bounty_daily" => Api.GetBool("assembly.bounty.enabled", true),
        "call_bounty_camp" => Api.GetBool("assembly.bounty.enabled", true) && Api.GetStringList("assembly.bounty.target_grades", new[] { "A", "S", "SS+" }).Any(g => g.Equals("SS+", StringComparison.OrdinalIgnoreCase)),
        "arena_daily" => Api.GetBool("duel.arena.enabled", true),
        "clan_daily" => Api.GetBool("clan.enabled", true),
        "village_trial" => Api.GetBool("daily.village_trial.enabled", true),
        "region_hangup" => Api.GetBool("region.enabled", true),
        "weekend_event" => Api.GetBool("assembly.weekend_events.enabled", true),
        "mail_claim" => Api.GetBool("daily.mail_claim", true),
        "red_dot_sweep" => Api.GetBool("daily.red_dot_sweep", true),
        _ => true
    };

    private static string FormatSizeMb(double mb) => mb >= 1024.0 ? $"{mb / 1024.0:F2} GB" : $"{mb:F1} MB";

    private static string FormatElapsed(double seconds)
    {
        int s = Math.Max(0, (int)seconds);
        int h = s / 3600, m = (s % 3600) / 60, sec = s % 60;
        return h > 0 ? $"{h:00}:{m:00}:{sec:00}" : $"{m:00}:{sec:00}";
    }

    public Control BuildDashboard()
    {
        var page = new StackPanel();

        // Parse live dashboard stats from backend
        var stats = Api.StatsSummary;
        int todayRuns = stats["today_runs"]?.GetValue<int>() ?? 0;
        int totalRuns = stats["total_runs"]?.GetValue<int>() ?? 0;
        int todayOkModules = stats["today_ok_modules"]?.GetValue<int>() ?? 0;
        string lastRunAt = stats["last_run_at"]?.GetValue<string>() ?? "";
        string lastResDelta = stats["last_resource_delta"]?.GetValue<string>() ?? "-";
        var completedToday = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (stats["today_completed_ids"] is JsonArray compArr)
        {
            foreach (var n in compArr)
            {
                var s = n?.GetValue<string>();
                if (!string.IsNullOrEmpty(s)) completedToday.Add(s);
            }
        }
        var storage = stats["storage"] as JsonObject;
        double cleanableMb = storage?["cleanable_mb"]?.GetValue<double>() ?? 0.0;
        int cleanableFiles = storage?["cleanable_files"]?.GetValue<int>() ?? 0;
        bool autoCleanOn = Api.GetBool("logging.auto_clean_screenshots", true);

        // Beijing time + 05:00 reset countdown
        var bj = DateTime.UtcNow.AddHours(8);
        int dow = (int)bj.DayOfWeek; // 0=Sun..6=Sat
        int mins = bj.Hour * 60 + bj.Minute;
        string[] wk = { "周日", "周一", "周二", "周三", "周四", "周五", "周六" };
        var nextReset = bj.Hour < 5 ? bj.Date.AddHours(5) : bj.Date.AddDays(1).AddHours(5);
        var toReset = nextReset - bj;

        int enabledQuickCount = Api.QuickTasks.Count(q => IsQuickTaskEnabled(q.Id));
        int doneQuickCount = Api.QuickTasks.Count(q => completedToday.Contains(q.Id) || (_win.QuickStates.TryGetValue(q.Id, out var qs0) && qs0 == "ok"));

        // Enabled seasonal events summary
        var allSeasonals = new[] { "拟态特训", "镜界百器", "异鬼活动", "天权演武", "幽狱永镇", "海音长鸣", "深渊军团", "藏宝图", "逆袭悬赏" };
        var activeSeasonals = new List<string>();
        for (int i = 0; i < allSeasonals.Length; i++)
        {
            bool on = i < 6
                ? Api.GetBool($"region.seasonal_configs.{allSeasonals[i]}.enabled", false)
                : Api.GetBool($"region.seasonal_events.{allSeasonals[i]}", false);
            if (on) activeSeasonals.Add(allSeasonals[i]);
        }

        // 0. 4-Column Live KPI Metric Strip
        GlassCard KpiCard(string label, string value, string valueHex, string sub, Control? trailing = null, Action? onClick = null)
        {
            var top = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
            top.Children.Add(new TextBlock { Text = label, FontSize = 11.4, Opacity = 0.66, VerticalAlignment = VerticalAlignment.Center });
            if (trailing != null)
            {
                Grid.SetColumn(trailing, 1);
                top.Children.Add(trailing);
            }
            var valTb = new TextBlock
            {
                Text = value,
                FontSize = value.Length > 12 ? 13.8 : 16.5,
                FontWeight = FontWeight.Bold,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            ToolTip.SetTip(valTb, value);
            if (!string.IsNullOrEmpty(valueHex))
                valTb.Foreground = new SolidColorBrush(Color.Parse(valueHex));

            var subTb = new TextBlock
            {
                Text = sub,
                FontSize = 10.8,
                Opacity = 0.62,
                TextTrimming = TextTrimming.CharacterEllipsis
            };

            var content = new StackPanel { Spacing = 4, Children = { top, valTb, subTb } };
            var card = new GlassCard
            {
                Padding = new Thickness(13, 10),
                Margin = new Thickness(4, 0, 4, 12),
                CornerRadius = new CornerRadius(14),
                Content = content
            };
            if (onClick != null)
            {
                card.Cursor = new Avalonia.Input.Cursor(Avalonia.Input.StandardCursorType.Hand);
                card.PointerPressed += (_, _) => onClick();
            }
            return card;
        }

        var kpi1 = KpiCard(
            "今日打卡进度",
            $"{doneQuickCount} / {Math.Max(1, enabledQuickCount)} 板块",
            doneQuickCount > 0 ? "#059669" : "",
            $"今日 {todayRuns} 轮 · 成功 {todayOkModules} 项",
            Badge("战果", "#2563EB", "#162563EB"),
            () => _win.Navigate("history"));

        string resDisplay = "-";
        string jadeNote = "";
        if (stats["last_resources"] is JsonObject lr && lr.Count > 0)
        {
            var parts = new List<string>();
            foreach (var key in new[] { "饭团", "忍币" })
            {
                var v = lr[key]?.ToString();
                if (!string.IsNullOrEmpty(v) && v != "?") parts.Add($"{key} {v}");
            }
            var jv = lr["勾玉"]?.ToString();
            if (!string.IsNullOrEmpty(jv) && jv != "?") jadeNote = $"勾玉 {jv}";
            if (parts.Count > 0) resDisplay = string.Join(" · ", parts);
            else if (!string.IsNullOrEmpty(jadeNote)) { resDisplay = jadeNote; jadeNote = ""; }
        }
        if (resDisplay == "-" && !string.IsNullOrEmpty(lastResDelta) && lastResDelta != "-")
            resDisplay = lastResDelta;
        string lastTimeShort = lastRunAt.Length >= 16 ? lastRunAt.Substring(5, 11) : lastRunAt;
        string resSub = string.IsNullOrEmpty(lastRunAt)
            ? "运行后自动记录饭团/忍币/勾玉"
            : (string.IsNullOrEmpty(jadeNote) ? $"更新于 {lastTimeShort}" : $"{jadeNote} · {lastTimeShort}");
        var kpi2 = KpiCard(
            "最近资源快照",
            resDisplay == "-" ? "等待首次运行" : resDisplay,
            "",
            resSub,
            null,
            () => _win.Navigate("history"));

        var kpi3 = KpiCard(
            "05:00 刷新倒计时",
            $"余 {(int)toReset.TotalHours}h {toReset.Minutes:00}m",
            "#2563EB",
            activeSeasonals.Count > 0 ? $"复刻：{string.Join("、", activeSeasonals.Take(2))}" : "未开复刻 · 点此前往活动页",
            activeSeasonals.Count > 0 ? Badge($"{activeSeasonals.Count}项开", "#059669", "#1C10B981") : null,
            () => _win.Navigate("events"));

        var btnQuickClean = new Button
        {
            Content = "一键瘦身",
            Classes = { cleanableMb >= 100.0 ? "Flat" : "Basic" },
            Padding = new Thickness(7, 2),
            FontSize = 10.6,
            CornerRadius = new CornerRadius(9)
        };
        btnQuickClean.Click += async (_, _) => await _win.CleanStorageAsync();
        string storageHex = cleanableMb >= 500.0 ? "#DC2626" : (cleanableMb >= 100.0 ? "#D97706" : "#059669");
        var kpi4 = KpiCard(
            "截图与缓存占用",
            cleanableFiles > 0 ? FormatSizeMb(cleanableMb) : "已精简 (0 MB)",
            storageHex,
            $"{cleanableFiles} 个文件 · 自动清理{(autoCleanOn ? "开" : "关")}",
            btnQuickClean);

        var kpiGrid = GridCols(4, kpi1, kpi2, kpi3, kpi4);
        kpiGrid.Margin = new Thickness(-4, 0, -4, 0);
        page.Children.Add(kpiGrid);

        // 1. Compact Beijing-Time Open Activity Radar Strip
        bool openWeekend = (dow == 5 && bj.Hour >= 5) || dow == 6 || dow == 0 || (dow == 1 && bj.Hour < 5);
        int end3v3 = (dow == 0 || dow == 6) ? 20 * 60 : 23 * 60;
        bool open3v3 = mins >= 11 * 60 && mins < end3v3;
        int rem3v3 = end3v3 - mins;
        bool isClanWarDay = dow == 6 || dow == 0;
        bool openClanWar = isClanWarDay && mins >= 20 * 60 && mins <= 21 * 60 + 30;
        bool openAbyss = dow == 5 && bj.Hour == 20;
        bool openNightPatrol = bj.Hour >= 21 || bj.Hour < 2;

        var radarRow = new WrapPanel { Orientation = Orientation.Horizontal };
        radarRow.Children.Add(TouchBox(
            new TextBlock { Text = $"北京时间 {wk[dow]} {bj:HH:mm}", FontSize = 11.5, FontWeight = FontWeight.SemiBold },
            new Thickness(10, 4), new Thickness(0, 2, 6, 2), 12));

        Button RadarChip(string text, bool live, bool soon, string view, string? subTab = null)
        {
            var color = live ? "#059669" : (soon ? "#D97706" : "#64748B");
            var b = new Button
            {
                Classes = { "Basic" }, Padding = new Thickness(9, 4), Margin = new Thickness(0, 2, 6, 2), CornerRadius = new CornerRadius(12),
                Content = new StackPanel
                {
                    Orientation = Orientation.Horizontal, Spacing = 5,
                    Children =
                    {
                        new Ellipse { Width = 6, Height = 6, Fill = new SolidColorBrush(Color.Parse(color)), VerticalAlignment = VerticalAlignment.Center },
                        new TextBlock { Text = text, FontSize = 11.3, FontWeight = live ? FontWeight.SemiBold : FontWeight.Normal }
                    }
                }
            };
            b.Click += (_, _) => _win.Navigate(view, subTab);
            return b;
        }

        radarRow.Children.Add(RadarChip(openWeekend ? "周末活动 开放中" : "周末活动 (周五5点开)", openWeekend, false, "events"));
        radarRow.Children.Add(RadarChip(open3v3 ? $"3V3 开放中 (余{rem3v3 / 60}h{rem3v3 % 60}m)" : "3V3 (11:00开放)", open3v3, open3v3 && rem3v3 <= 120, "combat", "duel"));
        radarRow.Children.Add(RadarChip(openClanWar ? "家族战 进行中" : (isClanWarDay && mins < 20 * 60 ? "今晚20:00 家族战" : "家族战 (周末20:00)"), openClanWar, isClanWarDay && mins < 20 * 60, "combat", "clan"));
        radarRow.Children.Add(RadarChip(openAbyss ? "深渊挑战 进行中" : "深渊 (周五20:00)", openAbyss, dow == 5 && bj.Hour < 20, "combat", "clan"));
        radarRow.Children.Add(RadarChip(openNightPatrol ? "竹叶寨8h夜间 开放中" : "竹叶寨夜间 (21–02点)", openNightPatrol, false, "daily"));

        page.Children.Add(new GlassCard
        {
            Padding = new Thickness(14, 10), Margin = new Thickness(0, 0, 0, 12), CornerRadius = new CornerRadius(14),
            Content = radarRow
        });

        // 1.5 Live Execution Telemetry Bar (Current Running Task + Elapsed Time + Quick Skip/Pause!)
        double lastRunDur = stats["last_run_duration"]?.GetValue<double>() ?? 0.0;
        string lastRunMode = stats["last_run_mode"]?.GetValue<string>() ?? "";
        var totalElapsedTb = new TextBlock { FontSize = 13.5, FontWeight = FontWeight.Bold, VerticalAlignment = VerticalAlignment.Center };
        var taskElapsedTb = new TextBlock { FontSize = 13.5, FontWeight = FontWeight.Bold, VerticalAlignment = VerticalAlignment.Center };
        var liveLogTb = new TextBlock { FontSize = 11.2, Opacity = 0.68, TextTrimming = TextTrimming.CharacterEllipsis };
        var liveProgBar = new ProgressBar { Minimum = 0, Maximum = 100, Height = 5 };

        var liveWrap = new StackPanel { Spacing = 8 };
        if (_win.IsRunning)
        {
            string modeLabel = _win.ActiveMode switch { "daemon" => "24h 托管", "single" => "单板块运行", _ => "一键日常" };
            string curTask = string.IsNullOrEmpty(_win.RunningTaskName) ? "正在连接模拟器并初始化..." : _win.RunningTaskName;
            int doneN = _win.ProgressDoneCount, totN = Math.Max(1, _win.ProgressTotalCount);
            int pct = Math.Clamp((int)Math.Round(doneN * 100.0 / totN), 0, 100);
            liveProgBar.Value = pct;

            var topBar = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
            var leftInfo = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
            leftInfo.Children.Add(new Ellipse
            {
                Width = 9, Height = 9,
                Fill = new SolidColorBrush(Color.Parse(_win.IsPaused ? "#F59E0B" : "#2563EB")),
                VerticalAlignment = VerticalAlignment.Center
            });
            leftInfo.Children.Add(Badge(_win.IsPaused ? "已暂停" : modeLabel, _win.IsPaused ? "#D97706" : "#2563EB", _win.IsPaused ? "#1FF59E0B" : "#182563EB"));
            leftInfo.Children.Add(new TextBlock
            {
                Text = $"当前任务：{curTask}",
                FontSize = 13.2,
                FontWeight = FontWeight.Bold,
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center
            });

            var rightBtns = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
            var btnPauseLive = new Button
            {
                Content = _win.IsPaused ? "继续" : "暂停",
                Classes = { "Basic" },
                Padding = new Thickness(10, 4),
                FontSize = 11.4,
                CornerRadius = new CornerRadius(10)
            };
            btnPauseLive.Click += async (_, _) => await _win.TogglePauseAsync();
            rightBtns.Children.Add(btnPauseLive);
            if (!string.IsNullOrEmpty(_win.RunningTaskId))
            {
                var btnSkipLive = new Button
                {
                    Content = "跳过此模块",
                    Classes = { "Outlined" },
                    Padding = new Thickness(10, 4),
                    FontSize = 11.4,
                    CornerRadius = new CornerRadius(10)
                };
                btnSkipLive.Click += async (_, _) => await _win.SkipRunningTaskAsync();
                rightBtns.Children.Add(btnSkipLive);
            }
            Grid.SetColumn(leftInfo, 0); Grid.SetColumn(rightBtns, 1);
            topBar.Children.Add(leftInfo); topBar.Children.Add(rightBtns);
            liveWrap.Children.Add(topBar);

            // Live ticking timers + progress row
            var metricsRow = new WrapPanel { Orientation = Orientation.Horizontal };
            Control MetricChip(string caption, TextBlock valTb, string accentHex)
            {
                valTb.Foreground = new SolidColorBrush(Color.Parse(accentHex));
                return TouchBox(new StackPanel
                {
                    Orientation = Orientation.Horizontal, Spacing = 6,
                    Children =
                    {
                        new TextBlock { Text = caption, FontSize = 11.3, Opacity = 0.65, VerticalAlignment = VerticalAlignment.Center },
                        valTb
                    }
                }, new Thickness(10, 5), new Thickness(0, 0, 8, 2), 9);
            }
            metricsRow.Children.Add(MetricChip("本轮总耗时", totalElapsedTb, "#2563EB"));
            metricsRow.Children.Add(MetricChip("当前模块耗时", taskElapsedTb, "#059669"));
            var progTb = new TextBlock { Text = $"{doneN} / {totN} ({pct}%)", FontSize = 13.2, FontWeight = FontWeight.Bold, VerticalAlignment = VerticalAlignment.Center };
            metricsRow.Children.Add(MetricChip("本轮进度", progTb, "#7C3AED"));
            liveWrap.Children.Add(metricsRow);
            liveWrap.Children.Add(liveProgBar);
            liveWrap.Children.Add(liveLogTb);

            void UpdateLiveTimers()
            {
                double nowTs = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
                totalElapsedTb.Text = _win.RunStartedAt.HasValue ? FormatElapsed(nowTs - _win.RunStartedAt.Value) : "00:00";
                taskElapsedTb.Text = _win.TaskStartedAt.HasValue ? FormatElapsed(nowTs - _win.TaskStartedAt.Value) : "00:00";
                var detail = !string.IsNullOrEmpty(_win.LatestLogLine)
                    ? $"最新动态：{_win.LatestLogLine}"
                    : (!string.IsNullOrEmpty(_win.RunningTaskSummary) ? _win.RunningTaskSummary : _win.BannerDetail);
                liveLogTb.Text = detail;
            }
            UpdateLiveTimers();
            _win.BindDashboardClockTick(UpdateLiveTimers);
        }
        else
        {
            string dotCol = _win.BannerStatus switch { "ok" => "#10B981", "error" => "#EF4444", "partial" => "#F59E0B", _ => "#94A3B8" };
            var idleGrid = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
            var left = new StackPanel { Spacing = 3 };
            var head = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 7 };
            head.Children.Add(new Ellipse { Width = 8, Height = 8, Fill = new SolidColorBrush(Color.Parse(dotCol)), VerticalAlignment = VerticalAlignment.Center });
            head.Children.Add(new TextBlock { Text = _win.BannerTitle, FontSize = 12.8, FontWeight = FontWeight.SemiBold, TextTrimming = TextTrimming.CharacterEllipsis });
            left.Children.Add(head);
            string subLine = !string.IsNullOrEmpty(lastRunAt) && lastRunDur > 0
                ? $"上次运行：{lastRunMode} · 耗时 {FormatElapsed(lastRunDur)} ({lastRunAt})  |  {_win.BannerDetail}"
                : _win.BannerDetail;
            left.Children.Add(new TextBlock { Text = subLine, FontSize = 11.2, Opacity = 0.65, TextTrimming = TextTrimming.CharacterEllipsis, Margin = new Thickness(15, 0, 0, 0) });

            var right = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
            if (lastRunDur > 0)
            {
                right.Children.Add(Badge($"上轮耗时 {FormatElapsed(lastRunDur)}", "#2563EB", "#142563EB"));
                var btnHist = new Button { Content = "查看战报", Classes = { "Basic" }, Padding = new Thickness(9, 4), FontSize = 11.4, CornerRadius = new CornerRadius(10) };
                btnHist.Click += (_, _) => _win.Navigate("history");
                right.Children.Add(btnHist);
            }
            Grid.SetColumn(left, 0); Grid.SetColumn(right, 1);
            idleGrid.Children.Add(left); idleGrid.Children.Add(right);
            liveWrap.Children.Add(idleGrid);
        }

        page.Children.Add(new GlassCard
        {
            Padding = new Thickness(14, 11),
            Margin = new Thickness(0, 0, 0, 12),
            CornerRadius = new CornerRadius(14),
            Content = liveWrap
        });

        // 2. 12 One-Stop Quick Launchers (Live Status Dot + Enabled Indicator + Click ⚙ -> Jump to Config!)
        var qGrid = new Grid();
        for (int c = 0; c < 4; c++) qGrid.ColumnDefinitions.Add(new ColumnDefinition(GridLength.Star));
        int rows = Math.Max(1, (Api.QuickTasks.Count + 3) / 4);
        for (int r = 0; r < rows; r++) qGrid.RowDefinitions.Add(new RowDefinition(GridLength.Auto));

        for (int i = 0; i < Api.QuickTasks.Count; i++)
        {
            var (tid, lbl, sub, _) = Api.QuickTasks[i];
            var qState = _win.QuickStates.TryGetValue(tid, out var qs) ? qs : "";
            bool doneToday = completedToday.Contains(tid) || qState == "ok";
            bool isEnabled = IsQuickTaskEnabled(tid);

            string dotHex = qState switch
            {
                "running" => "#2563EB",
                "error" => "#EF4444",
                "partial" => "#F59E0B",
                _ => doneToday ? "#10B981" : (isEnabled ? "#94A3B8" : "#CBD5E1")
            };
            string statusTag = qState switch
            {
                "running" => "运行中",
                "error" => "异常",
                "partial" => "未全完",
                _ => doneToday ? "✓" : (isEnabled ? "" : "已关")
            };

            var titleLine = new StackPanel
            {
                Orientation = Orientation.Horizontal, Spacing = 6,
                Children =
                {
                    new Ellipse { Width = 7, Height = 7, Fill = new SolidColorBrush(Color.Parse(dotHex)), VerticalAlignment = VerticalAlignment.Center },
                    new TextBlock
                    {
                        Text = string.IsNullOrEmpty(statusTag) ? lbl : $"{lbl} · {statusTag}",
                        FontSize = 12.4,
                        FontWeight = FontWeight.SemiBold,
                        TextTrimming = TextTrimming.CharacterEllipsis,
                        VerticalAlignment = VerticalAlignment.Center
                    }
                }
            };

            var mainBtn = new Button
            {
                HorizontalAlignment = HorizontalAlignment.Stretch,
                HorizontalContentAlignment = HorizontalAlignment.Left,
                Padding = new Thickness(11, 9, 28, 9),
                CornerRadius = new CornerRadius(11),
                Opacity = (isEnabled || doneToday || qState == "running") ? 1.0 : 0.62,
                Content = new StackPanel
                {
                    Spacing = 2,
                    Children =
                    {
                        titleLine,
                        new TextBlock { Text = sub, FontSize = 10.6, Opacity = 0.62, TextTrimming = TextTrimming.CharacterEllipsis, Margin = new Thickness(13, 0, 0, 0) }
                    }
                }
            };
            var capturedId = tid;
            mainBtn.Click += async (_, _) => await _win.StartRunAsync(false, new[] { capturedId });

            var cell = new Grid { Margin = new Thickness(3, 4) };
            cell.Children.Add(mainBtn);

            if (QuickConfigDest.TryGetValue(tid, out var dest))
            {
                var gear = new Button
                {
                    Classes = { "Basic", "Icon" },
                    Padding = new Thickness(4),
                    HorizontalAlignment = HorizontalAlignment.Right,
                    VerticalAlignment = VerticalAlignment.Top,
                    Margin = new Thickness(0, 4, 4, 0),
                    Opacity = 0.55,
                    Content = new PathIcon { Width = 12, Height = 12, Data = Geometry.Parse("M12,15.5A3.5,3.5 0 0,1 8.5,12A3.5,3.5 0 0,1 12,8.5A3.5,3.5 0 0,1 15.5,12A3.5,3.5 0 0,1 12,15.5M19.43,12.97C19.47,12.65 19.5,12.33 19.5,12C19.5,11.67 19.47,11.34 19.43,11L21.54,9.37L19.66,5.27L16.56,6.05L14.5,2.42H10L9.13,5.07L4.95,5.05L2.34,8.73L4.57,11L2.46,14.63L4.34,18.73L7.44,17.94L9.5,21.58H14L14.87,18.93L19.05,18.95L21.66,15.27L19.43,12.97Z") }
                };
                ToolTip.SetTip(gear, $"前往配置「{lbl}」");
                var dv = dest.View; var ds = dest.SubTab;
                gear.Click += (_, _) => _win.Navigate(dv, ds);
                cell.Children.Add(gear);
            }

            Grid.SetRow(cell, i / 4);
            Grid.SetColumn(cell, i % 4);
            qGrid.Children.Add(cell);
        }

        var c1Body = new StackPanel
        {
            Spacing = 6,
            Children = { qGrid }
        };
        page.Children.Add(Card(
            "一站式快捷作战台",
            $"已启用 {enabledQuickCount}/12 板块 · 绿点表示今日已完成 · 点卡片单跑闭环 · 点右上角齿轮直达配置",
            c1Body));

        // 3. Tools & Maintenance (All wired to real backend!)
        var tRow = new WrapPanel { Orientation = Orientation.Horizontal };
        Button ToolBtn(string text, string cls, Action click)
        {
            var b = new Button { Content = text, Padding = new Thickness(12, 6), Margin = new Thickness(0, 2, 8, 2), CornerRadius = new CornerRadius(15) };
            if (!string.IsNullOrEmpty(cls)) b.Classes.Add(cls);
            b.Click += (_, _) => click();
            return b;
        }
        tRow.Children.Add(ToolBtn("检测模拟器连接", "Flat", () => _win.OnProbeClick(null, new Avalonia.Interactivity.RoutedEventArgs())));
        tRow.Children.Add(ToolBtn(cleanableFiles > 0 ? $"清理无用截图与缓存 ({FormatSizeMb(cleanableMb)})" : "清理无用截图与缓存", "Outlined", async () => await _win.CleanStorageAsync()));
        tRow.Children.Add(ToolBtn("重置今日打卡记录", "", async () => await _win.ResetTodayCheckpointAsync()));
        tRow.Children.Add(ToolBtn("清空已兑换码台账", "", async () =>
        {
            try { var r = await Api.PostAsync("/api/tools/clear_redeem_ledger"); _win.ShowToast("台账已清空", $"已清空 {r["cleared"]} 条历史兑换记录。", NotificationType.Success); }
            catch (Exception ex) { _win.ShowToast("操作失败", ex.Message, NotificationType.Error); }
        }));
        tRow.Children.Add(ToolBtn("打开日志目录", "Basic", async () => { try { await Api.PostAsync("/api/tools/open_folder", new { kind = "logs" }); } catch { } }));
        tRow.Children.Add(ToolBtn("打开奖励截图", "Basic", async () => { try { await Api.PostAsync("/api/tools/open_folder", new { kind = "rewards" }); } catch { } }));

        page.Children.Add(Card("工具箱与一键维护", "支持一键释放冗余截图与缓存、重置今日打卡断点（严格保留战果历史、兑换码台账与老板娘题库）", tRow));
        return page;
    }

    /* ==================== PAGE 2: 常规日常 ==================== */

    public Control BuildDaily()
    {
        var page = new StackPanel();
        page.Children.Add(Card("基础福利与社交", "邮件、签到、好友饭团回赠补送、私聊钱袋与家族红包",
            GridCols(3,
                Chk("邮件一键读取", "daily.mail_claim", true),
                Chk("活动每日签到", "daily.daily_signin", true),
                Chk("好友饭团回赠领取", "daily.friend_rice_ball", true),
                Chk("好友列表补送饭团", "daily.friend_list_extra_send", true),
                Chk("私聊钱袋与家族红包", "daily.red_dot_sweep", true)),
            locTag: "主界面大厅"));

        var bpBody = new StackPanel { Spacing = 8 };
        var bpRow = new WrapPanel { Orientation = Orientation.Horizontal };
        bpRow.Children.Add(Chk("战令一站式 (每日/月度/奖励)", "daily.battlepass_claim", true));
        bpRow.Children.Add(ComboField("模式", "daily.battlepass_mode", new[] { "领取所有奖励", "仅领取每日试炼" }, "all",
            r => r == "daily_only" ? "仅领取每日试炼" : "领取所有奖励",
            d => JsonValue.Create(d.Contains("每日") ? "daily_only" : "all")!));
        bpBody.Children.Add(bpRow);
        bpBody.Children.Add(GridCols(2,
            Chk("忍阶声望与宝箱领取", "daily.rank_prestige_claim", true),
            Chk("自动完成忍阶每日任务", "daily.rank_auto_do_daily_quests", true),
            Chk("自动联网拉取最新有效码 (BWIKI)", "daily.redeem_auto_fetch", true),
            Chk("兑换成功后自动去邮箱一键领取", "daily.redeem_auto_claim_mail", true)));
        bpBody.Children.Add(TextField("手动补充码 (逗号隔开):", "daily.redeem_codes", "例如：NMD3VIP, 周末福利码", isCsv: true));
        bpBody.Children.Add(TextField("自定义兑换码源 URL:", "daily.redeem_custom_url", "留空使用内置 BWIKI"));
        page.Children.Add(Card("战令 · 忍阶与兑换码", "单次进入战令领完试炼 · 自动拉取社区有效兑换码", bpBody, locTag: "战令 / 忍阶 / 设置"));

        var growBody = new StackPanel { Spacing = 8 };
        growBody.Children.Add(GridCols(2,
            Chk("忍者修炼 (自动沿用原角色碎片)", "daily.ninja_cabin_training", true),
            Chk("巡逻使用额外口粮", "daily.beast_patrol.extra_food", false)));
        var patRow = new WrapPanel { Orientation = Orientation.Horizontal };
        patRow.Children.Add(Chk("通灵兽喂龙巡逻", "daily.beast_patrol.enabled", true));
        patRow.Children.Add(ComboField("巡逻地点", "daily.beast_patrol.location",
            new[] { "忍村 (2h·兽粮x2)", "忍之谷 (4h·兽粮x4)", "竹叶寨 (8h夜间·兽粮x8)", "雾之湖 (2h·经验)", "雷王山 (4h·锤子)", "云之国 (需云狐)" }, "忍村",
            raw => raw switch { "忍之谷" => "忍之谷 (4h·兽粮x4)", "竹叶寨" => "竹叶寨 (8h夜间·兽粮x8)", "雾之湖" => "雾之湖 (2h·经验)", "雷王山" => "雷王山 (4h·锤子)", "云之国" => "云之国 (需云狐)", _ => "忍村 (2h·兽粮x2)" },
            disp => JsonValue.Create(disp.Split(' ')[0])!));
        growBody.Children.Add(patRow);
        growBody.Children.Add(SubDivider("忍村试炼 · 6格资源优先级扫荡"));
        var vtRow = new WrapPanel { Orientation = Orientation.Horizontal };
        vtRow.Children.Add(Chk("启用忍村试炼扫荡", "daily.village_trial.enabled", true));
        var prio = Api.GetStringList("daily.village_trial.resource_priority", new[] { "忍币", "随机纹石", "忍币", "随机纹石", "锤子", "锤子" });
        while (prio.Count < 6) prio.Add("忍币");
        var vtOpts = new[] { "忍币", "随机纹石", "锤子" };
        for (int i = 0; i < 6; i++)
        {
            int idx = i;
            var cb = new ComboBox { Width = 92, Margin = new Thickness(0, 2, 5, 2) };
            foreach (var o in vtOpts) cb.Items.Add(o);
            int selIdx = Array.IndexOf(vtOpts, prio[idx]);
            cb.SelectedIndex = selIdx >= 0 ? selIdx : 0;
            cb.SelectionChanged += (_, _) =>
            {
                if (cb.SelectedIndex >= 0 && cb.SelectedItem is string s) { prio[idx] = s; Api.SetStringList("daily.village_trial.resource_priority", prio); _win.MarkDirty(); }
            };
            vtRow.Children.Add(cb);
        }
        growBody.Children.Add(vtRow);
        page.Children.Add(Card("养成巡逻与忍村试炼", "仅自动扫荡最高层剩余次数，饭团不足 5 自动停止", growBody, locTag: "小屋 / 通灵兽 / 试炼"));

        page.Children.Add(Card("当前版本限时福利", "只领免费福利，绝不触碰 ¥6 / 龙玉购买",
            GridCols(3,
                Chk("顶部版本活动领奖", "daily.limited_event_claim", true),
                Chk("累充每日免费奖励", "daily.cum_recharge_daily", true),
                Chk("猫太酬宾礼 (免费每周惊喜)", "daily.maotai_daily_gift", false)),
            locTag: "主界面顶部"));
        return page;
    }

    /* ==================== PAGE 3: 商店召唤 ==================== */

    public Control BuildShop()
    {
        var page = new StackPanel();

        var s1 = new StackPanel { Spacing = 6 };
        s1.Children.Add(GridCols(2,
            Chk("超值特惠 · 神龙契约领取", "daily.shenlong_contract", true),
            Chk("限购商店 · 每周特惠免费 (1万忍币)", "daily.limit_shop_free_claim", true)));
        var ssRow = new WrapPanel { Orientation = Orientation.Horizontal };
        ssRow.Children.Add(Chk("宝物养成 · 2000龙血换随机SS图卷", "daily.limit_shop_ss_scroll_blood", false));
        ssRow.Children.Add(ComboField("每周兑换", "daily.limit_shop_ss_scroll_count",
            new[] { "仅换1次", "全部换完(无神龙1次/神龙2次)" }, "2",
            r => r == "1" ? "仅换1次" : "全部换完(无神龙1次/神龙2次)",
            d => JsonValue.Create(d.StartsWith("仅") ? 1 : 2)!));
        s1.Children.Add(ssRow);
        page.Children.Add(Card("商店一站式", "神龙契约 · 每周特惠免费 · 宝物养成 SS 图卷", s1, locTag: "主界面 → 商店"));

        var items = new[] { "属性石", "悬赏令", "悬赏奖册", "宝物", "锤子", "外观券", "银钥匙", "金钥匙", "复活人偶", "神龙之血", "图卷" };
        var msBody = new StackPanel { Spacing = 8 };
        var topMs = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
        var leftMs = new WrapPanel { Orientation = Orientation.Horizontal };
        leftMs.Children.Add(NumField("勾玉刷新次数", "daily.mystery_shop.jade_refresh_count", 0, 5, 0, "次"));
        leftMs.Children.Add(ComboField("单格限购", "daily.mystery_shop.max_buy_per_slot",
            new[] { "默认全买", "最多1个", "最多2个", "最多3个" }, "0",
            r => r switch { "1" => "最多1个", "2" => "最多2个", "3" => "最多3个", _ => "默认全买" },
            d => JsonValue.Create(d switch { "最多1个" => 1, "最多2个" => 2, "最多3个" => 3, _ => 0 })!));

        var batchBtns = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        var bAllNb = new Button { Content = "忍币全选", Classes = { "Basic" }, Padding = new Thickness(9, 4), FontSize = 11.5 };
        bAllNb.Click += (_, _) => { foreach (var it in items) Api.SetBool($"daily.mystery_shop.buy_items.{it}", true); _win.MarkDirty(); _win.RefreshPage(); };
        var bClrJd = new Button { Content = "勾玉一键全关", Classes = { "Basic" }, Padding = new Thickness(9, 4), FontSize = 11.5 };
        bClrJd.Click += (_, _) =>
        {
            foreach (var it in items) Api.SetBool($"daily.mystery_shop.jade_buy_items.{it}", false);
            Api.SetInt("daily.mystery_shop.jade_refresh_count", 0);
            if (Api.GetNode("daily.mystery_shop.jade_ninja_fragments") is JsonObject fObj)
            {
                foreach (var name in fObj.Select(kv => kv.Key).ToList())
                    Api.SetBool($"daily.mystery_shop.jade_ninja_fragments.{name}", false);
            }
            _win.MarkDirty();
            _win.RefreshPage();
        };
        batchBtns.Children.Add(bAllNb); batchBtns.Children.Add(bClrJd);
        Grid.SetColumn(leftMs, 0); Grid.SetColumn(batchBtns, 1);
        topMs.Children.Add(leftMs); topMs.Children.Add(batchBtns);
        msBody.Children.Add(topMs);

        msBody.Children.Add(SubDivider("常规道具（逐件独立选择：忍币 / 勾玉）"));
        var rows = new List<Control>();
        foreach (var it in items)
        {
            var g = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto,Auto") };
            g.Children.Add(new TextBlock { Text = it == "图卷" ? "S/SS 图卷" : it, FontWeight = FontWeight.Medium, VerticalAlignment = VerticalAlignment.Center });
            var cNb = Chk("忍币", $"daily.mystery_shop.buy_items.{it}", true); Grid.SetColumn(cNb, 1);
            var cJd = Chk("勾玉", $"daily.mystery_shop.jade_buy_items.{it}", false); Grid.SetColumn(cJd, 2);
            g.Children.Add(cNb); g.Children.Add(cJd);
            rows.Add(TouchBox(g, new Thickness(10, 4), new Thickness(3), 9));
        }
        msBody.Children.Add(GridCols(2, rows.ToArray()));

        msBody.Children.Add(SubDivider("饭团购买（默认关闭）"));
        msBody.Children.Add(GridCols(3,
            Chk("经验点", "daily.mystery_shop.buy_items.经验点", false),
            Chk("鱼子酱", "daily.mystery_shop.buy_items.鱼子酱", false),
            Chk("肥美羊腿", "daily.mystery_shop.buy_items.肥美羊腿", false),
            Chk("炭烧牛排", "daily.mystery_shop.buy_items.炭烧牛排", false),
            Chk("牛奶", "daily.mystery_shop.buy_items.牛奶", false)));

        msBody.Children.Add(SubDivider("指定忍者碎片（勾选即用勾玉购买）"));
        var fragFilter = new TextBox { Text = _ninjaFilter, Watermark = "输入忍者名字筛选（如：小椒 / 苍牙 / 隼白）...", Width = 280, HorizontalAlignment = HorizontalAlignment.Left };
        var fragGrid = new WrapPanel { Orientation = Orientation.Horizontal };
        void RenderFrags()
        {
            fragGrid.Children.Clear();
            if (Api.GetNode("daily.mystery_shop.jade_ninja_fragments") is JsonObject fObj)
            {
                foreach (var kv in fObj)
                {
                    if (!string.IsNullOrWhiteSpace(_ninjaFilter) && !kv.Key.Contains(_ninjaFilter, StringComparison.OrdinalIgnoreCase)) continue;
                    var c = Chk(kv.Key, $"daily.mystery_shop.jade_ninja_fragments.{kv.Key}", false);
                    c.MinWidth = 112;
                    fragGrid.Children.Add(c);
                }
            }
        }
        RenderFrags();
        fragFilter.TextChanged += (_, _) => { _ninjaFilter = fragFilter.Text ?? ""; RenderFrags(); };
        msBody.Children.Add(fragFilter);
        msBody.Children.Add(fragGrid);
        msBody.Children.Add(TextField("补充新忍者碎片 (逗号隔开):", "daily.mystery_shop.custom_jade_fragments", "后续新出忍者直接填名字", isCsv: true));
        page.Children.Add(Card("神秘商店精细清单", "勾哪项花哪项，不勾绝不花", msBody, "daily.mystery_shop.enabled", "商店 → 神秘商店"));

        var sumBody = new StackPanel { Spacing = 8 };
        var skRow = new WrapPanel { Orientation = Orientation.Horizontal };
        skRow.Children.Add(Chk("白银武库 · 银钥匙", "daily.summon_free_silver", true));
        skRow.Children.Add(ComboField("抽取策略", "daily.daily_silver_key_policy",
            new[] { "仅免费", "免费|4000", "免费|4000|8000" }, "free_4000_8000",
            r => r switch { "free_only" => "仅免费", "free_4000" => "免费|4000", _ => "免费|4000|8000" },
            d => JsonValue.Create(d switch { "仅免费" => "free_only", "免费|4000" => "free_4000", _ => "free_4000_8000" })!));
        sumBody.Children.Add(skRow);
        sumBody.Children.Add(GridCols(2,
            Chk("咒印免费炼化 (金钥宝库 · 跳过60勾玉)", "daily.summon_free_seal_refine", true),
            Chk("十日签到 (自动扫新/返场角色UP池)", "daily.summon_10day_signin", false)));
        page.Children.Add(Card("召唤一站式", "白银武库 · 金钥咒印 · 返场十日签到", sumBody, locTag: "主界面 → 召唤"));
        return page;
    }

    /* ==================== PAGE 4: 悬赏竞技 (With Clean SukiUI Sub-Tabs!) ==================== */

    public Control BuildCombat()
    {
        var page = new StackPanel();
        var sub = _win.CombatSubTab;
        page.Children.Add(SubTabBar(new[]
        {
            ("bounty", "悬赏令 & SS+"),
            ("duel", "竞技场 · 3V3 · 武道会"),
            ("clan", "家族 · 深渊"),
            ("workshop", "创意工坊 · 雪落忍界")
        }, sub, k => { _win.CombatSubTab = k; _win.RefreshPage(); }));

        if (sub == "bounty")
        {
            var bBody = new StackPanel { Spacing = 8 };
            var gRow = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
            gRow.Children.Add(new TextBlock { Text = "目标难度:", FontSize = 12.2, Opacity = 0.78, VerticalAlignment = VerticalAlignment.Center });
            gRow.Children.Add(ChipMulti(new[] { ("D", "D"), ("C", "C"), ("B", "B"), ("A", "A"), ("S", "S"), ("SS+", "SS+") }, "assembly.bounty.target_grades", new[] { "A", "S", "SS+" }));
            bBody.Children.Add(gRow);

            var stRow = new WrapPanel { Orientation = Orientation.Horizontal };
            stRow.Children.Add(NumField("SS+ 最低星", "assembly.bounty.ss_plus_min_star", 1, 6, 1, "星"));
            stRow.Children.Add(NumField("SS+ 最高星", "assembly.bounty.ss_plus_max_star", 1, 6, 5, "星"));
            stRow.Children.Add(ComboField("队伍方式", "assembly.bounty.team_mode",
                new[] { "快捷加入陌生人队伍", "自己创建队伍邀请族员好友" }, "quick_join",
                r => r == "create_room" ? "自己创建队伍邀请族员好友" : "快捷加入陌生人队伍",
                d => JsonValue.Create(d.Contains("创建") ? "create_room" : "quick_join")!));
            bBody.Children.Add(stRow);

            bBody.Children.Add(GridCols(2,
                Chk("领取每日首次免费奖励次数", "assembly.bounty.claim_free_reward_count", true),
                Chk("领取每日任务 200 龙血奖励", "assembly.bounty.claim_daily_200_blood", true),
                Chk("忍币买商店 C/D 悬赏奖册", "assembly.bounty.buy_cd_books_ninbi", true),
                Chk("清理自己背包里的普通 S 悬赏", "assembly.bounty.clear_own_s_bounty", false),
                Chk("悬赏结算自动截图留档", "assembly.bounty.save_settlement_screenshots", true),
                Chk("悬赏帮打工具人 (尾置无限帮打)", "assembly.bounty.helper_enabled", false)));

            var hRow = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
            hRow.Children.Add(new TextBlock { Text = "帮打难度:", FontSize = 12.2, Opacity = 0.78, VerticalAlignment = VerticalAlignment.Center });
            hRow.Children.Add(ChipMulti(new[] { ("D", "D"), ("C", "C"), ("B", "B"), ("A", "A"), ("S", "S"), ("SS+", "SS+") }, "assembly.bounty.helper_grades", new[] { "A" }));
            bBody.Children.Add(hRow);
            page.Children.Add(Card("悬赏令一站式与尾置专蹲 SS+", "打满次数并领 200 龙血；快捷日常全清后回头无限蹲守 SS+", bBody, "assembly.bounty.enabled", "集会所 → 悬赏令"));
        }
        else if (sub == "duel")
        {
            var aBody = new StackPanel { Spacing = 8 };
            aBody.Children.Add(GridCols(3,
                Chk("每日排行榜领奖", "duel.arena.claim_daily_rank_reward", true),
                Chk("老板娘问答 (自学习10题)", "duel.arena.boss_lady_quiz", true),
                Chk("周常挑战领奖", "duel.arena.claim_weekly_challenge", true),
                Chk("猫猫抽奖 (消耗竞技币)", "duel.arena.cat_lottery_enabled", false),
                Chk("猫猫领累计宝箱", "duel.arena.cat_lottery_claim_chests", false)));
            var wkRow = new WrapPanel { Orientation = Orientation.Horizontal };
            wkRow.Children.Add(ComboField("难度模式", "duel.arena.difficulty", new[] { "经典模式", "疾风模式" }, "经典模式"));
            wkRow.Children.Add(Chk("首次进组 (未进组跑1局)", "duel.arena.first_group_entry", true));
            wkRow.Children.Add(Chk("清完周常挑战 (3/3)", "duel.arena.run_until_weekly_done", true));
            aBody.Children.Add(wkRow);
            aBody.Children.Add(GridCols(3,
                Chk("免费祝福", "duel.arena.free_blessing", true),
                Chk("开场冲刺", "duel.arena.use_opening_sprint", false),
                Chk("替身卷轴", "duel.arena.use_substitute_scroll", false),
                Chk("复活人偶", "duel.arena.use_resurrection_doll", false),
                Chk("每日免费接力", "duel.arena.free_relay", true),
                Chk("允许勾玉接力", "duel.arena.allow_paid_relay", false)));
            page.Children.Add(Card("竞技场一站式", "排行领奖 · 老板娘问答 · 自动跑图清周常", aBody, "duel.arena.enabled", "决斗场 → 竞技场"));

            var m3Body = new StackPanel { Spacing = 8 };
            var m3Row = new WrapPanel { Orientation = Orientation.Horizontal };
            m3Row.Children.Add(ComboField("跑图设备", "duel.mode_3v3.device_profile", new[] { "高配电脑", "中配设备", "低配设备" }, "高配电脑"));
            m3Row.Children.Add(ComboField("卡组", "duel.mode_3v3.card_group", new[] { "卡组1", "卡组2", "卡组3", "卡组4", "卡组5", "卡组6", "卡组7" }, "卡组4"));
            m3Row.Children.Add(ComboField("难度", "duel.mode_3v3.difficulty", new[] { "新手", "普通", "精锐", "困难", "危险", "噩梦", "无双", "天元" }, "困难"));
            m3Row.Children.Add(ComboField("任务数", "duel.mode_3v3.task_count", new[] { "1", "2", "3", "4", "5" }, "5"));
            m3Row.Children.Add(ComboField("任务限时", "duel.mode_3v3.time_limit", new[] { "50分钟", "60分钟", "70分钟", "80分钟", "90分钟", "120分钟", "不限时" }, "90分钟"));
            m3Row.Children.Add(NumField("单次上限", "duel.mode_3v3.max_matches", 1, 20, 8, "场"));
            m3Body.Children.Add(m3Row);
            m3Body.Children.Add(GridCols(3,
                Chk("限定活动领奖", "duel.mode_3v3.claim_limited", true),
                Chk("赛季充电站领奖", "duel.mode_3v3.claim_charging", true),
                Chk("仅领奖 (不开匹配)", "duel.mode_3v3.claim_rewards_only", false),
                Chk("自动匹配打满每日任务", "duel.mode_3v3.auto_match_enabled", false),
                Chk("阵亡自动接力", "duel.mode_3v3.relay_enabled", false),
                Chk("结算自动给队友点赞", "duel.mode_3v3.auto_like_teammates", false)));
            m3Body.Children.Add(NoteBox("北京时间匹配开放：周一至周五 11:00–23:00，周六至周日 11:00–20:00（关闭前3小时自动提前至队首）。"));
            page.Children.Add(Card("3V3 滑步匹配", "只打匹配绝不排位", m3Body, "duel.mode_3v3.enabled", "决斗场 → 3V3"));

            var wdBody = new StackPanel { Spacing = 8 };
            wdBody.Children.Add(GridCols(3,
                Chk("武道大会总开关", "parrot.duel.wudao_dahui", false),
                Chk("冠军竞猜自动投票", "parrot.duel.wudao_guess", true),
                Chk("领取参赛奖励和头像", "parrot.duel.wudao_claim_rewards", true),
                Chk("真人积分赛 (随胜负变动)", "parrot.duel.wudao_points", false),
                Chk("决胜狭路巡检领奖", "parity.juesheng_xialu.enabled", false),
                Chk("决胜狭路自动战斗", "parity.juesheng_xialu.auto_combat", false)));
            wdBody.Children.Add(TextField("冠军竞猜优先名单 (逗号隔开):", "parrot.duel.wudao_guess_preferred", "秀一, 无敌小婷婷, 左撇子, Joe", isCsv: true));
            page.Children.Add(Card("武道大会与决胜狭路", "淘汰赛最高优先蹲守竞猜与领奖", wdBody, locTag: "决斗场 → 赛事"));
        }
        else if (sub == "clan")
        {
            var clBody = new StackPanel { Spacing = 8 };
            clBody.Children.Add(GridCols(2,
                Chk("家族祈福 (0/5 免费)", "clan.pray_free", true),
                Chk("家族首领领奖 / 邀族员开打", "clan.boss_claim_and_run", true),
                Chk("备战副本领奖 / 参战", "clan.prep_dungeon", true),
                Chk("家族战领宝箱", "clan.clan_war", true),
                Chk("家族战自动打一场团队战", "clan.clan_war_auto_join_team", true),
                Chk("家族联赛巡检", "parrot.clan.clan_league", false)));
            var cNums = new WrapPanel { Orientation = Orientation.Horizontal };
            cNums.Children.Add(NumField("额外勾玉祈福", "clan.pray_jade_count", 0, 4, 0, "次"));
            cNums.Children.Add(NumField("首领拉人遍数", "clan.boss_recruit_attempts", 1, 10, 3, "遍"));
            cNums.Children.Add(NumField("等人超时", "clan.boss_wait_seconds", 30, 300, 90, "秒", 15));
            cNums.Children.Add(NumField("家族战巡逻上限", "clan.clan_war_patrol_minutes", 0, 240, 120, "分", 15));
            clBody.Children.Add(cNums);
            page.Children.Add(Card("家族一站式", "单次进入家族完成祈福、首领、备战与家族战宝箱", clBody, "clan.enabled", "主界面 → 家族"));

            var abBody = new StackPanel { Spacing = 8 };
            abBody.Children.Add(GridCols(2,
                Chk("深渊一键装配卡牌", "clan.abyss_card_equip_enabled", true),
                Chk("作为队长时自动退房防卡死", "clan.abyss_auto_leave_if_leader", true),
                Chk("装备百分比伤害卡牌", "parrot.clan.card_pct_enabled", true),
                Chk("装备普通卡牌", "parrot.clan.card_normal_enabled", true)));
            var aNums = new WrapPanel { Orientation = Orientation.Horizontal };
            aNums.Children.Add(NumField("超时退房", "clan.abyss_auto_leave_timeout_sec", 30, 240, 90, "秒", 15));
            aNums.Children.Add(ComboField("百分比卡牌时间", "parrot.clan.card_pct_time", new[] { "20:00后", "20:15后", "20:30后", "20:35后", "20:45后" }, "20:35后"));
            aNums.Children.Add(ComboField("普通卡牌时间", "parrot.clan.card_normal_time", new[] { "20:00后", "20:15后", "20:30后", "20:35后" }, "20:15后"));
            abBody.Children.Add(aNums);
            page.Children.Add(Card("深渊挑战 (周五 20:00–21:00)", "自动进场装配卡牌与防卡房", abBody, "clan.abyss_enabled", "家族 → 深渊"));
        }
        else
        {
            page.Children.Add(Card("创意工坊", "游玩推荐工坊地图完成每日试炼 (+10试炼点)",
                NumField("工坊赏金通关挑战限时 (0=仅跑1局日常)", "assembly.workshop_daily.bounty_challenge_minutes", 0, 90, 0, "分", 5),
                "assembly.workshop_daily.enabled", "集会所 → 创意工坊"));

            var snBody = new StackPanel { Spacing = 8 };
            var snowModes = new HashSet<string>(
                Api.GetStringList("parity.snow_realm_daily.modes", new[] { "multi", "single" }),
                StringComparer.OrdinalIgnoreCase);

            void SaveSnowModes()
            {
                var ordered = new[] { "multi", "single" }.Where(m => snowModes.Contains(m)).ToList();
                Api.SetStringList("parity.snow_realm_daily.modes", ordered);
                _win.MarkDirty();
            }

            // Row 1: 多人模式 <-> 多人限时
            var multiLimitCombo = ComboField("多人限时", "parrot.snow_detail.multi_limit",
                new[] { "限时30分钟", "限时60分钟", "限时90分钟", "限时120分钟" }, "限时90分钟");
            bool initMulti = snowModes.Contains("multi");
            multiLimitCombo.Opacity = initMulti ? 1.0 : 0.45;
            var cbMulti = new CheckBox { Content = "多人模式", IsChecked = initMulti, MinWidth = 112, VerticalAlignment = VerticalAlignment.Center };
            cbMulti.IsCheckedChanged += (_, _) =>
            {
                bool on = cbMulti.IsChecked == true;
                if (on == snowModes.Contains("multi")) return;
                if (on) snowModes.Add("multi"); else snowModes.Remove("multi");
                multiLimitCombo.Opacity = on ? 1.0 : 0.45;
                SaveSnowModes();
            };
            var multiRow = new WrapPanel { Orientation = Orientation.Horizontal };
            multiRow.Children.Add(cbMulti);
            multiRow.Children.Add(multiLimitCombo);
            snBody.Children.Add(multiRow);

            // Row 2: 单人模式 <-> 单人目标
            var singleGoalCombo = ComboField("单人目标", "parrot.snow_detail.single_mode",
                new[] { "完成每日任务", "打满奖励" }, "完成每日任务");
            bool initSingle = snowModes.Contains("single");
            singleGoalCombo.Opacity = initSingle ? 1.0 : 0.45;
            var cbSingle = new CheckBox { Content = "单人模式", IsChecked = initSingle, MinWidth = 112, VerticalAlignment = VerticalAlignment.Center };
            cbSingle.IsCheckedChanged += (_, _) =>
            {
                bool on = cbSingle.IsChecked == true;
                if (on == snowModes.Contains("single")) return;
                if (on) snowModes.Add("single"); else snowModes.Remove("single");
                singleGoalCombo.Opacity = on ? 1.0 : 0.45;
                SaveSnowModes();
            };
            var singleRow = new WrapPanel { Orientation = Orientation.Horizontal };
            singleRow.Children.Add(cbSingle);
            singleRow.Children.Add(singleGoalCombo);
            snBody.Children.Add(singleRow);

            page.Children.Add(Card("雪落忍界 (可拿狂雪头像)", "勾选对应模式后，右侧选项即刻生效；关闭模式则仅跳过该模式", snBody, "assembly.snow_realm_event.enabled", "集会所 → 雪落忍界"));
        }
        return page;
    }

    /* ==================== PAGE 5: 活动地区 (Weekend + ◀▶ Carousel + Region) ==================== */

    public Control BuildEvents()
    {
        var page = new StackPanel();

        // 1. Weekend Events right at top!
        var raceGoals = new[] { "完成4个任务后结束任务", "完成5个任务后结束（含第一名）", "跑25局进排行榜后结束任务", "跑25局以上并且拿到第一名后结束" };
        var weBody = new StackPanel { Spacing = 6 };
        weBody.Children.Add(Chk("讨伐鬼族 (自开1~3星打满9局奖励+领满贡献袋，绝不打4星)", "parrot.weekend_detail.taofa_guizu_enabled", true, "已实机核验", "#059669"));
        weBody.Children.Add(SubDivider("其余周末轮换活动（待官方开放后补齐实机逻辑）"));
        var paired = new (string En, string Lbl, string Gk, string[] Opts)[]
        {
            ("parrot.weekend_detail.luandou_enabled", "忍界乱斗", "parrot.weekend_detail.luandou_goal", new[] { "获取3个普通积分箱子后结束任务", "每日排行积分400+后结束任务", "每日排行积分500+后结束任务", "每日排行积分600+后结束任务", "每日排行积分700+后结束任务" }),
            ("parrot.weekend_detail.tongping_enabled", "同屏竞速", "parrot.weekend_detail.tongping_goal", raceGoals),
            ("parrot.weekend_detail.duoren_enabled", "多人竞速", "parrot.weekend_detail.duoren_goal", raceGoals),
            ("parrot.weekend_detail.guangying_enabled", "光影忍法帖", "parrot.weekend_detail.guangying_goal", new[] { "完成5个每日任务后结束任务", "获得30积分后结束任务", "获得40积分后结束任务", "获得50积分后结束任务", "获得60积分后结束任务" }),
        };
        foreach (var (en, lbl, gk, opts) in paired)
        {
            var r = new WrapPanel { Orientation = Orientation.Horizontal };
            var c = Chk(lbl, en, true, "待实现"); c.MinWidth = 152;
            r.Children.Add(c);
            r.Children.Add(ComboField("", gk, opts, opts[0]));
            weBody.Children.Add(r);
        }
        weBody.Children.Add(Chk("忍者委托 (只领取奖励，对应任务需自己勾选)", "parrot.weekend_detail.weituo_enabled", true, "待实现"));
        page.Children.Add(Card("周末活动", "多个周末活动可一起勾选，脚本自动识别当前开放项", weBody, "assembly.weekend_events.enabled", "集会所 → 周末活动"));

        // 2. Rotating Seasonal Events Center (True Sliding ◀ / ▶ Carousel + Expand All!)
        var events = new[] { "拟态特训", "镜界百器", "异鬼活动", "天权演武", "幽狱永镇", "海音长鸣", "深渊军团", "藏宝图", "逆袭悬赏" };
        int curIdx = Math.Max(0, Array.IndexOf(events, _win.SelectedSeasonal));
        bool expanded = _win.SeasonalExpanded;

        bool IsEvOn(int idx) => idx < 6
            ? Api.GetBool($"region.seasonal_configs.{events[idx]}.enabled", false)
            : Api.GetBool($"region.seasonal_events.{events[idx]}", false);

        var seaBody = new StackPanel { Spacing = 10 };
        var pillButtons = new Button[events.Length];
        var pillDots = new Ellipse[events.Length];
        var pillTexts = new TextBlock[events.Length];
        ScrollViewer? railScroller = null;
        Button? btnPrev = null;
        Button? btnNext = null;
        var metaText = new TextBlock { FontSize = 11.4, Opacity = 0.65, VerticalAlignment = VerticalAlignment.Center };
        var detailBorder = new Border
        {
            Padding = new Thickness(14, 12),
            CornerRadius = new CornerRadius(11)
        };
        detailBorder.Bind(Border.BackgroundProperty, detailBorder.GetResourceObservable("SukiControlTouchBackground"));

        var rankChoices = new[] { "上忍及以上", "狂忍及以上", "超忍及以上", "影忍及以上", "极忍及以上" };
        var fiveDiffs = new[] { ("简单", "简单"), ("普通", "普通"), ("困难", "困难"), ("噩梦", "噩梦"), ("炼狱", "炼狱") };

        void ScrollSelectedPillIntoView(int idx)
        {
            if (railScroller == null || expanded || idx < 0 || idx >= pillButtons.Length) return;
            var targetBtn = pillButtons[idx];
            Avalonia.Threading.Dispatcher.UIThread.Post(() =>
            {
                try
                {
                    if (railScroller == null || targetBtn.Bounds.Width <= 0) return;
                    double vpW = railScroller.Viewport.Width;
                    double extW = railScroller.Extent.Width;
                    if (vpW <= 0 || extW <= vpW)
                    {
                        railScroller.Offset = new Vector(0, 0);
                        return;
                    }
                    double maxOff = Math.Max(0, extW - vpW);
                    double propX = events.Length > 1 ? maxOff * (idx / (double)(events.Length - 1)) : 0;
                    // Guarantee the active pill stays fully visible inside the viewport with padding
                    double minVis = Math.Max(0, targetBtn.Bounds.Right - vpW + 8);
                    double maxVis = Math.Min(maxOff, Math.Max(0, targetBtn.Bounds.X - 8));
                    double targetX = minVis <= maxVis
                        ? Math.Clamp(propX, minVis, maxVis)
                        : Math.Clamp(targetBtn.Bounds.X + (targetBtn.Bounds.Width / 2.0) - (vpW / 2.0), 0, maxOff);
                    railScroller.Offset = new Vector(targetX, 0);
                }
                catch { }
            }, Avalonia.Threading.DispatcherPriority.Render);
        }

        void RefreshPillVisuals()
        {
            int onCount = Enumerable.Range(0, events.Length).Count(IsEvOn);
            metaText.Text = $"当前第 {curIdx + 1} / {events.Length} 个活动 · 已开启 {onCount} 项（点 ◀ ▶ 或滚轮左右滑动，后续新增活动自动扩展）";
            if (btnPrev != null) btnPrev.IsEnabled = curIdx > 0;
            if (btnNext != null) btnNext.IsEnabled = curIdx < events.Length - 1;
            bool isDark = Application.Current?.ActualThemeVariant == Avalonia.Styling.ThemeVariant.Dark;
            var inactiveFg = new SolidColorBrush(Color.Parse(isDark ? "#E2E8F0" : "#1E293B"));
            for (int i = 0; i < events.Length; i++)
            {
                bool isSel = i == curIdx;
                bool isOn = IsEvOn(i);
                var b = pillButtons[i];
                b.Classes.Clear();
                b.Classes.Add(isSel ? "Flat" : "Basic");
                pillDots[i].Fill = new SolidColorBrush(Color.Parse(isOn ? (isSel ? "#FFFFFF" : "#10B981") : (isSel ? "#BFDBFE" : "#94A3B8")));
                pillTexts[i].Foreground = isSel ? Brushes.White : inactiveFg;
            }
        }

        Control BuildSeasonalDetail(int idx)
        {
            var evName = events[idx];
            var detail = new StackPanel { Spacing = 8 };
            bool isFullEv = idx < 6;
            var enPath = isFullEv ? $"region.seasonal_configs.{evName}.enabled" : $"region.seasonal_events.{evName}";
            var detHead = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
            detHead.Children.Add(new TextBlock { Text = evName, FontSize = 13.8, FontWeight = FontWeight.Bold, VerticalAlignment = VerticalAlignment.Center });
            var evSw = new ToggleSwitch { IsChecked = Api.GetBool(enPath, false) };
            evSw.IsCheckedChanged += (_, _) =>
            {
                var v = evSw.IsChecked == true;
                Api.SetBool(enPath, v);
                if (isFullEv) Api.SetBool($"region.seasonal_events.{evName}", v);
                _win.MarkDirty();
                RefreshPillVisuals();
            };
            Grid.SetColumn(evSw, 1); detHead.Children.Add(evSw);
            detail.Children.Add(detHead);

            if (evName == "拟态特训")
            {
                detail.Children.Add(ComboField("挑战难度", "region.seasonal_configs.拟态特训.difficulty", new[] { "入门", "标准", "精英" }, "精英"));
                detail.Children.Add(GridCols(2,
                    Chk("做每日任务并领奖", "region.seasonal_configs.拟态特训.do_daily_tasks", false),
                    Chk("达底价出售β核心 (自家优先)", "region.seasonal_configs.拟态特训.auto_sell_highest", false),
                    Chk("凌晨预留1个特训点做早间每日任务 (00:00–05:05)", "region.seasonal_configs.拟态特训.reserve_morning_point", false)));
                detail.Children.Add(NumField("最低出售底价", "region.seasonal_configs.拟态特训.min_sell_price", 300, 525, 400, "β币", 10));
            }
            else if (evName == "镜界百器")
            {
                detail.Children.Add(ChipMulti(fiveDiffs, "region.seasonal_configs.镜界百器.difficulties", new[] { "炼狱" }));
                detail.Children.Add(GridCols(2, Chk("不打枯竭", "region.seasonal_configs.镜界百器.skip_exhausted", true), Chk("接受邀请", "region.seasonal_configs.镜界百器.accept_invite", true), Chk("明镜单人模式", "region.seasonal_configs.镜界百器.solo_mode_enabled", false)));
                var r = new WrapPanel { Orientation = Orientation.Horizontal };
                r.Children.Add(ComboField("忍阶限制", "region.seasonal_configs.镜界百器.rank_limit", rankChoices, "影忍及以上"));
                r.Children.Add(ComboField("明镜目标", "region.seasonal_configs.镜界百器.solo_mode_policy", new[] { "完成1局每日任务", "打5局", "打10局", "打30局", "打50局" }, "完成1局每日任务"));
                detail.Children.Add(r);
            }
            else if (evName == "异鬼活动")
            {
                var r = new WrapPanel { Orientation = Orientation.Horizontal };
                r.Children.Add(NumField("BOSS 最低级", "region.seasonal_configs.异鬼活动.min_level", 20, 165, 20, "级", 5));
                r.Children.Add(NumField("BOSS 最高级", "region.seasonal_configs.异鬼活动.max_level", 20, 165, 135, "级", 5));
                detail.Children.Add(r);
                detail.Children.Add(GridCols(2, Chk("参与特殊 BOSS", "region.seasonal_configs.异鬼活动.special_boss", true), Chk("奖励截图留档", "region.seasonal_configs.异鬼活动.reward_screenshot", false)));
            }
            else if (evName == "天权演武")
            {
                detail.Children.Add(ChipMulti(fiveDiffs, "region.seasonal_configs.天权演武.difficulties", new[] { "炼狱" }));
                var r = new WrapPanel { Orientation = Orientation.Horizontal };
                r.Children.Add(Chk("不打枯竭", "region.seasonal_configs.天权演武.skip_exhausted", true));
                r.Children.Add(Chk("同意邀请", "region.seasonal_configs.天权演武.accept_invite", false));
                r.Children.Add(ComboField("忍阶限制", "region.seasonal_configs.天权演武.rank_limit", rankChoices, "上忍及以上"));
                detail.Children.Add(r);
            }
            else if (evName == "幽狱永镇")
            {
                var r = new WrapPanel { Orientation = Orientation.Horizontal };
                r.Children.Add(ComboField("难度", "region.seasonal_configs.幽狱永镇.difficulty", new[] { "简单", "标准", "困难" }, "困难"));
                r.Children.Add(ComboField("卡组", "region.seasonal_configs.幽狱永镇.deck", new[] { "攻", "鬼" }, "鬼"));
                r.Children.Add(ComboField("忍阶限制", "region.seasonal_configs.幽狱永镇.rank_limit", rankChoices, "上忍及以上"));
                r.Children.Add(Chk("接受邀请", "region.seasonal_configs.幽狱永镇.accept_invite", false));
                detail.Children.Add(r);
            }
            else if (evName == "海音长鸣")
            {
                detail.Children.Add(ChipMulti(fiveDiffs, "region.seasonal_configs.海音长鸣.difficulties", new[] { "简单", "普通" }));
                detail.Children.Add(GridCols(3,
                    Chk("不打枯竭", "region.seasonal_configs.海音长鸣.skip_exhausted", true),
                    Chk("救援模式", "region.seasonal_configs.海音长鸣.rescue_mode", false),
                    Chk("接受邀请", "region.seasonal_configs.海音长鸣.accept_invite", false),
                    Chk("幻音塔爬塔", "region.seasonal_configs.海音长鸣.tower_climb", false),
                    Chk("幻音塔每日", "region.seasonal_configs.海音长鸣.tower_daily", false)));
            }
            else
            {
                detail.Children.Add(NoteBox($"开启右上角开关后，脚本在地区频道蹭车期间将自动识别并加入「{evName}」招募房间。"));
            }
            return detail;
        }

        void SelectIdx(int idx)
        {
            curIdx = Math.Clamp(idx, 0, events.Length - 1);
            _win.SelectedSeasonal = events[curIdx];
            detailBorder.Child = BuildSeasonalDetail(curIdx);
            RefreshPillVisuals();
            ScrollSelectedPillIntoView(curIdx);
        }

        for (int i = 0; i < events.Length; i++)
        {
            int idx = i;
            var dot = new Ellipse { Width = 7, Height = 7, VerticalAlignment = VerticalAlignment.Center };
            var pTxt = new TextBlock { Text = events[i], FontSize = 12.2, VerticalAlignment = VerticalAlignment.Center };
            pillDots[i] = dot;
            pillTexts[i] = pTxt;
            var btn = new Button
            {
                Padding = new Thickness(12, 6),
                Margin = new Thickness(0, 2, 6, 2),
                CornerRadius = new CornerRadius(15),
                Content = new StackPanel
                {
                    Orientation = Orientation.Horizontal, Spacing = 6,
                    Children = { dot, pTxt }
                }
            };
            btn.Click += (_, _) => SelectIdx(idx);
            pillButtons[i] = btn;
        }

        if (expanded)
        {
            var wrap = new WrapPanel { Orientation = Orientation.Horizontal };
            foreach (var b in pillButtons) wrap.Children.Add(b);
            seaBody.Children.Add(wrap);
        }
        else
        {
            var railGrid = new Grid { ColumnDefinitions = new ColumnDefinitions("Auto,*,Auto") };
            btnPrev = new Button { Content = "◀", Padding = new Thickness(10, 6), CornerRadius = new CornerRadius(10), Margin = new Thickness(0, 0, 6, 0) };
            btnPrev.Click += (_, _) => { if (curIdx > 0) SelectIdx(curIdx - 1); };
            btnNext = new Button { Content = "▶", Padding = new Thickness(10, 6), CornerRadius = new CornerRadius(10), Margin = new Thickness(6, 0, 0, 0) };
            btnNext.Click += (_, _) => { if (curIdx < events.Length - 1) SelectIdx(curIdx + 1); };

            var railStack = new StackPanel { Orientation = Orientation.Horizontal };
            foreach (var b in pillButtons) railStack.Children.Add(b);
            railScroller = new ScrollViewer
            {
                HorizontalScrollBarVisibility = ScrollBarVisibility.Hidden,
                VerticalScrollBarVisibility = ScrollBarVisibility.Disabled,
                Content = railStack
            };
            railScroller.PointerWheelChanged += (_, ev) =>
            {
                double maxOff = Math.Max(0, railScroller.Extent.Width - railScroller.Viewport.Width);
                if (maxOff > 0)
                {
                    double delta = -ev.Delta.Y * 72.0;
                    railScroller.Offset = new Vector(Math.Clamp(railScroller.Offset.X + delta, 0, maxOff), 0);
                    ev.Handled = true;
                }
            };
            railScroller.AttachedToVisualTree += (_, _) => ScrollSelectedPillIntoView(curIdx);

            Grid.SetColumn(btnPrev, 0); Grid.SetColumn(railScroller, 1); Grid.SetColumn(btnNext, 2);
            railGrid.Children.Add(btnPrev); railGrid.Children.Add(railScroller); railGrid.Children.Add(btnNext);
            seaBody.Children.Add(railGrid);
        }

        var metaRow = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
        metaRow.Children.Add(metaText);
        var btnExp = new Button { Content = expanded ? "收起为左右轮播" : $"展开全部 ({events.Length})", Classes = { "Basic" }, Padding = new Thickness(9, 3), FontSize = 11.4 };
        btnExp.Click += (_, _) => { _win.SeasonalExpanded = !expanded; _win.RefreshPage(); };
        Grid.SetColumn(btnExp, 1); metaRow.Children.Add(btnExp);
        seaBody.Children.Add(metaRow);

        detailBorder.Child = BuildSeasonalDetail(curIdx);
        RefreshPillVisuals();
        seaBody.Children.Add(detailBorder);
        page.Children.Add(Card("周期复刻活动中心", "绿点表示已开启 · 仅在对应活动开放期间开启", seaBody, locTag: "周期复刻"));

        // 3. Smart Region Hangup + Auto Shout
        var rBody = new StackPanel { Spacing = 8 };
        rBody.Children.Add(GridCols(2,
            Chk("家族 BOSS / 家族首领", "region.clan_boss", true),
            Chk("师徒 BOSS / 师徒首领", "region.mentor_boss", true),
            Chk("首领 BOSS (按下方等级过滤)", "region.story_boss", true),
            Chk("讨伐鬼族 (周末活动蹭车)", "region.weekend_ghost_hunt", true),
            Chk("顺带巡检「家族」聊天里的家族 BOSS", "region.watch_clan_chat", true)));
        var rNums = new WrapPanel { Orientation = Orientation.Horizontal };
        rNums.Children.Add(NumField("首领最低级", "region.story_boss_min_level", 10, 150, 90, "级", 10));
        rNums.Children.Add(NumField("首领最高级", "region.story_boss_max_level", 10, 150, 130, "级", 10));
        rNums.Children.Add(NumField("无车兜底超时", "region.duration_minutes", 0, 180, 10, "分", 5));
        rNums.Children.Add(NumField("房主挂机退房", "region.room_wait_timeout_sec", 25, 240, 45, "秒", 5));
        rBody.Children.Add(rNums);
        rBody.Children.Add(SubDivider("地区定时自动喊话（默认关闭）"));
        var shRow = new WrapPanel { Orientation = Orientation.Horizontal };
        shRow.Children.Add(Chk("开启自动喊话", "region.auto_shout_enabled", false));
        shRow.Children.Add(NumField("间隔", "region.auto_shout_interval_sec", 30, 600, 120, "秒", 15));
        rBody.Children.Add(shRow);
        rBody.Children.Add(TextField("喊话内容 (≤50字):", "region.auto_shout_text", "输入地区频道定时发送的话术"));
        rBody.Children.Add(NoteBox("风险提示：自动喊话存在禁言乃至封号风险，切勿对主力账号使用。", "danger"));
        page.Children.Add(Card("地区频道智能蹭车", "自动关闭3V3筛选 · 各目标满次自动停止", rBody, "region.enabled", "聊天 → 第4标签「地区」"));

        return page;
    }

    /* ==================== PAGE 6: 战果历史 ==================== */

    public Control BuildHistory()
    {
        var recs = _win.HistoryRecords;
        var tools = new WrapPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 8) };
        Button Btn(string t, string cls, Action a)
        {
            var b = new Button { Content = t, Padding = new Thickness(11, 5), Margin = new Thickness(0, 0, 8, 2), CornerRadius = new CornerRadius(12) };
            if (!string.IsNullOrEmpty(cls)) b.Classes.Add(cls);
            b.Click += (_, _) => a();
            return b;
        }
        tools.Children.Add(Btn("刷新战报", "Outlined", () => _ = _win.LoadHistoryAsync()));
        tools.Children.Add(Btn("打开日志目录", "Basic", async () => { try { await Api.PostAsync("/api/tools/open_folder", new { kind = "logs" }); } catch { } }));
        tools.Children.Add(Btn("打开奖励截图", "Basic", async () => { try { await Api.PostAsync("/api/tools/open_folder", new { kind = "rewards" }); } catch { } }));
        tools.Children.Add(Btn("清空历史", "Danger", async () =>
        {
            try { await Api.PostAsync("/api/history/clear"); await _win.LoadHistoryAsync(); _win.ShowToast("已清空战果历史", "", NotificationType.Success); }
            catch (Exception ex) { _win.ShowToast("清空失败", ex.Message, NotificationType.Error); }
        }));

        var body = new StackPanel { Spacing = 8, Children = { tools } };
        if (recs.Count == 0)
        {
            body.Children.Add(NoteBox("暂无运行战报。完成一轮日常后，将在此记录每次耗时、资源快照与明细证据。"));
            return Card("战果历史", "结构化执行战报", body);
        }

        int sel = Math.Clamp(_win.SelectedHistoryIdx, 0, recs.Count - 1);
        var split = new Grid { ColumnDefinitions = new ColumnDefinitions("265,*") };
        var list = new StackPanel { Spacing = 4, Margin = new Thickness(0, 0, 10, 0) };
        for (int i = 0; i < Math.Min(recs.Count, 40); i++)
        {
            var rec = recs[i];
            int idx = i;
            var started = rec["started_at"]?.GetValue<string>() ?? "";
            var mode = rec["mode"]?.GetValue<string>() ?? "once";
            var dur = rec["duration_sec"]?.GetValue<double>() ?? 0;
            var st = rec["stats"] as JsonObject;
            int ok = st?["ok"]?.GetValue<int>() ?? 0, pt = st?["partial"]?.GetValue<int>() ?? 0, er = st?["error"]?.GetValue<int>() ?? 0;
            var b = new Button
            {
                HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Left,
                Padding = new Thickness(10, 7), CornerRadius = new CornerRadius(10), Classes = { idx == sel ? "Flat" : "Basic" },
                Content = new StackPanel
                {
                    Spacing = 2,
                    Children =
                    {
                        new TextBlock { Text = $"{started}  ({dur:F0}s)", FontSize = 11.8, FontWeight = FontWeight.SemiBold },
                        new TextBlock { Text = $"{mode} · 成功{ok} 部分{pt} 异常{er}", FontSize = 10.8, Opacity = 0.7 }
                    }
                }
            };
            b.Click += (_, _) => { _win.SelectedHistoryIdx = idx; _win.RefreshPage(); };
            list.Children.Add(b);
        }

        var detailBox = new TextBox
        {
            Text = recs[sel]["detail_text"]?.GetValue<string>() ?? "",
            IsReadOnly = true, AcceptsReturn = true, TextWrapping = TextWrapping.Wrap,
            MaxHeight = 520, FontFamily = new FontFamily("Cascadia Mono, Consolas, Microsoft YaHei UI"), FontSize = 11.8
        };
        var leftSc = new ScrollViewer { MaxHeight = 520, Content = list };
        Grid.SetColumn(leftSc, 0); Grid.SetColumn(detailBox, 1);
        split.Children.Add(leftSc); split.Children.Add(detailBox);
        body.Children.Add(split);

        return Card($"战果历史 ({recs.Count} 条记录)", "真实读取本地 logs/history.json", body);
    }

    /* ==================== PAGE 7: 引擎授权 (Settings + License + Squads + Presets) ==================== */

    public Control BuildSettings()
    {
        var page = new StackPanel();
        var devCode = Api.License["device_code"]?.GetValue<string>() ?? "—";
        var code = Api.License["code"]?.GetValue<string>() ?? "";

        var licBody = new StackPanel { Spacing = 8 };
        licBody.Children.Add(new TextBlock
        {
            Text = $"当前版本：v{Api.AppVersion}   |   授权状态：{_win.FormatLiveExpiry()}" + (string.IsNullOrEmpty(code) ? "" : $"   |   邀请码：{code}"),
            FontWeight = FontWeight.SemiBold, TextWrapping = TextWrapping.Wrap
        });
        licBody.Children.Add(new TextBlock { Text = $"本机设备码：{devCode}", FontSize = 12, Opacity = 0.7 });
        var licRow = new WrapPanel { Orientation = Orientation.Horizontal };
        Button LBtn(string t, string cls, Action a)
        {
            var b = new Button { Content = t, Padding = new Thickness(12, 6), Margin = new Thickness(0, 2, 8, 2), CornerRadius = new CornerRadius(14) };
            if (!string.IsNullOrEmpty(cls)) b.Classes.Add(cls);
            b.Click += (_, _) => a();
            return b;
        }
        licRow.Children.Add(LBtn("复制设备码", "", async () => { if (_win.Clipboard != null) await _win.Clipboard.SetTextAsync(devCode); _win.ShowToast("已复制", "本机设备码已复制。", NotificationType.Success); }));
        licRow.Children.Add(LBtn("激活 / 更换邀请码", "Outlined", () => _win.OpenLicenseDialog("activate")));
        licRow.Children.Add(LBtn("邀请码续费", "Flat", () => _win.OpenLicenseDialog("recharge")));
        licRow.Children.Add(LBtn("自助换绑", "", () => _win.OpenLicenseDialog("rebind")));
        licRow.Children.Add(LBtn("检查在线更新", "Outlined", () => _win.CheckOnlineUpdate()));
        licBody.Children.Add(licRow);
        page.Children.Add(Card("授权状态与在线热更新", "邀请码硬件绑定 · 支持邀请码续费与一键自动覆盖更新", licBody));

        var safBody = new StackPanel { Spacing = 8 };
        safBody.Children.Add(GridCols(2,
            Chk("自动接受家族首领 / 悬赏邀请并参战", "safety.auto_accept_clan_bounty_invite", true),
            Chk("自动拒绝其余无关组队邀请", "safety.auto_reject_invite", true),
            Chk("游戏闪退自动重启并恢复", "safety.crash_auto_restart", true),
            Chk("画面卡屏自动重启 (无人挂机)", "safety.freeze_auto_restart", false)));
        var pRow = new WrapPanel { Orientation = Orientation.Horizontal };
        pRow.Children.Add(ComboField("执行速度", "safety.speed_profile", new[] { "标准(推荐·流畅)", "极速(高配电脑)", "稳健(低配/云机)" }, "normal",
            r => r switch { "fast" => "极速(高配电脑)", "safe" => "稳健(低配/云机)", _ => "标准(推荐·流畅)" },
            d => JsonValue.Create(d.StartsWith("极速") ? "fast" : (d.StartsWith("稳健") ? "safe" : "normal"))!));
        pRow.Children.Add(ComboField("OCR 引擎", "safety.ocr_backend", new[] { "自动(优先RapidOCR)", "RapidOCR(高精度)", "WinRT(系统原生)" }, "auto",
            r => r switch { "rapidocr" => "RapidOCR(高精度)", "winrt" => "WinRT(系统原生)", _ => "自动(优先RapidOCR)" },
            d => JsonValue.Create(d.StartsWith("Rapid") ? "rapidocr" : (d.StartsWith("WinRT") ? "winrt" : "auto"))!));
        pRow.Children.Add(NumField("拟人延迟", "safety.action_delay_ms", 50, 800, 120, "ms", 20));
        pRow.Children.Add(NumField("24h巡检间隔", "schedule.daemon_poll_minutes", 5, 120, 15, "分", 5));
        pRow.Children.Add(NumField("顶号重登冷却", "safety.kicked_relogin_minutes", 5, 180, 60, "分", 5));
        safBody.Children.Add(pRow);
        safBody.Children.Add(SubDivider("截图与磁盘自动清理（普通识别全内存运行，仅按需落盘留证并自动瘦身）"));
        var cleanRow = new WrapPanel { Orientation = Orientation.Horizontal };
        cleanRow.Children.Add(Chk("自动清理过期截图与旧日志", "logging.auto_clean_screenshots", true));
        cleanRow.Children.Add(Chk("保存奖励截图 (留7天/40张)", "logging.save_reward_screenshots", true));
        cleanRow.Children.Add(Chk("保存异常截图 (留3天/15张)", "logging.save_error_screenshots", true));
        safBody.Children.Add(cleanRow);
        page.Children.Add(Card("执行速度与安全护栏", "勾玉/龙玉按需直勾生效，未勾选全程拦截", safBody));

        // 13 Squad Presets
        var sqCells = new List<Control>();
        foreach (var (key, label, suggested) in Api.SquadChoices)
        {
            int curSlot = Api.GetInt($"squad.{key}", 0);
            bool isChecked = Api.GetBool($"squad.active.{key}", curSlot > 0);
            int dispSlot = curSlot > 0 ? curSlot : suggested;
            int maxSlot = dispSlot > 9 ? 11 : 9;

            var cb = new CheckBox { Content = $"{label}位置", IsChecked = isChecked, VerticalAlignment = VerticalAlignment.Center };
            var sel = new ComboBox { MinWidth = 108 };
            for (int n = 1; n <= maxSlot; n++) sel.Items.Add($"方案 {n}");
            int initSelIdx = Math.Clamp(dispSlot - 1, 0, maxSlot - 1);
            sel.SelectedIndex = initSelIdx;

            var k = key;
            int lastSelIdx = initSelIdx;
            cb.IsCheckedChanged += (_, _) =>
            {
                bool on = cb.IsChecked == true;
                if (Api.GetBool($"squad.active.{k}", curSlot > 0) == on && Api.GetNode($"squad.active.{k}") != null) return;
                Api.SetBool($"squad.active.{k}", on);
                if (on && sel.SelectedIndex >= 0) Api.SetInt($"squad.{k}", sel.SelectedIndex + 1);
                _win.MarkDirty();
            };
            sel.SelectionChanged += (_, _) =>
            {
                if (sel.SelectedIndex < 0 || sel.SelectedIndex == lastSelIdx) return;
                lastSelIdx = sel.SelectedIndex;
                Api.SetInt($"squad.{k}", sel.SelectedIndex + 1);
                Api.SetBool($"squad.active.{k}", cb.IsChecked == true);
                _win.MarkDirty();
            };

            var row = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
            row.Children.Add(cb); Grid.SetColumn(sel, 1); row.Children.Add(sel);
            sqCells.Add(TouchBox(row, new Thickness(10, 4), new Thickness(3), 9));
        }
        page.Children.Add(Card("小队预设更换", "按游戏「方案列表」从左到右编号 · 未勾选跟随默认小队", GridCols(2, sqCells.ToArray())));

        var relayRow = new WrapPanel { Orientation = Orientation.Horizontal };
        relayRow.Children.Add(NumField("新版悬赏接力", "assembly.bounty.relay_slot", 0, 2, 1));
        relayRow.Children.Add(NumField("地区挂机接力", "region.relay_slot", 0, 2, 1));
        relayRow.Children.Add(NumField("竞技场接力", "duel.arena.relay_slot", 1, 2, 1));
        relayRow.Children.Add(NumField("海音长鸣接力", "region.seasonal_configs.海音长鸣.relay_slot", 0, 2, 1));
        page.Children.Add(Card("忍者接力槽位", "0=不接力 · 1=位置1 · 2=位置2", relayRow));

        // Multi-Profile Preset Manager
        if (!Api.Presets.Contains(_selectedPreset)) _selectedPreset = Api.Presets.FirstOrDefault() ?? "";
        var prCombo = new ComboBox { MinWidth = 190 };
        if (Api.Presets.Count == 0) { prCombo.Items.Add("（暂无命名模板）"); prCombo.SelectedIndex = 0; }
        else { foreach (var p in Api.Presets) prCombo.Items.Add(p); prCombo.SelectedIndex = Math.Max(0, Api.Presets.IndexOf(_selectedPreset)); }
        prCombo.SelectionChanged += (_, _) => { if (prCombo.SelectedItem is string s && Api.Presets.Contains(s)) _selectedPreset = s; };

        var prRow = new WrapPanel { Orientation = Orientation.Horizontal };
        prRow.Children.Add(prCombo);
        prRow.Children.Add(LBtn("加载配置", "Outlined", async () =>
        {
            if (!Api.Presets.Contains(_selectedPreset)) return;
            try
            {
                var r = await Api.PostAsync("/api/presets/load", new { name = _selectedPreset });
                if (r["cfg"] is JsonObject c) Api.Cfg = c.DeepClone().AsObject();
                _win.ClearDirtyState();
                _win.ShowToast("已加载模板", $"已切换至「{_selectedPreset}」。", NotificationType.Success);
                _win.RefreshPage();
            }
            catch (Exception ex) { _win.ShowToast("加载失败", ex.Message, NotificationType.Error); }
        }));
        prRow.Children.Add(LBtn("另存新模板", "Flat", () => _win.PromptTextDialog("另存为新配置模板", "输入模板名（如：大号全日常 / 专蹲SS+）", "", async name =>
        {
            try
            {
                var r = await Api.PostAsync("/api/presets/save", new JsonObject { ["name"] = name, ["cfg"] = Api.Cfg.DeepClone() });
                Api.Presets = r["presets"] is JsonArray arr ? arr.Select(x => x?.GetValue<string>() ?? "").Where(x => !string.IsNullOrEmpty(x)).ToList() : Api.Presets;
                _selectedPreset = name;
                _win.ClearDirtyState();
                _win.ShowToast("模板已保存", $"已创建「{name}」。", NotificationType.Success);
                _win.RefreshPage();
            }
            catch (Exception ex) { _win.ShowToast("保存失败", ex.Message, NotificationType.Error); }
        })));
        prRow.Children.Add(LBtn("重命名", "", () =>
        {
            if (!Api.Presets.Contains(_selectedPreset)) return;
            var oldName = _selectedPreset;
            _win.PromptTextDialog("重命名配置模板", "输入新模板名称", oldName, async newName =>
            {
                try
                {
                    var r = await Api.PostAsync("/api/presets/rename", new { old_name = oldName, new_name = newName });
                    Api.Presets = r["presets"] is JsonArray arr ? arr.Select(x => x?.GetValue<string>() ?? "").Where(x => !string.IsNullOrEmpty(x)).ToList() : Api.Presets;
                    _selectedPreset = r["active"]?.GetValue<string>() ?? newName;
                    _win.ShowToast("模板已重命名", $"已更名为「{_selectedPreset}」。", NotificationType.Success);
                    _win.RefreshPage();
                }
                catch (Exception ex) { _win.ShowToast("重命名失败", ex.Message, NotificationType.Error); }
            });
        }));
        prRow.Children.Add(LBtn("删除模板", "Danger", async () =>
        {
            if (!Api.Presets.Contains(_selectedPreset)) return;
            try
            {
                var r = await Api.PostAsync("/api/presets/delete", new { name = _selectedPreset });
                Api.Presets = r["presets"] is JsonArray arr ? arr.Select(x => x?.GetValue<string>() ?? "").Where(x => !string.IsNullOrEmpty(x)).ToList() : new();
                _selectedPreset = Api.Presets.FirstOrDefault() ?? "";
                _win.ShowToast("已删除模板", "", NotificationType.Information);
                _win.RefreshPage();
            }
            catch (Exception ex) { _win.ShowToast("删除失败", ex.Message, NotificationType.Error); }
        }));
        page.Children.Add(Card("多方案模板管理", "单号用户点顶部「保存」即生效；多账号可在此保存多套模板一键切换", prRow));

        var emuBody = new StackPanel { Spacing = 8 };
        emuBody.Children.Add(TextField("模拟器目录 (留空=自动发现):", "emulator.ldplayer_dir", @"例如：D:\leidian\LDPlayer9"));
        emuBody.Children.Add(Chk("游戏未在前台时自动切回 / 启动游戏（边开其他应用请关闭）", "emulator.auto_launch_game", true));
        page.Children.Add(Card("模拟器连接与启动", "留空自动搜索本机雷电 / MuMu / 夜神 / BlueStacks 及渠道包名", emuBody));

        return page;
    }

    /* ==================== PAGE 8: 单模块调试 (Dev Test Harness) ==================== */

    public Control BuildDevTest()
    {
        var specs = _win.TestSpecs;
        var split = new Grid { ColumnDefinitions = new ColumnDefinitions("255,*") };

        var list = new StackPanel { Spacing = 4, Margin = new Thickness(0, 0, 10, 0) };
        foreach (var sp in specs)
        {
            var tid = sp["task_id"]?.GetValue<string>() ?? "";
            var name = sp["display_name"]?.GetValue<string>() ?? tid;
            var verdict = _win.TestHistory[tid]?["verdict"]?.GetValue<string>() ?? "";
            bool sel = tid == _win.SelectedTestId;

            var b = new Button
            {
                HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Left,
                Padding = new Thickness(10, 7), CornerRadius = new CornerRadius(9), Classes = { sel ? "Flat" : "Basic" },
                Content = new StackPanel
                {
                    Spacing = 1,
                    Children =
                    {
                        new TextBlock { Text = string.IsNullOrEmpty(verdict) ? name : $"{name} [{verdict}]", FontSize = 11.8, FontWeight = FontWeight.SemiBold, TextTrimming = TextTrimming.CharacterEllipsis },
                        new TextBlock { Text = tid, FontSize = 10.5, Opacity = 0.65 }
                    }
                }
            };
            b.Click += (_, _) => { _win.SelectedTestId = tid; _win.RefreshPage(); };
            list.Children.Add(b);
        }

        var right = new StackPanel { Spacing = 8 };
        var bar = new WrapPanel { Orientation = Orientation.Horizontal };
        Button TBtn(string lbl, string cls, Action click)
        {
            var b = new Button { Content = lbl, Padding = new Thickness(11, 5), Margin = new Thickness(0, 0, 6, 4), CornerRadius = new CornerRadius(12), IsEnabled = !_win.TestRunning };
            if (!string.IsNullOrEmpty(cls)) b.Classes.Add(cls);
            b.Click += (_, _) => click();
            return b;
        }
        async void RunMode(string m)
        {
            if (string.IsNullOrEmpty(_win.SelectedTestId)) return;
            _win.TestRunning = true; _win.TestOutputText = $"正在运行 [{_win.SelectedTestId}] ({m})...\n"; _win.RefreshPage();
            try { await Api.PostAsync("/api/tests/run", new { task_id = _win.SelectedTestId, mode = m }); }
            catch (Exception ex) { _win.TestRunning = false; _win.ShowToast("启动单测失败", ex.Message, NotificationType.Error); _win.RefreshPage(); }
        }
        bar.Children.Add(TBtn("离线检查 (inspect)", "", () => RunMode("inspect")));
        bar.Children.Add(TBtn("演练 (dry)", "Outlined", () => RunMode("dry")));
        bar.Children.Add(TBtn("实机单跑 (live)", "Flat", () => RunMode("live")));
        bar.Children.Add(TBtn("环境体检 Doctor", "Basic", async () =>
        {
            try { var r = await Api.PostAsync("/api/tests/doctor"); _win.TestOutputText = r["text"]?.GetValue<string>() ?? ""; _win.RefreshPage(); }
            catch (Exception ex) { _win.ShowToast("体检失败", ex.Message, NotificationType.Error); }
        }));
        right.Children.Add(bar);

        right.Children.Add(new TextBox
        {
            Text = _win.TestOutputText, IsReadOnly = true, AcceptsReturn = true, TextWrapping = TextWrapping.Wrap,
            Height = 430, FontFamily = new FontFamily("Cascadia Mono, Consolas, Microsoft YaHei UI"), FontSize = 11.6
        });

        var judgeBar = new WrapPanel { Orientation = Orientation.Horizontal };
        judgeBar.Children.Add(TBtn("判定：符合预期", "Outlined", async () =>
        {
            try { var r = await Api.PostAsync("/api/tests/judge", new { task_id = _win.SelectedTestId, verdict = "符合预期" }); if (r["history"] is JsonObject h) _win.TestHistory = h; _win.ShowToast("已记录判定", "符合预期", NotificationType.Success); _win.RefreshPage(); }
            catch (Exception ex) { _win.ShowToast("记录失败", ex.Message, NotificationType.Error); }
        }));
        judgeBar.Children.Add(TBtn("判定：不符合", "Danger", async () =>
        {
            try { var r = await Api.PostAsync("/api/tests/judge", new { task_id = _win.SelectedTestId, verdict = "不符合" }); if (r["history"] is JsonObject h) _win.TestHistory = h; _win.ShowToast("已记录判定", "不符合", NotificationType.Warning); _win.RefreshPage(); }
            catch (Exception ex) { _win.ShowToast("记录失败", ex.Message, NotificationType.Error); }
        }));
        right.Children.Add(judgeBar);

        var leftSc = new ScrollViewer { MaxHeight = 520, Content = list };
        Grid.SetColumn(leftSc, 0); Grid.SetColumn(right, 1);
        split.Children.Add(leftSc); split.Children.Add(right);

        return Card("单模块黑盒测试台 (开发模式)", "隔离验证单个模块 · 自动隐藏于正式发布版", split);
    }
}
