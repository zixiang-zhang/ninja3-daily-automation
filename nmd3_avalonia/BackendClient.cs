using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Media.Imaging;

namespace Nmd3SukiUI;

/// <summary>
/// Thread-safe REST + SSE + Live Preview Bitmap client connecting Nmd3SukiUI to
/// the local authenticated Python bridge (`nmd3/ui_server.py`).
/// </summary>
public sealed class BackendClient : IDisposable
{
    private readonly HttpClient _http;
    private readonly HttpClient _sseHttp;
    private CancellationTokenSource? _sseCts;

    public string BaseUrl { get; }
    public string Token { get; }
    public bool Connected => !string.IsNullOrEmpty(BaseUrl) && !string.IsNullOrEmpty(Token);

    public JsonObject Cfg { get; set; } = new();
    public long ConfigVersion { get; private set; }
    public JsonObject License { get; set; } = new();
    public JsonObject StatsSummary { get; set; } = new();
    public string AppVersion { get; set; } = "1.0.0";
    public bool HideDevTabs { get; set; }
    public List<(string Id, string Name)> Tasks { get; } = new();
    public List<(string Id, string Label, string Sub, string Icon)> QuickTasks { get; } = new();
    public List<(string Key, string Label, int Suggested)> SquadChoices { get; } = new();
    public List<string> Presets { get; set; } = new();

    public event Action<string, JsonNode?>? OnSseEvent;

    public BackendClient(string baseUrl, string token)
    {
        BaseUrl = (baseUrl ?? "").TrimEnd('/');
        Token = token ?? "";

        _http = new HttpClient { Timeout = TimeSpan.FromSeconds(45) };
        _sseHttp = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        if (!string.IsNullOrEmpty(Token))
        {
            _http.DefaultRequestHeaders.Add("X-Session-Token", Token);
            _sseHttp.DefaultRequestHeaders.Add("X-Session-Token", Token);
        }
    }

    public async Task<JsonObject> GetAsync(string path)
    {
        using var resp = await _http.GetAsync(BaseUrl + path);
        var text = await resp.Content.ReadAsStringAsync();
        var node = JsonNode.Parse(text)?.AsObject() ?? new JsonObject();
        if (!resp.IsSuccessStatusCode)
            throw new InvalidOperationException(node["error"]?.GetValue<string>() ?? $"HTTP {(int)resp.StatusCode}");
        return node;
    }

    public async Task<JsonObject> PostAsync(string path, object? payload = null)
    {
        var json = payload is JsonNode jn ? jn.ToJsonString() : JsonSerializer.Serialize(payload ?? new { });
        using var content = new StringContent(json, Encoding.UTF8, "application/json");
        using var resp = await _http.PostAsync(BaseUrl + path, content);
        var text = await resp.Content.ReadAsStringAsync();
        var node = JsonNode.Parse(text)?.AsObject() ?? new JsonObject();
        if (!resp.IsSuccessStatusCode)
            throw new InvalidOperationException(node["error"]?.GetValue<string>() ?? node["message"]?.GetValue<string>() ?? $"HTTP {(int)resp.StatusCode}");
        return node;
    }

    public async Task<Bitmap?> FetchPreviewBitmapAsync()
    {
        try
        {
            using var resp = await _http.GetAsync(BaseUrl + "/api/preview.jpg");
            if (resp.StatusCode == System.Net.HttpStatusCode.NoContent || !resp.IsSuccessStatusCode)
                return null;
            var bytes = await resp.Content.ReadAsByteArrayAsync();
            if (bytes.Length < 100) return null;
            using var ms = new MemoryStream(bytes);
            return new Bitmap(ms);
        }
        catch
        {
            return null;
        }
    }

    public async Task<JsonObject> BootstrapAsync()
    {
        var boot = await GetAsync("/api/bootstrap");
        AppVersion = boot["app_version"]?.GetValue<string>() ?? "1.0.0";
        HideDevTabs = boot["hide_dev_tabs"]?.GetValue<bool>() ?? false;
        Cfg = boot["cfg"]?.AsObject().DeepClone().AsObject() ?? new JsonObject();
        License = boot["license"]?.AsObject().DeepClone().AsObject() ?? new JsonObject();
        StatsSummary = boot["stats_summary"]?.AsObject().DeepClone().AsObject() ?? new JsonObject();

        Tasks.Clear();
        if (boot["tasks"] is JsonArray ta)
        {
            foreach (var n in ta)
            {
                if (n is JsonObject o)
                    Tasks.Add((o["task_id"]?.GetValue<string>() ?? "", o["display_name"]?.GetValue<string>() ?? ""));
            }
        }

        QuickTasks.Clear();
        if (boot["quick_tasks"] is JsonArray qa)
        {
            foreach (var n in qa)
            {
                if (n is JsonObject o)
                    QuickTasks.Add((
                        o["id"]?.GetValue<string>() ?? "",
                        o["label"]?.GetValue<string>() ?? "",
                        o["sub"]?.GetValue<string>() ?? "",
                        o["icon"]?.GetValue<string>() ?? "bolt"));
            }
        }

        SquadChoices.Clear();
        var sug = boot["suggested_positions"] as JsonObject;
        if (boot["squad_choices"] is JsonObject sq)
        {
            foreach (var kv in sq)
            {
                int pos = sug?[kv.Key]?.GetValue<int>() ?? 1;
                SquadChoices.Add((kv.Key, kv.Value?.GetValue<string>() ?? kv.Key, pos));
            }
        }

        Presets = boot["presets"] is JsonArray pa
            ? pa.Select(x => x?.GetValue<string>() ?? "").Where(s => !string.IsNullOrEmpty(s)).ToList()
            : new List<string>();

        return boot;
    }

    public async Task<bool> SaveConfigAsync()
    {
        long ver = ConfigVersion;
        var payload = new JsonObject { ["cfg"] = Cfg.DeepClone() };
        var res = await PostAsync("/api/config/save", payload);
        if (ConfigVersion == ver)
        {
            if (res["cfg"] is JsonObject saved)
                Cfg = saved.DeepClone().AsObject();
            return true;
        }
        return false;
    }

    public void StartSse()
    {
        if (!Connected) return;
        StopSse();
        _sseCts = new CancellationTokenSource();
        var ct = _sseCts.Token;

        Task.Run(async () =>
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    using var req = new HttpRequestMessage(HttpMethod.Get, BaseUrl + "/api/events");
                    using var resp = await _sseHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);
                    resp.EnsureSuccessStatusCode();
                    await using var stream = await resp.Content.ReadAsStreamAsync(ct);
                    using var reader = new StreamReader(stream, Encoding.UTF8);

                    string eventName = "message";
                    var dataBuf = new StringBuilder();
                    while (!ct.IsCancellationRequested)
                    {
                        var line = await reader.ReadLineAsync(ct);
                        if (line == null) break;
                        if (line.Length == 0)
                        {
                            if (dataBuf.Length > 0)
                            {
                                JsonNode? parsed = null;
                                try { parsed = JsonNode.Parse(dataBuf.ToString()); } catch { }
                                OnSseEvent?.Invoke(eventName, parsed);
                                dataBuf.Clear();
                            }
                            eventName = "message";
                        }
                        else if (line.StartsWith("event:"))
                        {
                            eventName = line.Substring(6).Trim();
                        }
                        else if (line.StartsWith("data:"))
                        {
                            if (dataBuf.Length > 0) dataBuf.Append('\n');
                            dataBuf.Append(line.Substring(5).TrimStart());
                        }
                    }
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch
                {
                    try { await Task.Delay(1200, ct); } catch { break; }
                }
            }
        }, ct);
    }

    public void StopSse()
    {
        try { _sseCts?.Cancel(); } catch { }
        _sseCts = null;
    }

    public async Task NotifyShutdownAsync()
    {
        if (!Connected) return;
        try
        {
            using var cts = new CancellationTokenSource(600);
            using var content = new StringContent("{}", Encoding.UTF8, "application/json");
            await _http.PostAsync(BaseUrl + "/api/shutdown", content, cts.Token);
        }
        catch { }
    }

    /* ---------- Ergonomic Config Path Accessors ---------- */

    public JsonNode? GetNode(string dotted)
    {
        JsonNode? cur = Cfg;
        foreach (var part in dotted.Split('.'))
        {
            if (cur is JsonObject obj && obj.TryGetPropertyValue(part, out var next))
                cur = next;
            else
                return null;
        }
        return cur;
    }

    public void SetNode(string dotted, JsonNode? value)
    {
        var parts = dotted.Split('.');
        JsonObject cur = Cfg;
        for (int i = 0; i < parts.Length - 1; i++)
        {
            if (!cur.TryGetPropertyValue(parts[i], out var next) || next is not JsonObject nextObj)
            {
                nextObj = new JsonObject();
                cur[parts[i]] = nextObj;
            }
            cur = nextObj;
        }
        cur[parts[^1]] = value;
        ConfigVersion++;
    }

    public bool GetBool(string dotted, bool fallback = false)
    {
        var n = GetNode(dotted);
        if (n == null) return fallback;
        try { return n.GetValue<bool>(); }
        catch
        {
            var s = n.ToString().Trim().ToLowerInvariant();
            if (s is "true" or "1" or "yes" or "on") return true;
            if (s is "false" or "0" or "no" or "off") return false;
            return fallback;
        }
    }

    public int GetInt(string dotted, int fallback = 0)
    {
        var n = GetNode(dotted);
        if (n == null) return fallback;
        try { return n.GetValue<int>(); }
        catch
        {
            if (double.TryParse(n.ToString().Trim(), System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out var d))
                return (int)Math.Round(d);
            return fallback;
        }
    }

    public string GetString(string dotted, string fallback = "")
    {
        var n = GetNode(dotted);
        if (n == null) return fallback;
        try { return n.GetValue<string>() ?? fallback; }
        catch { return n.ToString(); }
    }

    public List<string> GetStringList(string dotted, IEnumerable<string>? fallback = null)
    {
        if (GetNode(dotted) is JsonArray arr)
            return arr.Select(x => x?.GetValue<string>() ?? "").Where(s => !string.IsNullOrEmpty(s)).ToList();
        return fallback != null ? fallback.ToList() : new List<string>();
    }

    public void SetBool(string dotted, bool val) => SetNode(dotted, JsonValue.Create(val));
    public void SetInt(string dotted, int val) => SetNode(dotted, JsonValue.Create(val));
    public void SetString(string dotted, string val) => SetNode(dotted, JsonValue.Create(val));
    public void SetStringList(string dotted, IEnumerable<string> items)
    {
        var arr = new JsonArray();
        foreach (var s in items) arr.Add(JsonValue.Create(s));
        SetNode(dotted, arr);
    }

    public void Dispose()
    {
        StopSse();
        _http.Dispose();
        _sseHttp.Dispose();
    }
}
