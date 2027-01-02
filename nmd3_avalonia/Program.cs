using System;
using Avalonia;

namespace Nmd3SukiUI;

internal static class Program
{
    public static string ServerUrl { get; private set; } = "";
    public static string SessionToken { get; private set; } = "";
    public static string AuditOutDir { get; private set; } = "";

    [STAThread]
    public static void Main(string[] args)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--server" && i + 1 < args.Length)
                ServerUrl = args[++i].TrimEnd('/');
            else if (args[i] == "--token" && i + 1 < args.Length)
                SessionToken = args[++i];
            else if (args[i] == "--audit-ui" && i + 1 < args.Length)
                AuditOutDir = args[++i];
        }
        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
    }

    public static AppBuilder BuildAvaloniaApp()
        => AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}
