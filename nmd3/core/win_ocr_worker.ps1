# Persistent Windows Native WinRT OCR worker (zh-Hans-CN)
# Reads image path per line from stdin, writes JSON array of text boxes per line to stdout.
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.FileAccessMode,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.IRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime] | Out-Null

$ocr = $null
foreach ($tag in @('zh-Hans-CN', 'zh-CN', 'zh-Hans', 'zh-Hant-TW', 'zh-Hant')) {
    try {
        $lang = [Windows.Globalization.Language]::new($tag)
        $ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
        if ($null -ne $ocr) { break }
    } catch {}
}
if ($null -eq $ocr) {
    try {
        foreach ($al in [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages) {
            if ($al.LanguageTag -like 'zh*') {
                $ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($al)
                if ($null -ne $ocr) { break }
            }
        }
    } catch {}
}
if ($null -eq $ocr) {
    $ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $ocr) {
    [Console]::Error.WriteLine("ERROR: Windows Chinese OCR language pack (zh-Hans) not found. Install Chinese (Simplified) in Windows Settings -> Time & Language -> Language.")
    exit 2
}

Write-Output "READY"
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line -or $line -eq "QUIT") { break }
    $path = $line.Trim()
    if ([string]::IsNullOrEmpty($path) -or -not (Test-Path -LiteralPath $path)) {
        Write-Output "[]"
        [Console]::Out.Flush()
        continue
    }
    $fs = $null; $stream = $null; $bmp = $null
    try {
        $fs = [System.IO.File]::OpenRead($path)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $dec = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await-WinRT ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await-WinRT ($ocr.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        # Dispose BEFORE writing stdout so Python never races to overwrite the file while still open!
        $bmp.Dispose(); $bmp = $null
        $stream.Dispose(); $stream = $null
        $fs.Dispose(); $fs = $null

        $items = @()
        foreach ($ol in $res.Lines) {
            if ($ol.Words.Count -eq 0) { continue }
            $minX = 999999; $minY = 999999; $maxX = 0; $maxY = 0
            foreach ($w in $ol.Words) {
                $r = $w.BoundingRect
                if ($r.X -lt $minX) { $minX = $r.X }
                if ($r.Y -lt $minY) { $minY = $r.Y }
                if (($r.X + $r.Width) -gt $maxX) { $maxX = $r.X + $r.Width }
                if (($r.Y + $r.Height) -gt $maxY) { $maxY = $r.Y + $r.Height }
            }
            $txt = ($ol.Text -replace '\s+', '')
            $items += [PSCustomObject]@{
                text = $txt
                x1 = [int][Math]::Floor($minX)
                y1 = [int][Math]::Floor($minY)
                x2 = [int][Math]::Ceiling($maxX)
                y2 = [int][Math]::Ceiling($maxY)
            }
        }
        if ($items.Count -eq 0) {
            Write-Output "[]"
        } elseif ($items.Count -eq 1) {
            Write-Output ("[" + ($items[0] | ConvertTo-Json -Compress) + "]")
        } else {
            Write-Output ($items | ConvertTo-Json -Compress)
        }
    } catch {
        [Console]::Error.WriteLine($_.Exception.ToString())
        Write-Output '{"error":"ocr_failed"}'
    } finally {
        if ($null -ne $bmp) { $bmp.Dispose() }
        if ($null -ne $stream) { $stream.Dispose() }
        if ($null -ne $fs) { $fs.Dispose() }
    }
    [Console]::Out.Flush()
}
