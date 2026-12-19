# Windows OCR only, no window capture or files. Base64 PNG via stdin.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]
$convert = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Length -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation'+[char]96+'1' } | Select-Object -First 1
function Read-OperationResult($task, $type) {
    $job = $convert.MakeGenericMethod($type).Invoke($null, @($task))
    return $job.GetAwaiter().GetResult()
}
$engines = @{}
foreach ($lang in @('ru-RU','en-US')) {
    $engines[$lang] = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($lang))
}
while ($line = [Console]::ReadLine()) {
    $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
    $writer = [Windows.Storage.Streams.DataWriter]::new($stream)
    try {
        $writer.WriteBytes([Convert]::FromBase64String($line.Substring(2)))
        $null = Read-OperationResult $writer.StoreAsync() ([uint32])
        $null = $writer.DetachStream()
        $stream.Seek(0)
        $decoder = Read-OperationResult ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Read-OperationResult $decoder.GetSoftwareBitmapAsync() ([Windows.Graphics.Imaging.SoftwareBitmap])
        $lang = if ($line.StartsWith("en")) {'en-US'} else {'ru-RU'}
        $result = Read-OperationResult ($engines[$lang].RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $words = @(foreach ($item in $result.Lines) {
            foreach ($word in $item.Words) {
                $box = $word.BoundingRect
                @{"x"=[int]$box.X;"y"=[int]$box.Y;"w"=[int]$box.Width;"h"=[int]$box.Height;"s"=$word.Text}
            }
        })
        [Console]::WriteLine((ConvertTo-Json -InputObject $words -Depth 3 -Compress))
        $bitmap.Dispose()
    } finally { $writer.Dispose(); $stream.Dispose() }
}
