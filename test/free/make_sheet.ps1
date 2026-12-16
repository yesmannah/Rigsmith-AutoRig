# Combines the validation previews into one image.  Usage: powershell -File make_sheet.ps1 [-Out sheet.png] [-Cols 4]
param([string]$Out = "$PSScriptRoot\validation_sheet.png", [int]$Cols = 4, [int]$CellW = 640, [string[]]$Only = @())
Add-Type -AssemblyName System.Drawing
$res = Get-Content "$PSScriptRoot\results.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($Only.Count) { $res = $res | Where-Object { $Only -contains $_.name } }
$res = @($res)
$cellH = [int]($CellW * 0.62) + 44
$rows = [Math]::Ceiling($res.Count / $Cols)
$bmp = New-Object System.Drawing.Bitmap ($Cols * $CellW), ($rows * $cellH)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = 'HighQuality'; $g.InterpolationMode = 'HighQualityBicubic'; $g.TextRenderingHint = 'ClearTypeGridFit'
$g.Clear([System.Drawing.Color]::FromArgb(21, 21, 21))
$fName = New-Object System.Drawing.Font 'Segoe UI Semibold', 13
$fSmall = New-Object System.Drawing.Font 'Segoe UI', 10
$white = [System.Drawing.Brushes]::Gainsboro
for ($i = 0; $i -lt $res.Count; $i++) {
    $r = $res[$i]; $x = ($i % $Cols) * $CellW; $y = [Math]::Floor($i / $Cols) * $cellH
    $g.FillRectangle((New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(36, 36, 36))), $x + 4, $y + 4, $CellW - 8, $cellH - 8)
    if ($r.ok -and $r.score -ne $null) {
        $s = [double]$r.score
        $col = if ($s -ge 90) { [System.Drawing.Color]::FromArgb(86, 211, 100) } elseif ($s -ge 80) { [System.Drawing.Color]::FromArgb(227, 179, 65) } else { [System.Drawing.Color]::FromArgb(248, 81, 73) }
        $tag = "{0:N1}" -f $s
    } else { $col = [System.Drawing.Color]::FromArgb(248, 81, 73); $tag = "FAILED" }
    $g.DrawString(("{0:D2}  {1}" -f ($i + 1), $r.name), $fName, $white, $x + 14, $y + 10)
    $sz = $g.MeasureString($tag, $fName)
    $g.DrawString($tag, $fName, (New-Object System.Drawing.SolidBrush $col), $x + $CellW - 14 - $sz.Width, $y + 10)
    if ($r.preview -and (Test-Path $r.preview)) {
        $im = [System.Drawing.Image]::FromFile($r.preview)
        $aw = $CellW - 20; $ah = $cellH - 54
        $k = [Math]::Min($aw / $im.Width, $ah / $im.Height)
        $w = [int]($im.Width * $k); $h = [int]($im.Height * $k)
        $g.DrawImage($im, $x + 10 + [int](($aw - $w) / 2), $y + 44 + [int](($ah - $h) / 2), $w, $h)
        $im.Dispose()
    } else {
        $g.DrawString(("" + $r.err), $fSmall, $white, (New-Object System.Drawing.RectangleF ($x + 14), ($y + 50), ($CellW - 28), ($cellH - 70)))
    }
}
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
"saved $Out"
