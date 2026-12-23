# Builds "dist\Rigsmith AutoRig\Rigsmith AutoRig.exe": a folder you can copy anywhere.
# Blender 3.6 is copied into it (dist\Rigsmith AutoRig\blender), so the target PC needs nothing else.
# Usage:
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1                         (Blender from the default install folder)
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1 -Blender "D:\blender-3.6.23-windows-x64"
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1 -NoBlender              (program only; uses the PC's own Blender)
#   add -Zip to also write the release zip(s) into dist\
param(
    [string]$Blender = "C:\Program Files\Blender Foundation\Blender 3.6",
    [switch]$NoBlender,
    [switch]$Zip,
    [string]$Version = "dev"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -m PyInstaller --version | Out-Null
if ($LASTEXITCODE -ne 0) { python -m pip install pyinstaller }

python -m PyInstaller --noconfirm --clean --windowed --onedir --name "Rigsmith AutoRig" `
    --icon autorig.ico `
    --hidden-import autorig_view --hidden-import autorig_batch --hidden-import autorig_engine `
    --collect-submodules OpenGL --collect-all pyopengltk --collect-all tkinterdnd2 `
    "Rigsmith AutoRig.pyw"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# Blender runs the engine scripts with its own Python, so they sit next to the exe as plain files.
$dst = "dist\Rigsmith AutoRig"
foreach ($f in "autorig_core.py", "autorig_anim.py", "autorig_extras.py", "autorig.ico", "autorig_logo.png", "README.md", "THIRD_PARTY.md", "LICENSE") {
    Copy-Item $f $dst -Force
}

$zipBase = "dist\Rigsmith-AutoRig-$Version-windows"
if ($Zip) {
    # program-only zip (for people who already have Blender 3.6)
    Remove-Item "$zipBase-no-blender.zip" -ErrorAction SilentlyContinue
    Compress-Archive -Path $dst -DestinationPath "$zipBase-no-blender.zip" -CompressionLevel Optimal
}

if (-not $NoBlender) {
    if (-not (Test-Path "$Blender\blender.exe")) { throw "Blender not found at '$Blender' (pass -Blender <folder> or -NoBlender)" }
    # Blender prints harmless notes on stderr; with "Stop" Windows PowerShell would treat them as errors
    $ErrorActionPreference = "Continue"
    $ver = (& "$Blender\blender.exe" --version 2>$null | Select-Object -First 1)
    $ErrorActionPreference = "Stop"
    if ($ver -notmatch "^Blender 3\.6") { throw "Expected Blender 3.6, found: $ver" }
    Write-Host "Bundling $ver from $Blender"
    # robocopy exit codes below 8 mean success; skip the debug symbols (blender.pdb, ~100 MB)
    robocopy $Blender "$dst\blender" /MIR /XF blender.pdb /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "copying Blender failed ($LASTEXITCODE)" }
    # a 'config' folder makes this Blender portable: it keeps its settings here and never touches the user's own Blender
    New-Item -ItemType Directory -Force "$dst\blender\3.6\config" | Out-Null
    $global:LASTEXITCODE = 0
    if ($Zip) {
        Remove-Item "$zipBase.zip" -ErrorAction SilentlyContinue
        # Compress-Archive is slow on 1 GB; use tar (bsdtar, built into Windows 10+) which writes zip too
        tar -a -c -f "$zipBase.zip" -C dist "Rigsmith AutoRig"
        if ($LASTEXITCODE -ne 0) { throw "zip failed" }
    }
}
Write-Host "Built $dst\Rigsmith AutoRig.exe"
if ($Zip) { Get-ChildItem "dist\Rigsmith-AutoRig-$Version-windows*.zip" | ForEach-Object { Write-Host ("{0}  {1:N0} MB" -f $_.Name, ($_.Length / 1MB)) } }
