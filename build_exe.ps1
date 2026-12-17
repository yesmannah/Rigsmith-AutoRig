# Builds "dist\Rigsmith AutoRig\Rigsmith AutoRig.exe" (a folder you can copy anywhere; Blender 3.6 is still needed).
# Usage:  powershell -ExecutionPolicy Bypass -File build_exe.ps1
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
foreach ($f in "autorig_core.py", "autorig_anim.py", "autorig_extras.py", "autorig.ico", "README.md") {
    Copy-Item $f $dst -Force
}
Write-Host "Built $dst\Rigsmith AutoRig.exe"
