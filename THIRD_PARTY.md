# Third-party software

## Blender 3.6 (bundled in the release zip, folder `blender\`)

Rigsmith AutoRig uses [Blender](https://www.blender.org) as its computing engine. The release zip ships an
unmodified copy of the official Blender 3.6 LTS build for Windows (the debug symbol file `blender.pdb` is left out),
run as a separate program in the background.

- License: GNU General Public License. The full license texts are in `blender\license\` and `blender\copyright.txt`.
- Source code of exactly this version: https://download.blender.org/source/ (`blender-3.6.x.tar.xz`, same version
  number as `blender\blender.exe --version`) and https://projects.blender.org/blender/blender (tag `v3.6.x`).
- Blender is a trademark of the Blender Foundation. Rigsmith AutoRig is not made or endorsed by the Blender Foundation.

## Python packages inside `Rigsmith AutoRig.exe`

| Package | License |
|---|---|
| Python | PSF License |
| NumPy | BSD-3-Clause |
| PyOpenGL | BSD-3-Clause |
| pyopengltk | MIT |
| tkinterdnd2 (with tkdnd) | MIT / BSD-style |
| PyInstaller bootloader | GPL-2.0 with the bootloader exception |
