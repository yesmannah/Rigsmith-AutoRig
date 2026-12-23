"""
Rigsmith AutoRig engine front end: finds Blender, builds the engine command line, runs jobs, command-line mode.
Used by the GUI (autorig.py), the batch window and the test scripts. No GUI code here.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

# frozen build (Rigsmith AutoRig.exe): the engine scripts sit next to the executable
HERE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "autorig_core.py")
SETTINGS = os.path.join(os.path.expanduser("~"), ".autorig_settings.json")
MODEL_EXTS = (".fbx", ".obj", ".glb", ".gltf", ".stl", ".ply", ".dae", ".blend")

STAGE_KO = {
    "import": "Importing model",
    "orient": "Fixing orientation",
    "voxel": "Voxelizing",
    "joints": "Estimating joints",
    "armature": "Creating bones",
    "skin": "Skinning (weights)",
    "validate": "Validation / preview",
    "export": "Exporting",
}
SKIN_CHOICES = [
    ("voxel", "Voxel geodesic (recommended, robust on messy meshes)"),
    ("heat", "Bone Heat (smoother on clean meshes)"),
    ("auto", "Auto (Bone Heat, voxel where it fails)"),
]


# ----------------------------------------------------------------------------
# Blender discovery / job runner
# ----------------------------------------------------------------------------
def _ver_key(path):
    nums = re.findall(r"(\d+)\.(\d+)", path)
    return tuple(int(x) for x in nums[-1]) if nums else (0, 0)


def find_blender():
    cands = []
    env = os.environ.get("BLENDER_PATH")
    if env and os.path.isfile(env):
        return env
    # the release zip ships its own Blender next to the program
    for exe in ("blender.exe", "blender"):
        own = os.path.join(HERE, "blender", exe)
        if os.path.isfile(own):
            return own
    w = shutil.which("blender")
    if w:
        cands.append(w)
    pats = [
        r"C:\Program Files\Blender Foundation\*\blender.exe",
        r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Blender Foundation\*\blender.exe"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender", "/snap/bin/blender",
    ]
    for p in pats:
        cands += glob.glob(p)
    cands = [c for c in cands if os.path.isfile(c)]
    if not cands:
        return None
    # Blender 3.6 first: the version the release ships and the other Actorsmith Studio tools use
    return sorted(set(cands), key=lambda c: (_ver_key(c) == (3, 6), _ver_key(c)), reverse=True)[0]


# test animations (same keys as CLIPS in autorig_core.py)
CLIP_LIST = [("test", "Bend Test"), ("idle", "Idle"), ("walk", "Walk"), ("run", "Run"), ("jump", "Jump"),
             ("sit", "Sit Down"), ("squat", "Squat"), ("wave", "Wave"), ("dance", "Dance"),
             ("punch", "Punch"), ("kick", "Kick")]


# optional rig parts (engine flags)
EXTRA_BONES = {
    "twist": ("Twist Bones", "Upper arm and forearm twist bones: the forearm keeps its shape when the hand turns."),
    "face": ("Face Bones", "Jaw and eye bones (Unity Humanoid optional bones). Eyeballs modelled as separate pieces follow the eye bones."),
    "chains": ("Hair / Cape Chains", "Bone chains for long hair, ponytails, capes and tails hanging behind the body, for posing or physics in the engine."),
}
PRESETS = [("unity", "Unity / Generic"), ("unreal", "Unreal Engine")]


def build_cmd(blender, core_args):
    return [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", CORE, "--"] + core_args


def rig_args(inp, outdir, formats, skin="voxel", res=128, orient=True, symmetry=True,
             test_anim=False, preview=True, fingers=True, clips=None, extras=(), preset="unity", in_place=False):
    a = ["--input", inp, "--outdir", outdir, "--formats", ",".join(formats), "--skin", skin, "--res", str(res)]
    fingers = 5 if fingers is True else int(fingers or 0)
    if fingers == 0:
        a.append("--no-fingers")
    elif fingers == 3:
        a += ["--fingers", "3"]
    if not orient:
        a.append("--no-orient")
    if not symmetry:
        a.append("--no-symmetry")
    if test_anim:
        a.append("--test-anim")
        if clips:
            a += ["--anims", ",".join(clips)]
    if not preview:
        a.append("--no-preview")
    a += ["--" + x for x in extras if x in EXTRA_BONES]
    if preset and preset != "unity":
        a += ["--preset", preset]
    if in_place:
        a.append("--in-place")
    return a


def run_job(cmd, on_line, proc_holder=None):
    """Runs Blender, streams lines to on_line. Returns (ok, done_payload, error)."""
    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", creationflags=flags)
    if proc_holder is not None:
        proc_holder.append(proc)
    done, err = None, None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith("@@DONE "):
            try:
                done = json.loads(line[7:])
            except ValueError:
                done = {}
        elif line.startswith("@@ERROR "):
            err = line[8:]
        on_line(line)
    code = proc.wait()
    if code != 0 and err is None:
        err = f"engine exit code {code}"
    return (done is not None and err is None), done, err


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def cli(argv):
    for s in (sys.stdout, sys.stderr):  # a Korean / Japanese console code page can't print ✔ ✘ ▶ ⚠
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass
    p = argparse.ArgumentParser(description="Rigsmith AutoRig - automatic humanoid rigging")
    p.add_argument("inputs", nargs="+", help="model files or folders")
    p.add_argument("-o", "--outdir", default=None, help="output folder (default: rigged/ next to the input file)")
    p.add_argument("--formats", default="fbx", help="one or more of fbx,glb,blend, comma separated")
    p.add_argument("--skin", default="voxel", choices=[c[0] for c in SKIN_CHOICES])
    p.add_argument("--res", type=int, default=128, help="voxel resolution (64-256)")
    p.add_argument("--no-orient", action="store_true")
    p.add_argument("--anims", help="test animations to include (implies --test-anim), comma separated: "
                   + ",".join(k for k, _ in CLIP_LIST))
    p.add_argument("--no-symmetry", action="store_true")
    p.add_argument("--test-anim", action="store_true", help="include a test animation for checking")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--no-fingers", action="store_true", help="do not create finger bones")
    p.add_argument("--fingers", type=int, default=5, choices=[0, 3, 5], help="finger bones per hand: 5, 3 (thumb, index, middle) or 0")
    p.add_argument("--twist", action="store_true", help="add upper arm / forearm twist bones")
    p.add_argument("--face", action="store_true", help="add Jaw, LeftEye, RightEye bones")
    p.add_argument("--chains", action="store_true", help="add bone chains to hanging hair / capes / tails")
    p.add_argument("--preset", default="unity", choices=[k for k, _ in PRESETS],
                   help="unreal: adds a 'root' bone that carries the root motion")
    p.add_argument("--in-place", action="store_true", help="exported walk / run / jump stay in place")
    p.add_argument("--blender", default=None, help="path of the blender executable")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    blender = a.blender or find_blender()
    if not blender:
        print("Rigging engine not found. Give its path with --blender.")
        return 2
    files = []
    for i in a.inputs:
        if os.path.isdir(i):
            files += [os.path.join(i, f) for f in sorted(os.listdir(i)) if f.lower().endswith(MODEL_EXTS)]
        else:
            files.append(i)
    fails = 0
    for f in files:
        out = a.outdir or os.path.join(os.path.dirname(os.path.abspath(f)), "rigged")
        print(f"\n▶ {f}")
        args = rig_args(os.path.abspath(f), os.path.abspath(out), a.formats.split(","), a.skin, a.res,
                        not a.no_orient, not a.no_symmetry, a.test_anim or bool(a.anims), not a.no_preview,
                        0 if a.no_fingers else a.fingers, [c for c in (a.anims or "").split(",") if c],
                        [k for k in EXTRA_BONES if getattr(a, k)], a.preset, a.in_place)

        def show(line):
            if line.startswith("@@STAGE"):
                parts = line.split()
                print(f"  [{parts[1]}] {STAGE_KO.get(parts[2], parts[2])}")
            elif a.verbose or line.startswith("@@ERROR"):
                print("   ", line)
        ok, done, err = run_job(build_cmd(blender, args), show)
        if ok:
            print(f"  ✔ done (quality score {done.get('score')})")
            for wmsg in done.get("warnings") or []:
                print(f"  ⚠ check the skeleton: {wmsg}")
            for o in done.get("outputs", []):
                print(f"    - {o}")
        else:
            fails += 1
            print(f"  ✘ failed: {err}")
    return 1 if fails else 0
