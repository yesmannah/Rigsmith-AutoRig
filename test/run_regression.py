"""Regression test: rigs every test model and compares with test/regression_baseline.json.

    python test/run_regression.py                 all models, all test animations exported (FBX)
    python test/run_regression.py michelle xbot   only these
    python test/run_regression.py --quick         no animations, no preview (faster)
    python test/run_regression.py --update        write the new scores as the baseline

Results go to test/regress_out/<name>/ and test/regress_out/summary.json.
A model fails when rigging fails, its score drops more than --tol points (default 1.0),
its orientation changes, or it gets new skeleton warnings. Exit code 1 if any model fails.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import autorig  # noqa: E402

BASELINE = os.path.join(HERE, "regression_baseline.json")
EXTS = (".glb", ".gltf", ".fbx", ".dae", ".obj")
# models outside the repository (used when present)
EXTRA = [os.path.join(os.path.expanduser("~"), "Downloads", "Walk_test.fbx"),
         os.path.join(os.path.expanduser("~"), "Downloads", "subject-1_refined.fbx")]


def models():
    out = []
    free = os.path.join(HERE, "free", "models")
    for name in sorted(os.listdir(free)) if os.path.isdir(free) else []:
        d = os.path.join(free, name)
        for ext in EXTS:
            fs = sorted(f for f in os.listdir(d) if f.lower().endswith(ext))
            if fs:
                out.append((name, os.path.join(d, fs[0])))
                break
    for f in sorted(os.listdir(HERE)):
        if f.lower().endswith(EXTS):
            out.append((os.path.splitext(f)[0], os.path.join(HERE, f)))
    for f in glob.glob(os.path.join(ROOT, "samples", "*.fbx")) + [e for e in EXTRA if os.path.isfile(e)]:
        out.append((os.path.splitext(os.path.basename(f))[0], f))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--quick", action="store_true", help="no animations and no preview")
    p.add_argument("--update", action="store_true", help="save the scores as the new baseline")
    p.add_argument("--tol", type=float, default=1.0, help="allowed score drop")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", default=os.path.join(HERE, "regress_out"))
    p.add_argument("--extra-args", default="", help="more engine arguments, e.g. \"--twist --face\"")
    a = p.parse_args()

    blender = autorig.find_blender()
    if not blender:
        print("Blender not found")
        return 2
    base = json.load(open(BASELINE, encoding="utf-8")) if os.path.isfile(BASELINE) else {}
    items = [m for m in models() if not a.names or m[0] in a.names]
    clips = [] if a.quick else [k for k, _ in autorig.CLIP_LIST]

    def run(item):
        name, f = item
        o = os.path.join(a.out, name)
        os.makedirs(o, exist_ok=True)
        lines = []
        t0 = time.time()
        args = autorig.rig_args(f, o, ["fbx"], "voxel", 128, True, True, bool(clips), not a.quick, 5, clips)
        args += a.extra_args.split()
        ok, done, err = autorig.run_job(autorig.build_cmd(blender, args), lines.append)
        open(os.path.join(o, "log.txt"), "w", encoding="utf-8").write("\n".join(lines))
        rep = glob.glob(os.path.join(o, "*_report.json"))
        rj = json.load(open(rep[0], encoding="utf-8")) if rep and ok else {}
        r = {"name": name, "ok": ok, "err": err, "score": (done or {}).get("score"),
             "rot": rj.get("rotated_deg"), "warnings": (done or {}).get("warnings") or [],
             "sec": round(time.time() - t0, 1)}
        b = base.get(name)
        why = []
        if not ok:
            why.append(f"failed: {err}")
        elif b:
            if r["score"] is not None and r["score"] < b["score"] - a.tol:
                why.append(f"score {b['score']} -> {r['score']}")
            if b.get("rot") is not None and r["rot"] != b["rot"]:
                why.append(f"orientation {b['rot']} -> {r['rot']}")
            if r["warnings"] and not b.get("warnings"):
                why.append("new warnings: " + "; ".join(r["warnings"]))
        r["problems"] = why
        old = f"(base {b['score']})" if b else "(new)"
        print(f"{'FAIL' if why else ' ok '}  {name:20s} score={r['score']} {old:12s} rot={r['rot']} "
              f"{r['sec']:6.1f}s  {'; '.join(why)}", flush=True)
        return r

    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, items))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    bad = [r for r in res if r["problems"]]
    print(f"\n{len(res) - len(bad)} / {len(res)} passed")
    if a.update:
        for r in res:
            if r["ok"]:
                base[r["name"]] = {"score": r["score"], "rot": r["rot"], "warnings": r["warnings"]}
        json.dump(base, open(BASELINE, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print("baseline updated")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
