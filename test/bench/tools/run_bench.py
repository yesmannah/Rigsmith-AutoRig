"""Benchmark: rig every model with AutoRig and score every rig (AutoRig's and other tools') the same way.

    python test/bench/tools/run_bench.py autorig [--jobs 3] [--only name,name]   rig + evaluate with AutoRig
    python test/bench/tools/run_bench.py eval <tool>                              evaluate out/<tool>/<name>/*.fbx|glb
    python test/bench/tools/run_bench.py list                                     list the models

Models: the regression set (test/free/models, test/*.glb ...) plus test/bench/models/*.
Results: test/bench/out/<tool>/<name>/eval.json, render/*.png, sheet.png; summary in test/bench/out/<tool>.json.
Finished models are skipped, so a stopped run can be started again.
"""
import os, sys, json, glob, time, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
TEST = os.path.dirname(BENCH)
ROOT = os.path.dirname(TEST)
OUT = os.path.join(BENCH, "out")
sys.path.insert(0, TEST)
sys.path.insert(0, ROOT)
import run_regression  # noqa: E402
from autorig_engine import find_blender  # noqa: E402
sys.path.insert(0, HERE)
from sheet import sheet  # noqa: E402

EXTS = (".glb", ".gltf", ".fbx", ".dae", ".obj")
BLENDER = find_blender()


def models():
    out = list(run_regression.models())
    d = os.path.join(BENCH, "models")
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        p = os.path.join(d, name)
        for ext in EXTS:
            fs = sorted(f for f in os.listdir(p) if f.lower().endswith(ext))
            if fs:
                out.append((name, os.path.join(p, fs[0])))
                break
    return out


def evaluate(rigged, odir):
    ej = os.path.join(odir, "eval.json")
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P",
                        os.path.join(HERE, "eval_rig.py"), "--", rigged, ej, os.path.join(odir, "render")],
                       capture_output=True, text=True, errors="replace", timeout=1800)
    if r.returncode or not os.path.isfile(ej):
        tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-6:]
        json.dump({"error": "\n".join(tail)}, open(ej, "w"), indent=1)
        return
    try:
        sheet(os.path.join(odir, "render"), os.path.join(odir, "sheet.png"))
    except Exception as e:  # noqa: BLE001
        print("sheet failed", odir, e)


def rig_autorig(name, src, tool="autorig"):
    odir = os.path.join(OUT, tool, name)
    if os.path.isfile(os.path.join(odir, "eval.json")):
        return
    os.makedirs(odir, exist_ok=True)
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "autorig.py"), src, "-o", odir, "--formats", "fbx",
                        "--no-preview"], capture_output=True, text=True, errors="replace", timeout=3600)
    open(os.path.join(odir, "rig_log.txt"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    fbx = glob.glob(os.path.join(odir, "*_rigged.fbx"))
    if not fbx:
        json.dump({"error": "rigging failed", "rig_time": time.time() - t}, open(os.path.join(odir, "eval.json"), "w"))
        print("  FAIL rig", name)
        return
    rt = time.time() - t
    evaluate(fbx[0], odir)
    e = json.load(open(os.path.join(odir, "eval.json")))
    e["rig_time"] = round(rt, 1)
    for l in r.stdout.splitlines():
        if "quality score" in l:
            e["autorig_score"] = l.split("quality score")[-1].strip(" )")
    json.dump(e, open(os.path.join(odir, "eval.json"), "w"), indent=1)
    print("  done", name, e.get("mean", e.get("error")), flush=True)


def eval_tool(tool, only=None):
    for name in sorted(os.listdir(os.path.join(OUT, tool))):
        if only and name not in only:
            continue
        odir = os.path.join(OUT, tool, name)
        if os.path.isfile(os.path.join(odir, "eval.json")):
            continue
        fs = [f for f in glob.glob(os.path.join(odir, "*")) if f.lower().endswith((".fbx", ".glb"))]
        if fs:
            evaluate(fs[0], odir)
            print("  done", name, json.load(open(os.path.join(odir, "eval.json"))).get("mean"))


def summary(tool):
    res = {}
    for ej in sorted(glob.glob(os.path.join(OUT, tool, "*", "eval.json"))):
        res[os.path.basename(os.path.dirname(ej))] = json.load(open(ej))
    json.dump(res, open(os.path.join(OUT, tool + ".json"), "w"), indent=1)
    ok = [r for r in res.values() if "mean" in r]
    print(f"{tool}: {len(ok)}/{len(res)} evaluated")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("tool", nargs="?")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--src", default="", help="rig the model files of this folder instead (autorig command)")
    a = ap.parse_args()
    only = set(x for x in a.only.split(",") if x)
    if a.cmd == "list":
        for n, p in models():
            print(n, p)
        print(len(models()), "models")
    elif a.cmd == "autorig":
        tool = a.tool or "autorig"
        ms = models() if not a.src else [(os.path.splitext(f)[0], os.path.join(a.src, f))
                                          for f in sorted(os.listdir(a.src)) if f.lower().endswith(EXTS)]
        todo = [(n, p) for n, p in ms if not only or n in only]
        print(len(todo), "models", flush=True)
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda m: rig_autorig(*m, tool=tool), todo))
        summary(tool)
    elif a.cmd == "reeval":  # evaluate again every rig scored by an older eval_rig.py
        t0 = os.path.getmtime(os.path.join(HERE, "eval_rig.py"))
        jobs = []
        for ej in glob.glob(os.path.join(OUT, a.tool, "*", "eval.json")):
            if os.path.getmtime(ej) < t0:
                old = json.load(open(ej))
                if "error" in old and "rig" in old["error"]:
                    continue
                fs = [f for f in glob.glob(os.path.join(os.path.dirname(ej), "*")) if f.lower().endswith((".fbx", ".glb"))]
                if fs:
                    jobs.append((ej, fs[0], {k: old[k] for k in ("rig_time", "autorig_score") if k in old}))
        print(len(jobs), "to evaluate again", flush=True)

        def one(j):
            ej, f, keep = j
            evaluate(f, os.path.dirname(ej))
            e = json.load(open(ej))
            e.update(keep)
            json.dump(e, open(ej, "w"), indent=1)
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(one, jobs))
        summary(a.tool)
    elif a.cmd == "eval":
        eval_tool(a.tool, only)
        summary(a.tool)
