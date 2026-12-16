"""Batch validation on free characters: python run_all.py [name ...]  ->  out/<name>/ , results.json"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import autorig  # noqa: E402

MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, os.environ.get("AUTORIG_OUT", "out"))
EXTS = (".glb", ".gltf", ".fbx", ".dae", ".obj")


def model_file(name):
    d = os.path.join(MODELS, name)
    for ext in EXTS:
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(ext):
                return os.path.join(d, f)
    return None


def run(name, blender):
    f = model_file(name)
    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    lines = []
    t0 = time.time()
    args = autorig.rig_args(f, out, ["fbx"], "voxel", int(os.environ.get("AUTORIG_RES", "128")), True, True, False, True, True)
    ok, done, err = autorig.run_job(autorig.build_cmd(blender, args), lines.append)
    open(os.path.join(out, "log.txt"), "w", encoding="utf-8").write("\n".join(lines))
    r = {"name": name, "file": os.path.basename(f), "ok": ok, "err": err, "sec": round(time.time() - t0, 1)}
    if done:
        r.update({k: done.get(k) for k in ("score", "preview", "fingers", "bones", "verts", "report")})
    print(f"{name:18s} ok={ok} score={r.get('score')} {r['sec']}s {err or ''}", flush=True)
    return r


def main():
    blender = autorig.find_blender()
    names = sys.argv[1:] or sorted(os.listdir(MODELS))
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda n: run(n, blender), names))
    path = os.path.join(HERE, os.environ.get("AUTORIG_RESULTS", "results.json"))
    old = {}
    if os.path.isfile(path) and sys.argv[1:]:
        old = {r["name"]: r for r in json.load(open(path, encoding="utf-8"))}
    for r in res:
        old[r["name"]] = r
    json.dump(sorted(old.values(), key=lambda r: r["name"]), open(path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

