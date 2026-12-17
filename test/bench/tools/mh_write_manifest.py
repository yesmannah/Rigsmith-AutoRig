import csv, json, sys, os
gen = json.load(open(sys.argv[1], encoding="utf8")); ver = {r["name"]: r for r in json.load(open(sys.argv[2], encoding="utf8"))}
url = "https://extensions.blender.org/add-ons/mpfb/ (add-on-mpfb-v2.0.18.zip: data/3dobjs/base.obj + data/targets)"
root = os.path.dirname(os.path.abspath(sys.argv[3]))
with open(sys.argv[3], "w", newline="", encoding="utf8") as f:
    w = csv.writer(f); w.writerow(["name","source","source_url","license","file","vertices","height","had_rig","notes"])
    for g in gen:
        v = ver[g["name"]]; assert v["ok"] and v["meshes"] == 1
        w.writerow([g["name"], "MakeHuman hm08 base mesh + targets (via MPFB 2.0.18), numpy morph", url, "CC0-1.0",
                    os.path.relpath(g["file"], root).replace("\\", "/"), v["vertices"], v["height"], v["had_rig"],
                    g["notes"] + "; body group only (helpers/joints/eyes removed), A-pose, metres, feet at y=0"])
