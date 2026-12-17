"""Downloads the free test characters listed in sources.json into test/free/models/<name>/.

The models belong to their authors (three.js examples, Khronos glTF samples, Babylon.js assets, VRM samples) and are
not stored in this repository; fetch them from the original places with:
    python test/free/fetch_models.py            (all)
    python test/free/fetch_models.py xbot kira  (some)
Files that are already there are skipped.
"""
import json
import os
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")


def main(names):
    with open(os.path.join(HERE, "sources.json"), encoding="utf-8") as f:
        src = json.load(f)
    for name in names or sorted(src):
        if name not in src:
            print(f"unknown model: {name}")
            continue
        d = os.path.join(MODELS, name)
        os.makedirs(d, exist_ok=True)
        for url in src[name]["files"]:
            fname = urllib.parse.unquote(url.rsplit("/", 1)[1])
            if fname.lower().endswith(".vrm"):  # a VRM is a glTF binary: saved as .glb so Blender imports it
                fname = fname[:-4] + ".glb"
            dst = os.path.join(d, fname)
            if os.path.isfile(dst):
                continue
            print(f"{name}: {url}")
            urllib.request.urlretrieve(url, dst)
    print("done")


if __name__ == "__main__":
    main(sys.argv[1:])
