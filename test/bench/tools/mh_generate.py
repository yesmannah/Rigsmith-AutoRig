"""Generate MakeHuman (hm08, CC0) body meshes with numpy, without Blender.

Data source: base.obj + .target.gz files shipped in the MPFB 2.0.18 extension zip
(extensions.blender.org, data is CC0). The macro-target weighting reproduces
MPFB's TargetService.calculate_target_stack_from_macro_info_dict.

Usage: python -I mh_generate.py <mpfb_data_dir> <models_out_dir> <manifest_json_out>
Output: <models_out_dir>/mh_<name>/mh_<name>.glb (body group only, metres, feet at y=0)
"""
import gzip, json, os, struct, sys
import numpy as np

DATA = sys.argv[1]
OUT = sys.argv[2]
MANIFEST = sys.argv[3]
TGT = os.path.join(DATA, "targets")

with open(os.path.join(TGT, "macrodetails", "macro.json"), encoding="utf8") as f:
    MACRO = json.load(f)["macrotargets"]


# ---------------------------------------------------------------- base mesh
def load_base(path):
    verts, faces = [], []
    group = None
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("g "):
                group = line.split()[1]
            elif line.startswith("f ") and group == "body":
                faces.append([int(p.split("/")[0]) - 1 for p in line.split()[1:]])
    return np.array(verts, np.float64), faces


BASE, BODY_FACES = load_base(os.path.join(DATA, "3dobjs", "base.obj"))
NV = len(BASE)

_cache = {}


def load_target(rel):
    if rel in _cache:
        return _cache[rel]
    p = os.path.join(TGT, rel + ".target.gz")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    idx, d = [], []
    with gzip.open(p, "rt", encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#\"":
                continue
            s = line.split()
            idx.append(int(s[0]))
            d.append([float(s[1]), float(s[2]), float(s[3])])
    r = (np.array(idx, np.int64), np.array(d, np.float64).reshape(-1, 3))
    if len(idx) == 0:
        print("  (empty target)", rel)
    _cache[rel] = r
    return r


# ---------------------------------------------------------------- macro logic (port of MPFB)
def interp(name, value):
    comps = []
    for p in MACRO[name]["parts"]:
        lo, hi = p["lowest"], p["highest"]
        if lo < value < hi:
            pct = (value - lo) / (hi - lo)
            if p["low"]:
                comps.append([p["low"], round(1 - pct, 4)])
            if p["high"]:
                comps.append([p["high"], round(pct, 4)])
    return comps


def macro_stack(m, cutoff=0.01):
    c = {k: interp(k, m[k]) for k in ["gender", "age", "muscle", "weight", "proportions", "height", "cupsize", "firmness"]}
    out = []
    for race, rw in m["race"].items():
        if rw > 0.0001:
            for a in c["age"]:
                for g in c["gender"]:
                    w = rw * g[1] * a[1]
                    if w > cutoff:
                        out.append(["macrodetails/%s-%s-%s" % (race, g[0], a[0]), w])
    for g in c["gender"]:
        for a in c["age"]:
            for mu in c["muscle"]:
                for we in c["weight"]:
                    base = g[1] * a[1] * mu[1] * we[1]
                    nm = "%s-%s-%s-%s" % (g[0], a[0], mu[0], we[0])
                    if base > cutoff:
                        out.append(["macrodetails/universal-" + nm, base])
                    for h in c["height"]:
                        w = base * h[1]
                        if w > cutoff:
                            out.append(["macrodetails/height/%s-%s" % (nm, h[0]), w])
                    for pr in c["proportions"]:
                        w = base * pr[1]
                        if w > cutoff and "-baby-" not in nm:
                            out.append(["macrodetails/proportions/%s-%s" % (nm, pr[0]), w])
                    if g[0] == "female":
                        for cu in c["cupsize"]:
                            for fi in c["firmness"]:
                                w = a[1] * mu[1] * we[1] * cu[1] * fi[1]
                                bn = "breast/%s-%s-%s" % (nm, cu[0], fi[0])
                                if w > cutoff and "averagecup-averagefirmness" not in bn and "-baby-" not in bn:
                                    out.append([bn, w])
    return out


# local modifiers: name -> (folder, stem). value in [-1,1]; <0 uses -decr, >0 uses -incr
def local_stack(mods):
    out = []
    for key, v in mods.items():
        if abs(v) < 1e-6:
            continue
        folder, stem = key.split("/")
        sides = [stem]
        if stem.startswith("lr-"):
            sides = ["l-" + stem[3:], "r-" + stem[3:]]
        for s in sides:
            suf = "incr" if v > 0 else "decr"
            out.append(["%s/%s-%s" % (folder, s, suf), abs(v)])
    return out


def build(macro, mods):
    v = BASE.copy()
    for rel, w in macro_stack(macro) + local_stack(mods):
        idx, d = load_target(rel)
        v[idx] += w * d
    return v


# ---------------------------------------------------------------- GLB writer
def write_glb(path, pos, tris):
    pos = pos.astype(np.float32)
    tris = tris.astype(np.uint32)
    # normals
    n = np.zeros_like(pos, dtype=np.float64)
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n = n.astype(np.float32)
    pb, nb, ib = pos.tobytes(), n.tobytes(), tris.tobytes()
    binbuf = pb + nb + ib
    gl = {
        "asset": {"version": "2.0", "generator": "mh_generate.py (MakeHuman hm08 CC0 data via MPFB 2.0.18)"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": os.path.splitext(os.path.basename(path))[0]}],
        "meshes": [{"name": "body", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": len(binbuf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pb), "target": 34962},
            {"buffer": 0, "byteOffset": len(pb), "byteLength": len(nb), "target": 34962},
            {"buffer": 0, "byteOffset": len(pb) + len(nb), "byteLength": len(ib), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(pos), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": tris.size, "type": "SCALAR"},
        ],
    }
    js = json.dumps(gl, separators=(",", ":")).encode("utf8")
    js += b" " * ((4 - len(js) % 4) % 4)
    binbuf += b"\0" * ((4 - len(binbuf) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(binbuf)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binbuf), 0x004E4942) + binbuf)


# body-only compaction
used = sorted({i for f in BODY_FACES for i in f})
remap = -np.ones(NV, np.int64)
remap[used] = np.arange(len(used))
TRIS = []
for f in BODY_FACES:
    f = [remap[i] for i in f]
    for k in range(1, len(f) - 1):
        TRIS.append([f[0], f[k], f[k + 1]])
TRIS = np.array(TRIS, np.int64)
USED = np.array(used)


# ---------------------------------------------------------------- body definitions
def age_val(years):
    if years <= 11:
        return (years - 1) / 10 * 0.1875
    if years <= 25:
        return 0.1875 + (years - 11) / 14 * 0.3125
    return 0.5 + (years - 25) / 65 * 0.5


RACE = {"asian": 1 / 3, "caucasian": 1 / 3, "african": 1 / 3}


def M(gender, years=25, muscle=0.5, weight=0.5, height=0.5, proportions=0.5, cup=0.5, firm=0.5, race=None):
    return {"gender": gender, "age": age_val(years), "muscle": muscle, "weight": weight,
            "height": height, "proportions": proportions, "cupsize": cup, "firmness": firm,
            "race": race or RACE, "_years": years}


AF = {"african": 1.0, "asian": 0.0, "caucasian": 0.0}
AS = {"african": 0.0, "asian": 1.0, "caucasian": 0.0}
CA = {"african": 0.0, "asian": 0.0, "caucasian": 1.0}

LONG_LEGS = {"legs/upperlegs-height": 1.0, "legs/lowerlegs-height": 1.0}
SHORT_LEGS = {"legs/upperlegs-height": -1.0, "legs/lowerlegs-height": -1.0}
BIG_HEAD = {"head/head-scale-vert": 1.0, "head/head-scale-horiz": 1.0, "head/head-scale-depth": 1.0}
SMALL_HEAD = {"head/head-scale-vert": -1.0, "head/head-scale-horiz": -1.0, "head/head-scale-depth": -1.0}
LONG_ARMS = {"arms/measure-upperarm-length": 1.0, "arms/measure-lowerarm-length": 1.0}
SHORT_ARMS = {"arms/measure-upperarm-length": -1.0, "arms/measure-lowerarm-length": -1.0}

BODIES = [
    ("male_average", M(1.0), {}),
    ("female_average", M(0.0), {}),
    ("androgynous_average", M(0.5), {}),
    ("male_child_9y", M(1.0, 9), {}),
    ("female_child_8y", M(0.0, 8), {}),
    ("male_child_10y_heavy", M(1.0, 10, weight=0.9), {}),
    ("female_child_9y_thin", M(0.0, 9, weight=0.1, muscle=0.3), {}),
    ("male_teen_15y", M(1.0, 15), {}),
    ("female_teen_14y", M(0.0, 14), {}),
    ("male_teen_16y_tall_thin", M(1.0, 16, weight=0.15, height=0.75), {}),
    ("male_elderly_80y", M(1.0, 80), {}),
    ("female_elderly_85y", M(0.0, 85, cup=0.6, firm=0.0), {}),
    ("male_elderly_75y_obese", M(1.0, 75, weight=1.0, muscle=0.3), {}),
    ("female_elderly_80y_thin_short", M(0.0, 80, weight=0.1, height=0.0), {}),
    ("male_very_thin", M(1.0, 30, weight=0.0, muscle=0.2), {}),
    ("female_very_thin", M(0.0, 25, weight=0.0, muscle=0.3, cup=0.2), {}),
    ("male_obese", M(1.0, 40, weight=1.0, muscle=0.5), {}),
    ("female_obese", M(0.0, 40, weight=1.0, muscle=0.4, cup=0.9), {}),
    ("male_obese_short", M(1.0, 50, weight=1.0, muscle=0.2, height=0.0), {}),
    ("male_very_muscular", M(1.0, 28, muscle=1.0, weight=0.7), {}),
    ("female_very_muscular", M(0.0, 28, muscle=1.0, weight=0.6, cup=0.3), {}),
    ("male_bodybuilder_heavy", M(1.0, 30, muscle=1.0, weight=1.0), {"torso/torso-vshape": 1.0}),
    ("male_muscular_lean", M(1.0, 25, muscle=1.0, weight=0.2), {}),
    ("male_very_tall", M(1.0, 30, height=0.8), {}),
    ("female_very_tall", M(0.0, 30, height=0.85), {}),
    ("male_very_short", M(1.0, 30, height=0.0), {}),
    ("female_very_short", M(0.0, 30, height=0.0), {}),
    ("male_long_legs", M(1.0, 25), LONG_LEGS),
    ("female_long_legs", M(0.0, 25, height=0.8), LONG_LEGS),
    ("male_short_legs", M(1.0, 35, weight=0.6), SHORT_LEGS),
    ("female_short_legs_heavy", M(0.0, 45, weight=0.85), SHORT_LEGS),
    ("male_big_head", M(1.0, 25), BIG_HEAD),
    ("female_big_head_short", M(0.0, 20, height=0.0), dict(BIG_HEAD, **SHORT_LEGS)),
    ("male_small_head_extreme_tall", M(1.0, 25, height=1.0), SMALL_HEAD),
    ("male_long_arms_thin", M(1.0, 25, weight=0.1), LONG_ARMS),
    ("female_short_arms", M(0.0, 30), SHORT_ARMS),
    ("male_uncommon_proportions", M(1.0, 30, proportions=0.0), {}),
    ("female_ideal_proportions", M(0.0, 25, proportions=1.0, cup=0.7), {}),
    ("male_african_tall_muscular", M(1.0, 27, muscle=0.85, height=0.75, race=AF), {}),
    ("female_asian_petite", M(0.0, 24, weight=0.3, height=0.15, race=AS, cup=0.35), {}),
    ("male_caucasian_middleaged_heavy", M(1.0, 55, weight=0.8, muscle=0.4, race=CA), {"stomach/stomach-pregnant": 0.4}),
    ("female_curvy_wide_hips", M(0.0, 30, weight=0.7, cup=0.8), {"torso/measure-hips-circ": 1.0, "hip/hip-scale-horiz": 0.8}),
    ("male_broad_shoulders_long_torso", M(1.0, 30, muscle=0.7), {"torso/measure-shoulder-dist": 1.0, "torso/torso-scale-vert": 0.8}),
    ("female_teen_16y_tall_long_legs_thin", M(0.0, 16, weight=0.15, height=0.9), LONG_LEGS),
]

os.makedirs(OUT, exist_ok=True)
manifest = []
for name, macro, mods in BODIES:
    # sanity: target files exist (hip/stomach names etc.)
    v = build(macro, mods)[USED] * 0.1  # decimetres -> metres
    v[:, 1] -= v[:, 1].min()
    v[:, 0] -= (v[:, 0].max() + v[:, 0].min()) / 2
    v[:, 2] -= (v[:, 2].max() + v[:, 2].min()) / 2
    d = os.path.join(OUT, "mh_" + name)
    os.makedirs(d, exist_ok=True)
    fp = os.path.join(d, "mh_" + name + ".glb")
    write_glb(fp, v, TRIS)
    notes = "gender=%.2f age=%dy(%.3f) muscle=%.2f weight=%.2f height=%.2f proportions=%.2f cup=%.2f firm=%.2f race=%s" % (
        macro["gender"], macro["_years"], macro["age"], macro["muscle"], macro["weight"], macro["height"],
        macro["proportions"], macro["cupsize"], macro["firmness"],
        "mixed" if macro["race"] is RACE else max(macro["race"], key=macro["race"].get))
    if mods:
        notes += "; " + " ".join("%s=%+.2f" % (k.split("/")[1], x) for k, x in mods.items())
    manifest.append({"name": "mh_" + name, "file": fp, "notes": notes, "gen_height": float(v[:, 1].max()),
                     "gen_vertices": int(len(v))})
    print("%-40s h=%.3f  v=%d" % (name, v[:, 1].max(), len(v)))

with open(MANIFEST, "w", encoding="utf8") as f:
    json.dump(manifest, f, indent=1)
