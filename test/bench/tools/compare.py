"""compare.py <toolA> <toolB> [more tools]: compare the evaluated rigs of several tools.

Writes test/bench/out/compare.md (metric tables, per-model winners) and a blind review page
test/bench/out/blind/index.html, where each model shows the pose sheets of the tools as "A" / "B" / ... in a
random order; the answer key is test/bench/out/blind/key.json (open it only after rating).
"""
import os, sys, json, random, shutil, html

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
METRICS = ("torn", "stretch", "collapse", "leak", "follow")
# not a full body (a head-and-shoulders bust): neither tool can pose arms or legs on it
EXCLUDE = {"alien"}
LABEL = {"torn": "torn area %", "stretch": "stretched edges %", "collapse": "collapse %", "leak": "leak %", "follow": "follow err %H"}


def load(tool):
    res = {}
    d = os.path.join(OUT, tool)
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        ej = os.path.join(d, name, "eval.json")
        if os.path.isfile(ej):
            res[name] = json.load(open(ej))
    return res


def badness(e):
    """one number per rig, lower is better: torn surface area + collapsed triangles + bleeding + loose hands/feet"""
    m = e["mean"]
    return m["torn"] + m["collapse"] + 0.2 * m["leak"] + 2.0 * (m["follow"] or 0) + 0.5 * e["unweighted"]


def main(tools):
    R = {t: load(t) for t in tools}
    names = sorted(set.intersection(*[set(r) for r in R.values()]) - EXCLUDE)
    lines = [f"# Rig comparison: {' vs '.join(tools)}", "", f"Models rigged by every tool: {len(names)}", ""]
    fails = {t: [n for n in names if "mean" not in R[t][n]] for t in tools}
    for t in tools:
        lines.append(f"- **{t}** failed on {len(fails[t])}: {', '.join(fails[t]) or '-'}")
    both = [n for n in names if all("mean" in R[t][n] for t in tools)]
    lines += ["", f"## Averages over the {len(both)} models every tool rigged", "",
              "| tool | " + " | ".join(LABEL[m] for m in METRICS) + " | unweighted % | badness |",
              "|---|" + "---|" * (len(METRICS) + 2)]
    for t in tools:
        vals = [sum((R[t][n]["mean"][m] or 0) for n in both) / max(len(both), 1) for m in METRICS]
        uw = sum(R[t][n]["unweighted"] for n in both) / max(len(both), 1)
        bd = sum(badness(R[t][n]) for n in both) / max(len(both), 1)
        lines.append(f"| {t} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {uw:.2f} | {bd:.2f} |")
    wins = {t: 0 for t in tools}
    lines += ["", "## Per model (badness, lower is better; per-pose stretch in eval.json)", "",
              "| model | " + " | ".join(tools) + " | better |", "|---|" + "---|" * (len(tools) + 1)]
    for n in both:
        b = {t: badness(R[t][n]) for t in tools}
        best = min(b, key=b.get)
        close = sorted(b.values())[1] - b[best] < 0.15 * max(b[best], 0.5) if len(tools) > 1 else False
        if not close:
            wins[best] += 1
        lines.append(f"| {n} | " + " | ".join(f"{b[t]:.2f}" for t in tools) + f" | {'~ tie' if close else best} |")
    lines += ["", "Wins (clear margin): " + ", ".join(f"{t} {w}" for t, w in wins.items()), ""]
    # by pose
    lines += ["## Torn area % by pose (mean)", "", "| pose | " + " | ".join(tools) + " |", "|---|" + "---|" * len(tools)]
    for p in (list(R[tools[0]][both[0]]["poses"]) if both else []):
        lines.append(f"| {p} | " + " | ".join(
            f"{sum(R[t][n]['poses'][p]['torn'] for n in both) / len(both):.2f}" for t in tools) + " |")
    lines += ["", "## Stretched edges % by pose (mean)", "", "| pose | " + " | ".join(tools) + " |", "|---|" + "---|" * len(tools)]
    poses = list(R[tools[0]][both[0]]["poses"]) if both else []
    for p in poses:
        lines.append(f"| {p} | " + " | ".join(
            f"{sum(R[t][n]['poses'][p]['stretch'] for n in both) / len(both):.2f}" for t in tools) + " |")
    open(os.path.join(OUT, "compare.md"), "w", encoding="utf-8").write("\n".join(lines))

    # blind page
    bd = os.path.join(OUT, "blind")
    os.makedirs(bd, exist_ok=True)
    rnd = random.Random(7)
    key, rows = {}, []
    for n in both:
        order = tools[:]
        rnd.shuffle(order)
        key[n] = {chr(65 + i): t for i, t in enumerate(order)}
        cells = []
        for i, t in enumerate(order):
            src = os.path.join(OUT, t, n, "sheet.png")
            if not os.path.isfile(src):
                continue
            dst = f"{n}_{chr(65 + i)}.png"
            shutil.copyfile(src, os.path.join(bd, dst))
            cells.append(f'<figure><figcaption>{chr(65 + i)}</figcaption><img src="{dst}"></figure>')
        opts = "".join(f'<label><input type="radio" name="{html.escape(n)}" value="{c}">{c}</label>'
                       for c in [chr(65 + i) for i in range(len(order))] + ["same"])
        rows.append(f'<section><h2>{html.escape(n)}</h2><div class="row">{"".join(cells)}</div>'
                    f'<div class="vote">Better: {opts}</div></section>')
    json.dump(key, open(os.path.join(bd, "key.json"), "w"), indent=1)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Blind rig review</title><style>
body{{font:14px system-ui;background:#1d1d1f;color:#eee;margin:20px}} h2{{font-size:16px;margin:24px 0 6px}}
.row{{display:flex;gap:10px;flex-wrap:wrap}} figure{{margin:0}} figcaption{{font-weight:bold;font-size:18px}}
img{{width:640px;border:1px solid #444}} .vote label{{margin-right:14px}} #res{{white-space:pre;background:#000;padding:8px}}
</style></head><body><h1>Blind rig review ({len(both)} models)</h1>
<p>Each model was rigged by different tools, shown as A / B in random order. Look at the elbows, armpits, knees, hips and
twisting torso, pick the better one, then press Export and send the text. The answer key is in key.json.</p>
{''.join(rows)}<p><button onclick="ex()">Export answers</button></p><div id="res"></div>
<script>function ex(){{const r={{}};document.querySelectorAll('input:checked').forEach(i=>r[i.name]=i.value);
document.getElementById('res').textContent=JSON.stringify(r);}}</script></body></html>"""
    open(os.path.join(bd, "index.html"), "w", encoding="utf-8").write(page)
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
