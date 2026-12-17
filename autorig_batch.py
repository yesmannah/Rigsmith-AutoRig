"""
Rigsmith AutoRig batch window: rigs a list of models one after another with the current settings
(automatic joints, no editing) and shows each one's progress and quality score.
"""
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from autorig_engine import MODEL_EXTS, STAGE_KO, build_cmd, rig_args, run_job

_open = {"win": None}


def open_batch(ui):
    if _open["win"] is not None:
        try:
            _open["win"].lift()
            return
        except tk.TclError:
            pass
    C, px = ui["C"], ui["px"]
    F, FB, FS = ui["F"], ui["FB"], ui["FS"]
    st = ui["st"]
    win = ui["popup"]("Batch Rigging", 860, 560)
    _open["win"] = win
    items = []  # dicts: path, status, score, out
    q = queue.Queue()
    job = {"running": False, "procs": [], "stop": False}

    top = tk.Frame(win, bg=C["panel2"])
    top.pack(fill="x")
    for txt, fn, tip in (("＋ Add Files…", lambda: add_files(), "Add model files to the list."),
                         ("＋ Add Folder…", lambda: add_folder(), "Add every model file in a folder."),
                         ("− Remove", lambda: remove(), "Remove the selected rows."),
                         ("Clear", lambda: clear(), "Empty the list.")):
        b = ui["button"](top, txt, fn, "ghost")
        b.pack(side="left", padx=(px(6), 0), pady=px(6))
        ui["tooltip"](b, tip)

    # table
    mid = tk.Frame(win, bg=C["bg"])  # packed after the bottom bars, so they always keep their room
    sty = ttk.Style(win)
    sty.configure("Batch.Treeview", background="#121212", fieldbackground="#121212", foreground=C["text"],
                  rowheight=px(22), borderwidth=0, font=F)
    sty.configure("Batch.Treeview.Heading", background=C["header"], foreground=C["bright"], font=FB, relief="flat")
    sty.map("Batch.Treeview", background=[("selected", C["accent"])], foreground=[("selected", "#ffffff")])
    cols = ("model", "status", "score", "time")
    tv = ttk.Treeview(mid, columns=cols, show="headings", style="Batch.Treeview", selectmode="extended", height=8)
    for c, w, t in (("model", 420, "Model"), ("status", 220, "Status"), ("score", 70, "Score"), ("time", 70, "Time")):
        tv.heading(c, text=t)
        tv.column(c, width=px(w), anchor="w" if c in ("model", "status") else "center")
    sb = ttk.Scrollbar(mid, orient="vertical", command=tv.yview, style="UE.Vertical.TScrollbar")
    tv.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    tv.pack(fill="both", expand=True)
    tv.tag_configure("ok", foreground=C["ok"])
    tv.tag_configure("warn", foreground=C["warn"])
    tv.tag_configure("err", foreground=C["err"])
    tv.tag_configure("run", foreground=C["stage"])

    # output folder
    bot = tk.Frame(win, bg=C["panel2"])
    bot.pack(fill="x", side="bottom")
    row = tk.Frame(win, bg=C["bg"])
    row.pack(fill="x", side="bottom", padx=px(10), pady=(0, px(8)))
    tk.Label(row, text="Output folder", bg=C["bg"], fg=C["text"], font=F).pack(side="left")
    v_out = tk.StringVar(value=st.get("batch_out") or ui["outdir"] or "")
    tk.Entry(row, textvariable=v_out, bg=C["input"], fg=C["text"], relief="flat", bd=0, font=F, highlightthickness=1,
             highlightbackground=C["border"], highlightcolor=C["accent"], insertbackground=C["text"]).pack(
        side="left", fill="x", expand=True, padx=px(8), ipady=px(3))
    ui["button"](row, "…", lambda: v_out.set(filedialog.askdirectory(parent=win, title="Output folder") or v_out.get()),
                 "small").pack(side="left")
    tk.Label(win, text="Empty: a 'rigged' folder next to each model.  Uses the settings of the main window "
                       "(skinning, fingers, extra bones, animations, formats, target engine).",
             bg=C["bg"], fg=C["dim"], font=FS).pack(side="bottom", anchor="w", padx=px(10))
    mid.pack(fill="both", expand=True, padx=px(6), pady=px(6))
    summary = tk.Label(bot, text="", bg=C["panel2"], fg=C["text"], font=FS)
    summary.pack(side="left", padx=px(12))
    b_start = ui["button"](bot, "▶  Start", lambda: start(), "primary")
    b_start.pack(side="right", padx=(px(6), px(12)), pady=px(8))
    b_stop = ui["button"](bot, "■  Stop", lambda: stop(), "normal")
    b_stop.pack(side="right", pady=px(8))
    b_open = ui["button"](bot, "▤  Open Folder", lambda: open_folder(), "ghost")
    b_open.pack(side="right", padx=px(6), pady=px(8))

    def refresh():
        tv.delete(*tv.get_children())
        for i, it in enumerate(items):
            tag = {"done": "ok", "warn": "warn", "failed": "err", "running": "run"}.get(it["state"], "")
            tv.insert("", "end", iid=str(i), values=(it["path"], it["status"], it.get("score") or "",
                                                     it.get("time") or ""), tags=(tag,))
        n_ok = sum(1 for it in items if it["state"] in ("done", "warn"))
        n_bad = sum(1 for it in items if it["state"] == "failed")
        summary.configure(text=f"{len(items)} model(s)  ·  {n_ok} done  ·  {n_bad} failed")
        b_start.set_enabled(not job["running"] and any(it["state"] == "waiting" for it in items))
        b_stop.set_enabled(job["running"])

    def add(paths):
        have = {it["path"] for it in items}
        for p in paths:
            p = os.path.abspath(p)
            if p.lower().endswith(MODEL_EXTS) and p not in have:
                items.append(dict(path=p, state="waiting", status="waiting"))
                have.add(p)
        refresh()

    def add_files():
        add(filedialog.askopenfilenames(parent=win, title="Models to rig", filetypes=[
            ("3D models", " ".join("*" + e for e in MODEL_EXTS)), ("All files", "*.*")]))

    def add_folder():
        d = filedialog.askdirectory(parent=win, title="Folder with models")
        if d:
            add([os.path.join(d, f) for f in sorted(os.listdir(d))])

    def remove():
        if job["running"]:
            return
        for i in sorted((int(x) for x in tv.selection()), reverse=True):
            del items[i]
        refresh()

    def clear():
        if not job["running"]:
            items.clear()
            refresh()

    def out_of(path):
        o = v_out.get().strip()
        return o or os.path.join(os.path.dirname(path), "rigged")

    def open_folder():
        o = v_out.get().strip() or (out_of(items[0]["path"]) if items else "")
        if o and os.path.isdir(o):
            os.startfile(o) if os.name == "nt" else None

    def start():
        b = ui["check_blender"]()
        if not b or job["running"]:
            return
        s = ui["settings"]()
        fm = [k for k in ("fbx", "glb", "blend") if s[k]] or ["fbx"]
        st["batch_out"] = v_out.get().strip()
        ui["save_settings"]()
        todo = [i for i, it in enumerate(items) if it["state"] == "waiting"]
        job.update(running=True, stop=False, procs=[])
        refresh()

        def work():
            for i in todo:
                if job["stop"]:
                    break
                it = items[i]
                out = out_of(it["path"])
                os.makedirs(out, exist_ok=True)
                args = rig_args(it["path"], out, fm, s["skin"], s["res"], s["orient"], s["symmetry"], s["anim"],
                                s["preview"], s["fingers"], s["clips"], s["extras"], s["preset"], s["in_place"])
                q.put(("state", i, "running", "starting…", None))
                t0 = time.time()

                def line(ln, i=i):
                    if ln.startswith("@@STAGE"):
                        parts = ln.split()
                        q.put(("state", i, "running", f"[{parts[1]}] {STAGE_KO.get(parts[2], parts[2])}", None))
                job["procs"].clear()
                ok, done, err = run_job(build_cmd(b, args), line, job["procs"])
                dt = f"{time.time() - t0:.0f}s"
                if ok:
                    sc = done.get("score")
                    w = done.get("warnings") or []
                    q.put(("state", i, "warn" if w or (sc or 0) < 80 else "done",
                           ("check: " + w[0]) if w else "done", (sc, dt)))
                else:
                    q.put(("state", i, "failed" if not job["stop"] else "waiting",
                           ("failed: " + str(err)) if not job["stop"] else "waiting (stopped)", (None, dt)))
            q.put(("end",))
        threading.Thread(target=work, daemon=True).start()

    def stop():
        job["stop"] = True
        for p in job["procs"]:
            try:
                p.kill()
            except Exception:
                pass

    def poll():
        try:
            while True:
                m = q.get_nowait()
                if m[0] == "end":
                    job["running"] = False
                    ui["log"]("Batch finished: " + summary.cget("text"), "ok")
                else:
                    _, i, state_, status, extra = m
                    items[i].update(state=state_, status=status)
                    if extra:
                        items[i]["score"], items[i]["time"] = extra
                refresh()
        except queue.Empty:
            pass
        try:
            win.after(200, poll)
        except tk.TclError:
            pass

    def close():
        if job["running"] and not messagebox.askyesno("Batch", "Rigging is still running. Stop it and close?", parent=win):
            return
        stop()
        _open["win"] = None
        win.destroy()
    win.protocol("WM_DELETE_WINDOW", close)
    try:  # drop files on the window
        from tkinterdnd2 import DND_FILES
        win.drop_target_register(DND_FILES)

        def drop(e):
            paths = []
            for f in win.tk.splitlist(e.data):
                paths += [os.path.join(f, x) for x in sorted(os.listdir(f))] if os.path.isdir(f) else [f]
            add(paths)
            return e.action
        win.dnd_bind("<<Drop>>", drop)
    except Exception:
        pass
    refresh()
    poll()
