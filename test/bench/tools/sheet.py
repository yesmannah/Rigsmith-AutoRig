"""sheet.py <render dir> <out.png>: put the pose renders of one rig side by side (3 x 2)"""
import sys, os, tkinter as tk

NAMES = ["arms_down", "arms_up", "elbow_curl", "sit", "squat", "torso"]


def sheet(src, out, cols=3):
    r = tk.Tk()
    r.withdraw()
    ims = [tk.PhotoImage(file=os.path.join(src, n + ".png")) for n in NAMES if os.path.isfile(os.path.join(src, n + ".png"))]
    W, H = ims[0].width(), ims[0].height()
    rows = (len(ims) + cols - 1) // cols
    o = tk.PhotoImage(width=W * cols, height=H * rows)
    for i, im in enumerate(ims):
        o.tk.call(o, "copy", im, "-to", (i % cols) * W, (i // cols) * H)
    o.write(out, format="png")
    r.destroy()


if __name__ == "__main__":
    sheet(sys.argv[1], sys.argv[2])
