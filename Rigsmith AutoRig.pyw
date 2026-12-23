"""Starts Rigsmith AutoRig (opens only the program window, no console). Double-click it or use the 'Rigsmith AutoRig' shortcut."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
models = [os.path.abspath(a) for a in sys.argv[1:] if not a.startswith("-")]  # a model to open, if any
os.chdir(HERE)

import autorig  # noqa: E402

autorig.gui(autorun="--autorun" in sys.argv[1:], model=models[0] if models else None)
