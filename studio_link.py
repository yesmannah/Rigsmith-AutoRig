"""How a program inside Actorsmith Studio talks to it. The same file is in Studio and in every program.

Confirm: the program puts its result into Studio's library, and Studio shows it on its left side. Studio, the other
way, tells a program to open a file of the library. On its own, without Studio, a program does neither: active() is
False then.

The library is a folder with "characters" and "motions" in it. Each item is a folder of its own, with its file and an
item.json: {"by": the program, "made": seconds since 1970}. The folder's name is the item's name.
"""
import json
import os
import re
import shutil
import time
import uuid

LIBRARY = "ACTORSMITH_LIBRARY"  # environment: the library's folder
INBOX = "ACTORSMITH_INBOX"  # environment: the folder Studio leaves its messages to this program in


def active() -> bool:
    return bool(os.environ.get(LIBRARY))


def clean_name(name: str) -> str:
    """The name without what Windows does not allow in a file name."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:80] or "untitled"


def free_name(folder: str, name: str) -> str:
    """The name, or 'name 2', 'name 3' ... when it is taken: a confirmed item is never overwritten."""
    name, number = clean_name(name), 1
    free = name
    while os.path.exists(os.path.join(folder, free)):
        number += 1
        free = f"{name} {number}"
    return free


def keep(kind: str, name: str, file: str, by: str) -> str:
    """Copies the file into the library as a new item. kind: "characters" or "motions". Returns the item's name."""
    root = os.environ[LIBRARY]
    folder = os.path.join(root, kind)
    os.makedirs(folder, exist_ok=True)
    half = os.path.join(root, ".new", uuid.uuid4().hex)  # Studio sees the item only when it is whole
    os.makedirs(half)
    try:
        name = free_name(folder, name)
        shutil.copyfile(file, os.path.join(half, name + os.path.splitext(file)[1].lower()))
        with open(os.path.join(half, "item.json"), "w", encoding="utf-8") as handle:
            json.dump({"by": by, "made": time.time()}, handle)
        os.rename(half, os.path.join(folder, name))
    except OSError:
        shutil.rmtree(half, ignore_errors=True)
        raise
    return name


def outside(folder: str) -> str:
    """Where to offer saving: the folder, or the user's Documents when it lies in the library, which is Studio's own."""
    root = os.environ.get(LIBRARY)
    if root and folder:
        path, root = (os.path.normcase(os.path.abspath(p)) for p in (folder, root))
        if path == root or path.startswith(root + os.sep):
            documents = os.path.join(os.path.expanduser("~"), "Documents")
            return documents if os.path.isdir(documents) else os.path.expanduser("~")
    return folder


def send(inbox: str, slot: str, path: str) -> None:
    """Studio: tells the program with this inbox to open a file. slot: "character" or "motion"."""
    os.makedirs(inbox, exist_ok=True)
    name = os.path.join(inbox, f"{time.time_ns():020d}")
    with open(name + ".part", "w", encoding="utf-8") as handle:
        json.dump({"slot": slot, "path": path}, handle)
    os.replace(name + ".part", name + ".json")


def receive() -> "tuple[str, str] | None":
    """The program: (slot, path) of the next file Studio wants opened, or None."""
    inbox = os.environ.get(INBOX)
    if not inbox or not os.path.isdir(inbox):
        return None
    for name in sorted(n for n in os.listdir(inbox) if n.endswith(".json")):
        path = os.path.join(inbox, name)
        try:
            with open(path, encoding="utf-8") as handle:
                message = json.load(handle)
            os.remove(path)
            if os.path.isfile(message["path"]):
                return message["slot"], message["path"]
        except (OSError, ValueError, KeyError):
            continue
    return None
