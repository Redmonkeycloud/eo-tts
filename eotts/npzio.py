"""Checkpoint files that survive interruptions on Windows too.

``np.load`` of an .npz keeps the file open until the NpzFile is closed; on Windows an open file
cannot be replaced, so an atomic ``os.replace`` onto it fails ("access denied"). Checkpoints are
therefore read fully and closed at once (``load_npz``) and replaced with a few retries
(``save_npz_atomic``), which also covers a virus scanner briefly holding the new file.
"""
from __future__ import annotations

import os
import time

import numpy as np


def load_npz(path: str) -> dict:
    """All arrays of an .npz, read into memory; the file is closed on return."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def save_npz_atomic(path: str, retries: int = 20, wait: float = 0.5, **arrays) -> None:
    """Write to <path>.tmp.npz, then replace <path> in one step (retried if the file is held)."""
    tmp = path + ".tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())                   # on disk before it replaces the old file
    _replace(tmp, path, retries, wait)


def _replace(tmp: str, path: str, retries: int = 20, wait: float = 0.5) -> None:
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(wait)


def save_json_atomic(obj, path: str, indent: int = 1) -> None:
    """Write JSON to <path>.tmp, then replace <path> in one step: a power cut leaves the old file
    or the new one, never half a file."""
    import json
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def check_npz(path: str) -> bool:
    """True if every array of the .npz can be read (a file cut short by a power cut cannot)."""
    try:
        load_npz(path)
        return True
    except Exception:
        return False


def quarantine_broken(roots, log=print, only=None) -> list[str]:
    """Move every unreadable .npz / .json under `roots` to <name>.broken, so the step that wrote it
    redoes that piece. only(filename) -> bool limits which files are checked. Returns the moved
    paths."""
    import json
    moved = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for d, _, files in os.walk(root):
            for f in files:
                p = os.path.join(d, f)
                if only is not None and not only(f):
                    continue
                if f.endswith(".tmp.npz") or f.endswith(".json.tmp"):
                    os.remove(p)                       # an unfinished write; the original is intact
                    continue
                ok = True
                if f.endswith(".npz"):
                    ok = check_npz(p)
                elif f.endswith(".json"):
                    try:
                        with open(p, encoding="utf-8") as fh:
                            json.load(fh)
                    except Exception:
                        ok = False
                if not ok:
                    os.replace(p, p + ".broken")
                    moved.append(p)
                    log(f"[check] unreadable, moved aside and to be redone: {p}")
    return moved
