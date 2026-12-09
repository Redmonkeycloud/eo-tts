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
    np.savez(tmp, **arrays)
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(wait)
