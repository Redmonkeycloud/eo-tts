"""Study 3, part B: zero-order search over the initial noise (Ma et al., CVPR 2025), protocol v3 amendment 1.

Per tile, with the 100-step Euler ODE sampler of Study 2 (deterministic given the noise):

    iteration 0   the Study 2 samples 0-3 (Best-of-4); the best by the verifier is the pivot
    iteration i   4 neighbours of the pivot, x_ij = sqrt(1 - lam^2) * pivot + lam * eps_ij,
    (i = 1..3)    eps_ij ~ N(0, I) seeded by ("zo", split, hf_idx, i, j); each is denoised and
                  scored; the best of {pivot, neighbours} becomes the new pivot

After iteration i the search has used 4 (i + 1) samples, 400 (i + 1) NFE: 400, 800, 1,200 and
1,600 NFE, the budgets of Best-of-4, 8, 12 and 16. The selected sample at a budget is the pivot.
The neighbour keeps the N(0, I) marginal the sampler expects for any lam in (0, 1); lam = 1 is an
independent draw (random search), lam -> 0 stays at the pivot. eps does not depend on lam, so
every lam sees the same random numbers.

Sample index of a tile: k = 0..15 are the Study 2 samples; the neighbour j of iteration i is
k = 16 + 4 (i - 1) + j (k = 16..27). Images: <run>/samples/<stem>/kNN.png, as Study 2.

State (<run>/zo_state.npz, written atomically after each step): `scores` (T, 28) verifier scores,
NaN where not computed; `pivot` (T, 4) the pivot after iterations 0..3, -1 where not reached.
The noise of any sample is rebuilt from the pivot history, so no noise is stored.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

N_BASE = 4          # iteration 0: Study 2 samples 0..3
N_NEIGHBOURS = 4
N_ITERS = 3
N_TOTAL = 16 + N_ITERS * N_NEIGHBOURS    # columns of the state arrays


def zo_k(i: int, j: int) -> int:
    return 16 + N_NEIGHBOURS * (i - 1) + j


def zo_ij(k: int) -> tuple[int, int]:
    return 1 + (k - 16) // N_NEIGHBOURS, (k - 16) % N_NEIGHBOURS


def eps_seed(split: str, hf_idx: int, i: int, j: int) -> int:
    h = hashlib.sha256(f"zo:{split}:{int(hf_idx)}:{int(i)}:{int(j)}".encode()).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def mix(pivot, eps, lam: float):
    """Neighbour of a pivot noise: keeps N(0, I) when pivot and eps are independent N(0, I)."""
    return (1.0 - lam * lam) ** 0.5 * pivot + lam * eps


class NoiseBook:
    """Rebuilds the initial noise of any sample of a tile from seeds and the pivot history.

    randn(shape, seed) -> tensor; base_seed(split, hf_idx, k) -> seed of Study 2 sample k.
    """

    def __init__(self, randn, base_seed, split: str, lam: float, shape):
        self.randn, self.base_seed, self.split, self.lam, self.shape = randn, base_seed, split, lam, shape

    def noise(self, hf_idx: int, k: int, pivot_hist):
        """Noise of sample k; pivot_hist[i] = pivot after iteration i (needed for k >= 16)."""
        if k < 16:
            return self.randn(self.shape, self.base_seed(self.split, hf_idx, k))
        i, j = zo_ij(k)
        parent = self.noise(hf_idx, int(pivot_hist[i - 1]), pivot_hist)
        return mix(parent, self.randn(self.shape, eps_seed(self.split, hf_idx, i, j)), self.lam)


def update_pivot(scores_row: np.ndarray, prev_pivot: int, i: int) -> int:
    """Best of {previous pivot, the neighbours of iteration i}; ties keep the earlier sample."""
    cands = [prev_pivot] + [zo_k(i, j) for j in range(N_NEIGHBOURS)]
    vals = [scores_row[c] for c in cands]
    if any(np.isnan(v) for v in vals):
        raise ValueError("unscored candidate")
    return cands[int(np.argmax(vals))]


def init_state(base_scores: np.ndarray) -> dict:
    """base_scores: (T, >=4) verifier scores of Study 2 samples 0..3."""
    T = base_scores.shape[0]
    scores = np.full((T, N_TOTAL), np.nan)
    scores[:, :N_BASE] = base_scores[:, :N_BASE]
    pivot = np.full((T, N_ITERS + 1), -1, np.int64)
    pivot[:, 0] = np.argmax(base_scores[:, :N_BASE], axis=1)        # = Best-of-4 (first maximum)
    return {"scores": scores, "pivot": pivot}


def run_search(state: dict, tiles: list, split: str, lam: float, *, render, score, save_state,
               image_path, log=print, max_iters: int | None = None) -> dict:
    """Run iterations 1..3, resuming from `state`; with max_iters, at most that many unfinished
    iterations in this call (the runner starts a fresh process per iteration).

    render(tasks) generates the images of tasks [(tile_index, k, pivot_hist)] that are not on
    disk (it builds the noise with a NoiseBook); score(tile_indices, ks) -> (len, len(ks)) verifier
    scores of existing images, one tile at a time; save_state(state) writes it atomically.
    """
    T = len(tiles)
    done_here = 0
    for i in range(1, N_ITERS + 1):
        if (state["pivot"][:, i] >= 0).all():
            continue
        if max_iters is not None and done_here >= max_iters:
            break
        done_here += 1
        ks = [zo_k(i, j) for j in range(N_NEIGHBOURS)]
        todo = [(t, k, state["pivot"][t].copy()) for t in range(T) for k in ks if not os.path.exists(image_path(t, k))]
        log(f"[zo] lam {lam}: iteration {i}: {len(todo)} images to generate")
        if todo:
            render(todo)
        need = [t for t in range(T) if np.isnan(state["scores"][t, ks]).any()]
        log(f"[zo] lam {lam}: iteration {i}: scoring {len(need)} tiles")
        if need:
            score(need, ks, state)                    # fills state["scores"] and saves as it goes
        for t in range(T):
            state["pivot"][t, i] = update_pivot(state["scores"][t], int(state["pivot"][t, i - 1]), i)
        save_state(state)
        moved = float((state["pivot"][:, i] != state["pivot"][:, i - 1]).mean())
        log(f"[zo] lam {lam}: iteration {i} done; pivot moved on {100 * moved:.1f} % of tiles")
    return state


def reuse_rows(state: dict, tiles: list, src_state: dict, src_tiles: list, copy_images) -> dict:
    """Take finished trajectories of the same tiles from another run (R2000 -> RFULL).

    The noise of a tile depends only on (split, hf_idx, k) and its pivot history, so a tile whose
    four base scores are identical in both runs has exactly the same search in both. Such tiles
    are copied (state row and images, by copy_images(t, s)); any other tile is searched anew.
    Both runs must have the same split and lam (checked by the caller).
    """
    pos = {int(t["hf_idx"]): i for i, t in enumerate(src_tiles)}
    stats = {"same_tile": 0, "copied": 0, "base_scores_differ": 0, "source_unfinished": 0, "already_done": 0}
    for t, tile in enumerate(tiles):
        s = pos.get(int(tile["hf_idx"]))
        if s is None:
            continue
        stats["same_tile"] += 1
        if (state["pivot"][t] >= 0).all():
            stats["already_done"] += 1
            continue
        if not np.array_equal(state["scores"][t, :N_BASE], src_state["scores"][s, :N_BASE]):
            stats["base_scores_differ"] += 1
            continue
        if (src_state["pivot"][s] < 0).any():
            stats["source_unfinished"] += 1
            continue
        copy_images(t, s)
        state["scores"][t] = src_state["scores"][s]
        state["pivot"][t] = src_state["pivot"][s]
        stats["copied"] += 1
    return stats


def finished(state: dict) -> bool:
    return bool((state["pivot"] >= 0).all())


def selected_score(state: dict, i: int) -> np.ndarray:
    """Verifier score of the pivot after iteration i (budget 4 (i + 1)), per tile."""
    p = state["pivot"][:, i]
    return state["scores"][np.arange(len(p)), p]


def selections(state: dict) -> dict:
    """Selected sample index per tile at each budget: {"zo/4": ..., "zo/8", "zo/12", "zo/16"}."""
    return {f"zo/{N_BASE * (i + 1)}": state["pivot"][:, i].astype(int) for i in range(N_ITERS + 1)}
