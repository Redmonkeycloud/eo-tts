"""Protocol v3, amendment 1: the tuning tiles (STUNE) and the choice of lambda.

STUNE: positions 500..699 of the seed-0 permutation of the Git-Spatial rows. S500 is positions
0..499 of the same permutation (checked here), and RFULL/R2000 are Git-Rand, so STUNE shares no
tile with any evaluation set.

Choice of lambda: the grid value whose zero-order search reaches the highest mean V3 score of the
selected sample at 1,600 NFE (budget 16) on STUNE; a tie goes to the smaller lambda. Only V3
scores, the search objective, are used: no evaluator and no FID is computed on STUNE.
"""
from __future__ import annotations

import json
import os

import numpy as np

from eotts.data.subsets import PERMUTATION_SEED, permutation
from eotts.stats.bootstrap import paired_mean_diff, tile_weights
from eotts.zo.search import N_ITERS, N_BASE, selected_score

LAMBDAS = (0.2, 0.4, 0.6, 0.8)
STUNE_RANGE = (500, 700)


def write_stune_list(split_dir: str, s500_list: str, out_path: str) -> str:
    rows = json.load(open(os.path.join(split_dir, "metadata.json"), encoding="utf-8"))
    perm = permutation(len(rows), PERMUTATION_SEED)
    s500 = json.load(open(s500_list, encoding="utf-8"))
    head = [rows[i]["img_name"] for i in perm[:500]]
    if head != [t["img_name"] for t in s500["tiles"]]:
        raise ValueError("S500 is not positions 0..499 of the seed-0 permutation: STUNE would not be disjoint")
    a, b = STUNE_RANGE
    tiles = [{"img_name": rows[i]["img_name"], "hf_idx": int(rows[i]["hf_idx"])} for i in perm[a:b]]
    if {t["img_name"] for t in tiles} & set(head):
        raise ValueError("STUNE overlaps S500")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"seed": PERMUTATION_SEED, "n": len(tiles), "split_rows": len(rows), "positions": [a, b],
               "purpose": "lambda tuning of the zero-order search (protocol v3, amendment 1); disjoint from S500",
               "tiles": tiles}, open(out_path, "w", encoding="utf-8"), indent=1)
    return out_path


def choose_lambda(states: dict) -> dict:
    """states: lam -> finished search state on STUNE. Returns the summary and the chosen lambda."""
    lams = sorted(states)
    T = len(states[lams[0]]["pivot"])
    W = tile_weights(T, 10_000, 12345).astype(np.float64)
    per = {}
    for lam in lams:
        st = states[lam]
        if (st["pivot"] < 0).any():
            raise ValueError(f"lambda {lam}: search not finished")
        per[lam] = {f"budget_{N_BASE * (i + 1)}": float(selected_score(st, i).mean()) for i in range(N_ITERS + 1)}
        per[lam]["pivot_moved_share"] = [float((st["pivot"][:, i] != st["pivot"][:, i - 1]).mean())
                                         for i in range(1, N_ITERS + 1)]
        per[lam]["final_pivot_is_neighbour"] = float((st["pivot"][:, -1] >= 16).mean())
    best = max(lams, key=lambda l: (per[l]["budget_16"], -l))      # tie -> smaller lambda
    diffs = {str(l): paired_mean_diff(selected_score(states[best], N_ITERS), selected_score(states[l], N_ITERS), W)
             for l in lams if l != best}
    return {"criterion": "highest mean V3 score of the selected sample at budget 16 (1,600 NFE); tie -> smaller lambda",
            "tiles": T, "grid": list(lams), "per_lambda": {str(l): per[l] for l in lams},
            "chosen_lambda": best, "chosen_minus_other_at_16": diffs,
            "note": "descriptive CIs (10,000 paired tile resamples); the choice is the rule above, not a test"}
