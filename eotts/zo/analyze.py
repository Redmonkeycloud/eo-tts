"""Study 3, part B analysis (protocol v3, amendment 1): zero-order search vs Best-of-N at equal NFE.

From cached scores only. A tile has 28 samples: 0..15 from Study 2 (runs/bon/<set>_omega_base)
and the zero-order neighbours 16..27 (runs/zo/<set>_lam<lambda>). Selections, all with V3:

    BoN/n   best of samples 0..n-1 (n = 2, 4, 8, 12, 16), 100 n NFE per tile
    ZO/n    the pivot after the search has used n samples (n = 4, 8, 12, 16); ZO/4 = BoN/4

Metrics, bootstrap and references as in part A: CLIP, LPIPS, SSIM per image (10,000 tile
resamples, seed 12345); KID-Inception, KID-DINOv2 and FID (1,000 resamples, seed 54321), every
difference paired on the same resamples. FID CIs at n = 16 only.

Endpoints (per set; RFULL primary): ZO/16 - BoN/16 on CLIP and FID, Holm over the two. Guard:
KID-DINOv2 of ZO/16 non-inferior to BoN/16, margin 10 % of BoN/16's value.
"""
from __future__ import annotations

import numpy as np

from eotts.bon.analyze import B_KID, B_MEAN, FEATURES, PER_IMAGE, SEED_KID, SEED_MEAN, _real_term
from eotts.bon.select import best_of
from eotts.stats.bootstrap import holm, paired_mean_diff, summarize, tile_weights
from eotts.stats.fid import fid_resampled
from eotts.stats.kid import resampled_mmd2_parts
from eotts.study3.analyze import GUARD_MARGIN, _digest, fid_resampled_resumable
from eotts.zo.search import N_BASE, N_ITERS, selections

BON_N = (2, 4, 8, 12, 16)
ZO_N = (4, 8, 12, 16)
COMPARED_N = (8, 12, 16)              # ZO/4 = BoN/4 by construction


def take2(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per tile, column idx of [a | b] without building it: a (T, Ka, ...), b (T, Kb, ...)."""
    idx = np.asarray(idx)
    r = np.arange(len(idx))
    m = idx < a.shape[1]
    out = np.empty((len(idx),) + a.shape[2:], dtype=np.result_type(a.dtype, b.dtype))
    out[m] = a[r[m], idx[m]]
    out[~m] = b[r[~m], idx[~m] - a.shape[1]]
    return out


def build_selections(v3_base: np.ndarray, state: dict) -> dict:
    T, K = v3_base.shape
    sel = {"k0": np.zeros(T, int), **{f"draw/{k}": np.full(T, k) for k in range(1, K)}}
    for n in BON_N:
        sel[f"BoN/{n}"] = best_of(v3_base, n)
    for name, idx in selections(state).items():
        sel["ZO/" + name.split("/")[1]] = idx
    if not np.array_equal(sel["ZO/4"], sel["BoN/4"]):
        raise ValueError("ZO/4 must equal BoN/4 (iteration 0 is Best-of-4)")
    return sel


def analyze_zo(sc2: dict, scz: dict, state: dict, v3_base: np.ndarray, set_name: str, lam: float,
               device=None, progress=None, b_kid: int = B_KID, cache: str | None = None) -> dict:
    """sc2: load_scores() of the Study 2 run (K = 16); scz: load_scores() of the zero-order run
    (ks 16..27); state: the finished search; v3_base: (T, 16) Study 2 V3 scores."""
    log = progress or (lambda m: None)
    T, K = v3_base.shape
    if (state["pivot"] < 0).any():
        raise ValueError("search not finished")
    if not np.array_equal(np.asarray(state["scores"][:, :N_BASE], np.float64), np.asarray(v3_base[:, :N_BASE], np.float64)):
        raise ValueError("search state does not start from the Study 2 V3 scores")
    v3_all = np.concatenate([np.asarray(v3_base, np.float64), state["scores"][:, 16:]], axis=1)
    if np.isnan(v3_all).any():
        raise ValueError("unscored neighbour")
    sel = build_selections(v3_base, state)
    W = tile_weights(T, B_MEAN, SEED_MEAN).astype(np.float64)
    Wk = tile_weights(T, b_kid, SEED_KID)
    Wk_aug = np.vstack([np.ones((1, T), Wk.dtype), Wk])
    ev = {m: (sc2[f"evaluators.{m}"], scz[f"evaluators.{m}"]) for m in PER_IMAGE}
    feats = {f: (sc2[f"{f}.samples"], scz[f"{f}.samples"], sc2[f"{f}.gt"]) for f in FEATURES}
    real_term = {f: _real_term(feats[f][2], device) for f in FEATURES}
    draws = ["k0"] + [f"draw/{k}" for k in range(1, K)]

    parts = {f: {k: resampled_mmd2_parts(take2(feats[f][0], feats[f][1], idx), feats[f][2], Wk_aug, device=device)
                 for k, idx in sel.items()} for f in FEATURES}
    log("kid done")
    sa, sb, gt = feats["inception"]
    fid_full = fid_resampled({k: take2(sa, sb, idx) for k, idx in sel.items()}, gt, np.ones((1, T)))
    log("fid full sample done")
    boot_keys = draws + ["BoN/16", "ZO/16"]
    fid_boot = fid_resampled_resumable({k: take2(sa, sb, sel[k]) for k in boot_keys}, gt, Wk,
                                       cache, _digest({k: sel[k] for k in boot_keys}, Wk), progress)
    fid_boot_draw = np.mean([fid_boot[d] for d in draws], axis=0)
    pm_draw = {f: np.mean([parts[f][d] for d in draws], axis=0) for f in FEATURES}

    out = {"set": set_name, "lambda": lam, "tiles": T,
           "bootstrap": {"per_image_resamples": B_MEAN, "kid_fid_resamples": b_kid, "seeds": [SEED_MEAN, SEED_KID],
                         "fid_ci": "n = 16 only; FID values at every n"},
           "kid_backend": "numpy-float64" if device is None else f"torch-float32-{device}",
           "references": {}, "selections": {}, "comparisons": {}}
    ref = out["references"]
    for m in PER_IMAGE:
        ref.setdefault("sample0", {})[m] = float(ev[m][0][:, 0].mean())
        ref.setdefault("mean_draw", {})[m] = float(ev[m][0].mean())
    for f, name in FEATURES.items():
        ref["sample0"][name] = float(parts[f]["k0"][0]) + real_term[f]
        ref["mean_draw"][name] = float(pm_draw[f][0]) + real_term[f]
    ref["sample0"]["fid"] = float(fid_full["k0"][0])
    ref["per_draw_fid"] = [float(fid_full[d][0]) for d in draws]
    ref["mean_draw"]["fid"] = float(np.mean(ref["per_draw_fid"]))
    ref["sample0"]["v3"] = float(v3_base[:, 0].mean())
    ref["mean_draw"]["v3"] = float(v3_base.mean())

    for k in [f"BoN/{n}" for n in BON_N] + [f"ZO/{n}" for n in ZO_N]:
        idx = sel[k]
        c = {m: float(take2(*ev[m], idx).mean()) for m in PER_IMAGE}
        c.update({FEATURES[f]: float(parts[f][k][0]) + real_term[f] for f in FEATURES})
        c["fid"] = float(fid_full[k][0])
        c["v3"] = float(take2(v3_all[:, :K], v3_all[:, K:], idx).mean())
        c["selected_index_hist"] = np.bincount(idx, minlength=v3_all.shape[1]).tolist()
        out["selections"][k] = c

    def compare(a, b, with_fid_ci):
        ia, ib = sel[a], sel[b]
        d = {m: paired_mean_diff(take2(*ev[m], ia), take2(*ev[m], ib), W) for m in PER_IMAGE}
        for f, name in FEATURES.items():
            pa, pb = parts[f][a], parts[f][b]
            d[name] = summarize(float(pa[0] - pb[0]), pa[1:] - pb[1:])
        d["v3"] = paired_mean_diff(take2(v3_all[:, :K], v3_all[:, K:], ia), take2(v3_all[:, :K], v3_all[:, K:], ib), W)
        fv = float(fid_full[a][0] - fid_full[b][0])
        d["fid"] = summarize(fv, fid_boot[a] - fid_boot[b]) if with_fid_ci else {"estimate": fv}
        return d

    for n in COMPARED_N:
        out["comparisons"][f"ZO/{n} - BoN/{n}"] = compare(f"ZO/{n}", f"BoN/{n}", n == 16)
    for k in ("ZO/16", "BoN/16"):                     # against the average single draw
        ik = sel[k]
        d = {m: paired_mean_diff(take2(*ev[m], ik), ev[m][0].mean(1), W) for m in PER_IMAGE}
        for f, name in FEATURES.items():
            p = parts[f][k]
            d[name] = summarize(float(p[0] - pm_draw[f][0]), p[1:] - pm_draw[f][1:])
        d["fid"] = summarize(float(fid_full[k][0]) - ref["mean_draw"]["fid"], fid_boot[k] - fid_boot_draw)
        out["comparisons"][f"{k} - mean draw"] = d

    st = state
    out["search"] = {
        "pivot_moved_share": [float((st["pivot"][:, i] != st["pivot"][:, i - 1]).mean()) for i in range(1, N_ITERS + 1)],
        "final_pivot_is_neighbour": float((st["pivot"][:, -1] >= 16).mean()),
        "final_pivot_iteration_share": np.bincount(np.where(st["pivot"][:, -1] < 16, 0,
                                                            1 + (st["pivot"][:, -1] - 16) // 4), minlength=4).tolist()}
    out["endpoints"] = endpoints_zo(out)
    out["complete"] = True
    return out


def endpoints_zo(r: dict) -> dict:
    c = r["comparisons"]["ZO/16 - BoN/16"]
    pv = {"clip_cos": c["clip_cos"]["p_boot"], "fid": c["fid"]["p_boot"]}
    h = holm(pv)
    fam = {m: {**c[m], **h[m], "direction": "higher is better" if m == "clip_cos" else "lower is better"} for m in pv}
    base = r["selections"]["BoN/16"]["kid_dino"]
    g = c["kid_dino"]
    guard = {"diff": g, "margin": GUARD_MARGIN * base, "non_inferior": bool(g["ci_high"] < GUARD_MARGIN * base)}
    better = (fam["clip_cos"]["reject"] and fam["clip_cos"]["estimate"] > 0) or (fam["fid"]["reject"] and fam["fid"]["estimate"] < 0)
    worse = (fam["clip_cos"]["reject"] and fam["clip_cos"]["estimate"] < 0) or (fam["fid"]["reject"] and fam["fid"]["estimate"] > 0)
    verdict = ("zero-order better than Best-of-N at equal NFE" if better and not worse and guard["non_inferior"] else
               "zero-order worse than Best-of-N at equal NFE" if worse and not better else
               "mixed: one metric better, one worse" if better and worse else
               "better, but the guard fails" if better else "no difference detected")
    return {"family_zo16_vs_bon16": fam, "guard_kid_dino_vs_bon16": guard, "verdict": verdict}
