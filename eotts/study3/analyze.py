"""Study 3, part A analysis (protocol v3): VLM verifier rules on the Study 2 samples.

From cached scores only (no model is loaded). For every rule "model:prompt" and N, the full
metric suite of Study 2 (CLIP, LPIPS, SSIM, FID, KID-Inception, KID-DINOv2), each against three
references: sample 0 (N = 1, registered in v2), the average single draw (amendment 3 of v2) and
V3 of Study 2 (InternVL3-2B, P1) at the same N. Bootstrap as in Study 2: 10,000 tile resamples
for per-image metrics (seed 12345), 1,000 for KID and FID (seed 54321), the same resamples for
every selection, so all differences are paired. FID CIs at N = 16 (protocol v3); FID values at
every N.

The FID bootstrap on the full split takes hours; it is computed in chunks of 50 resamples,
each saved to a cache file, so an interrupted analysis resumes where it stopped. The cache is
keyed by a digest of the selections and resample weights, so a stale cache is never reused.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from eotts.bon.analyze import FEATURES, PER_IMAGE, B_KID, B_MEAN, SEED_KID, SEED_MEAN, _real_term
from eotts.bon.select import best_of, take
from eotts.bon.sets import N_VALUES
from eotts.stats.bootstrap import holm, paired_mean_diff, summarize, tile_weights
from eotts.stats.fid import fid_resampled
from eotts.stats.kid import resampled_mmd2_parts

CHUNK = 50
GUARD_MARGIN = 0.10          # KID-DINOv2 non-inferiority margin, fraction of the reference value


def _digest(sel: dict, weights: np.ndarray) -> str:
    h = hashlib.sha256()
    for k in sorted(sel):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sel[k], np.int64).tobytes())
    h.update(np.ascontiguousarray(weights, np.int64).tobytes())
    return h.hexdigest()[:16]


def fid_resampled_resumable(fakes: dict, real: np.ndarray, weights: np.ndarray, cache: str | None,
                            digest: str, progress=None) -> dict:
    """fid_resampled in chunks of CHUNK resamples, each chunk cached; identical results."""
    names = sorted(fakes)
    out = {k: np.full(len(weights), np.nan) for k in names}
    done = 0
    path = os.path.join(cache, f"fid_{digest}.npz") if cache else None
    if path and os.path.exists(path):
        z = np.load(path)
        done = int(z["__done"])
        for k in names:
            out[k][:done] = z[k][:done]
        if progress:
            progress(f"fid: resuming at resample {done}/{len(weights)}")
    for start in range(done, len(weights), CHUNK):
        stop = min(start + CHUNK, len(weights))
        r = fid_resampled(fakes, real, weights[start:stop])
        for k in names:
            out[k][start:stop] = r[k]
        if path:
            os.makedirs(cache, exist_ok=True)
            np.savez(path + ".tmp.npz", __done=stop, **out)
            os.replace(path + ".tmp.npz", path)
        if progress:
            progress(f"fid resample {stop}/{len(weights)}")
    return out


def analyze_v3(sc: dict, set_name: str, rules: dict, v3: np.ndarray, device=None, progress=None,
               b_kid: int = B_KID, cache: str | None = None, replicate: str | None = None) -> dict:
    """sc: load_scores() of a K = 16 run; rules: name -> (T, K) verifier scores; v3: (T, K)
    Study 2 V3 scores; replicate: the rule that recomputes V3 (checked, not tested)."""
    log = progress or (lambda m: None)
    T, K = v3.shape
    W = tile_weights(T, B_MEAN, SEED_MEAN).astype(np.float64)
    Wk = tile_weights(T, b_kid, SEED_KID)
    Wk_aug = np.vstack([np.ones((1, T), Wk.dtype), Wk])      # row 0 = the original sample
    ev = {m: sc[f"evaluators.{m}"] for m in PER_IMAGE}
    feats = {f: (sc[f"{f}.samples"], sc[f"{f}.gt"]) for f in FEATURES}
    real_term = {f: _real_term(feats[f][1], device) for f in FEATURES}
    draws = ["k0"] + [f"draw/{k}" for k in range(1, K)]
    sel = {"k0": np.zeros(T, int), **{f"draw/{k}": np.full(T, k) for k in range(1, K)}}
    all_rules = {"V3": v3, **rules}
    for name, s in all_rules.items():
        for n in N_VALUES[1:]:
            sel[f"{name}/{n}"] = best_of(s, n)
    key = lambda name, n: "k0" if n == 1 else f"{name}/{n}"

    parts = {f: {k: resampled_mmd2_parts(take(feats[f][0], idx), feats[f][1], Wk_aug, device=device)
                 for k, idx in sel.items()} for f in FEATURES}
    log("kid done")
    smp, gt = feats["inception"]
    fid_full = fid_resampled({k: take(smp, idx) for k, idx in sel.items()}, gt, np.ones((1, T)))
    log("fid full sample done")
    boot_keys = draws + ["V3/16"] + [f"{r}/16" for r in rules]
    fid_boot = fid_resampled_resumable({k: take(smp, sel[k]) for k in boot_keys}, gt, Wk,
                                       cache, _digest({k: sel[k] for k in boot_keys}, Wk), progress)
    fid_boot_mean_draw = np.mean([fid_boot[d] for d in draws], axis=0)

    out = {"set": set_name, "tiles": T, "samples_per_tile": K, "n_values": list(N_VALUES),
           "bootstrap": {"per_image_resamples": B_MEAN, "kid_fid_resamples": b_kid, "seeds": [SEED_MEAN, SEED_KID],
                         "fid_ci": "N = 16 only (protocol v3); FID values at every N"},
           "kid_backend": "numpy-float64" if device is None else f"torch-float32-{device}",
           "references": {}, "rules": {}}
    ref = out["references"]
    for m in PER_IMAGE:
        ref.setdefault("sample0", {})[m] = float(ev[m][:, 0].mean())
        ref.setdefault("mean_draw", {})[m] = float(ev[m].mean())
    for f, name in FEATURES.items():
        ref["sample0"][name] = float(parts[f]["k0"][0]) + real_term[f]
        ref["mean_draw"][name] = float(np.mean([parts[f][d][0] for d in draws])) + real_term[f]
    ref["sample0"]["fid"] = float(fid_full["k0"][0])
    ref["per_draw_fid"] = [float(fid_full[d][0]) for d in draws]
    ref["mean_draw"]["fid"] = float(np.mean(ref["per_draw_fid"]))

    for name in all_rules:
        rr = {}
        for n in N_VALUES[1:]:
            k, kv = key(name, n), key("V3", n)
            idx = sel[k]
            cell = {"selected_index_hist": np.bincount(idx, minlength=K).tolist()}
            for m in PER_IMAGE:
                ch = take(ev[m], idx)
                cell[m] = {"mean": float(ch.mean()),
                           "diff_vs_sample0": paired_mean_diff(ch, ev[m][:, 0], W),
                           "diff_vs_mean_draw": paired_mean_diff(ch, ev[m].mean(1), W)}
                if name != "V3":
                    cell[m]["diff_vs_v3"] = paired_mean_diff(ch, take(ev[m], sel[kv]), W)
            for f, fname in FEATURES.items():
                p = parts[f][k]
                pm = np.mean([parts[f][d] for d in draws], axis=0)
                cell[fname] = {"mmd2_full_sample": float(p[0]) + real_term[f],
                               "diff_vs_sample0": summarize(float(p[0] - parts[f]["k0"][0]), p[1:] - parts[f]["k0"][1:]),
                               "diff_vs_mean_draw": summarize(float(p[0] - pm[0]), p[1:] - pm[1:])}
                if name != "V3":
                    pv = parts[f][kv]
                    cell[fname]["diff_vs_v3"] = summarize(float(p[0] - pv[0]), p[1:] - pv[1:])
            fv = float(fid_full[k][0])
            cell["fid"] = {"full_sample": fv, "minus_sample0": fv - ref["sample0"]["fid"],
                           "minus_mean_draw": fv - ref["mean_draw"]["fid"]}
            if name != "V3":
                cell["fid"]["minus_v3"] = fv - float(fid_full[kv][0])
            if n == 16:
                b = fid_boot[k]
                cell["fid"]["diff_vs_sample0"] = summarize(fv - ref["sample0"]["fid"], b - fid_boot["k0"])
                cell["fid"]["diff_vs_mean_draw"] = summarize(fv - ref["mean_draw"]["fid"], b - fid_boot_mean_draw)
                if name != "V3":
                    cell["fid"]["diff_vs_v3"] = summarize(fv - float(fid_full["V3/16"][0]), b - fid_boot["V3/16"])
            rr[str(n)] = cell
        out["rules"][name] = rr

    if replicate in rules:
        a, b = rules[replicate], v3
        d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
        same = float((best_of(a, 16) == best_of(b, 16)).mean())
        out["replicate_check"] = {
            "rule": replicate, "of": "Study 2 V3 scores", "max_abs_diff": float(d.max()),
            "median_abs_diff": float(np.median(d)), "same_selection_n16": same,
            "criterion": "same N = 16 selection on >= 99 % of tiles (protocol v3)", "pass": same >= 0.99}
    out["endpoints"] = endpoints_v3(out, [r for r in rules if r != replicate])
    out["complete"] = True
    return out


def endpoints_v3(r: dict, tested: list[str]) -> dict:
    """Protocol v3, part A: two Holm families at N = 16, each over (tested rules × {CLIP, FID}).

    F1 (does the verifier help): difference to the average single draw.
    F2 (versus V3): difference to V3 of Study 2 at the same N.
    Guard: KID-DINOv2 against the average single draw, non-inferior with a margin of 10 % of the
    average draw's KID-DINOv2.
    """
    fam = {}
    for fname, ref in (("F1_vs_mean_draw", "diff_vs_mean_draw"), ("F2_vs_v3", "diff_vs_v3")):
        pv, eff = {}, {}
        for rule in tested:
            for metric in ("clip_cos", "fid"):
                d = r["rules"][rule]["16"][metric][ref]
                pv[f"{metric}/{rule}"], eff[f"{metric}/{rule}"] = d["p_boot"], d
        h = holm(pv)
        fam[fname] = {k: {**eff[k], **h[k], "direction": "higher is better" if k.startswith("clip")
                          else "lower is better"} for k in eff}
    base = r["references"]["mean_draw"]["kid_dino"]
    guard = {}
    for rule in tested:
        d = r["rules"][rule]["16"]["kid_dino"]["diff_vs_mean_draw"]
        guard[rule] = {"diff": d, "margin": GUARD_MARGIN * base, "non_inferior": bool(d["ci_high"] < GUARD_MARGIN * base)}
    fam["guard_kid_dino_vs_mean_draw"] = guard
    return fam
