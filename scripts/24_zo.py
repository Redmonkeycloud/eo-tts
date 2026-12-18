"""Study 3, part B (protocol v3, amendment 1): zero-order search, GPU steps. Normally run by
scripts/26_run_zo.py, which calls these in order; every step resumes where it stopped.

    python scripts/24_zo.py stune-list                  # configs/subsets/spatial_tune_200.json
    python scripts/24_zo.py base                        # STUNE: samples 0-3 and their V3 scores
    python scripts/24_zo.py search --set STUNE --lam 0.4
    python scripts/24_zo.py tune                        # -> results/zo/tuning.json (the lambda)
    python scripts/24_zo.py search --set S500           # lambda from results/zo/tuning.json
    python scripts/24_zo.py score --set S500            # evaluators + features of the new samples

Runs: runs/zo/<set>_lam<lambda>/ with samples/<stem>/k16..k27.png, zo_state.npz, zo_meta.json.
Iteration 0 uses the Study 2 samples 0-3 and their stored V3 scores (runs/bon/<set>_omega_base);
for STUNE they are generated here (runs/zo/STUNE_base), with the Study 2 seeds and settings.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from eotts.bon.sets import SETS, load_set, sample_path
from eotts.npzio import load_npz, save_json_atomic, save_npz_atomic
from eotts.provenance import REPO_ROOT, provenance
from eotts.study3.verifiers import V3_MODEL
from eotts.zo.search import N_BASE, N_TOTAL, finished, init_state, reuse_rows, run_search, selected_score
from eotts.zo.tuning import LAMBDAS, choose_lambda, write_stune_list

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["stune-list", "base", "search", "tune", "score"])
ap.add_argument("--set", choices=["STUNE", "S500", "R2000", "RFULL"])
ap.add_argument("--lam", type=float, default=None, help="STUNE only; evaluation sets take it from tuning.json")
ap.add_argument("--data-root", default="data/terradit")
ap.add_argument("--subset-root", default="data/git10m_subset")
ap.add_argument("--weights-root", default="data/weights")
ap.add_argument("--runs-root", default="runs")
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--limit-tiles", type=int, default=None, help="smoke test only: first N tiles")
ap.add_argument("--no-reuse", action="store_true", help="RFULL: do not take the R2000 trajectories")
ap.add_argument("--max-iters", type=int, default=None,
                help="search: at most this many iterations in this process (the runner uses 1: a fresh process "
                     "per iteration keeps GPU memory clean; on 2026-12-17 the second renderer in one process ran 8x slower)")
args = ap.parse_args()

TUNING = os.path.join(REPO_ROOT, "results", "zo", "tuning.json")
STUNE_BASE = os.path.join(args.runs_root, "zo", "STUNE_base")
t0 = time.time()


def log(m):
    print(f"[zo {time.time() - t0:7.0f}s] {m}", flush=True)


def run_dir(set_name, lam):
    return os.path.join(args.runs_root, "zo", f"{set_name}_lam{lam:.1f}")


def base_run(set_name):
    return STUNE_BASE if set_name == "STUNE" else os.path.join(args.runs_root, "bon", f"{set_name}_omega_base")


def tiles_of(set_name):
    s = load_set(set_name, args.data_root)
    tiles = s["tiles"][:args.limit_tiles] if args.limit_tiles else s["tiles"]
    return s["split"], tiles


def captions(split, tiles):
    from eotts.data.git10m_subset import Git10MSubset
    sub = Git10MSubset(os.path.join(args.subset_root, split))
    cache = {}

    def of(t):
        if t not in cache:
            cache[t] = sub[tiles[t]["hf_idx"]]["caption"]
        return cache[t]
    return of


def base_scores(set_name, T):
    if set_name == "STUNE":
        p = os.path.join(STUNE_BASE, "v3_base.npz")
        if not os.path.exists(p):
            sys.exit("STUNE base samples not scored: run  python scripts/24_zo.py base")
        s = load_npz(p)["scores"][:T]
    else:
        p = os.path.join(base_run(set_name), "scores", f"vlm_{V3_MODEL}.npz")
        if not os.path.exists(p):
            sys.exit(f"{p} missing: the Study 2 V3 scores of {set_name} are needed")
        s = load_npz(p)["samples"][:T, :N_BASE]
    if np.isnan(s).any():
        sys.exit(f"{set_name}: base scores incomplete")
    return np.asarray(s, np.float64)


def chosen_lambda():
    if not os.path.exists(TUNING):
        sys.exit(f"{TUNING} missing: tune lambda on STUNE first (python scripts/24_zo.py tune)")
    return float(json.load(open(TUNING, encoding="utf-8"))["chosen_lambda"])


def load_meta(path, init):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else init


# ---------------------------------------------------------------- stune-list
if args.step == "stune-list":
    out = SETS["STUNE"]["list"]
    if os.path.exists(out):
        log(f"{out} exists")
    else:
        write_stune_list(os.path.join(args.data_root, "splits", "spatial"), SETS["S500"]["list"], out)
        log(f"-> {out}")
    sys.exit(0)

# ---------------------------------------------------------------- base (STUNE samples 0-3)
if args.step == "base":
    from eotts.zo.gpu import LoopScorer, Renderer
    split, tiles = tiles_of("STUNE")
    T = len(tiles)
    path_of = lambda t, k: sample_path(STUNE_BASE, tiles[t]["stem"], k)
    todo = [(t, k, np.full(4, -1)) for t in range(T) for k in range(N_BASE) if not os.path.exists(path_of(t, k))]
    meta_path = os.path.join(STUNE_BASE, "generation.json")
    os.makedirs(STUNE_BASE, exist_ok=True)
    meta = load_meta(meta_path, {"set": "STUNE", "split": split, "model": "omega_base", "precision": "bf16",
                                 "sample_ids": list(range(N_BASE)), "num_tiles": T, "num_steps": 100, "cfg_scale": 0.0,
                                 "batch_size": args.batch_size,
                                 "seed_rule": 'first 8 bytes of sha256("{split}:{hf_idx}:{k}"), CPU torch.Generator (Study 2)',
                                 "provenance_at_start": provenance(), "runs": []})
    entry = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "pending_at_start": len(todo)}
    log(f"STUNE base: {T} tiles x {N_BASE} samples, {len(todo)} to generate")
    if todo:
        r = Renderer(split, batch_size=args.batch_size, data_root=args.data_root, subset_root=args.subset_root,
                     weights_root=args.weights_root)
        entry["render_s_per_image"] = round(r.render(todo, tiles, 0.0, path_of, log), 3)
        r.close()
    sp = os.path.join(STUNE_BASE, "v3_base.npz")
    st = {"scores": load_npz(sp)["scores"] if os.path.exists(sp) else np.full((T, N_BASE), np.nan)}
    need = [t for t in range(T) if np.isnan(st["scores"][t]).any()]
    if need:
        sc = LoopScorer()
        entry["v3_s_per_image"] = round(sc.score_tiles(
            need, list(range(N_BASE)), st, path_of, captions(split, tiles),
            lambda s: save_npz_atomic(sp, scores=s["scores"]), every=50, log=log), 4)
        sc.close()
    entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["runs"].append(entry)
    save_json_atomic(meta, meta_path)
    log(f"-> {STUNE_BASE}")
    sys.exit(0)

# ---------------------------------------------------------------- tune
if args.step == "tune":
    states = {}
    for lam in LAMBDAS:
        p = os.path.join(run_dir("STUNE", lam), "zo_state.npz")
        if not os.path.exists(p):
            sys.exit(f"{p} missing: run the STUNE search for lambda {lam} first")
        z = load_npz(p)
        states[lam] = {"scores": z["scores"], "pivot": z["pivot"]}
    res = choose_lambda(states)
    res["provenance"] = provenance()
    os.makedirs(os.path.dirname(TUNING), exist_ok=True)
    save_json_atomic(res, TUNING)
    L = ["# Zero-order search: choice of lambda on STUNE", "",
         f"{res['tiles']} Git-Spatial tiles disjoint from S500 (protocol v3, amendment 1). Mean V3 score "
         "(InternVL3-2B, P1) of the selected sample at each budget; NFE per tile = 100 x samples.", "",
         "| lambda | 4 (= Best-of-4) | 8 | 12 | 16 | pivot moved, iterations 1/2/3 | final pivot is a neighbour |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for lam in LAMBDAS:
        v = res["per_lambda"][str(lam)]
        L.append(f"| {lam} | {v['budget_4']:.4f} | {v['budget_8']:.4f} | {v['budget_12']:.4f} | {v['budget_16']:.4f} | "
                 + " / ".join(f"{100 * x:.0f} %" for x in v["pivot_moved_share"]) + f" | {100 * v['final_pivot_is_neighbour']:.0f} % |")
    L += ["", f"**Chosen lambda: {res['chosen_lambda']}** ({res['criterion']})."]
    open(os.path.join(os.path.dirname(TUNING), "tuning.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log(f"chosen lambda {res['chosen_lambda']} -> {TUNING}")
    sys.exit(0)

# ---------------------------------------------------------------- search / score
if not args.set:
    sys.exit("--set is required")
if args.set == "STUNE":
    if args.lam is None:
        sys.exit("STUNE: give --lam (one of the grid)")
    lam = args.lam
else:
    lam = chosen_lambda()
    if args.lam is not None and abs(args.lam - lam) > 1e-9:
        sys.exit(f"--lam {args.lam} differs from the tuned lambda {lam}: evaluation sets use the tuned value")
split, tiles = tiles_of(args.set)
T = len(tiles)
run = run_dir(args.set, lam)
os.makedirs(run, exist_ok=True)
state_path, meta_path = os.path.join(run, "zo_state.npz"), os.path.join(run, "zo_meta.json")
brun = base_run(args.set)
image_path = lambda t, k: sample_path(brun if k < 16 else run, tiles[t]["stem"], k)
hf = np.array([t["hf_idx"] for t in tiles], np.int64)

if args.step == "score":
    from eotts.data.git10m_subset import Git10MSubset
    from eotts.scoring.score_run import score_images
    import torch
    st = load_npz(state_path) if os.path.exists(state_path) else None
    if st is None or (st["pivot"] < 0).any():
        sys.exit(f"{run}: search not finished; run  python scripts/24_zo.py search --set {args.set}")
    score_images(tiles=tiles, image_path=lambda t, k: sample_path(run, t["stem"], k), ks=list(range(16, N_TOTAL)),
                 out_dir=run, subset=Git10MSubset(os.path.join(args.subset_root, split)),
                 device="cuda" if torch.cuda.is_available() else "cpu", batch_size=args.batch_size,
                 components=("evaluators", "inception", "dino"))
    log(f"scored -> {run}/scores")
    sys.exit(0)

# search
base = base_scores(args.set, T)
if os.path.exists(state_path):
    z = load_npz(state_path)
    if abs(float(z["lam"]) - lam) > 1e-12 or str(z["split"]) != split or not np.array_equal(z["hf_idx"], hf):
        sys.exit(f"{state_path} belongs to another lambda, split or tile list")
    if not np.array_equal(z["scores"][:, :N_BASE], base):
        sys.exit(f"{state_path}: base scores differ from {brun}")
    state = {"scores": z["scores"], "pivot": z["pivot"]}
    log(f"resuming {state_path}")
else:
    state = init_state(base)
meta = load_meta(meta_path, {"set": args.set, "split": split, "lambda": lam, "tiles": T, "base_run": brun,
                             "verifier": f"{V3_MODEL}, P1 (V3 of Study 2)", "budgets_nfe": [400, 800, 1200, 1600],
                             "provenance_at_start": provenance(), "runs": []})
entry = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "provenance": provenance()}
meta["runs"].append(entry)


def save_state(s):
    save_npz_atomic(state_path, scores=s["scores"], pivot=s["pivot"], lam=np.float64(lam), split=np.array(split),
                    hf_idx=hf)


save_state(state)
save_json_atomic(meta, meta_path)
cap = captions(split, tiles)

old = meta.get("batch_check")
if old and old.get("batch") != 16:       # a check made before amendment 3 (batch of 4): keep it on record
    meta.setdefault("batch_check_history", []).append({**old, "batch": old.get("batch", 4)})
    del meta["batch_check"]
if args.set != "STUNE" and not meta.get("batch_check", {}).get("pass"):
    # Study 2 scored the 16 samples of a tile in one batch. The loop scores 4, padded to a batch
    # of 16 (amendment 3). Check: samples 0-3 scored this way give the same best of 4 as the
    # stored Study 2 scores on >= 99 % of 100 tiles.
    from PIL import Image
    from eotts.zo.gpu import LoopScorer
    sc = LoopScorer()
    n = min(100, T)
    re = np.stack([sc.score_images([Image.open(image_path(t, k)).convert("RGB") for k in range(N_BASE)], cap(t))
                   for t in range(n)])
    sc.close()
    d = np.abs(re - base[:n])
    same = float((re.argmax(1) == base[:n].argmax(1)).mean())
    meta["batch_check"] = {"tiles": n, "batch": 16, "max_abs_diff": float(d.max()), "median_abs_diff": float(np.median(d)),
                           "same_best_of_4": same, "criterion": "same best of samples 0-3 on >= 99 % of tiles",
                           "pass": same >= 0.99}
    save_json_atomic(meta, meta_path)
    log(f"batch check: max |diff| {d.max():.2e}, same best-of-4 on {100 * same:.0f} % of {n} tiles")
    if same < 0.99:
        sys.exit("batch check FAILED: V3 scores depend on the batch size; stop and report (amendment 1)")
    if args.max_iters is not None:
        log("batch check done; the search starts in a fresh process")
        sys.exit(0)

if args.set == "RFULL" and not args.no_reuse:
    src_run = run_dir("R2000", lam)
    sp = os.path.join(src_run, "zo_state.npz")
    if os.path.exists(sp):
        z = load_npz(sp)
        _, src_tiles = tiles_of("R2000")
        if str(z["split"]) != split or abs(float(z["lam"]) - lam) > 1e-12:
            sys.exit(f"{sp}: other split or lambda")

        def copy_images(t, s):
            for k in range(16, N_TOTAL):
                dst, src = image_path(t, k), sample_path(src_run, src_tiles[s]["stem"], k)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
        stats = reuse_rows(state, tiles, {"scores": z["scores"], "pivot": z["pivot"]}, src_tiles[:len(z["pivot"])],
                           copy_images)
        save_state(state)
        entry["reused_from_R2000"] = stats
        save_json_atomic(meta, meta_path)
        log(f"reused from {src_run}: {stats}")
        if stats["base_scores_differ"]:
            log(f"WARNING: {stats['base_scores_differ']} R2000 tiles have other base scores in RFULL; searched anew")


def render(todo):
    from eotts.zo.gpu import Renderer
    r = Renderer(split, batch_size=args.batch_size, data_root=args.data_root, subset_root=args.subset_root,
                 weights_root=args.weights_root)
    entry.setdefault("render_s_per_image", []).append(round(r.render(todo, tiles, lam, image_path, log), 3))
    r.close()
    save_json_atomic(meta, meta_path)


def score(need, ks, s):
    from eotts.zo.gpu import LoopScorer
    sc = LoopScorer()
    entry.setdefault("v3_s_per_image", []).append(round(sc.score_tiles(need, ks, s, image_path, cap, save_state, log=log), 4))
    sc.close()
    save_json_atomic(meta, meta_path)


run_search(state, tiles, split, lam, render=render, score=score, save_state=save_state,
           image_path=image_path, log=log, max_iters=args.max_iters)
if not finished(state):
    entry["paused"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save_json_atomic(meta, meta_path)
    log(f"{args.set} lambda {lam}: paused after --max-iters {args.max_iters}; run again to continue")
    sys.exit(0)
entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
entry["mean_v3_selected"] = {f"budget_{N_BASE * (i + 1)}": float(selected_score(state, i).mean()) for i in range(4)}
save_json_atomic(meta, meta_path)
log(f"{args.set} lambda {lam}: done; mean V3 of the selection at budgets 4/8/12/16: "
    + " / ".join(f"{v:.4f}" for v in entry["mean_v3_selected"].values()))
