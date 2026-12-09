"""Study 3, stage A1: every VLM × every way of asking, on REAL tiles only (protocol v3).

    python scripts/20_vlm_prompt_validity.py                    # all models and passes, ~6 h on an RTX 3060
    python scripts/20_vlm_prompt_validity.py --tiles 5 --distractors 3 --pool-tiles 50   # smoke test

The tiles, distractor captions and measure are those of protocol v2, amendment 2: the first 500
R2000 tiles, each real image scored against its own caption and 20 captions of other R2000
tiles (seed 2027); measure = share of the 20 scoring above the own caption (0 = own first,
0.5 = chance) and how often the own caption is first, with 95 % bootstrap CIs over tiles.
Pairs are scored one at a time, so no prompt is padded.

Pre-registered (protocol v3): for each model, its best prompt variant is the one with the
lowest share (ties: the lower number). With eotts.study3.verifiers.plan this fixes what is
scored on generated samples (stage A2). No generated sample and no evaluator is used here.

Writes results/study3/validity.json and .md. Resumes per (model, pass) and within a pass every
25 tiles (runs/study3/validity_cache/).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from eotts.bon.sets import load_set
from eotts.data.git10m_subset import Git10MSubset
from eotts.npzio import load_npz, save_npz_atomic
from eotts.provenance import REPO_ROOT, provenance
from eotts.scoring.vlm import QUESTIONS, VLMS, VlmVerifier
from eotts.stats.bootstrap import summarize, tile_weights
from eotts.study3.verifiers import (MODEL_LABEL, MODELS, PASSES, PROMPT_LABEL, PROMPTS, plan, prompt_score,
                                    split_sentences)

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="R2000")
ap.add_argument("--tiles", type=int, default=500)
ap.add_argument("--distractors", type=int, default=20)
ap.add_argument("--seed", type=int, default=2027)
ap.add_argument("--pool-tiles", type=int, default=None, help="draw distractors from the first N tiles (smoke tests only)")
ap.add_argument("--models", default=",".join(MODELS))
ap.add_argument("--data-root", default="data/terradit")
ap.add_argument("--subset-root", default="data/git10m_subset")
ap.add_argument("--out", default=os.path.join(REPO_ROOT, "results", "study3"))
ap.add_argument("--cache", default=os.path.join("runs", "study3", "validity_cache"))
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
smoke = args.tiles != 500 or args.distractors != 20 or args.pool_tiles is not None
tag = "_smoke" if smoke else ""
s = load_set(args.set, args.data_root)
sub = Git10MSubset(os.path.join(args.subset_root, s["split"]))
pool = s["tiles"][:args.pool_tiles] if args.pool_tiles else s["tiles"]
tiles = pool[:args.tiles]
rng = np.random.default_rng(args.seed)            # identical draws to scripts/12_vlm_validity.py
dis = [rng.choice(np.delete(np.arange(len(pool)), i), args.distractors, replace=False) for i in range(len(tiles))]
cap = {j: sub[pool[j]["hf_idx"]]["caption"] for j in set(range(len(tiles))) | {int(x) for d in dis for x in d}}
captions = [[cap[i]] + [cap[int(j)] for j in dis[i]] for i in range(len(tiles))]   # own caption first
image = lambda i: sub[tiles[i]["hf_idx"]]["image"].convert("RGB")

os.makedirs(args.out, exist_ok=True)
os.makedirs(args.cache, exist_ok=True)
path = os.path.join(args.out, f"validity{tag}.json")
res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
settings = {"set": args.set, "tiles": args.tiles, "distractors": args.distractors, "seed": args.seed}
if res and any(res.get(k) != v for k, v in settings.items()):
    sys.exit(f"{path} was written with other settings; move it away first")
res.update(settings)
res.update({"passes": PASSES, "prompts": {p: {"pass": PROMPTS[p][0], "score": PROMPT_LABEL[p]} for p in PROMPTS},
            "measure": "share of distractor captions scoring above the own caption (0 = own first, 0.5 = chance); "
                       "top1 = own caption scores highest",
            "choice_rule": "best prompt of a model = lowest mean share; ties: lower prompt number (protocol v3)",
            "models": res.get("models", {})})
W = tile_weights(len(tiles), 1000, args.seed)


def summary(scores):
    """scores: (tiles, 1 + distractors), own caption in column 0."""
    share = (scores[:, 1:] > scores[:, :1]).mean(1)
    top1 = (scores[:, 1:] < scores[:, :1]).all(1).astype(float)
    boot = lambda x: summarize(float(x.mean()), (W @ x) / W.sum(1))
    return {"share_above_own": boot(share), "top1": boot(top1)}


def save():
    res["provenance"] = provenance()
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)


def run_pass(v, model, pass_):
    """Arrays (tiles, 1 + distractors) of one pass, resumable every 25 tiles."""
    part = os.path.join(args.cache, f"{model}_{pass_}{tag}.npz")
    shape = (len(tiles), 1 + args.distractors)
    keys = ("yes", "no", "yes_any", "no_any") if pass_ != "q3" else ("yes_mean", "yes_min", "no_mean", "n_sent")
    arrays, start = {k: np.zeros(shape) for k in keys}, 0
    if os.path.exists(part):
        z = load_npz(part)                   # read and closed: Windows cannot replace an open file
        start, arrays = int(z["__done"]), {k: z[k] for k in keys}
        print(f"[A1] {model} {pass_}: resuming at tile {start}")
    t0, n0 = time.time(), start
    for i in range(start, len(tiles)):
        im = image(i)
        for j, c in enumerate(captions[i]):
            if pass_ in ("q1", "q2"):
                r = v.score([im], [c], template=QUESTIONS[pass_], return_all=True)   # one pair: no padding
                for k in keys:
                    arrays[k][i, j] = float(r[k][0])
            else:
                ys, ns = [], []
                for sent in split_sentences(c):
                    r = v.score([im], [sent], template=QUESTIONS["q1"], return_all=True)
                    ys.append(float(r["yes"][0]))
                    ns.append(float(r["no"][0]))
                arrays["yes_mean"][i, j], arrays["yes_min"][i, j] = np.mean(ys), np.min(ys)
                arrays["no_mean"][i, j], arrays["n_sent"][i, j] = np.mean(ns), len(ys)
        if (i + 1) % 25 == 0 or i + 1 == len(tiles):
            save_npz_atomic(part, __done=i + 1, **arrays)
            print(f"[A1] {model} {pass_}: {i + 1}/{len(tiles)} tiles, "
                  f"{(time.time() - t0) / (i + 1 - n0):.1f} s/tile", flush=True)
    return arrays, (time.time() - t0) / max(1, (len(tiles) - n0) * shape[1])


for model in args.models.split(","):
    entry = res["models"].setdefault(model, {**VLMS[model], "label": MODEL_LABEL[model], "passes": {}, "prompts": {}})
    todo = [q for q in PASSES if q not in entry["passes"]]
    if not todo:
        print(f"[A1] {model}: done, skipped")
        continue
    v = VlmVerifier(model, device)
    entry["answer_tokens"] = {"yes": v.processor.tokenizer.decode([v.answer_id]),
                              "no": v.processor.tokenizer.decode([v.negative_id])}
    for q in todo:
        arrays, spp = run_pass(v, model, q)
        d = {"seconds_per_pair": spp}
        if q != "q3":
            d.update({"p_yes_plus_no_mean": float((arrays["yes"] + arrays["no"]).mean()),
                      "p_yes_any_plus_no_any_mean": float((arrays["yes_any"] + arrays["no_any"]).mean()),
                      "p_yes_own_mean": float(arrays["yes"][:, 0].mean()),
                      "p_yes_distractor_mean": float(arrays["yes"][:, 1:].mean())})
            d["diagnostic_any_spelling"] = summary(arrays["yes_any"])     # not a prompt variant
        else:
            d.update({"sentences_mean": float(arrays["n_sent"].mean()),
                      "diagnostic_min_over_sentences": summary(arrays["yes_min"])})
        entry["passes"][q] = d
        for p, (pq, _) in PROMPTS.items():
            if pq == q:
                entry["prompts"][p] = summary(prompt_score(arrays, p))
        save()
    del v
    torch.cuda.empty_cache() if device == "cuda" else None

done_models = [m for m in MODELS if m in res["models"] and len(res["models"][m]["prompts"]) == len(PROMPTS)]
best = {m: min(sorted(PROMPTS), key=lambda p: (res["models"][m]["prompts"][p]["share_above_own"]["estimate"], p))
        for m in done_models}
res["best_prompt"] = best
if len(done_models) == len(MODELS):
    res["plan"] = plan(best)
# V1, V2 and the Study 2 V3 measurement on the same tiles, for reference
ref = os.path.join(REPO_ROOT, "results", "bon_v2", "vlm_validity.json")
if os.path.exists(ref) and not smoke:
    r2 = json.load(open(ref, encoding="utf-8"))["verifiers"]
    res["study2_reference"] = {k: {"share_above_own": d["share_above_own"]["estimate"], "top1": d["top1"]["estimate"]}
                               for k, d in r2.items() if k in ("v1_remoteclip_b32", "v2_georsclip_l14", "v3_internvl3_2b")}
save()

L = [f"# Study 3, stage A1: VLM verifiers on real tiles ({res['set']}, first {res['tiles']} tiles, "
     f"{res['distractors']} distractor captions)", "",
     "Share of distractor captions scoring above the tile's own caption (0 = own caption first, 0.5 = chance) "
     "and how often the own caption is first; 95 % bootstrap CIs over tiles. Lower share is better.", "",
     "| Model | Prompt | Share above own [95 % CI] | Own caption first [95 % CI] |", "| --- | --- | --- | --- |"]
for m in MODELS:
    if m not in res["models"]:
        continue
    for p in sorted(res["models"][m]["prompts"]):
        d = res["models"][m]["prompts"][p]
        a, t = d["share_above_own"], d["top1"]
        star = " **(best)**" if best.get(m) == p else ""
        L.append(f"| {MODEL_LABEL[m]} | {p}: {PROMPT_LABEL[p]}{star} | {a['estimate']:.3f} [{a['ci_low']:.3f}, "
                 f"{a['ci_high']:.3f}] | {t['estimate']:.3f} [{t['ci_low']:.3f}, {t['ci_high']:.3f}] |")
if "study2_reference" in res:
    L += ["", "Study 2 on the same tiles: " + ", ".join(
        f"{k} share {d['share_above_own']:.3f}, own first {d['top1']:.3f}" for k, d in res["study2_reference"].items())
          + ". InternVL3-2B P1 here must reproduce the Study 2 V3 value."]
L += ["", "| Model | Pass | s/pair | P(yes)+P(no) | sentences per caption |", "| --- | --- | --- | --- | --- |"]
for m in MODELS:
    for q, d in res["models"].get(m, {}).get("passes", {}).items():
        L.append(f"| {MODEL_LABEL[m]} | {q} | {d['seconds_per_pair']:.3f} | {d.get('p_yes_plus_no_mean', float('nan')):.3f} | "
                 f"{d.get('sentences_mean', float('nan')):.2f} |")
if "plan" in res:
    L += ["", "Scored on the generated samples (stage A2): " + ", ".join(res["plan"]["rules"]) + "."]
open(path[:-5] + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
