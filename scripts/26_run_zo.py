"""Run all of Study 3, part B (protocol v3, amendment 1), one step after the other.

    python scripts/26_run_zo.py              # everything; after any interruption run the same command again
    python scripts/26_run_zo.py --dry-run    # print the steps, the image counts and a time estimate

Steps (each resumes where it stopped and skips what is finished):
  1. STUNE tile list (200 Git-Spatial tiles disjoint from S500)
  2. STUNE samples 0-3 and their V3 scores
  3. zero-order search on STUNE for each lambda of the grid
  4. choice of lambda -> results/zo/tuning.json
  5. S500:  search, evaluator scoring, analysis
  6. R2000: search, evaluator scoring, analysis
  7. RFULL: search (R2000 trajectories reused), evaluator scoring, analysis
Stops at the first failing step. Log: runs/zo/runner.log.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eotts.zo.tuning import LAMBDAS

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
LOG = os.path.join("runs", "zo", "runner.log")
os.makedirs(os.path.dirname(LOG), exist_ok=True)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def step(name, cmd):
    log(f"START {name}: {' '.join(cmd[1:])}")
    if args.dry_run:
        return
    t0 = time.time()
    code = subprocess.call(cmd, cwd=os.getcwd())
    if code != 0:
        log(f"FAILED {name} (exit code {code}). Fix the cause and run the same command again: finished work is kept.")
        sys.exit(code)
    log(f"DONE {name} in {(time.time() - t0) / 3600:.2f} h")


if args.dry_run:
    tiles = {"STUNE": 200, "S500": 500, "R2000": 2000, "RFULL": 14932}
    new = 200 * 4 + len(LAMBDAS) * 200 * 12 + 500 * 12 + 2000 * 12 + (14932 - 2000) * 12
    scored = 500 * 12 + 2000 * 12 + 14932 * 12
    s_img = None
    g = os.path.join("runs", "bon", "RFULL_omega_base", "generation.json")
    if os.path.exists(g):
        rr = [r["s_per_image"] for r in json.load(open(g, encoding="utf-8"))["runs"] if "s_per_image" in r]
        s_img = max(rr) if rr else None
    log(f"images to generate and score with V3: {new:,}; to score with the evaluators: {scored:,}")
    if s_img:
        log(f"generation alone at the Study 2 rate ({s_img:.2f} s/image): {new * s_img / 3600:.0f} h; "
            f"V3 at ~0.12 s/image: {new * 0.124 / 3600:.0f} h; evaluators and analysis come on top")
else:
    from eotts.npzio import quarantine_broken
    moved = quarantine_broken([os.path.join("runs", "zo"), os.path.join(ROOT, "results", "zo")], log)
    log(f"file check: {len(moved)} unreadable file(s) moved aside")

py = sys.executable
zo = lambda *a: [py, os.path.join(ROOT, "scripts", "24_zo.py"), *a]


def search(name, *a):
    # One process per iteration (plus one for the batch check): on 2026-12-17 the second
    # TerraDiT renderer loaded in the same process ran at 23-28 s/image instead of 2.9.
    # A call with nothing left to do exits at once.
    for part in range(4):
        step(f"{name} (part {part + 1}/4)", zo("search", *a, "--max-iters", "1"))
step("STUNE tile list", zo("stune-list"))
step("STUNE samples 0-3", zo("base"))
for lam in LAMBDAS:
    search(f"STUNE search lambda {lam}", "--set", "STUNE", "--lam", str(lam))
step("choice of lambda", zo("tune"))
if not args.dry_run:
    log(f"lambda = {json.load(open(os.path.join(ROOT, 'results', 'zo', 'tuning.json'), encoding='utf-8'))['chosen_lambda']}")
for s in ("S500", "R2000", "RFULL"):
    search(f"{s} search", "--set", s)
    step(f"{s} evaluator scoring", zo("score", "--set", s))
    step(f"{s} analysis", [py, os.path.join(ROOT, "scripts", "25_analyze_zo.py"), "--set", s])
log("Study 3 part B complete: results/zo/")
