"""Run all of Study 3, part A (protocol v3), one step after the other.

    python scripts/22_run_study3.py              # everything; run the same command again after any interruption
    python scripts/22_run_study3.py --dry-run    # print the steps and what is already done

Steps, in order (each one resumes where it stopped and skips what is finished):
  1. stage A1 on real tiles: every model × every pass  (scripts/20_vlm_prompt_validity.py)
     -> results/study3/validity.json, with the scoring plan fixed by the protocol rule
  2. S500: score the plan's passes, then analyse        (06_score_bon.py, 21_analyze_v3.py)
  3. R2000: score the plan's passes, then analyse       (early results on Git-Rand)
  4. RFULL: score the plan's passes, then analyse
Stops at the first step that fails; nothing after it runs. Log: runs/study3/runner.log.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

VALIDITY = os.path.join(ROOT, "results", "study3", "validity.json")
LOG = os.path.join("runs", "study3", "runner.log")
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


try:                                        # the SmolVLM processor needs it; fail now, not hours in
    import num2words  # noqa: F401
except ImportError:
    sys.exit("pip install num2words   (needed by the SmolVLM processor), then run again")

# after a power cut: a file cut short cannot be read; move it aside so its step redoes it
from eotts.npzio import quarantine_broken
if not args.dry_run:
    moved = quarantine_broken([os.path.join("runs", "study3"), os.path.join(ROOT, "results", "study3")], log)
    moved += quarantine_broken([os.path.join("runs", "bon", r, "scores") for r in      # Study 3 files only
                                ("S500_omega_base", "R2000_omega_base", "RFULL_omega_base")], log,
                               only=lambda f: f.startswith("vlm3_") or f.endswith(".json"))
    log(f"file check: {len(moved)} unreadable file(s) moved aside")

py = sys.executable
step("A1 validity on real tiles", [py, os.path.join(ROOT, "scripts", "20_vlm_prompt_validity.py")])
if args.dry_run and not os.path.exists(VALIDITY):
    log("(dry run) the scoring plan exists only after step 1")
    sys.exit(0)
plan = json.load(open(VALIDITY, encoding="utf-8")).get("plan")
if plan is None:
    log("validity.json has no plan: step 1 did not finish")
    sys.exit(1)
log("plan: passes " + ", ".join(plan["passes"]) + " | rules " + ", ".join(plan["rules"]))
passes = [a for p in plan["passes"] for a in ("--vlm-pass", p)]
score = lambda run: [py, os.path.join(ROOT, "scripts", "06_score_bon.py"), "--run", run, "--components", "none", *passes]
analyze = lambda s: [py, os.path.join(ROOT, "scripts", "21_analyze_v3.py"), "--set", s]

step("S500 scoring", score("S500_omega_base"))
step("S500 analysis", analyze("S500"))
step("R2000 scoring", score("R2000_omega_base"))
step("R2000 analysis", analyze("R2000"))
step("RFULL scoring", score("RFULL_omega_base"))
step("RFULL analysis", analyze("RFULL"))
log("Study 3 part A complete: results/study3/")
