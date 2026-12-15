"""Protocol v3, amendment 2 (exploratory): score and analyse every VLM with every prompt variant.

    python scripts/27_run_grid.py                 # S500 and R2000; run the same command again after any interruption
    python scripts/27_run_grid.py --with-rfull    # also RFULL (about 2 days more)
    python scripts/27_run_grid.py --dry-run

Part A scored the plan of stage A1. The passes it left out are scored here: InternVL3-1B q2 and q3
(P2, P3), SmolVLM2-500M and -256M q2 (P2). Passes already scored are skipped. Each set is then
analysed with all 16 rules -> results/study3/<set>_grid.json and report_<set>_grid.md.
Stops at the first failing step. Log: runs/study3/runner_grid.log.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eotts.study3.verifiers import grid_plan

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--with-rfull", action="store_true")
args = ap.parse_args()
LOG = os.path.join("runs", "study3", "runner_grid.log")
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


try:
    import num2words  # noqa: F401
except ImportError:
    sys.exit("pip install num2words   (needed by the SmolVLM processor), then run again")
if not args.dry_run:
    from eotts.npzio import quarantine_broken
    moved = quarantine_broken([os.path.join("runs", "study3"), os.path.join(ROOT, "results", "study3")], log)
    moved += quarantine_broken([os.path.join("runs", "bon", f"{s}_omega_base", "scores") for s in ("S500", "R2000", "RFULL")],
                               log, only=lambda f: f.startswith("vlm3_") or f.endswith(".json"))
    log(f"file check: {len(moved)} unreadable file(s) moved aside")

py = sys.executable
passes = [a for p in grid_plan()["passes"] for a in ("--vlm-pass", p)]
for s in ["S500", "R2000"] + (["RFULL"] if args.with_rfull else []):
    step(f"{s} scoring (missing passes)", [py, os.path.join(ROOT, "scripts", "06_score_bon.py"), "--run",
                                           f"{s}_omega_base", "--components", "none", *passes])
    step(f"{s} analysis, all 16 rules", [py, os.path.join(ROOT, "scripts", "21_analyze_v3.py"), "--set", s, "--grid"])
step("tables", [py, os.path.join(ROOT, "scripts", "23_tables_v3.py")])
log("amendment 2 complete: results/study3/*_grid.json, tables.md")
