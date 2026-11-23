#!/usr/bin/env python3
"""Pick the next bruticus batch: never-attempted jobs from the tail of
jobs.txt, sized by empirical nearest-band median wall time to hit a target
number of hours. Writes the chosen stems (one per line) to stdout, or
nothing if the remaining pool is exhausted.
"""
import json, re, os, sys, statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

TARGET_HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5
CLAIMANT = sys.argv[2] if len(sys.argv) > 2 else "unknown"

meta = json.load(open("meta.json"))
jobs = [l.strip() for l in open("jobs_full.txt") if l.strip()]

# Claims: stems currently in flight on some machine, so two machines never
# pick the same job. {stem: machine}. Cleared by the orchestrator on copy-back.
CLAIM_FILE = "claims.json"
claims = json.load(open(CLAIM_FILE)) if os.path.exists(CLAIM_FILE) else {}

done_times = {}
for line in open("run_log.txt"):
    m = re.search(r"DONE \d+/\d+ (\S+) rc=(\d+) wall=(\d+)s", line)
    if m and int(m.group(2)) == 0:
        done_times[m.group(1)] = int(m.group(3))

extra_times = json.load(open("extra_times.json")) if os.path.exists("extra_times.json") else {}
all_times = {**done_times, **extra_times}

def _fully_complete(s):
    """A job counts as done only if ORCA finished cleanly AND wrote a
    non-empty .engrad -- the energy line alone can be present in a run that
    was killed during the gradient stage (see sult_001)."""
    o = f"orca/{s}/{s}.out"
    g = f"orca/{s}/{s}.engrad"
    if not os.path.exists(o):
        return False
    t = open(o, errors="replace").read()
    return ("FINAL SINGLE POINT ENERGY" in t
            and "ORCA TERMINATED NORMALLY" in t
            and os.path.exists(g) and os.path.getsize(g) > 0)

complete_now = set(s for s in jobs if _fully_complete(s))
remaining = [s for s in jobs if s not in complete_now]
# A recorded timing means "attempted", not "finished" -- a job that was
# attempted but is not fully complete must stay pickable. Only genuine
# completion or another machine's live claim removes a stem from the pool.
claimed = set(claims.keys())
tail_candidates = [s for s in remaining if s not in claimed]

if not tail_candidates:
    sys.exit(0)

by_n = defaultdict(list)
for s, w in all_times.items():
    if s in meta:
        by_n[meta[s]["natoms"]].append(w)

def nearest_band_median(n, window=5):
    vals = []
    for nn, ws in by_n.items():
        if abs(nn - n) <= window:
            vals += ws
    return statistics.median(vals) if vals else 3000

TARGET = TARGET_HOURS * 3600
chunk = []
cum = 0
for s in reversed(tail_candidates):
    n = meta[s]["natoms"]
    est = nearest_band_median(n)
    chunk.append(s)
    cum += est
    if cum >= TARGET:
        break
chunk.reverse()

# record the claim so the other machine's picker skips these
for s in chunk:
    claims[s] = CLAIMANT
json.dump(claims, open(CLAIM_FILE, "w"), indent=1)

for s in chunk:
    print(s)
print(f"# estimated total: {cum/3600:.1f}h, {len(chunk)} jobs, natoms range {min(meta[s]['natoms'] for s in chunk)}-{max(meta[s]['natoms'] for s in chunk)} [claimed by {CLAIMANT}]", file=sys.stderr)
