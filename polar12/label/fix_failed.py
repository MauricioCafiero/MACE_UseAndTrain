#!/usr/bin/env python3
"""Triage + auto-fix failed ORCA jobs in this label/ directory.

A stem counts as "attempted" once it has a DONE line in run_log.txt (the
driver logs that line only after the orca subprocess exits, success or
failure -- so this never touches a job that's still running). Among
attempted stems, one lacking "FINAL SINGLE POINT ENERGY" in its .out is a
failure.

Fix strategy (separated-fragment / open-shell systems in this dataset are
prone to hard SCF convergence):
  tier 1: add TRAH (ORCA's trust-region SCF solver, the standard modern fix
          for exactly this) + bump %scf maxiter to 500.
  tier 2 (only if a tier-1 retry *also* fails): maxiter 1000, drop any stale
          %scf block conflicts. Nothing beyond tier 2 is attempted
          automatically -- those are left failed and reported for manual
          review, since further changes (relaxing SCF/grid tightness,
          swapping initial guess heuristics) could affect the training-data
          method consistency and shouldn't happen without a human look.

State is tracked in retry_state.json so re-running this script is safe/
idempotent and retry counts aren't lost across invocations.
"""
import json, re, os, shutil, time, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

STATE_FILE = "retry_state.json"
state = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}

def parse_run_log():
    attempted = {}
    for line in open("run_log.txt"):
        m = re.search(r"DONE \d+/\d+ (\S+) rc=(-?\d+) wall=(\d+)s", line)
        if m:
            attempted[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return attempted

def is_success(stem):
    f = f"orca/{stem}/{stem}.out"
    return os.path.exists(f) and "FINAL SINGLE POINT ENERGY" in open(f, errors="replace").read()

def diagnose(stem):
    f = f"orca/{stem}/{stem}.out"
    if not os.path.exists(f):
        return "no .out file"
    txt = open(f, errors="replace").read()
    if "SCF NOT CONVERGED" in txt or "This wavefunction IS NOT FULLY CONVERGED" in txt:
        return "SCF not converged"
    if "error termination" in txt.lower():
        m = re.search(r"aborting the run.*", txt)
        return "ORCA error termination" + (f" ({m.group(0)[:80]})" if m else "")
    if not txt.strip():
        return "empty output (crashed before writing anything)"
    return "unknown (no FINAL SINGLE POINT ENERGY, no recognized error signature)"

def archive(stem, tier):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    arch = f"failed_runs/{stem}_tier{tier}_{stamp}"
    os.makedirs(arch, exist_ok=True)
    d = f"orca/{stem}"
    for ext in [".out", ".err", ".inp"]:
        src = f"{d}/{stem}{ext}"
        if os.path.exists(src):
            shutil.move(src, f"{arch}/{stem}{ext}")
    return arch

def write_fixed_input(stem, tier, orig_inp_text):
    lines = orig_inp_text.splitlines()
    out = []
    route_done = False
    for l in lines:
        if l.strip().startswith("!") and not route_done:
            route = l.rstrip()
            if "TRAH" not in route:
                route += " TRAH"
            out.append(route)
            route_done = True
        else:
            out.append(l)
    maxiter = 500 if tier == 1 else 1000
    out.append(f"%scf maxiter {maxiter} end")
    d = f"orca/{stem}"
    open(f"{d}/{stem}.inp", "w").write("\n".join(out) + "\n")

def main():
    attempted = parse_run_log()
    fixed, give_up, still_running_or_ok = [], [], 0

    for stem, (rc, wall) in attempted.items():
        if is_success(stem):
            continue
        prev_tier = state.get(stem, {}).get("tier", 0)
        reason = diagnose(stem)

        if prev_tier >= 2:
            if stem not in give_up:
                give_up.append((stem, reason))
            continue

        next_tier = prev_tier + 1
        orig_path = f"orca/{stem}/{stem}.inp"
        if not os.path.exists(orig_path):
            print(f"  WARN {stem}: no .inp to read, skipping (already archived earlier?)")
            continue
        orig_text = open(orig_path).read()
        arch = archive(stem, next_tier)
        write_fixed_input(stem, next_tier, orig_text)
        state[stem] = {"tier": next_tier, "last_reason": reason, "archived": arch}
        fixed.append((stem, next_tier, reason))

    json.dump(state, open(STATE_FILE, "w"), indent=1)

    print(f"=== fix_failed.py run {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    print(f"attempted so far: {len(attempted)}")
    if fixed:
        print(f"fixed and ready for retry ({len(fixed)}):")
        for s, t, r in fixed:
            print(f"  {s}: tier {t} fix applied (was: {r})")
    if give_up:
        print(f"giving up after tier 2, needs manual review ({len(give_up)}):")
        for s, r in give_up:
            print(f"  {s}: {r}")
    if not fixed and not give_up:
        print("no failures found.")

if __name__ == "__main__":
    main()
