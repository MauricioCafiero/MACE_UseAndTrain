"""Scan curves (scan_data/, from make_scan_inputs.py) vs the wB97M-V labels, in kcal/mol.

Every curve is referenced to its own farthest point (pair d = +14 A, beyond the
12 A cutoff; trimer d = +8 A), so dE(d) = E(d) - E(far) is the interaction energy
relative to separated fragments, and per-atom offsets cancel. Reported per system
and kind: RMSE of dE over the non-far points; mean signed error of dE nearest
contact (smallest d >= 0 in the grid: +0.5 A for pairs, +2 A for trimers; the
parent d = 0 geometry is an MBE label, not a scan frame); and mean signed error
over the 4-9 A tail points (pairs only).

Per-frame model energies are cached in mbe_out/scan_<name>.json (delete to recompute).

    OMP_NUM_THREADS=6 KMP_DUPLICATE_LIB_OK=TRUE ../../cafquant/.venv/bin/python scan_vs_labels.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import polar12_modules  # noqa: F401,E402  (fine-tuned models pickle these classes)
from mace.calculators import MACECalculator  # noqa: E402

KCAL = 23.060548
MODELS = {"base 6->12": str(HERE / "polar1s_r12_init.model"),
          "p12s-ft scan": str(HERE / "cluster/runs/p12s_ft_scan/p12s_ft_scan.model"),   # run 5
          "p12s-frz scan": str(HERE / "cluster/runs/p12s_frz_scan/p12s_frz_scan.model")}   # run 6

meta = json.loads((HERE / "scan_data" / "meta.json").read_text())
frames = {}
split_of = {}
for split in ("train", "valid"):
    for a in read(HERE / "scan_data_xyz" / f"{split}.xyz", index=":"):
        frames[a.info["stem"]] = a
        split_of[a.info["stem"]] = split
E = {"wB97M-V labels": {s: a.info["REF_energy"] for s, a in frames.items()}}

for name, path in MODELS.items():
    if not Path(path).exists():
        print(f"({name}: {path} not found, skipped)")
        continue
    cache = HERE / "mbe_out" / f"scan_{name}.json"
    e = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [s for s in frames if s not in e]
    if todo:
        calc = MACECalculator(model_paths=[path], device="cpu", default_dtype="float64",
                              charges_key="charge", head="Default")
        for k, s in enumerate(todo):
            a = frames[s].copy()
            a.info["charge"], a.info["spin"] = frames[s].info["total_charge"], frames[s].info["total_spin"]
            a.calc = calc
            e[s] = a.get_potential_energy()
            if k % 50 == 49:
                cache.write_text(json.dumps(e))
                print(f"  {name}: {k + 1}/{len(todo)}", flush=True)
        cache.write_text(json.dumps(e))
    E[name] = e

# curves: (system, kind, parent) -> {d: stem}
curves = defaultdict(dict)
for s, m in meta.items():
    if s in frames:
        curves[(m["system"], m["kind"], m["frame"])][m["d"]] = s


def dE(name, curve):
    far = max(curve)
    return {d: (E[name][s] - E[name][curve[far]]) * KCAL for d, s in curve.items() if d != far}


ref = "wB97M-V labels"
print("\n| system | kind | curves | method | RMSE dE | err dE contact | err dE tail (4-9 A) | label dE contact |")
print("|---|---|---|---|---|---|---|---|")
for sysname in ("sult", "comt", "aldh"):
    for kind in ("pair", "triple"):
        cs = [c for (s, k, _), c in curves.items() if s == sysname and k == kind and len(c) > 1]
        if not cs:
            continue
        for name in E:
            if name == ref:
                continue
            err, ec, et, lc = [], [], [], []
            for c in cs:
                r, p = dE(ref, c), dE(name, c)
                err += [p[d] - r[d] for d in r]
                dc = min(d for d in r if d >= 0)
                ec.append(p[dc] - r[dc]); lc.append(r[dc])
                et += [p[d] - r[d] for d in r if 4 <= d <= 9]
            print(f"| {sysname} | {kind} | {len(cs)} | {name} | {np.sqrt(np.mean(np.square(err))):.2f} | "
                  f"{np.mean(ec):+.2f} | {np.mean(et) if et else float('nan'):+.2f} | {np.mean(lc):+.2f} |")
