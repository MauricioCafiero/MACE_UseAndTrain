"""Collect finished ORCA EnGrad jobs in polar12/label/ into extxyz for run_train12.py.

For every stem in label/meta.json whose <stem>.out says ORCA TERMINATED NORMALLY
and whose <stem>.engrad exists:
  REF_energy  = engrad total energy (Eh -> eV)
  REF_forces  = -engrad gradient   (Eh/bohr -> eV/A)
  total_charge, total_spin (= multiplicity), config_type = system, pbc F F F
on the centred geometry from <stem>.xyz (same keys as data/omol25_spice20k_c_*).

Split from meta.json: test systems -> test.xyz; training systems -> train.xyz,
with every 10th training frame (in stem order) -> valid.xyz. Unfinished or
failed jobs are counted and skipped, so this can be re-run as labels arrive.

    .venv/bin/python polar12/collect_labels.py      # -> polar12/label_data/{train,valid,test}.xyz
    .venv/bin/python polar12/collect_labels.py comt label_data_comtout   # comt held out instead
Optional argv: [1] comma-separated test systems (overrides meta.json's split; "-" = use meta.json), [2] output dir, [3] label dir (default label; e.g. scan_data).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from ase.io import read, write

EH_EV = 27.211386245988
BOHR_A = 0.529177210903

HERE = Path(__file__).resolve().parent
LABEL = HERE / (sys.argv[3] if len(sys.argv) > 3 else "label")
TEST_SYS = set(sys.argv[1].split(",")) if len(sys.argv) > 1 and sys.argv[1] != "-" else None
OUT = HERE / (sys.argv[2] if len(sys.argv) > 2 else "label_data")
meta = json.loads((LABEL / "meta.json").read_text())

sets = {"train": [], "valid": [], "test": []}
status = Counter()
n_train = 0
for stem in sorted(meta):
    m = meta[stem]
    d = LABEL / "orca" / stem
    out, eg = d / f"{stem}.out", d / f"{stem}.engrad"
    if not out.exists():
        status["not run"] += 1
        continue
    if "ORCA TERMINATED NORMALLY" not in out.read_text(errors="ignore") or not eg.exists():
        status["failed"] += 1
        print(f"FAILED {stem}")
        continue
    vals = [ln.split() for ln in eg.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    nat, energy = int(vals[0][0]), float(vals[1][0])
    grad = np.array([float(v[0]) for v in vals[2:2 + 3 * nat]]).reshape(nat, 3)
    zs = [int(v[0]) for v in vals[2 + 3 * nat:2 + 4 * nat]]
    at = read(d / f"{stem}.xyz")
    assert nat == len(at) and zs == list(at.numbers), f"{stem}: engrad atoms differ from xyz"
    at.info = {"REF_energy": energy * EH_EV, "total_charge": float(m["charge"]),
               "total_spin": float(m["mult"]), "config_type": m["system"], "stem": stem}
    at.arrays["REF_forces"] = -grad * EH_EV / BOHR_A
    at.pbc = False
    if (m["system"] in TEST_SYS) if TEST_SYS else m["split"] == "test":
        sets["test"].append(at)
    else:
        sets["valid" if n_train % 10 == 9 else "train"].append(at)
        n_train += 1
    status["done"] += 1

OUT.mkdir(exist_ok=True)
for name, frames in sets.items():
    if frames:
        write(OUT / f"{name}.xyz", frames, format="extxyz")
    per_sys = Counter(a.info["config_type"] for a in frames)
    print(f"{name}: {len(frames)} frames {dict(per_sys)}")
print(dict(status), f"of {len(meta)}")
