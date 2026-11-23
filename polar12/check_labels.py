"""PLAN step 2 (E0s) + a sanity check of the collected labels against stock POLAR-1.

1. POLAR-1's Default-head atomic energies vs our ORCA isolated atoms at the same
   level (longrange/atom_e0s/e0s_wb97mv_tzvpd.json). A large per-element gap
   would mean our ORCA settings differ from OMol25's.
2. POLAR-1 (6 A, stock) on a sample of label_data frames: per-frame energy
   offset per atom and force RMSE. If the labels are OMol25-level and parsed
   right, the offset is small and has no per-system trend.

    KMP_DUPLICATE_LIB_OK=TRUE TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=2 \
      ../cafquant/.venv/bin/python polar12/check_labels.py [s|m] [n_per_split] [model_path] [splits,comma,sep]
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from mace.calculators import MACECalculator

EH_EV = 27.211386245988
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
size = sys.argv[1] if len(sys.argv) > 1 else "s"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
model = sys.argv[3] if len(sys.argv) > 3 else str(Path.home() / ".cache" / "mace" / f"MACEPOLAR1{size.upper()}model")
splits = sys.argv[4].split(",") if len(sys.argv) > 4 else ["train", "valid", "test"]
sys.path.insert(0, str(HERE)); import polar12_modules  # noqa: F401  (fine-tuned models pickle these classes)

calc = MACECalculator(model_paths=[model],
                      device="cpu", default_dtype="float64", charges_key="charge", head="Default")
m = calc.models[0]
zs = m.atomic_numbers.tolist()
e0_model = m.atomic_energies_fn.atomic_energies.detach().numpy()
e0_model = e0_model[-1] if e0_model.ndim == 2 else e0_model   # [heads, elements]
orca = json.loads((REPO / "longrange" / "atom_e0s" / "e0s_wb97mv_tzvpd.json").read_text())["hartree"]
print("element  POLAR-1 E0 (eV)  ORCA atom (eV)  diff (eV)")
for z in (1, 6, 7, 8, 12, 15, 16):
    if str(z) in orca and z in zs:
        a, b = e0_model[zs.index(z)], orca[str(z)] * EH_EV
        print(f"{z:7d} {a:16.4f} {b:15.4f} {a - b:10.4f}")

rng = np.random.default_rng(0)
print(f"\nPOLAR-1-{size} vs labels ({n} random frames per split)")
print("split  sys    nat  q  M   dE/atom (meV)  F RMSE (meV/A)")
rows = []
for split in splits:
    frames = read(HERE / "label_data" / f"{split}.xyz", index=":")
    for i in rng.choice(len(frames), min(n, len(frames)), replace=False):
        at = frames[i]
        a = at.copy()
        a.info["charge"], a.info["spin"] = at.info["total_charge"], at.info["total_spin"]
        a.calc = calc
        dE = (at.info["REF_energy"] - a.get_potential_energy()) / len(at) * 1000
        dF = np.sqrt(np.mean((at.arrays["REF_forces"] - a.get_forces()) ** 2)) * 1000
        rows.append((at.info["config_type"], dE, dF))
        print(f"{split:5s} {at.info['config_type']:5s} {len(at):4d} {int(at.info['total_charge']):2d} "
              f"{int(at.info['total_spin']):2d} {dE:14.2f} {dF:15.1f}", flush=True)
print("\nper system: mean dE/atom (meV), std, mean F RMSE (meV/A)")
for s in sorted({r[0] for r in rows}):
    d = np.array([r[1] for r in rows if r[0] == s]); f = np.array([r[2] for r in rows if r[0] == s])
    print(f"{s:5s} n={len(d):3d}  {d.mean():8.2f} {d.std():7.2f} {f.mean():8.1f}")
