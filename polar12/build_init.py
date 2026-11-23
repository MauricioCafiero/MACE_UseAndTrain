"""Build the 12 A starting model from MACE-POLAR-1 and check it equals POLAR-1.

    KMP_DUPLICATE_LIB_OK=TRUE TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
      /Users/cafierom/python_mac/cafquant/.venv/bin/python polar12/build_init.py s [n_frames]

Writes polar12/polar1{s,m}_r12_init.model, then evaluates POLAR-1 (6 A graph)
and the extended model (12 A graph) on the n largest spice20k_c validation
frames, prints max |dE| and |dF|, and checks the new branch gets gradient.
Needs graph_longrange (cafquant's venv), like the other POLAR evaluations.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import polar12_modules  # noqa: E402  (must be importable to unpickle the saved model)
import mace.modules.extensions as ext  # noqa: E402

torch.set_num_threads(2)
# all frames are pbc F F F (real-space path); shrink the unused k-grid, as frame_errors.py does
_kv = ext.compute_k_vectors_flat
ext.compute_k_vectors_flat = lambda cut, cell, rcell: _kv(1e-6, cell, rcell)
from mace.calculators import MACECalculator  # noqa: E402

size = sys.argv[1] if len(sys.argv) > 1 else "s"
n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 10
base = Path.home() / ".cache" / "mace" / f"MACEPOLAR1{size.upper()}model"

if len(sys.argv) > 3:                         # verify an existing model, e.g. run_train12's dumped init
    out = Path(sys.argv[3]).resolve()
else:
    model = torch.load(base, map_location="cpu", weights_only=False)
    # stock POLAR-1 with only the r_max buffer at 12: the --foundation_model for run_train12.py
    # (run_train then builds every graph at 12 A; POLAR-1's own 6 A envelope still zeroes 6-12 A edges)
    model.r_max.fill_(12.0)
    torch.save(model, HERE / f"polar1{size}_r12buf.model")
    out = HERE / f"polar1{size}_r12_init.model"
    model = torch.load(base, map_location="cpu", weights_only=False)
    polar12_modules.extend_to_long(model)
    torch.save(model, out)
    print(f"wrote {out.relative_to(REPO)} and polar1{size}_r12buf.model  r_max={float(model.r_max)}")

calcs = {k: MACECalculator(model_paths=[str(p)], device="cpu", default_dtype="float64",
                           charges_key="charge", head="Default")
         for k, p in (("polar1", base), ("r12", out))}
zs = set(calcs["r12"].models[0].atomic_numbers.tolist())   # a fine-tune keeps only its data's elements
frames = read(REPO / "data" / "omol25_spice20k_c_valid.xyz", index=":", format="extxyz")
frames = sorted((a for a in frames if set(a.numbers) <= zs), key=len, reverse=True)[:n_frames]
print(f"{'nat':>4} {'q':>3} {'M':>3} {'edges6':>7} {'edges12':>8} {'dE meV/at':>10} {'max dF meV/A':>13}")
dEs, dFs = [], []
for at in frames:
    res = {}
    for k, c in calcs.items():
        a = at.copy()
        a.info["charge"], a.info["spin"] = at.info["total_charge"], at.info["total_spin"]
        a.calc = c
        res[k] = (a.get_potential_energy(), a.get_forces())
    d = np.linalg.norm(at.positions[:, None] - at.positions[None], axis=-1)
    e6, e12 = int(((d > 0) & (d < 6)).sum()), int(((d > 0) & (d < 12)).sum())
    dE = abs(res["r12"][0] - res["polar1"][0]) / len(at) * 1000
    dF = np.abs(res["r12"][1] - res["polar1"][1]).max() * 1000
    dEs.append(dE); dFs.append(dF)
    print(f"{len(at):4d} {int(at.info['total_charge']):3d} {int(at.info['total_spin']):3d} "
          f"{e6:7d} {e12:8d} {dE:10.2e} {dF:13.2e}")
print(f"max |dE| = {max(dEs):.2e} meV/atom   max |dF| = {max(dFs):.2e} meV/A")

# the new branch must be trainable: its zeroed last layer gets gradient from the energy
m = calcs["r12"].models[0]
for p in m.parameters():                      # the calculator freezes them
    p.requires_grad_(True)
a = frames[0].copy()
a.info["charge"], a.info["spin"] = a.info["total_charge"], a.info["total_spin"]
batch = calcs["r12"]._atoms_to_batch(a)
m.zero_grad()
e = m(calcs["r12"]._clone_batch(batch).to_dict(), compute_force=False)["energy"].sum()
e.backward()
for i, blk in enumerate(m.interactions):
    g = blk.conv_tp_weights_long.net[-1].weight.grad
    print(f"interaction {i}: |grad| of new branch last layer = {float(g.norm()):.3e}")
