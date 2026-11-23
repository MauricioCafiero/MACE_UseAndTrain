"""mace_run_train with MACE-POLAR-1 extended exactly to 12 A message passing.

Same arguments as mace_run_train, following cafquant's proven POLAR recipe
(dft_check/legacy_reference/modal/polar_finetune.md): --model PolarMACE,
--foundation_model, --pt_train_file <OMol25 replay>, int-keyed --E0s literal
(or --E0s=foundation). Pass polar12/polar1{s,m}_r12buf.model (from
build_init.py) as --foundation_model: its r_max buffer is 12, so run_train
builds every graph at 12 A and its r_max assert passes. After configure_model
has loaded the foundation weights, the radial embedding is reset to POLAR-1's
6 A one and polar12_modules.extend_to_long adds the zero-initialised 12 A branch.

    python polar12/run_train12.py --name ... --model PolarMACE \
        --foundation_model polar12/polar1s_r12buf.model ...

Set POLAR12_FREEZE=1 to freeze every foundation parameter and train only the
12 A branch (polar12_modules.freeze_foundation). Set POLAR12_DUMP_INIT=<path> to save the model as built, before any training
step (check it with build_init.py s <n> <path>). Non-periodic data only: the
unused PolarMACE k-grid is shrunk to k=0, as in code/modal_finetune.py.
"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import polar12_modules  # noqa: E402

import mace.modules.extensions as ext  # noqa: E402

_kv = ext.compute_k_vectors_flat
ext.compute_k_vectors_flat = lambda cut, cell, rcell: _kv(1e-6, cell, rcell)

import mace.cli.run_train as rt  # noqa: E402
from mace.modules.blocks import RadialEmbeddingBlock  # noqa: E402

R_SHORT = 6.0            # MACE-POLAR-1 s/m/l local cutoff
_configure_model = rt.configure_model


def configure_model(args, *a, **kw):
    model, output_args = _configure_model(args, *a, **kw)
    re = model.radial_embedding
    model.radial_embedding = RadialEmbeddingBlock(
        r_max=R_SHORT, num_bessel=re.out_dim, num_polynomial_cutoff=int(re.cutoff_fn.p),
        radial_type="bessel", apply_cutoff=False)
    polar12_modules.extend_to_long(model, float(model.r_max), num_bessel_long=2 * re.out_dim)
    print(f"polar12: extended to r_max={float(model.r_max)} "
          f"({len(model.interactions)} interaction block(s))", flush=True)
    if os.environ.get("POLAR12_FREEZE"):
        n, tot = polar12_modules.freeze_foundation(model)
        print(f"polar12: foundation frozen; trainable {n:,} of {tot:,} parameters", flush=True)
    if os.environ.get("POLAR12_DUMP_INIT"):
        torch.save(model, os.environ["POLAR12_DUMP_INIT"])
    return model, output_args


rt.configure_model = configure_model
sys.argv[0] = "mace_run_train"
rt.main()
