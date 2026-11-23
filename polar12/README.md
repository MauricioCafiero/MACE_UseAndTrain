# polar12: MACE-POLAR-1 extended to 12 Å message passing

Plan, status and next steps: **`PLAN.md`**. Longer explanation of the construction and of how POLAR differs from standard MACE: `METHOD.md` / `METHOD.pdf`.

Goal: fine-tune the published MACE-POLAR-1 with a 12 Å local cutoff on a small set of labelled large-system frames, starting from a model that **is** POLAR-1. POLAR-1-s is used for the first test; cafquant's production fine-tunes use POLAR-1-m.

## Why not just load the weights into an r_max = 12 model

POLAR-1's interaction block is `RealAgnosticResidualNonLinearInteractionBlock` (mace 0.3.16), built with `apply_cutoff=False`:

- `tp_weights = RadialMLP([Bessel(r), src_emb, tgt_emb]) * envelope(r)`. The radial MLP also sees both atoms' node embeddings (input 8 + 1024 = 1032 for -s), and it has biases and LayerNorm.
- `edge_density = tanh(density_fn([...])**2) * envelope(r)`, and messages are divided by `density·β + α`.
- The field-update maps and the local electron-energy readout are one-body: they take `edge_feats` but never use it. The electrostatics (GTO features, k-space cutoff) don't depend on the local r_max. `avg_num_neighbors` (30) is not used by this block.

Raising r_max stretches the Bessel features and gives weight to the 6–12 Å neighbours, and a stock 12 Å MLP can't represent POLAR-1's function exactly. `mace_run_train --foundation_model` also forces r_max to the foundation model's value.

## The construction (`polar12_modules.py`)

```
tp_weights = MLP_6 ([B_6(r),  src, tgt]) * env_6(r)      # POLAR-1, unchanged
           + MLP_12([B_12(r), src, tgt]) * env_12(r)     # new branch, last layer = 0
edge_density = tanh(density_fn([B_6, src, tgt])**2) * env_6(r)   # unchanged (6 Å only)
```

- `DualRadialEmbedding` outputs `[B_6, env_6, B_12]` as the edge features and passes `env_12` as the cutoff. `LongRangeNLInteraction` is the 0.3.16 block forward with the split added. Nothing in PolarMACE's own forward changes.
- `MLP_12` starts as a copy of `MLP_6`. Its Bessel columns are mapped exactly using B_6,n = √2·B_12,2n (16 Bessel functions at 12 Å), the odd columns are zero, and the last layer is zero, so it contributes nothing at step 0 and still gets gradient.
- Design choice: the edge density stays on the 6 Å neighbours. It can't be extended additively, because a zero-initialised term inside tanh(·²) gets no gradient.
- Saved models pickle these classes as `polar12_modules.*`. Put `polar12/` on `sys.path` (or `PYTHONPATH`) and import the module before `torch.load`. This applies to calculators, cafquant and the Modal image.

## Build and check

```sh
KMP_DUPLICATE_LIB_OK=TRUE TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  /Users/cafierom/python_mac/cafquant/.venv/bin/python polar12/build_init.py s 10
```

Run 2026-11-09 for POLAR-1-s (`build_init_s.log`), on the 10 largest `omol25_spice20k_c` validation frames (60 atoms, about 1.4k edges at 6 Å and 3.1k at 12 Å), float64:

| Check | Result |
|---|---|
| max \|ΔE\| vs POLAR-1-s | 0.00e+00 meV/atom |
| max \|ΔF\| vs POLAR-1-s | 1.78e-12 meV/Å |
| \|grad\| of new branch's last layer | 0.71 (trainable) |

Outputs (34 MB each; not in git):
- `polar1s_r12_init.model`: the extended model.
- `polar1s_r12buf.model`: stock POLAR-1-s with only its `r_max` buffer set to 12. This is the `--foundation_model` for training. On a 12 Å graph it is still exactly POLAR-1-s, because its own 6 Å envelope zeroes the 6–12 Å edges.

## Training (`run_train12.py`)

A drop-in replacement for `mace_run_train`. It follows cafquant's proven POLAR recipe (`cafquant/dft_check/legacy_reference/modal/polar_finetune.md`): `--model PolarMACE`, multihead fine-tuning with an OMol25 `--pt_train_file` replay set (without replay the foundation is destroyed), and E0s as an int-keyed literal or `foundation`. How it works:
1. The foundation passed in is `polar1{s,m}_r12buf.model`, so `run_train` builds every graph (train, valid, replay) at 12 Å and its r_max assert passes.
2. A wrapper around `configure_model` runs after the foundation weights are loaded. It resets the radial embedding to POLAR-1's 6 Å one and calls `extend_to_long`.
3. The unused k-grid is shrunk to k = 0, as in `code/modal_finetune.py`, so this is for non-periodic data only.
4. `POLAR12_DUMP_INIT=<path>` saves the model as built, before any training step.

### CPU smoke (`smoke.sh`, 2026-11-09, `smoke.log`)

POLAR-1-s. Data: 8 train, 4 valid and 16 replay frames of 20–40 atoms, taken from `omol25_spice20k_c`. Settings: 1 epoch, batch 2, 2 threads, float32, `--E0s=foundation`.

| Check | Result |
|---|---|
| Hook | 12 Å graphs, extended after the foundation load, 11 steps, `.model` saved |
| Built model (as dumped) vs POLAR-1-s, 4 × 60-atom frames | max \|ΔE\| 5.2e-6 meV/atom, max \|ΔF\| 2.1e-4 meV/Å (float32 weights; 0 in float64 above) |
| Saved model | `PolarMACE`, heads `['pt_head', 'Default']`, r_max 12, extended blocks intact, new branch's last layer has moved off zero (\|W\|max 9.6e-4) |
| Cost | 17 s wall; peak memory 2.0 GB |

The saved `config.yaml` (from `extract_config_mace_model`) describes the 6 Å branch only and can't rebuild the model. Load the pickled `.model`.

## Still to do

- Labelled large-system frames, and an OMol25 replay set (cafquant's `make_replay_omol25.py`, centred).
- A Modal entrypoint: the image needs `polar12/` added and on `sys.path`, plus cafquant's `graph_longrange` and `nvalchemiops` copies, as in `code/modal_finetune.py`'s `polar_image`. Measure memory per frame on the largest labelled frames before choosing a GPU.
