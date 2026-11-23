# Extending MACE-POLAR-1 from 6 Å to 12 Å message passing

How the published POLAR-1 weights are placed inside a 12 Å model so that the new model starts out identical to POLAR-1. The second part explains how POLAR differs from standard MACE. Code: `polar12/polar12_modules.py`, `build_init.py` and `run_train12.py`. Status and plan: `PLAN.md`.

## 1. Standard MACE in brief

A standard MACE model writes the energy as a sum of atomic terms:

```
E = Σ_i E0(Z_i) + Σ_i E_i(environment of i)
```

- E0 is a fixed reference energy per element.
- E_i depends only on atoms within the cutoff r_max. With T interaction layers, the information reaching an atom comes from at most T·r_max away.

Each interaction layer builds edge features for every pair i–j within r_max:

- **Angular part:** spherical harmonics Y(r̂_ij).
- **Radial part:** n Bessel functions, multiplied by a smooth polynomial envelope that goes to zero at r_max:
  ```
  B_n(r) = sqrt(2/r_max) · sin(nπr/r_max) / r ,        n = 1..N
  env(r) = 1 − (p+1)(p+2)/2·x^p + p(p+2)·x^(p+1) − p(p+1)/2·x^(p+2),   x = r/r_max
  ```

A radial MLP turns the enveloped Bessel vector into the weights of a tensor product between neighbour features and Y(r̂_ij). The messages are summed over neighbours and divided by a fixed constant, the average number of neighbours. A symmetric product (body order up to 4) then combines them into new atomic features, and a readout gives E_i.

Standard MACE has no notion of total charge or spin and no explicit electrostatics. Anything beyond T·r_max is invisible to it.

## 2. How POLAR differs from standard MACE

MACE-POLAR-1 (`PolarMACE` in mace-torch 0.3.16) keeps a MACE backbone for the short-range energy. On top of that it adds an explicit charge model, a self-consistent response to the electrostatic field, and a Coulomb energy with no cutoff. The figures below are for POLAR-1-s, read from the loaded model.

### 2.1 Inputs

In addition to positions and elements, every structure carries a total charge Q and a spin multiplicity M. Both enter the model directly. Standard MACE has no such inputs, so it cannot tell a neutral molecule from its ion at the same geometry.

### 2.2 The short-range backbone

- POLAR-1-s has 1 interaction layer, 512 scalar channels (L = 0), 8 Bessel functions, envelope power p = 5, r_max = 6 Å, 83 elements and 8.05 M parameters. POLAR-1-m has 2 interaction layers.
- The interaction block (`RealAgnosticResidualNonLinearInteractionBlock`) differs from the standard one in three ways that matter here:
  1. **The radial MLP sees the elements.** Its input is [B(r), sender element vector, receiver element vector], which is 8 + 512 + 512 = 1032 numbers for -s. It has biases and LayerNorm (Linear → LayerNorm → SiLU, four layers, output 2048).
  2. **The envelope is applied after the MLP, not to the Bessel input** (`apply_cutoff=False`):
     ```
     tp_weights = MLP([B(r), src, tgt]) · env(r)
     ```
     This is necessary because an MLP with biases and LayerNorm does not give zero at r_max even when its radial input is zero.
  3. **The normalisation is learned per atom.** Instead of dividing by a fixed average neighbour count, each message sum is divided by a learned edge density ρ_i, where d is a small MLP and α, β are learned scalars (−s: α = 67.3, β = −0.040). The fixed `avg_num_neighbors` is stored but not used by this block.
     ```
     ρ_i = Σ_j tanh( d([B(r_ij), src, tgt])² ) · env(r_ij)
     message_i = W · Σ_j (...) / (β·ρ_i + α)
     ```
- Each layer's atomic energies are scaled and shifted, as in `ScaleShiftMACE`.

### 2.3 Atomic charge densities

- Each atom carries two Gaussian-smeared charge distributions, one for each spin channel (α and β). Each has a monopole and a dipole (l ≤ 1, width 1.5 Å).
- Their starting values are linear maps of the atomic features, summed over the interaction layers.
- **Total charge and spin are then enforced exactly.** A per-atom weight f_i ≥ 0 is predicted for each channel and normalised to sum to one; it plays the role of a Fukui function. The missing charge in each channel is shared out according to f_i:
  ```
  q_i,α ← q_i,α + f_i,α · [ (Q + (M−1))/2 − Σ_k q_k,α ]
  q_i,β ← q_i,β + f_i,β · [ (Q − (M−1))/2 − Σ_k q_k,β ]
  ```

### 2.4 Self-consistent response to the field

- From the current charge densities, the model computes the electrostatic potential and field at every atom, smeared with Gaussians of width 1.5 and 3.0 Å (l ≤ 1). For an isolated molecule these are evaluated over all atom pairs in real space, **with no cutoff**. A periodic system uses a reciprocal-space sum.
- A per-atom update map takes the atom's features, the potential and field it feels, and its current charges, and returns a correction to its charges plus new Fukui weights. The totals are then re-imposed as above.
- POLAR-1 runs 2 of these update steps. This is how it represents polarisation and charge transfer driven by distant atoms: a charge 20 Å away changes the potential on atom i, and that changes q_i.
- The update maps are **one-body**: they receive the edge features in their signature but don't use them.

### 2.5 Energy

```
E = Σ_i E0(Z_i)                         reference energies
  + Σ_i E_i^local                       MACE backbone (scaled and shifted)
  + Σ_i ε_i(q_i⁰, q_i, potential_i)      one-body "local electron energy" readout
  + E_Coulomb[ final smeared charges ]   all pairs, no cutoff (self-interaction included)
  + E_ext · μ                            only if an external field is applied
```

Forces are −∂E/∂r by automatic differentiation of the whole expression, including the charge updates.

### 2.6 Where the 6 Å limit sits

Only the backbone's message passing (§2.2) and the starting charges built from it are limited by r_max. The Coulomb term, the potentials and the update loop already reach every atom. What the 6 Å limit restricts is how far the **local chemistry** that sets the charges, and the non-electrostatic part of the energy, can see. Raising it to 12 Å is the change studied here.

## 3. Why the 6 Å weights can't simply be loaded into a 12 Å model

Building a stock PolarMACE with r_max = 12 Å and copying the POLAR-1 weights in changes the function in three places:

- **The Bessel functions stretch.** B_n at 12 Å oscillates half as fast as at 6 Å, so the first MLP layer sees different numbers at every distance.
- **The envelope moves.** env_12(r) is not zero between 6 and 12 Å, so pairs that POLAR-1 ignored now send messages, through an MLP that was never trained on them.
- **The learned density ρ_i picks up the extra neighbours as well,** which changes the normalisation of every message.

The radial MLP takes element vectors as input and contains LayerNorm. So no rescaling of a 1-D radial function, and no fit of a 12 Å MLP to the 6 Å one, can reproduce it exactly. A model that is only approximately POLAR-1 at the start would lose part of what the small fine-tuning set can't teach back.

## 4. The construction: an added 12 Å branch that starts at zero

Each interaction block keeps POLAR-1's 6 Å radial path untouched and gets a second, parallel 12 Å path:

```
tp_weights = MLP_6 ([B_6(r),  src, tgt]) · env_6(r)       POLAR-1, unchanged
           + MLP_12([B_12(r), src, tgt]) · env_12(r)      new, output layer = 0
ρ_i        = Σ_j tanh( d([B_6(r_ij), src, tgt])² ) · env_6(r_ij)      unchanged
```

- The neighbour list is built at 12 Å.
- On pairs beyond 6 Å, env_6 = 0, so the original path contributes nothing there, exactly as in POLAR-1.

### 4.1 Starting MLP_12 from MLP_6

- MLP_12 is a copy of MLP_6, with its input layer widened from 8 to 16 Bessel columns.
- The Bessel functions at the two cutoffs are related exactly:
  ```
  B_6,n(r) = sqrt(2/6)·sin(nπr/6)/r = sqrt(2) · sqrt(2/12)·sin(2nπr/12)/r = sqrt(2) · B_12,2n(r)
  ```
- So the old weight column for B_6,n is placed, multiplied by √2, in the column for B_12,2n. The odd columns B_12,1, B_12,3, … start at zero. The element columns and biases are copied unchanged.
- Within 6 Å, MLP_12's first layer therefore computes exactly what MLP_6's does. Its hidden features start as meaningful functions of distance and element pair, not as random numbers.

### 4.2 Zero output, but not zero gradient

- The last linear layer of MLP_12 (weights and bias) is set to zero, so the new path adds exactly nothing at step 0 and **the extended model is POLAR-1**.
- The gradient of the energy with respect to that layer's weights is (hidden features of MLP_12) × env_12 × (sensitivity of the energy to tp_weights). This is non-zero, so training moves it from the first step.
- A zero-initialised layer *inside* the network would get no gradient. One at the output does.

### 4.3 Why the learned density stays at 6 Å

The same trick doesn't work for ρ_i. A term added inside tanh(x²) starting at x = 0 has derivative 2x·sech²(x²) = 0, so it would never leave zero. The normalisation therefore keeps counting only the 6 Å neighbours. The 6–12 Å messages are divided by the same ρ_i as the short-range ones. This is a deliberate choice, to be revisited only if training shows the normalisation is the limit.

### 4.4 What else had to change

- The edge-feature vector passed between modules becomes [B_6 (8), env_6 (1), B_12 (16)], and the block's cutoff argument becomes env_12. This is in `DualRadialEmbedding`.
- The interaction block's forward method is mace 0.3.16's, with only the split of that vector and the two lines above changed (`LongRangeNLInteraction`).
- The field update maps and the local electron energy are one-body and ignore the edge features, so they need no change. The electrostatics don't depend on r_max at all.
- The model's `r_max` buffer is set to 12, so calculators build 12 Å neighbour lists.

## 5. Checks

POLAR-1-s, 10 largest frames of the `omol25_spice20k_c` validation set (60 atoms; about 1.4 k pairs within 6 Å and 3.1 k within 12 Å).

| Check | Result |
|---|---|
| max \|ΔE\| extended vs POLAR-1-s, float64 | 0 meV/atom |
| max \|ΔF\| extended vs POLAR-1-s, float64 | 1.8 × 10⁻¹² meV/Å |
| Gradient norm on MLP_12 output layer | 0.71 (trainable) |
| Same model built inside `mace_run_train`, float32 | \|ΔE\| 5 × 10⁻⁶ meV/atom, \|ΔF\| 2 × 10⁻⁴ meV/Å |
| After 1 training epoch (CPU smoke) | output layer has moved off zero (\|W\|max 9.6 × 10⁻⁴); saved model reloads with the 12 Å branch intact |

## 6. How it is trained

- `mace_run_train --foundation_model` insists that the new model has the foundation's r_max. So the foundation passed in is POLAR-1 with only its r_max buffer set to 12 (`polar1s_r12buf.model`).
  - On a 12 Å neighbour list that model is still exactly POLAR-1, because its own 6 Å envelope zeros the longer pairs.
  - This makes `mace_run_train` build every training, validation and replay graph at 12 Å.
- `run_train12.py` wraps the model set-up step. After the foundation weights are loaded, it restores POLAR-1's 6 Å radial basis and applies the construction in §4.
- Training follows cafquant's POLAR recipe: two heads, with OMol25 frames replayed alongside the new data so that the original accuracy isn't lost (without replay, cafquant's earlier fine-tunes lost most of their accuracy on S66), and E0s taken from the foundation.
- New data: ωB97M-V/def2-TZVPD energies and forces on cafquant's capped 2- and 3-body binding-site fragments. ddc is held out as the test system (`PLAN.md` step 1).

## 7. Caveats

- Saved models contain the classes `polar12_modules.*`. Put `polar12/` on the Python path and import the module before loading.
- The `config.yaml` that `mace_run_train` writes describes only the 6 Å branch and can't rebuild the model. Load the saved `.model` file instead.
- The k-space grid is reduced to k = 0 in training, so the current set-up is for non-periodic systems only.
- For POLAR-1-m (2 layers), the backbone's reach grows from 12 Å to 24 Å.
