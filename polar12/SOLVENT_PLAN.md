# Plan: solvent-conditioned POLAR at 12 Å

Written 2026-11-12. This is the stage after `PLAN.md` (the 12 Å vacuum fine-tune). Method of the 12 Å extension: `METHOD.md`.

## Goal

A single MLIP that has:
- POLAR's explicit charges, spin and Coulomb energy;
- 12 Å message passing;
- conditioning on an implicit solvent.

With the solvent off (vacuum, ε = 1) it must be exactly the 12 Å vacuum model. That model itself starts as POLAR-1.

## Why build on POLAR12 rather than ConSolv

ConSolv (the base of the sibling repo `../MLISP`) is a JAX/haiku MACE:
- 5 Å cutoff and 2 layers, so its reach is 10 Å;
- `64x0e + 32x1o` features, max_ell 3, correlation 3;
- trained on SPICE at ωB97M-D3(BJ)/def2-TZVPPD, in nm and kJ/mol;
- no charges, spin or electrostatics.

Its weights can't be moved into POLAR: the framework, architecture, level of theory and units all differ. A port into mace-torch would give a plain MACE without POLAR's charge model.

What carries over is ConSolv's **design**:
- solvent descriptors (15 RDKit descriptors, 147 solvents);
- where the solvent enters: the node embedding, a multiplicative change to the radial input `rbf·(1+y)`, and the output.

MLISP's **lessons** carry over too:
- the delta scheme works best;
- the published ConSolv gets the solvent ordering of binding energies wrong on rotaxanes;
- training on ALPB moves it the right way.

## Where the solvent enters POLAR

Every addition starts at zero, so that solvent = vacuum reproduces the 12 Å vacuum model exactly (the same approach as the 12 Å branch, `METHOD.md` §4).

1. **Electrostatic solvation through POLAR's own charges.** Add a reaction-field energy of the Generalized Born type (the same family as ALPB):
   ```
   E_pol = −½ (1 − 1/ε) Σ_ij q_i q_j / f_GB(r_ij, R_i, R_j)
   ```
   - The Born radii R_i are predicted from the atomic features.
   - (1 − 1/ε) = 0 in vacuum, so the start is exact without any special initialisation. Optionally gate it with a learnable scale for a softer start.
   - This is the physical long-range solvent term. ConSolv can't have it, because it has no charges.
2. **Solvent-dependent charges.** Feed the reaction-field potential, and optionally the solvent descriptors, into POLAR's charge-update loop. Then the charges polarise differently in water than in hexane. The descriptor input starts at zero.
3. **Short-range, non-electrostatic effects (cavity, dispersion, H-bonding), as ConSolv does it.**
   - The solvent descriptor vector modulates the node embedding, the radial input and the readout.
   - Each is an added term whose output layer starts at zero.
   - Descriptors rather than a per-solvent lookup table let the model interpolate to solvents it hasn't seen.
   - Descriptor table: MLISP's `upstream/descriptor.csv` (ConSolv's). It has no licence, so read it locally and don't commit it here.

## Order of work

1. **Finish the 12 Å vacuum fine-tune** (`PLAN.md`). The solvent part is trained on top of the final vacuum model.
2. **Write the solvent module** in PyTorch next to `polar12_modules.py`, in this repo (not MLISP, which is JAX).
   - Check exactness: solvent = vacuum must give ΔE = ΔF = 0 against the vacuum model, in float64.
   - Check that every new part receives gradient.
3. **Labels: relabel the same geometries** (the 750 MBE frames in `label/`, and optionally MLISP's rotaxane frames) in a few solvents spanning ε: water, DMSO, acetone, chloroform and hexane, as in MLISP.
   - **Consistent option:** the same ωB97M-V/def2-TZVPD with CPCM or SMD in ORCA, energies and gradients. This is about one more full labelling run per solvent, so it's expensive. Calibrate the cost from the gas-phase run first, and consider a subset of frames or solvents.
   - **Cheap fallback:** GFN2/ALPB deltas, at seconds per frame. This mixes levels of theory, but it's what MLISP does (`MLISP/scripts/make_gfn2_data.py --relabel`).
4. **Train on the delta, E_solv − E_gas,** with the vacuum model frozen or lightly trained. This is MLISP's delta scheme: it keeps the vacuum accuracy and isolates the solvent effect. Keep replaying vacuum data so the vacuum model isn't forgotten.
5. **Test:**
   - **ddc**, held out, in each solvent.
   - **Rotaxane binding energies** in MLISP's solvents against its GFN2/ALPB references (`MLISP/DEV.md`). The test is whether binding comes out weakest in the least polar solvent, which is the trend the published ConSolv got wrong.
   - **A solvent left out of training**, to check interpolation.
   - **Vacuum regression:** with the solvent off, the model must still match the vacuum model.

## Open questions

- CPCM or SMD in ORCA for ωB97M-V with gradients: check support and cost on one frame before committing.
- The form of the Generalized Born term (the f_GB variant and how the Born radii are predicted), and whether its reaction-field potential should enter every charge-update step.
- Whether a delta trained at GFN2/ALPB on top of a DFT vacuum model is good enough, or whether DFT solvent labels are needed.
