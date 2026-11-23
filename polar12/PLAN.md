# Plan: fine-tune MACE-POLAR-1 with 12 Å message passing

Started 2026-11-09. Method and verified results are in `README.md`; this file is the plan for the whole project and where it stands. The next stage (solvent conditioning on top of the 12 Å model) is planned in `SOLVENT_PLAN.md`.

## Goal

Start from the published MACE-POLAR-1 (6 Å local cutoff) and fine-tune it with 12 Å message passing, using a small set of newly labelled frames from larger systems. The training set will be small, so the starting point must be faithful: at step 0 the 12 Å model **is** POLAR-1.

## Decisions made (and why)

| Decision | Why |
|---|---|
| Start from published POLAR-1, not our from-scratch r6/r12 models | The small fine-tuning set needs a strong prior. The from-scratch PolarMACE models misplace charge (`longrange/SCAN_NOTES_polar.md`), while POLAR-1-m gets all 11 scan pairs right. |
| **POLAR-1-s for the first test, POLAR-1-m for production** | -s is cheaper (1 interaction block, 8.1M parameters). cafquant registers both sizes, but all of its fine-tunes are of -m (`polar1m-ft150`, `legacy_polar1m_ft2_ep*`). |
| **Exact zero-initialised 12 Å branch**, not a weight copy or distillation | POLAR-1's radial MLPs take [Bessel(r), sender embedding, receiver embedding] with LayerNorm and biases, and the envelope is applied after the MLP. So a stock 12 Å model can't reproduce it, and a 1-D radial fit isn't possible. The additive branch `MLP_6·env_6 + MLP_12·env_12`, with MLP_12's last layer at zero, is exact and still trainable. |
| The edge density (message normalisation) stays on the 6 Å neighbours | It enters as tanh(·²), so a zero-initialised additional term would get no gradient. Revisit only if training shows the normalisation is limiting. |
| MLP_12 starts as a copy of MLP_6, with Bessel columns mapped by B_6,n = √2·B_12,2n (16 Bessel functions) | Its hidden features start meaningful rather than random, and only its output layer is zeroed. |
| Multihead fine-tune with OMol25 replay (cafquant recipe) | cafquant's notes record that leaving out replay wrecked the foundation (OFF23 precedent: S66 MAE 0.22 → 7.22). |
| Work lives in `polar12/` | Kept separate from `longrange/`, which is the r6-vs-r12 from-scratch comparison. |

## Done

1. **Exact extension built and verified** (`polar12_modules.py`, `build_init.py`): on POLAR-1-s in float64, ΔE = 0 and ΔF ≤ 1.8e-12 meV/Å, and the new branch receives gradient.
2. **Training hook** (`run_train12.py`): `mace_run_train` with the r12-buffer foundation, so all graphs are 12 Å, and the extension is swapped in after the foundation load. Includes the k = 0 grid patch (non-periodic only).
3. **CPU smoke** (`smoke.sh`, `smoke.log`): 1 epoch on 8/4/16 frames. The model as built matches POLAR-1-s to float32 rounding, it trains, and the saved model passes cafquant's checks with the extension intact. 17 s, 2.0 GB.
4. **Labelling inputs** (`make_label_inputs.py` → `label/`): 750 ORCA EnGrad jobs from cafquant's MBE 2- and 3-body frames. ddc is held out as the test system. See step 1 below.

## To do, in order

### 1. Labelled frames: cafquant's MBE 2- and 3-body sets (inputs written 2026-11-09)

**Source (user's choice):** the already-cut, already-capped frames of the four binding sites in `cafquant/mbe/out/<sys>/frames.xyz`, with (q, M) from `charges.json`. These are the ligand–residue pairs, residue–residue pairs, ligand + 2-residue triples, monomers and the ligand total. The complex and protein totals (220–313 atoms) and comt's PEG-cut totals (273 and 297 atoms) are left out (`MAX_ATOMS = 100`), because they would take days per frame at this level.

**They have long-range content:** the median frame span is about 16 Å (maximum 28 Å), and about 45% of the atom pairs within 12 Å lie between 6 and 12 Å.

**Split by system.** ddc is the **held-out test**: it is the worst 12 Å case in `longrange/mbe` (POLAR 12 Å −508 vs DFT −78 kcal/mol), the most charged (PLP phosphate, ion pairs, q down to −2), and its MBE does not converge. sult, comt and aldh are training. comt stays in training because it is the only source of Mg²⁺. Every frame is labelled and the split is recorded only in `meta.json`, so it can change later. The ddc labels also give the MBE benchmark an OMol25-level reference, in addition to the legacy ωB97XD one.

| System | Split | Frames | Atoms (median / max) | Multiplicities |
|---|---|---|---|---|
| sult | train | 112 | 45 / 73 | M 1: 74, 2: 36, 3: 2 |
| ddc | **test** | 184 | 47 / 76 | M 1: 61, 2: 68, 3: 43, 4: 12 |
| comt | train | 242 | 45 / 78 | M 1: 116, 2: 92, 3: 32, 4: 4 (Mg²⁺, |q| ≤ 3) |
| aldh | train | 212 | 44 / 76 | all neutral singlets |

Elements: H, C, N, O, S, Mg, P. P comes only from ddc's PLP, so training covers P only through replay. Make sure the replay set includes P.

**Files** (`polar12/label/`, written by `polar12/make_label_inputs.py`):
- `orca/<stem>/<stem>.{xyz,inp}`: 750 jobs, 4–78 atoms, geometries centred.
  - Input: `! wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF DEFGRID3 EnGrad`, `%pal nprocs 14`, `%maxcore 1100`, for a 14-core / 20 GB host.
  - Template: `longrange/scan/make_scans.py:orca_inp`, now parameterised (mult, nprocs, maxcore, engrad) with defaults unchanged for the scans. This keeps the labels consistent with the scans and `atom_e0s`.
- `jobs.txt`: the run order, smallest first.
- `meta.json`: maps each stem to its system, frame, natoms, q, M and split.

**Running:**
- Use `longrange/scan/run_scan_seq.sh <label dir>`: sequential, resumable (skips finished jobs), with ORCA input from `/dev/null`. It now takes the job directory as `$1`, an `$ORCA` override, and uses caffeinate only on macOS.
- Copy the whole `label/` folder to the host. Set `ORCA=/abs/path/to/orca` and put that host's MPI on `PATH`.
- Delete ORCA scratch files (`.gbw`, `.densities`, `.tmp`) afterwards. Keep `.inp`, `.xyz`, `.out` and `.engrad`.

**Cost (rough):** the 24-atom scan single points took 4–9 min on 4 cores. Scaling as about N^2.7, with ×1.7 for EnGrad and 14 cores, the estimate is about 1.5 h for the largest (≈78-atom) frames. In total that's about 400 node-hours for the three training systems and about 120 for ddc, or roughly 3 weeks of one node running sequentially. **Calibrate from the first jobs' real wall times** and decide on a subset if needed. One option is to label the training systems first and ddc last; that ordering would be a `jobs.txt` edit.

**GFN2 dynamics: not needed for now.** The 566 training frames (about 25k atoms, about 76k force components) are already more than the DFT budget comfortably allows. MD only makes sense if labelling turns out much cheaper than estimated, or if training shows too little geometric diversity. The tools exist: `code/gfn2_data.py:sample_md` takes about 0.6 s per step on the 220-atom sult complex and 1.5 s on the 313-atom comt complex, with 2 threads.

**Still to write, once outputs exist:** a collector that turns `.out`/`.engrad` into extxyz with `REF_energy` (Eh → eV), `REF_forces` (= −gradient, Eh/bohr → eV/Å), `total_charge`, `total_spin` (= M) and `pbc="F F F"`, split by `meta.json`. Validation: every 10th training frame, or one whole system.

### 2. E0s

- If the labels are at the OMol25 level, use `--E0s=foundation` (POLAR-1's own E0s), as in the smoke run.
- Check first: compare POLAR-1's atomic energies with `longrange/atom_e0s/e0s_wb97mv_tzvpd.json` (the ORCA isolated atoms at the same level). A large gap means our ORCA settings differ from OMol25's, and that would show up as a constant energy offset per element.

### 3. OMol25 replay set

- Build it with cafquant's `dft_check/legacy_reference/make_replay_omol25.py` (run in cafquant's venv, as in `longrange/TRAINING.md` step 1). cafquant's legacy fine-tune used 3,677 training frames and `--num_samples_pt=10000`.
- Centre the frames. The existing `data/omol25_spice20k_c_*.xyz` (20k centred OMol25 frames) can be used directly as replay. That avoids a rebuild, but it covers only SPICE-2 elements.
- Replay frames are also graphed at 12 Å, which adds to the cost of every epoch.

### 4. Memory and cost probe (local, cheap)

- Before choosing a GPU, run one forward/backward pass of the extended model on the **largest** labelled frame, and on one replay batch, on CPU with 2 threads. Record peak RSS and the edge count.
- Scaling to expect: the edge count grows by roughly (12/6)³ in bulk-like systems (about 2.3× on the 60-atom frames). -m has 2 interaction blocks. The k-grid patch removes the largest memory term.
- Then give a cost estimate. L4 ≈ $0.89/h all-in. A GPU with more memory may be needed for -m on large frames.

### 5. Modal entrypoint

- Add a `polar12` function to `code/modal_finetune.py` that reuses `polar_image`, adds `polar12/` to the image and to `sys.path`, and calls `run_train12.py` in place of the `python -c` run_train launcher.
- Upload the r12-buffer foundation (`polar1{s,m}_r12buf.model`, built by `build_init.py`), the data and the replay set to the `mace-ft` volume.
- Keep this repo's persistence pattern: work, model and log dirs on the volume, commit every 300 s, `--restart_latest`, and a fully detached launcher (`longrange/TRAINING.md` steps 3–4).
- Flags: `--model=PolarMACE --foundation_model=<r12buf> --foundation_head=Default --pt_train_file=<replay> --E0s=foundation --default_dtype=float32 --save_cpu`. Multihead mode forces lr 1e-4 and EMA 0.99999 unless `--force_mh_ft_lr` is set. Energy:forces weights are to be decided; cafquant used 100:100, and this repo's from-scratch runs used 10:10.
- **Ask before any spend, with a cost estimate.**

### 6. Runs

1. A 1-epoch smoke on Modal with POLAR-1-s and the real data.
2. A POLAR-1-s fine-tune, as the test of the method.
3. If -s improves the long-range behaviour without hurting the short-range accuracy, a POLAR-1-m fine-tune (`build_init.py m` to build its r12-buffer foundation and check it).

### 7. Evaluation (local, CPU, one job at a time)

Compare against stock POLAR-1 (and our r6/r12 models where useful):
- Distance scans: `longrange/scan/eval_scans.py`. It needs a `polar12` model entry, and `polar12/` must be on `sys.path` before loading.
- Per-frame errors: `longrange/frame_errors.py --polar` on spice20k validation (a short-range forgetting check) and on the new validation frames.
- `longrange/eval_cafquant.py` and cafquant's protein binding-site MBE benchmark (`longrange/mbe/`, results presented in cafquant's `RESULTS.md` table format).
- Forgetting gate: S66 / S30L-CI, as in cafquant's fine-tunes.

Every loader needs `import polar12_modules` (with `polar12/` on the path) before `torch.load`. Use cafquant's venv, which has `graph_longrange`.

### 8. Future runs: add the distance scans as training data (idea, 2026-11-15)

The 11 bimolecular distance scans (`longrange/scan/`, 195 ORCA single points, 2.5–20 Å minimum gap) are at the same level as the 750 labels (ωB97M-V/def2-TZVPD, RIJCOSX, def2/J, TightSCF, DEFGRID3). They cover exactly the 6–12 Å range the new branch is meant to learn, in clean ion–ion, ion–dipole, dipole–dipole and dispersion cases.

To settle before using them:
- **The main test stays the held-out binding site (ddc, 184 frames)**, which is unaffected. The scans were built to look at behaviour past the cutoffs (6 and 12 Å), not as an accuracy test, so they can go into training. To keep that diagnostic honest, train only on points inside 12 Å and leave the points beyond 12 Å out (gaps of 13, 14, 16 and 20 Å). That way, what the curves do past the new cutoff is still a prediction, not a fit.
- **Energies only.** They were run without `EnGrad`, so there are no forces. Either rerun them with `EnGrad` (195 small jobs; the largest pair is about 24 atoms, minutes each), or train them energy-only (check how `mace_run_train` treats frames with no `REF_forces` before relying on it).
- **Charges and spin.** Every point needs `total_charge` and `total_spin`. The pairs include ions (Na⁺, Cl⁻, NH₄⁺, acetate), and the totals are in `longrange/scan/meta.json`.
- **Weight.** 195 small frames against 510 binding-site frames and 2,000 replay frames. Consider a `config_type` weight if their effect is too small.

## Results so far (2026-11-19)

Energies in kcal/mol. Scripts: `mbe_vs_labels.py` (2B / 2B+3B sums over the labelled frames, cafquant's `decompose()` imported read-only; per-frame model energies cached in `mbe_out/`), `check_labels.py` (per-frame E/F vs labels; model path and splits are optional arguments).

**Run 1, `p12s_ft` (racc 571482, 30 epochs, all weights trainable, 2,000 replay frames, lr 1e-4, E:F 100:100).** Model and log in `cluster/runs/p12s_ft/`. Per-frame errors (RMSE):

| split | E (kcal/mol/atom) foundation → ft | F (kcal/mol/Å) foundation → ft |
|---|---|---|
| train (510) | — → 0.048 | — → 0.89 |
| valid (56) | 0.116 → 0.083 | 2.70 → 1.22 |
| ddc test (184 E / 40 F) | 0.145 → 0.101 | 1.81 → 1.79 |

(Foundation valid numbers are the "Initial" line of run 2's log; run 1's log was a `--restart_latest` continuation, so its "Initial" line is the model after epoch 0, not the foundation.) The force gain is confined to the training systems. On ddc the binding-energy sums got **worse** than the foundation:

| ddc (held out), 13 pairs / 78 triples | 2B | 2B+3B | net 3B |
|---|---|---|---|
| ωB97M-V labels | −102.61 | −77.01 | +25.60 |
| base 6→12 (= POLAR-1-s) | −126.76 | +14.32 | +141.08 |
| p12s-ft, Default head | −132.95 | +61.52 | +194.47 |
| p12s-ft, pt_head | −131.09 | +62.19 | +193.28 |
| p12s-ft, 12 Å branch zeroed | −126.38 | +74.33 | +200.71 |

- Both heads agree, so the shift is in the shared weights, not the readout.
- With the 12 Å branch removed, 3B is still +201: **the drift of the 6 Å weights is the whole problem**; the branch's own contribution is small (−6.6 on 2B, wrong direction; |W_last|max 0.36).
- The 3B error is a broad positive bias (67 of 78 triples), worst on the triplet fragments proline and Phe1 (base model already bad there, unchanged) and, after fine-tuning, on the lysine ion pair (+7 → +50), Thr2 and Tyr (doublets).
- Replay cannot prevent this: the 2,000 sampled replay frames contain ~28 triplets and ~30 charged-and-open-shell frames, and the energy loss is per atom (0.1 kcal/mol/atom ≈ 5 kcal/mol per 50-atom frame, the size of a 2B term), so interaction energies are not resolved by the loss.
- With the correct labels, the labels' own MBE converges: 2B+3B −77.0 vs the legacy ωB97XD total −77.7.

**Label fix.** `ddc_025` (ligand + proline) had been run as a singlet; proline is a triplet fragment, so the frame must be a triplet. Rerun on menasor (mult 3, ⟨S²⟩ = 2.007); `label/meta.json`, `label_data/` rebuilt. The singlet run and old files are in `label/superseded/`. The error had made every proline triple's label 3B ≈ −13 and hidden part of the model error. cafquant's `charges.json` and the legacy reference carry the same singlet (not changed here). A spin-consistency check over all four systems found no other case.

**Run 2, `p12s_frz` (racc 571822, Young 154311 backup; started 08:32).** Same recipe with `POLAR12_FREEZE=1`: every POLAR-1-s parameter frozen, only the 12 Å branch trains (208,448 of 8.09 M parameters; verified that no other parameter receives gradient). The 6 Å part is then the foundation by construction, so the worst case on ddc is the base row above. Completed 12:44 (4h12, 8.7 min/epoch, 9.2 GB). Model and log in `cluster/runs/p12s_frz/`. Valid E/F (kcal/mol/atom, kcal/mol/Å): foundation 0.116 / 2.70 → epoch 29 0.092 / 2.17, monotonic; train 0.092 / 1.55; pt_head flat (forces 100 meV/Å throughout).

**Result: freezing did not make ddc "at worst the foundation".** The 12 Å branch alone, the only thing that trained, moved ddc the same way as run 1:

| ddc (held out) | 2B | 2B+3B | net 3B | per-frame E RMSE (kcal/mol) |
|---|---|---|---|---|
| ωB97M-V labels | −102.61 | −77.01 | +25.60 | — |
| base 6→12 (= POLAR-1-s) | −126.76 | +14.32 | +141.08 | 6.48 |
| p12s-ft (run 1, all weights) | −132.95 | +61.52 | +194.47 | 3.90 |
| p12s-frz (run 2, 12 Å branch only) | −135.43 | +45.49 | +180.92 | 5.28 |

Per residue (cached energies, `mbe_vs_labels.py` caches), the frozen branch adds −8.7 to 2B (every pair a little more bound; Phe1 and proline unchanged at −9/−12, these are the base model's triplet-fragment errors) and +40 to 3B, mostly on the lysine ion pair (+7 → +31), Thr2 and Tyr: the same fragments run 1 hurt, to a smaller degree. 65 of 78 triples have a positive 3B error. So the sign of the change is set by what the training labels teach, not by which weights are free: fitting sult/comt/aldh frames (with the per-atom energy loss and 100:100 forces) makes the 6–12 Å contribution attractive in pairs and over-counted in triples.

**In-sample 2B/3B (sult/comt/aldh = train+valid, 566 frames; `mbe_vs_labels.py sult comt aldh`, ~2 s/frame, caches in `mbe_out/`).** Errors vs the ωB97M-V sums, kcal/mol:

| system | model | 2B | 2B+3B | err 2B | err 2B+3B |
|---|---|---|---|---|---|
| sult (10 pairs, 45 triples) | labels | −122.82 | −135.71 | | |
| | base 6→12 | −113.86 | −140.86 | +9.0 | −5.1 |
| | p12s-ft | −127.86 | −119.05 | −5.0 | +16.7 |
| | p12s-frz | −122.12 | −126.83 | +0.7 | +8.9 |
| comt (15, 105) | labels | −301.29 | +181.04 | | |
| | base 6→12 | −331.79 | +474.62 | −30.5 | +293.6 |
| | p12s-ft | −325.36 | +343.00 | −24.1 | +162.0 |
| | p12s-frz | −327.75 | +447.12 | −26.5 | +266.1 |
| aldh (14, 91) | labels | −54.57 | −54.95 | | |
| | base 6→12 | −51.75 | −51.23 | +2.8 | +3.7 |
| | p12s-ft | −55.79 | −59.40 | −1.2 | −4.5 |
| | p12s-frz | −54.86 | −53.47 | −0.3 | +1.5 |
| ddc (13, 78, held out) | base 6→12 | | | −24.2 | +91.3 |
| | p12s-ft | | | −30.3 | +138.5 |
| | p12s-frz | | | −32.8 | +122.5 |

In-sample the training does act on the interaction sums: the frozen run gets sult's and aldh's 2B within 1 kcal/mol and moves every training system's 3B towards its label (comt +806 → +775, sult −27 → −5, aldh +0.5 → +1.4 vs −0.4); run 1 goes further on comt (+668) and overshoots sult and aldh. On ddc both runs move 2B and 3B *away* from the labels. So this is a generalisation gap, not simply a loss that cannot see interaction energies: the corrections learned on the three training systems (dominated by comt's huge charged-fragment 3B terms, +482 label / +806 base) do not transfer to ddc's fragments. (My earlier reading that training "pushes 3B positive everywhere" was wrong: comt's 3B goes down.) Note the base model's sult total was closest only by cancellation of a +9 2B and −14 3B error.

**Runs 3/4: comt held out** (`collect_labels.py comt label_data_comtout` → `cluster/data_comtout/`, 458 train / 50 valid aldh+ddc+sult, 242 test comt; `TRAIN_DIR=polar12/cluster/data_comtout`). Run 3 `p12s_ft_comtout` (all weights, racc 572548, 15:47–21:05, 5h10): valid E/F 0.076 / 0.93 → 0.055 / 0.41 kcal/mol/atom, kcal/mol/Å. Run 4 `p12s_frz_comtout` (frozen, Young 156388, 16:37–22:30, 5h50): valid 0.076 / 0.93 → 0.075 / 0.78. comt (held out), kcal/mol:

| comt (held out) | 2B | 2B+3B | net 3B | err 2B | err 2B+3B |
|---|---|---|---|---|---|
| ωB97M-V labels | −301.29 | +181.04 | +482.33 | | |
| base 6→12 | −331.79 | +474.62 | +806.41 | −30.5 | +293.6 |
| p12s-ft comt-out (run 3) | −345.20 | +450.93 | +796.13 | −43.9 | +269.9 |
| p12s-frz comt-out (run 4) | −344.29 | +460.68 | +804.97 | −43.0 | +279.6 |
| (in-sample runs 1/2 for comparison) | −325.36 / −327.75 | +343.00 / +447.12 | | −24.1 / −26.5 | +162.0 / +266.1 |

Same picture as ddc, and the same for both recipes: held out, the pair sum drifts more attractive (−13 beyond the base) and 3B barely moves (806 → 796 / 805), so the small improvement in 2B+3B is the 2B drift, not a 3B fix. In-sample (run 1) the same comt frames improved by +132. The out-of-sample failure is therefore not a ddc peculiarity.

**Scan data** (`make_scan_inputs.py` → `scan_data/`, not run): pair distance scans (contact pairs with closest atoms 2.2–4 Å, second fragment displaced along the COM axis by −0.3…+14 Å, 9 points) and trimer walk-aways (mutually contacting triples, farther residue out by 2/4/8 Å) for sult/comt/aldh; 546 frames, 18–73 atoms, 171 open-shell, ~106 node-h by the measured ORCA fit (closed t = 0.112 N^2.32 s, open 0.060 N^2.60 s). ddc excluded (held out). Rationale: along a scan all frames share the same atoms, so the total-energy loss sees the interaction curve; the far point anchors the zero.

**Scan labels done (2026-11-19, menasor):** 546/546 terminated normally with EnGrad; `.out`/`.engrad` in `scan_data/orca/`, extxyz via `collect_labels.py - scan_data_xyz scan_data` (492 train / 54 valid). **Runs 5/6:** `cluster/data_scan/` = MBE labels + scans (1002 train, 110 valid; test = ddc 184), `TRAIN_DIR=polar12/cluster/data_scan`, 30 epochs. Run 5 `p12s_ft_scan` all weights, racc 577595 (14 h requested); run 6 `p12s_frz_scan` frozen, Young 170262 (16 h). Submitted 08:25. Run 5 completed 12:58 (4h28, 8.9 min/epoch; valid incl. scans 0.087 / 1.78 → 0.081 / 1.80 kcal/mol/atom, kcal/mol/Å). Run 6 started on Young 13:50. ddc (held out), kcal/mol:

| ddc | 2B | 2B+3B | net 3B | err 2B | err 2B+3B |
|---|---|---|---|---|---|
| ωB97M-V labels | −102.61 | −77.01 | +25.60 | | |
| base 6→12 | −126.76 | +14.32 | +141.08 | −24.2 | +91.3 |
| p12s-ft (run 1) | −132.95 | +61.52 | +194.47 | −30.3 | +138.5 |
| p12s-frz (run 2) | −135.43 | +45.49 | +180.92 | −32.8 | +122.5 |
| p12s-ft scan (run 5) | −136.73 | +67.18 | +203.91 | −34.1 | +144.2 |
| p12s-frz scan (run 6) | −134.30 | +35.20 | +169.50 | −31.7 | +112.2 |

**The scans did not help ddc**: run 5 is the worst of the four on both sums, continuing run 1's direction (2B a further −3.8, 3B a further +9.4). Run 6 (completed 19:52 on Young, 6h03, 30 epochs, ~12 min/epoch; final valid 0.105 / 2.01 kcal/mol/atom, kcal/mol/Å) is the best fine-tuned model on ddc: compared with run 2, 2B+3B is 10.3 better and 2B is 1.1 better. Every fine-tuned model is still worse than the base model (2B+3B err +91.3).

**Scan curves in-sample** (`scan_vs_labels.py`, caches `mbe_out/scan_<model>.json`; dE(d) = E(d) − E(far), far = +14 Å pairs / +8 Å trimers; "contact" = +0.5 Å pairs, +2 Å trimers; tail = 4–9 Å), kcal/mol:

| system | kind | curves | model | RMSE dE | err contact | err tail | label dE contact |
|---|---|---|---|---|---|---|---|
| sult | pair | 11 | base | 1.39 | +0.61 | +0.19 | −3.93 |
| | | | run 5 | 1.06 | +0.88 | +0.30 | |
| sult | triple | 1 | base | 0.55 | +0.74 | +0.21 | −1.14 |
| | | | run 5 | 1.15 | +1.51 | +0.60 | |
| comt | pair | 32 | base | 5.43 | +1.99 | +0.67 | +5.62 |
| | | | run 5 | 2.98 | +1.51 | +0.50 | |
| comt | triple | 6 | base | 2.47 | +2.44 | +1.23 | +5.40 |
| | | | run 5 | 2.00 | +1.69 | +0.99 | |
| aldh | pair | 15 | base | 0.28 | +0.27 | +0.03 | −1.33 |
| | | | run 5 | 0.21 | +0.04 | +0.01 | |
| aldh | triple | 1 | base | 0.25 | +0.35 | +0.09 | −0.28 |
| | | | run 5 | 0.10 | +0.13 | +0.05 | |

The base model already gets the distance dependence nearly right: tail errors are ≤ 1.2 kcal/mol per curve and the curve RMSE is large only for comt's charged pairs. Run 5 learned the scans in-sample (comt pair RMSE 5.4 → 3.0). So the 6–12 Å interaction along the scan direction was not what the base model was missing, and the ddc 2B/3B errors (tens of kcal/mol summed over 13 pairs / 78 triples) sit at the contact geometries, which scans away from contact do not constrain.

**Totals.** `make_label_inputs.py totals` → `label_totals/`: 14 energy-only ORCA inputs for the complex, binding site and ligand of each system (plus comt's PEG-free `_red` pair). Not run. From the ORCA timing blocks of the 380 closed-shell label runs (SCF scales as N^2.76, gradient only ~17% of the time) the energy-only totals extrapolate to ~9 h (sult protein, 195 atoms) up to ~30 h (comt/ddc complexes, ~300 atoms) on one 14-core node, probably upper bounds; the ligand inputs duplicate existing labels.

## Where it stands (2026-11-19)

- **No fine-tune beats the base model on a held-out binding site.** Errors in kcal/mol on ddc, for 2B+3B: base +91, then run 6 +112, run 2 +123, run 1 +139 and run 5 +144. With comt held out (runs 3/4) the pattern is the same: 2B drifts more attractive and 3B doesn't move. So the failure isn't specific to ddc.
- **In-sample, training does improve the sums** (see the in-sample table above), so this is a generalisation gap. With only three training systems, what the model learns doesn't transfer.
- **The scans fit but don't address the gap.** The base model already gets the 4–9 Å tails within 1.2 kcal/mol per curve. Most of the ddc error is in the 3B sum at the contact geometries: the base gives +141 against the labels' +26.
- **Interaction energies stay out of the loss.** The user rejected that as cheating, so the loss is on total energies and forces only.
- **Not done:** the scan-curve test for run 6 (`scan_vs_labels.py`; only run 6 would be computed, about 18 min). The `label_totals/` inputs have not been run.
- **Open, and the user's decision:** what to add next. Candidates are more binding-site systems or contact-region fragments (open- and closed-shell, any size), breaking the ddc 3B error down by triple to see which ones dominate, and POLAR-1-m.
- How to run on the clusters: `cluster/README.md`. Nothing from `polar12/` is committed to git yet.

## Ground rules (from `longrange/TRAINING.md` and project memory)

- Ask before Modal spend, and never stop or cancel a running job without asking.
- Don't edit a shell script while it runs.
- Caffeinate long jobs and launch multi-hour ones fully detached.
- This laptop has 8 GB of RAM and 6 cores: run one heavy local job at a time, with 2 threads while ORCA runs.
- Model files (34 MB+) and `smoke/` are not in git.
