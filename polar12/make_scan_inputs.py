"""Distance scans of cafquant's MBE fragments: new training frames for the 6-12 A tail.

Why: every labelled pair sits at one geometry (its binding-site distance), so the
12 A branch can only learn a per-pair offset, not a distance dependence (PLAN.md,
"In-sample 2B/3B"). Along a scan every frame has the same atoms, so the total-energy
loss sees the interaction curve directly, and a far point anchors the zero.

Pair scans: for every contact pair (min interatomic distance DMIN_LO..DMIN_HI A;
closer pairs are bonded/overlapping cut fragments and are left alone), the second
fragment is rigidly displaced along the centre-of-mass axis by each d in PAIR_D (A).
Trimer walk-aways: for every triple whose three fragments are all in mutual contact,
the residue farther from the ligand is displaced away from the other two by TRI_D.
Charge and multiplicity are those of the parent frame (cafquant charges.json).

Writes polar12/scan_data/:
  orca/<stem>/<stem>.{xyz,inp}   same level as label/ (wB97M-V/def2-TZVPD, EnGrad)
  frames.xyz                     all scan frames (info: parent, fragments, d, charge, mult)
  jobs.txt, meta.json            as label/ (stem -> system, parent frame, natoms, charge,
                                 mult, split, kind, d), so collect_labels.py can read them

    .venv/bin/python polar12/make_scan_inputs.py            # all four systems
    .venv/bin/python polar12/make_scan_inputs.py sult ddc   # subset
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "longrange" / "scan"))
from make_scans import orca_inp  # noqa: E402

MBE = Path("/Users/cafierom/python_mac/cafquant/mbe/out")
SPLIT = {"sult": "train", "comt": "train", "aldh": "train"}   # ddc (the held-out system) gets no scans
DMIN_LO, DMIN_HI = 2.2, 4.0            # contact pair: closest atoms this far apart (A)
PAIR_D = [-0.3, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0]   # displacement along COM axis (A)
TRI_D = [2.0, 4.0, 8.0]               # third-body walk-away (A)
NPROCS, MAXCORE = 14, 1100

systems = sys.argv[1:] or list(SPLIT)
out = HERE / "scan_data"
(out / "orca").mkdir(parents=True, exist_ok=True)
meta, jobs, allframes = {}, [], []


def dmin(a, b):
    return np.min(np.linalg.norm(a.positions[:, None, :] - b.positions[None, :, :], axis=2))


def emit(sysname, stem, atoms, parent, fids, kind, d, q, m):
    a = atoms.copy()
    a.info = {"system": sysname, "parent": parent, "fragments": list(fids), "kind": kind,
              "d": d, "total_charge": float(q), "total_spin": float(m), "stem": stem}
    a.pbc = False
    allframes.append(a)
    a = a.copy()
    a.info.clear()
    a.positions -= a.positions.mean(0)
    dd = out / "orca" / stem
    dd.mkdir(exist_ok=True)
    write(dd / f"{stem}.xyz", a, format="xyz")
    (dd / f"{stem}.inp").write_text(orca_inp(stem, q, mult=m, nprocs=NPROCS, maxcore=MAXCORE, engrad=True))
    meta[stem] = {"system": sysname, "frame": parent, "natoms": len(a), "charge": q, "mult": m,
                  "split": SPLIT[sysname], "kind": kind, "fragments": list(fids), "d": d}
    jobs.append((len(a), stem))


for sysname in systems:
    frames = read(MBE / sysname / "frames.xyz", index=":")
    ch = json.loads((MBE / sysname / "charges.json").read_text())
    man = json.loads((MBE / sysname / "manifest.json").read_text())
    mono = {f["fid"]: frames[f["fid"]] for f in man["fragments"]}   # monomer frame index == fid
    npair = ntri = 0
    for a, b, idx in man["pairs_ld"] + man["pairs_rr"]:
        A, B = mono[a], mono[b]
        if not DMIN_LO <= dmin(A, B) <= DMIN_HI:
            continue
        u = B.get_center_of_mass() - A.get_center_of_mass()
        u /= np.linalg.norm(u)
        q, m = int(ch["charges"][idx]), int(ch["mults"][idx])
        for d in PAIR_D:
            Bd = B.copy()
            Bd.positions += d * u
            emit(sysname, f"{sysname}_p{idx:03d}_{d:+.1f}", A + Bd, idx, (a, b), "pair", d, q, m)
        npair += 1
    ld = man["ld_fid"]
    for a, b, c, idx in man["triples"]:
        if not all(DMIN_LO <= dmin(mono[x], mono[y]) <= DMIN_HI for x, y in ((a, b), (a, c), (b, c))):
            continue
        res = [x for x in (a, b, c) if x != ld]
        mover = max(res, key=lambda x: dmin(mono[ld], mono[x]))   # residue farther from the ligand
        stay = [x for x in (a, b, c) if x != mover]
        pair = mono[stay[0]] + mono[stay[1]]
        M = mono[mover]
        u = M.get_center_of_mass() - pair.get_center_of_mass()
        u /= np.linalg.norm(u)
        q, m = int(ch["charges"][idx]), int(ch["mults"][idx])
        for d in TRI_D:
            Md = M.copy()
            Md.positions += d * u
            emit(sysname, f"{sysname}_t{idx:03d}_{d:+.1f}", pair + Md, idx, (stay[0], stay[1], mover),
                 "triple", d, q, m)
        ntri += 1
    print(f"{sysname} ({SPLIT[sysname]}): {npair} contact pairs x {len(PAIR_D)}, "
          f"{ntri} contact triples x {len(TRI_D)}")

jobs.sort()
write(out / "frames.xyz", allframes, format="extxyz")
(out / "jobs.txt").write_text("".join(f"{s}\n" for _, s in jobs))
(out / "meta.json").write_text(json.dumps(meta, indent=1))
nopen = sum(1 for v in meta.values() if v["mult"] > 1)
print(f"{len(jobs)} jobs, {jobs[0][0]}-{jobs[-1][0]} atoms, {nopen} open-shell -> {out.relative_to(REPO)}/")
