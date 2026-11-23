"""ORCA inputs to label cafquant's MBE 2- and 3-body frames at the OMol25 level.

Source: cafquant/mbe/out/<sys>/{frames.xyz, charges.json, manifest.json}, i.e. the
already-cut, already-capped ligand-residue pairs, residue-residue pairs,
ligand + 2-residue triples, monomers and the ligand total (cafquant mbe/README.md).
The complex and protein totals, and any other frame over MAX_ATOMS (comt's
PEG-cut totals, 273/297 atoms), are left out: too costly at this level.

Split by system: ddc is the held-out test (worst 12 A case, most charged);
sult, comt, aldh are training. The split is only recorded in meta.json, so
every frame is labelled and the split can change later.

Writes polar12/label/:
  orca/<stem>/<stem>.{xyz,inp}   wB97M-V/def2-TZVPD RIJCOSX def2/J DEFGRID3 EnGrad
                                 (template: longrange/scan/make_scans.py:orca_inp)
  jobs.txt                       run order, smallest first
  meta.json                      stem -> system, frame index, natoms, charge, mult, split

    .venv/bin/python polar12/make_label_inputs.py
    .venv/bin/python polar12/make_label_inputs.py totals
      -> polar12/label_totals/: energy-only (no EnGrad) inputs for the complex,
         protein (binding site) and ligand totals of every system (+ comt's
         PEG-free complex_red/protein_red), for total binding energies.
Run with longrange/scan/run_scan_seq.sh polar12/label (ORCA path via $ORCA).
Geometries are centred on their centroid (energies and forces unchanged).
"""
import json
import sys
from pathlib import Path

from ase.io import read, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "longrange" / "scan"))
from make_scans import orca_inp  # noqa: E402

MBE = Path("/Users/cafierom/python_mac/cafquant/mbe/out")
SYSTEMS = {"sult": "train", "ddc": "test", "comt": "train", "aldh": "train"}
MAX_ATOMS = 100
NPROCS, MAXCORE = 14, 1100          # 14 cores, 20 GB host: 14 x 1100 MB + ORCA overshoot

TOTALS = len(sys.argv) > 1 and sys.argv[1] == "totals"
out = HERE / ("label_totals" if TOTALS else "label")
(out / "orca").mkdir(parents=True, exist_ok=True)
meta, jobs = {}, []
for sysname, split in SYSTEMS.items():
    frames = read(MBE / sysname / "frames.xyz", index=":")
    ch = json.loads((MBE / sysname / "charges.json").read_text())
    tot = json.loads((MBE / sysname / "manifest.json").read_text())["totals"]
    skip = {tot["complex"], tot["protein"]}
    keep = {i: k for k, i in tot.items()}
    n = 0
    for i, at in enumerate(frames):
        if TOTALS and i not in keep:
            continue
        if not TOTALS and (i in skip or len(at) > MAX_ATOMS):
            continue
        q, m = int(ch["charges"][i]), int(ch["mults"][i])
        stem = f"{sysname}_{keep[i]}" if TOTALS else f"{sysname}_{i:03d}"
        d = out / "orca" / stem
        d.mkdir(exist_ok=True)
        a = at.copy()
        a.info.clear()
        a.positions -= a.positions.mean(0)
        write(d / f"{stem}.xyz", a, format="xyz")
        (d / f"{stem}.inp").write_text(orca_inp(stem, q, mult=m, nprocs=NPROCS,
                                                maxcore=MAXCORE, engrad=not TOTALS))
        meta[stem] = {"system": sysname, "frame": i, "natoms": len(a), "charge": q,
                      "mult": m, "split": split,
                      **({"role": keep[i]} if TOTALS else {})}
        jobs.append((len(a), stem))
        n += 1
    print(f"{sysname} ({split}): {n} inputs")
jobs.sort()
(out / "jobs.txt").write_text("".join(f"{s}\n" for _, s in jobs))
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"{len(jobs)} jobs, {jobs[0][0]}-{jobs[-1][0]} atoms -> {out.relative_to(REPO)}/")
