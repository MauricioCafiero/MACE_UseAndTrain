"""CV trace and F(d) for a run_consolv_metad.py run (COLVAR + HILLS in one directory).

F(d) is `plumed sum_hills --mintozero` on the same fixed grid as the OpenMM rot2 run's
analyze_metad.py (+/-12.77 A, 360 bins), so the two profiles are directly comparable.
Optionally overlays that run's Fes.dat (--ref). Energies in kcal/mol.

    ../../MLISP/.venv/bin/python plot_metad.py runs/rot2_water_pub \
        --ref ~/python_mac/openmm/rotaxanes/metad/metad_run/Fes.dat
"""
import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KJ_TO_KCAL = 1 / 4.184
HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("run", help="directory with COLVAR and HILLS")
p.add_argument("--ref", help="reference Fes.dat (d, F in kJ/mol) to overlay")
p.add_argument("--plumed", default=str(HERE / ".plumed-env/bin/plumed"))
args = p.parse_args()
run = Path(args.run).resolve()

fes = run / "fes.dat"
subprocess.run([args.plumed, "sum_hills", "--hills", str(run / "HILLS"), "--mintozero",
                "--min", "-12.77", "--max", "12.77", "--bin", "360", "--outfile", str(fes)],
               check=True, cwd=run, capture_output=True)

t, d = np.loadtxt(run / "COLVAR", comments="#", usecols=(0, 1), unpack=True)
cv, F = np.loadtxt(fes, comments="#", usecols=(0, 1), unpack=True)
F = (F - F.min()) * KJ_TO_KCAL
# transits: moves between the two sides (d < -3 and d > 3 A), ignoring noise around d = 0
side, crossings = 0, 0
for z in np.where(d < -3, -1, np.where(d > 3, 1, 0)):
    if z and z != side:
        crossings += side != 0
        side = z
lo, hi = d.min(), d.max()
m = (cv >= lo) & (cv <= hi)  # report the profile only over the sampled range

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.plot(t / 1e6, d, lw=0.4)
a1.axhline(0, color="k", lw=0.6, ls=":")
a1.set(xlabel="time (ns)", ylabel="d (Å)", title=f"shuttle CV: {crossings} transits (d<-3 <-> d>3)")
a2.plot(cv[m], F[m], lw=2, label="ConSolv (this run)")
if args.ref:
    rcv, rF = np.loadtxt(args.ref, comments="#", usecols=(0, 1), unpack=True)
    rF = (rF - np.nanmin(rF)) * KJ_TO_KCAL
    a2.plot(rcv, rF, lw=1.5, ls="--", label="OpenMM/TIP3P (ref)")
    a2.legend()
a2.set(xlabel="d (Å)", ylabel="F(d) (kcal/mol)", title=f"F(d) from {sum(1 for l in open(run / 'HILLS') if not l.startswith('#'))} hills")
plt.tight_layout()
plt.savefig(run / "metad.png", dpi=150)
print(f"t = {t[-1] / 1e6:.3f} ns, d range {lo:.2f} .. {hi:.2f} A, {crossings} transits between d<-3 and d>3")
print(f"F(d) over sampled range: max {F[m].max():.1f} kcal/mol; -> {run / 'metad.png'}")
