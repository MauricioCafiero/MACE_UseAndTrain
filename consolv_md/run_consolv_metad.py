"""ConSolv implicit-solvent MD with PLUMED: well-tempered metadynamics of the rotaxane shuttle.

Forces: the ConSolv JAX MACE from ../MLISP (published checkpoint by default, or a model
trained there: --params / --vacuum-params, same meaning as MLISP/scripts/binding_energy.py).
Bias: PLUMED through ase.calculators.plumed. Dynamics: ASE Langevin NVT.

The default bias is the shuttle CV of ~/python_mac/openmm/rotaxanes/metad/make_plumed.py:

    cv = ( W - midpoint(A1, A2) ) . (A2 - A1) / |A2 - A1|      [Angstrom]

W = centroid of the wheel's O atoms; A1, A2 = the rod's two amide N atoms (rot1, rot2htpuma,
rot3), or --axis-atoms i,j (1-based) for rods with another number of N (the dethread series).
Rod = the covalent component holding atom 1 (MLISP convention: rod first, then wheel).
Same WT-MetaD defaults as the OpenMM run, so HILLS/COLVAR are comparable. Give --plumed to
use your own PLUMED input instead.

Run with MLISP's venv (JAX 0.4.30, py3.11) and the PLUMED kernel from consolv_md/.plumed-env
(conda-forge plumed 2.10; override with PLUMED_KERNEL, e.g. on RACC):

    ../../MLISP/.venv/bin/python run_consolv_metad.py rot2htpuma.xyz --solvent acetone=7 \
        --steps 2000 --out runs/test

Outputs in --out: plumed.dat, HILLS, COLVAR (cv, metad.bias), md.traj (positions + momenta),
md.log. --restart continues from md.traj and appends to HILLS (resumable after a kill).
Units: ConSolv works in nm and kJ/mol; everything here is Angstrom / eV (ASE) except the
PLUMED files, which are in Angstrom, fs and kJ/mol (UNITS line).
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
MLISP = Path(os.environ.get("MLISP", HERE.parents[1] / "MLISP")).resolve()
UPSTREAM = MLISP / "upstream"
sys.path.insert(0, str(MLISP / "scripts"))
for lib in ("libplumedKernel.dylib", "libplumedKernel.so"):
    if (HERE / ".plumed-env/lib" / lib).exists():
        os.environ.setdefault("PLUMED_KERNEL", str(HERE / ".plumed-env/lib" / lib))

import jax
import jax.numpy as jnp
import numpy as onp
import scipy.sparse.csgraph as csgraph
import tomli
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.plumed import Plumed, restart_from_trajectory
from ase.data import covalent_radii
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.logger import MDLogger
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from jax_md import partition, space

import consolv_model
from chemtrain.data import graphs

KJ_PER_EV = 96.48533212

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("xyz", help="starting geometry (Angstrom), rod first then wheel")
p.add_argument("--solvent", required=True, help="name=solv_species, e.g. acetone=7 (MLISP/scripts/solvent_index.py)")
p.add_argument("--params", help="MLISP runs/<name> dir (default: published ConSolv checkpoint)")
p.add_argument("--vacuum-params", help="MLISP runs/<name> vacuum model added to --params (delta models)")
p.add_argument("--plumed", help="your own PLUMED input (default: WT-MetaD on the shuttle CV)")
p.add_argument("--axis-atoms", help="1-based i,j of the two rod atoms defining the axis (default: the 2 rod N)")
p.add_argument("--steps", type=int, default=2000, help="total MD steps (a restart runs the remainder)")
p.add_argument("--dt", type=float, default=0.5, help="fs")
p.add_argument("--temp", type=float, default=300.0, help="K")
p.add_argument("--friction", type=float, default=0.01, help="Langevin friction, 1/fs")
p.add_argument("--sigma", type=float, default=0.5, help="hill width, Angstrom")
p.add_argument("--height", type=float, default=2.5, help="initial hill height, kJ/mol")
p.add_argument("--pace", type=int, default=500, help="hill deposition stride, steps")
p.add_argument("--biasfactor", type=float, default=15.0)
p.add_argument("--colvar-stride", type=int, default=100, help="steps between COLVAR rows")
p.add_argument("--traj-every", type=int, default=100, help="steps between md.traj frames")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--restart", action="store_true", help="continue from <out>/md.traj, append HILLS")
p.add_argument("--out", default="runs/consolv_metad")
args = p.parse_args()

out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
atoms = read(args.xyz)
Z = atoms.get_atomic_numbers()
n = len(atoms)
solv_name, solv = args.solvent.split("=")[0], int(args.solvent.split("=")[1])

# --- ConSolv model (loading as in MLISP/scripts/binding_energy.py) ------------------
if args.params:
    run = Path(args.params).resolve()
    config = tomli.load(open(run / "config.toml", "rb"))
    params = consolv_model.load_params(run / "params.pkl")
else:
    config = tomli.load(open(UPSTREAM / "solvent/config.toml", "rb"))
    params = consolv_model.published_solvent_params(
        UPSTREAM / "vacuum/best_params_1.pkl", UPSTREAM / "solvent/full_init_params.pkl",
        UPSTREAM / "solvent/final_params.pkl")
consol = config["model"]["type"] == "MACE_CONSOL"
if args.vacuum_params:
    vrun = Path(args.vacuum_params).resolve()
    vconfig = tomli.load(open(vrun / "config.toml", "rb"))
    assert vconfig["model"]["type"] == "MACE" and vconfig["model"]["r_cutoff"] == config["model"]["r_cutoff"]
    vparams = consolv_model.load_params(vrun / "params.pkl")


class ConSolvCalc(Calculator):
    """ConSolv energy/forces. The neighbour list's edge capacity is fixed when it is
    allocated, so on overflow it is re-allocated at the current geometry (one re-jit).
    avg_num_neighbors is a normalisation inside the model, so it is taken from the start
    geometry and kept fixed for the whole run; otherwise a re-allocation would shift E."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, R_nm):
        super().__init__()
        self.avg_nn = None
        self._allocate(R_nm)

    def _allocate(self, R_nm):
        box = jnp.eye(3) * 50.0
        disp, _ = space.periodic(jnp.diag(box))
        data = {"R": R_nm[None], "mask": onp.ones((1, n), bool), "species": Z[None],
                "solv_species": onp.full((1, n), solv)}
        nbrs0, (_, max_edges, avg_nn) = graphs.allocate_neighborlist(
            data, disp, box, config["model"]["r_cutoff"], mask_key="mask",
            format=partition.Sparse, fractional_coordinates=False, capacity_multiplier=2.0)
        if self.avg_nn is None:
            self.avg_nn = avg_nn
        _, tmpl = consolv_model.build(config["model"], disp, max_edges, self.avg_nn)
        efn = tmpl(params)
        vfn = consolv_model.build(vconfig["model"], disp, max_edges, self.avg_nn)[1](vparams) \
            if args.vacuum_params else None
        species, mask = jnp.asarray(Z), jnp.ones(n, bool)
        solv_kw = {"solv_species": jnp.full(n, solv)} if consol else {}

        def energy(R):
            nbrs = nbrs0.update(R, mask=mask)
            e = efn(R, nbrs, species=species, mask=mask, **solv_kw)
            if vfn is not None:
                e = e + vfn(R, nbrs, species=species, mask=mask)
            return e, nbrs.did_buffer_overflow

        self._egrad = jax.jit(jax.value_and_grad(energy, has_aux=True))
        print(f"neighbour list: max_edges={max_edges} avg_nn={self.avg_nn:.3f}", flush=True)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        R = jnp.asarray(self.atoms.positions * 0.1)
        (e, ovf), g = self._egrad(R)
        if ovf:
            print("neighbour-list overflow: re-allocating", flush=True)
            self._allocate(onp.asarray(R))
            (e, ovf), g = self._egrad(R)
            assert not ovf
        self.results["energy"] = float(e) / KJ_PER_EV
        self.results["forces"] = -onp.asarray(g) / KJ_PER_EV / 10.0


# --- PLUMED input ------------------------------------------------------------------
plumed_dat = out / "plumed.dat"
if args.plumed:
    lines = Path(args.plumed).read_text().splitlines()
elif args.restart and plumed_dat.exists():
    lines = plumed_dat.read_text().splitlines()  # same bias as the run being continued
else:
    rcov = covalent_radii[Z]
    ncomp, label = csgraph.connected_components(
        atoms.get_all_distances() < 1.2 * (rcov[:, None] + rcov[None, :]), directed=False)
    assert ncomp == 2, f"expected 2 covalent components (rod, wheel), got {ncomp}"
    rod = label == label[0]
    if args.axis_atoms:
        a1, a2 = (int(i) for i in args.axis_atoms.split(","))
    else:
        rod_n = onp.where(rod & (Z == 7))[0] + 1
        assert len(rod_n) == 2, f"rod has {len(rod_n)} N atoms; give --axis-atoms i,j"
        a1, a2 = rod_n
    wheel_o = onp.where(~rod & (Z == 8))[0] + 1
    assert len(wheel_o), "no O atoms in the wheel"
    half = 1.5 * atoms.get_distance(a1 - 1, a2 - 1) + 1.5  # grid half-width, as make_plumed.py
    lines = f"""# rotaxane shuttle WT-MetaD (CV of openmm/rotaxanes/metad/make_plumed.py), ConSolv {solv_name}={solv}
UNITS LENGTH=A TIME=fs ENERGY=kj/mol
MID: CENTER ATOMS={a1},{a2}
WHL: CENTER ATOMS={",".join(map(str, wheel_o))}
axis: DISTANCE ATOMS={a1},{a2} COMPONENTS
dvec: DISTANCE ATOMS=MID,WHL COMPONENTS
cv: CUSTOM ARG=dvec.x,dvec.y,dvec.z,axis.x,axis.y,axis.z VAR=dvx,dvy,dvz,ax,ay,az FUNC=(dvx*ax+dvy*ay+dvz*az)/sqrt(ax*ax+ay*ay+az*az) PERIODIC=NO
metad: METAD ARG=cv SIGMA={args.sigma} HEIGHT={args.height} PACE={args.pace} BIASFACTOR={args.biasfactor} TEMP={args.temp} GRID_MIN={-half:.2f} GRID_MAX={half:.2f} GRID_BIN=360 FILE=HILLS
PRINT ARG=cv,metad.bias STRIDE={args.colvar_stride} FILE=COLVAR
FLUSH STRIDE={args.colvar_stride}""".splitlines()
    print(f"CV: axis atoms {a1},{a2}; wheel O {list(wheel_o)}; grid +/-{half:.2f} A", flush=True)
plumed_dat.write_text("\n".join(lines) + "\n")
# ASE feeds lines to readInputLine, which rejects comments/blanks (multi-line "..." blocks too)
lines = [l.split("#")[0].strip() for l in lines if l.split("#")[0].strip()]

# --- MD ---------------------------------------------------------------------------
os.chdir(out)  # PLUMED writes HILLS/COLVAR to the cwd
traj_path = out / "md.traj"
kT = units.kB * args.temp
done = 0
if args.restart:
    with Trajectory(traj_path) as t:
        done = (len(t) - 1) * args.traj_every
    calc = restart_from_trajectory(traj_path, ConSolvCalc(atoms.positions * 0.1), lines, args.dt * units.fs,
                                   prev_steps=done, atoms=atoms, kT=kT, log=str(out / "plumed.log"))
    print(f"restart from step {done}", flush=True)
else:
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temp, rng=onp.random.default_rng(args.seed))
    Stationary(atoms)
    ZeroRotation(atoms)
    atoms.calc = Plumed(ConSolvCalc(atoms.positions * 0.1), lines, args.dt * units.fs,
                        atoms=atoms, kT=kT, log=str(out / "plumed.log"))

dyn = Langevin(atoms, args.dt * units.fs, temperature_K=args.temp, friction=args.friction / units.fs,
               rng=onp.random.default_rng(args.seed + done))
mdlog = MDLogger(dyn, atoms, str(out / "md.log"), mode="a" if args.restart else "w")
dyn.attach(mdlog, interval=args.colvar_stride)
traj = Trajectory(traj_path, "a" if args.restart else "w", atoms)
if not args.restart:
    dyn.attach(traj.write, interval=args.traj_every)
else:  # the restart frame is already the last one in md.traj
    dyn.attach(lambda: dyn.nsteps and traj.write(), interval=args.traj_every)
remaining = max(args.steps - done, 0)
print(f"{solv_name}={solv}: {remaining} steps x {args.dt} fs at {args.temp} K -> {out}", flush=True)
t0 = time.time()
dyn.run(remaining)
dt_wall = time.time() - t0
print(f"{remaining} steps in {dt_wall:.1f} s ({dt_wall / max(remaining, 1) * 1e3:.0f} ms/step)", flush=True)
traj.close()
mdlog.close()
atoms.calc.plumed.finalize()
del dyn, mdlog, traj  # let ASE's IOContext __del__ run now, not at interpreter teardown (noisy)
gc.collect()
print("done", flush=True)
