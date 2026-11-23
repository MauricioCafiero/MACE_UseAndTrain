"""2B and 2B+3B MBE interaction sums vs the wB97M-V labels, on the labelled frames only.

Labels stop at 100 atoms, so there is no complex/protein total. Every method is
summed over the same labelled frames using cafquant's decompose() (imported
read-only). Model energies are cached in mbe_out/<system>_<method>.json.

  ../cafquant/.venv/bin/python polar12/mbe_vs_labels.py ddc [sult comt aldh]
"""
import json
import sys
from pathlib import Path

from ase.io import read

HERE = Path(__file__).resolve().parent
MBE = Path("/Users/cafierom/python_mac/cafquant/mbe")
sys.path.insert(0, str(MBE)); sys.path.insert(0, str(HERE))
from pipeline import decompose  # noqa: E402
import polar12_modules  # noqa: E402,F401
from mace.calculators import MACECalculator  # noqa: E402

KCAL = 23.060548
FT = str(HERE / "cluster/runs/p12s_ft/p12s_ft.model")
MODELS = {"base 6->12": (str(HERE / "polar1s_r12_init.model"), "Default"),   # name -> (path, head)
          "p12s-ft": (FT, "Default"),
          "p12s-frz": (str(HERE / "cluster/runs/p12s_frz/p12s_frz.model"), "Default"),   # run 2: foundation frozen
          "p12s-ft scan": (str(HERE / "cluster/runs/p12s_ft_scan/p12s_ft_scan.model"), "Default"),   # run 5: MBE + scans, all weights
          "p12s-frz scan": (str(HERE / "cluster/runs/p12s_frz_scan/p12s_frz_scan.model"), "Default")}   # run 6: MBE + scans, frozen
# ddc-only diagnostics, cached in mbe_out (move back into MODELS to rerun):
#         "p12s-ft pt_head": (FT, "pt_head"),
#         "p12s-ft 6A part only": (str(HERE / "cluster/runs/p12s_ft/p12s_ft_6only.model"), "Default"),   # 12 A branch zeroed
# comt-held-out runs 3/4 (cached for comt only; ddc was in their training set):
#         "p12s-ft comt-out": (str(HERE / "cluster/runs/p12s_ft_comtout/p12s_ft_comtout.model"), "Default"),
#         "p12s-frz comt-out": (str(HERE / "cluster/runs/p12s_frz_comtout/p12s_frz_comtout.model"), "Default"),
OLD = ()   # existing cafquant per-frame energies
(HERE / "mbe_out").mkdir(exist_ok=True)

meta = json.loads((HERE / "label" / "meta.json").read_text())
labels = {}
for split in ("train", "valid", "test"):
    for a in read(HERE / "label_data" / f"{split}.xyz", index=":"):
        labels[a.info["stem"]] = a.info["REF_energy"]

rows = []
for system in sys.argv[1:] or ["ddc"]:
    d = MBE / "out" / system
    frames = read(d / "frames.xyz", index=":")
    ch = json.loads((d / "charges.json").read_text())
    man = json.loads((d / "manifest.json").read_text())
    rr = {(a, b): i for a, b, i in man["pairs_rr"]}
    lr = {(a, b): i for a, b, i in man["pairs_ld"]}
    E_lab = {i: labels[f"{system}_{i:03d}"] for i in range(len(frames)) if f"{system}_{i:03d}" in labels}
    idx = sorted(E_lab)
    Es = {"wB97M-V labels": E_lab}
    for name, (path, head) in MODELS.items():
        if not Path(path).exists():
            print(f"({name}: {path} not found, skipped)"); continue
        cache = HERE / "mbe_out" / f"{system}_{name}.json"
        E = {int(k): v for k, v in json.loads(cache.read_text()).items()} if cache.exists() else {}
        todo = [i for i in idx if i not in E]   # delete a frame from the cache to recompute it
        if todo:
            calc = MACECalculator(model_paths=[path], device="cpu", default_dtype="float64",
                                  charges_key="charge", head=head)
            for i in todo:
                mt = meta[f"{system}_{i:03d}"]   # label charge/mult (ddc_025 fixed to mult 3)
                a = frames[i].copy()
                a.info["charge"], a.info["spin"] = mt["charge"], mt["mult"]
                a.calc = calc
                E[i] = a.get_potential_energy()
            cache.write_text(json.dumps(E))
        Es[name] = E
    for name in OLD:
        p = d / f"sp_{name}.json"
        if p.exists():
            e = json.loads(p.read_text())["energies_eV"]
            Es[name] = {i: e[i] for i in idx if e[i] is not None}
    for name, E in Es.items():
        r = decompose(man, E, lr, rr)
        tb = None if r["two_plus_three"] is None else r["two_plus_three"] * KCAL
        rows.append((system, name, r["twobody"] * KCAL, tb, r["pairs_used"], r["triples_used"]))
        print(f"{system:5s} {name:15s} 2B {r['twobody'] * KCAL:9.2f}  2B+3B "
              f"{tb if tb is None else round(tb, 2)}  [{r['pairs_used']} pairs, {r['triples_used']} triples]", flush=True)

print("\n| system | method | 2B | 2B+3B | net 3B | pairs | triples |\n|---|---|---|---|---|---|---|")
for s, m, two, tb, p, t in rows:
    f = lambda v: "—" if v is None else f"{v:.2f}"
    print(f"| {s} | {m} | {two:.2f} | {f(tb)} | {f(None if tb is None else tb - two)} | {p} | {t} |")
