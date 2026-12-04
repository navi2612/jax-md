"""Lever rule: at fixed R_T, do the two densities stay fixed while the mean phi changes?

    python validity_checks/lever.py    # prints, writes results/validity_check/lever.csv

For phase separation the dilute and dense peaks (lo, hi) of the local area fraction stay the same when the
mean phi changes; only the share of the dense phase changes, linearly: f = (phi - lo) / (hi - lo).
For finite clusters the peaks move with phi or there is only one peak.

Runs: R_T 20, 40, 80 um and straight, phi 0.325-0.60, random start, seed 0, in the 4x box (b5-b10) and, for
comparison, the 1x box (b1, b4). Window: 1000-1499 s for every run, and 2500-2999 s for the 3000 s runs (b10).
Peaks and dip from dens.one (disks of 3 and 5 l). f_dense: share of the probe disks (3 l) with local phi > 0.55,
which lies between the peaks in every run with two peaks.
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import re
import numpy as np, pandas as pd, spheropolygon as S
from scipy.spatial import cKDTree
from runs import load_run
import dens
R = dens.R; l = S.SIDE
CUT = 0.55


def runs():
    out = []
    for b in ("collective_b1", "collective_b4", "collective_b5", "collective_b6", "collective_b7", "collective_b9", "collective_b10"):
        for d in sorted((R / b).glob("*_square_phi*")):
            m = re.search(r"_square_phi([\d.]+)_RT([\d.]+|inf)(_A\d+)?(_T3000)?$", d.name)   # no seeds, no slabs
            if not m or not (d / "trajectory.npz").exists():
                continue
            phi, rt = float(m.group(1)), m.group(2)
            if phi < 0.32 or rt not in ("20", "40", "80", "inf"):
                continue
            out.append((d, (1000, 1499)))
            if m.group(4):
                out.append((d, (2500, 2999)))
    return out


def f_dense(d, w):
    q = load_run(d); X = np.asarray(q["centers"]); box = float(q["box"])
    rng = np.random.default_rng(0); v = []
    for f in np.linspace(w[0], w[1], 25).astype(int):
        x = np.mod(X[f], box); x[x >= box] = 0
        c = cKDTree(x, boxsize=box).query_ball_point(rng.random((4000, 2)) * box, 3 * l, return_length=True)
        v.append(c * S.AREA / (np.pi * (3 * l) ** 2))
    return float((np.concatenate(v) > CUT).mean())


def one(a):
    d, w = a
    r3, r5 = dens.one((d, 3, *w)), dens.one((d, 5, *w))
    return dict(phi=r3["phi"], RT=r3["RT"], A=r3["A"], window=f"{w[0]}-{w[1]}", lo=r3["lo"], hi=r3["hi"], dip=r3["dip"],
                lo5=r5["lo"], hi5=r5["hi"], dip5=r5["dip"], f_dense=f_dense(d, w), run=d.name)


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as ex:
        t = pd.DataFrame(list(ex.map(one, runs())))
    t["f_lever"] = (t.phi - t.lo) / (t.hi - t.lo)
    t = t.sort_values(["RT", "A", "window", "phi"])
    t.to_csv(R / "validity_check" / "lever.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.drop(columns=["run"]).round(2).to_string(index=False))
