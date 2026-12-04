"""b10 (and the b8 slabs at the same points): slab start against random start, both 3000 s, 4x box.

    python validity_checks/b10.py     # prints, writes results/validity_check/hysteresis_b10.csv and _density.csv

Per 250 s window: largest cluster / N, rho_disp, mode_x / mode_y (as in hysteresis.py). Two-peak test of dens.py
at 3 and 5 l in 1000-1499 s and 2500-2999 s for every run. Uses hysteresis.series and dens.one.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from b7 import R
import hysteresis as H, dens

def tag(d):
    n = d.name
    st = "slab" if n.endswith("_slab") or "_slab_" in n else "random"
    s = "s1" if "_s1_" in n else "s0"
    if "k4" in n: st += "_stiff"
    return f"{st}_{s}"

J = []
for d in sorted((R / "collective_b10").glob("b10_*")):
    if (d / "trajectory.npz").exists(): J.append((tag(d), d))
for lab in ("square_phi0.50_RT40_A4_T3000_slab", "square_phi0.40_RTinf_A4_T3000_slab"):
    d = next((R / "collective_b8").glob(f"*_{lab}")); J.append(("slab_s0(b8)", d))
SP = R / "validity_check"
if __name__ == "__main__":
    with ProcessPoolExecutor(12) as ex:
        t = pd.DataFrame([x for o in ex.map(H.series, J) for x in o],
                         columns="phi RT start window clmax clmean rho L mode_x mode_y".split())
        D = [(d, rad, *w) for st, d in J for rad in (3, 5) for w in [(1000, 1499), (2500, 2999)]]
        e = pd.DataFrame(list(ex.map(dens.one, D)))
        e.insert(0, "window", [f"{j[2]}-{j[3]}" for j in D]); e.insert(0, "tag", [tag(j[0]) if "b8" not in str(j[0]) else "slab_s0(b8)" for j in D])
    t.to_csv(SP / "hysteresis_b10.csv", index=False); e.to_csv(SP / "hysteresis_b10_density.csv", index=False)
    pd.set_option("display.width", 250)
    for k, g in t.groupby(["phi", "RT"], sort=False):
        print("\n##", k)
        print(g.pivot_table(index="window", columns="start", values="rho", sort=False).round(2).to_string())
        print(g.pivot_table(index="window", columns="start", values="clmax", sort=False).round(2).to_string())
    print(e.sort_values(["rad", "phi", "RT", "tag", "window"]).drop(columns=["A"]).round(2).to_string(index=False))
