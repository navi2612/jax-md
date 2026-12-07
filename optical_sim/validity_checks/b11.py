"""b11: is the dense phase at phi 0.5 a phase separation? All random start, 3000 s (phi 0.4 straight: 6000 s).

    python validity_checks/b11.py     # prints, writes results/validity_check/b11_time.csv and b11_density.csv

Per 250 s window: largest cluster / N, rho_disp, mode_x / mode_y (hysteresis.series). Two-peak test of dens.py
at 3 and 5 l in 1000-1499 s and 2500-2999 s (and 5500-5999 s for the 6000 s run), plus the dense share
(lever.f_dense, local phi > 0.55 in disks of 3 l). The b10 random starts at phi 0.5 (R_T 30, 40, 80 um) are
included for comparison.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from b7 import R
import hysteresis as H, dens, lever


def tag(d):
    n = d.name
    t = f"A{n.split('_A')[1].split('_')[0]}"
    t += "_s1" if "_s1_" in n else "_s0"
    if "k4" in n: t += "_stiff"
    return f"{d.parent.name[-3:]}:{t}"


J = [(tag(d), d) for d in sorted((R / "collective_b11").glob("b11_*")) if (d / "trajectory.npz").exists()]
J += [(tag(d), d) for d in sorted((R / "collective_b10").glob("b10_*_phi0.50_*"))
      if "slab" not in d.name and "k4" not in d.name and (d / "trajectory.npz").exists()]


def dens_one(a):
    d, rad, w0, w1 = a
    r = dens.one(a)
    r["f_dense"] = lever.f_dense(d, (w0, w1)) if rad == 3 else np.nan
    return r


if __name__ == "__main__":
    SP = R / "validity_check"
    with ProcessPoolExecutor(12) as ex:
        t = pd.DataFrame([x for o in ex.map(H.series, J) for x in o],
                         columns="phi RT tag window clmax clmean rho L mode_x mode_y".split())
        D = [(d, rad, *w) for _, d in J for rad in (3, 5)
             for w in [(1000, 1499), (2500, 2999)] + ([(5500, 5999)] if "T6000" in d.name else [])]
        e = pd.DataFrame(list(ex.map(dens_one, D)))
        e.insert(0, "window", [f"{j[2]}-{j[3]}" for j in D]); e.insert(0, "tag", [tag(j[0]) for j in D])
    t.to_csv(SP / "b11_time.csv", index=False); e.to_csv(SP / "b11_density.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for k, g in t.groupby(["phi", "RT"], sort=False):
        print("\n##", k)
        for v in ("rho", "clmax", "mode_x", "mode_y"):
            print(v); print(g.pivot_table(index="window", columns="tag", values=v, sort=False).round(2).to_string())
    print(e.sort_values(["rad", "phi", "RT", "tag", "window"]).drop(columns=["A", "start"]).round(2).to_string(index=False))
