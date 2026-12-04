"""b9 over time, every run: stopped fraction (20 s path speed < 0.25 v0) and largest cluster per 250 s window.
Shows whether the head-on pairs and the clusters are still growing at 1500 s.

    python validity_checks/b9.py      # prints, writes results/validity_check/b9_time.csv
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, analysis as A
from b7 import load, R, core, r, l
def one(d):
    X, TH, box, m = load(d); T, N = TH.shape
    v0 = float(m["F_N"]) / float(m["resistance_body"][0][0])
    dd = np.diff(X, axis=0); dd -= box * np.round(dd / box); sp = np.linalg.norm(dd, axis=-1) / v0
    n = len(sp) // 20; st = (sp[:n * 20].reshape(n, 20, N).mean(1) < .25).mean(1)
    stop = [st[i * 12:(i + 1) * 12].mean() for i in range(n // 12)]
    cl = []
    for t0 in range(0, T - 249, 250):
        z = [np.bincount(A.clusters(N, A.contacts(X[f], TH[f], box, core, r, .02e-6))).max() for f in np.linspace(t0, t0 + 249, 4).astype(int)]
        cl.append(np.mean(z))
    return dict(phi=m["phi"], RT=round(m["R_T_m"] * 1e6, 2), A=m.get("area_factor", 1), N=N,
                stop="/".join(f"{x:.2f}" for x in stop), cl="/".join(f"{x:.0f}" for x in cl))
if __name__ == "__main__":
    ds = sorted(d for d in (R / "collective_b9").glob("b9_*") if (d / "trajectory.npz").exists())
    with ProcessPoolExecutor(14) as ex: t = pd.DataFrame(list(ex.map(one, ds)))
    t = t.sort_values(["phi", "RT"]); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
    t.to_csv(R / "validity_check" / "b9_time.csv", index=False)
    print(t.to_string(index=False))
