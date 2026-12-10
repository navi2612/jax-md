"""b13: where does phase separation end inside the dense region? (COLLECTIVE_PLAN.md, "b13")

    python validity_checks/b13.py           # prints, writes results/validity_check/b13_{time,density,exchange}.csv
    python validity_checks/b13.py --frames  # snapshots only: results/validity_check/b13_frames.png

Runs: every b13 run (16x slabs at phi 0.6 R_T 12.5/15/20 um and phi 0.5 R_T 20/25/30 um, 4x random at phi 0.6
R_T 12.5/15/20 um, 16x random seed 1 at phi 0.5 R_T 40 um, 6000 s). Measures as in b12.py:

1. time (b13_time.csv): per 250 s window (hysteresis.series) largest cluster / N, rho_disp, L [l], box-scale
   modes, and the dense share fd (particles with phi_loc > 0.55 in disks of 3 l, lever.CUT).
   One domain: clmax within 0.05 of fd.
2. density (b13_density.csv): two-peak test (dens.one) at 3 and 5 l in 1000-1499 and 2500-2999 s
   (and 5500-5999 s for the 6000 s run), with the probe-disk dense share f_dense.
3. exchange (b13_exchange.csv): b12.exchange against t = 0 for the slabs and t = 3000 s for the seed-1 run.
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import hysteresis as H, lever
from b7 import load, R
from b12 import finished, name, density, exchange, local_phi, wrap

RUNS = finished("collective_b13", "b13_*")


def tag(d):
    return name(d).split(":", 1)[1] + ("" if "slab" in d.name else "_rand")


def time_series(d):
    rows = H.series((tag(d), d))
    X, TH, box, m = load(d); T = len(X); fd = []
    for t in range(0, T - 249, 250):
        fd.append(np.mean([(local_phi(wrap(X[f], box), box) > lever.CUT).mean()
                           for f in np.linspace(t, t + 249, 10).astype(int)]))
    p0 = (local_phi(wrap(X[0], box), box) > lever.CUT).mean()
    return [(*r, p0 if r[3] == "t=0" else fd[i - 1]) for i, r in enumerate(rows)]


if __name__ == "__main__" and "--frames" not in sys.argv:
    SP = R / "validity_check"
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("runs:", [tag(d) for d in RUNS])
    D = [(tag(d), d, 0.0, rad, *w) for d in RUNS for rad in (3, 5)
         for w in [(1000, 1499), (2500, 2999)] + ([(5500, 5999)] if "T6000" in d.name else [])]
    EX = [(tag(d), d, 0.0, 0 if "slab" in d.name else 3000) for d in RUNS if "slab" in d.name or "T6000" in d.name]
    with ProcessPoolExecutor(12) as ex:
        t = pd.DataFrame([x for o in ex.map(time_series, RUNS) for x in o],
                         columns="phi RT run window clmax clmean rho L mode_x mode_y fd".split())
        e = pd.DataFrame(list(ex.map(density, D)))
        x = pd.DataFrame([r for o in ex.map(exchange, EX) for r in o])
    t.to_csv(SP / "b13_time.csv", index=False); e.to_csv(SP / "b13_density.csv", index=False)
    x.to_csv(SP / "b13_exchange.csv", index=False)
    for v in ("clmax", "fd", "L", "mode_x", "mode_y"):
        print(f"\n## {v}"); print(t.pivot_table(index="window", columns="run", values=v, sort=False).round(2).to_string())
    print("\n## two-peak test")
    print(e[["series", "window", "rad", "lo", "hi", "dip", "dip_halves", "f_dense"]]
          .sort_values(["rad", "series", "window"]).round(2).to_string(index=False))
    print("\n## exchange (every 500 s)"); print(x[x.t % 500 == 0].round(3).to_string(index=False))


def frames(path):
    """Snapshots (5 times per run), particles coloured by phi_loc -> path (b13_frames.png)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(RUNS), 5, figsize=(11, 2.2 * len(RUNS)))
    for i, d in enumerate(RUNS):
        X, TH, box, m = load(d); T = len(X)
        for j, f in enumerate(np.linspace(0, T - 1, 5).astype(int)):
            x = wrap(X[f], box); a = ax[i, j]
            a.scatter(x[:, 0], x[:, 1], c=local_phi(x, box), s=0.05 if len(x) > 5000 else 0.3, cmap="viridis",
                      vmin=0, vmax=1, rasterized=True)
            a.set_aspect(1); a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, box); a.set_ylim(0, box)
            a.set_title(f"t = {f} s", fontsize=7)
        ax[i, 0].set_ylabel(tag(d), fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close(fig)


if __name__ == "__main__" and "--frames" in sys.argv:
    frames(R / "validity_check" / "b13_frames.png")
