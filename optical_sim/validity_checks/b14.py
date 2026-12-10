"""b14: can the linear-pol metasurface (13, 14 of 16 rows) reach the dense phase? (COLLECTIVE_PLAN.md, "b14")

    python validity_checks/b14.py           # prints, writes results/validity_check/b14_{time,density,order}.csv
    python validity_checks/b14.py --frames  # snapshots only: results/validity_check/b14_frames.png

Runs: every b14 run (4x, random start, 3000 s) and the circular-pol references at the same loop radius and phi
(4x, random, seed 0): phi 0.5 at R_T 15 (b6, 1500 s), 20, 25 (b11), 30, 40 um (b10); phi 0.4 and 0.6 at 40 um
(b11); phi 0.6 at 15 and 20 um (b13).

1. time (b14_time.csv): per 250 s window (hysteresis.series) largest cluster / N, rho_disp, L [l], modes.
2. density (b14_density.csv): two-peak test (dens.one) at 3 and 5 l in 1000-1499 and 2500-2999 s, f_dense,
   joined with E_contact and E_pot of the batch's structure_summary.csv.
3. order (b14_order.csv), 25 frames of 2500-2999 s (1000-1499 s for 1500 s runs):
     S, S_gas, S_dense   nematic heading order |<e^{2 i theta}>| over all, deep-gas (phi_loc < 0.35) and
                         deep-dense (phi_loc > 0.75) particles; c2 = <cos 2 theta> (> 0: along the polarization x)
     S_single            the single-particle (noise-free loop) value of row_model.loop, for the linear runs
     aniso               domain anisotropy of S(k) for 0 < |k| < 2 pi / (6 l):
                         sum S (ky^2 - kx^2) / sum S k^2. > 0: density varies along y, domains stretched along x
     aniso_sd            spread of aniso over the 25 frames
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np, pandas as pd
import hysteresis as H, dens, lever, row_model
from b7 import load, R, l
from b12 import finished, local_phi, wrap, DEEP_GAS, DEEP_DENSE

LIN = finished("collective_b14", "b14_*")
REF = [d for pat in ("collective_b6/b6_*_square_phi0.50_RT15_A4", "collective_b11/b11_*_square_phi0.50_RT20_A4_T3000",
                     "collective_b11/b11_*_square_phi0.50_RT25_A4_T3000", "collective_b10/b10_*_square_phi0.50_RT30_A4_T3000",
                     "collective_b10/b10_*_square_phi0.50_RT40_A4_T3000", "collective_b11/b11_*_square_phi0.40_RT40_A4_T3000",
                     "collective_b11/b11_*_square_phi0.60_RT40_A4_T3000", "collective_b13/b13_*_square_phi0.60_RT15_A4_T3000",
                     "collective_b13/b13_*_square_phi0.60_RT20_A4_T3000")
       for d in finished(*pat.split("/"))]
RUNS = LIN + REF


def meta(d):
    return json.loads((d / "metadata.json").read_text())


def tag(d):
    m = meta(d); rt = round(m["R_T_m"] * 1e6, 1)
    if "rows" in m:
        return f"lin {m['rows']}r phi{m['phi']:.2f} R{rt:g}"
    if "design" in m:
        return f"lin {m['design']} phi{m['phi']:.2f} R{rt:g}"
    return f"circ phi{m['phi']:.2f} R{rt:g}"


def windows(d):
    return [(1000, 1499)] + ([(2500, 2999)] if "T3000" in d.name else [])


def density(a):
    d, rad, w0, w1 = a
    r = dens.one((d, rad, w0, w1))
    r["f_dense"] = lever.f_dense(d, (w0, w1)) if rad == 3 else np.nan
    r.update(run=tag(d), window=f"{w0}-{w1}", folder=d.name)
    return r


def single(d):
    m = meta(d)
    if "FX_pN" not in m:
        return np.nan, np.nan
    th = np.linspace(0, 2 * np.pi, 200000, endpoint=False)
    tz = np.abs(row_model._ang(np.array(m["TZ_pN_nm"]), -th))
    w = 1 / tz; z = (np.exp(2j * th) * w).sum() / w.sum()
    return abs(z), z.real


def order(d):
    X, TH, box, m = load(d); T = len(X)
    w = windows(d)[-1]
    kmax = 2 * np.pi / (6 * l); n = int(np.ceil(kmax * box / (2 * np.pi)))
    g = np.arange(-n, n + 1)
    gx, gy = np.meshgrid(g, g, indexing="ij"); kx, ky = 2 * np.pi / box * gx.ravel(), 2 * np.pi / box * gy.ravel()
    k2 = kx ** 2 + ky ** 2; sel = (k2 > 0) & (k2 < kmax ** 2); kx, ky, k2 = kx[sel], ky[sel], k2[sel]
    S_, Sg, Sd, c2, an = [], [], [], [], []
    for f in np.linspace(*w, 25).astype(int):
        x = wrap(X[f], box); p = local_phi(x, box); z = np.exp(2j * TH[f])
        S_.append(abs(z.mean())); c2.append(z.real.mean())
        Sg.append(abs(z[p < DEEP_GAS].mean()) if (p < DEEP_GAS).any() else np.nan)
        Sd.append(abs(z[p > DEEP_DENSE].mean()) if (p > DEEP_DENSE).any() else np.nan)
        rho = np.exp(-1j * (np.outer(kx, x[:, 0]) + np.outer(ky, x[:, 1]))).sum(1)
        s = np.abs(rho) ** 2 / len(x)
        an.append((s * (ky ** 2 - kx ** 2)).sum() / (s * k2).sum())
    s1, c1 = single(d)
    return dict(run=tag(d), window=f"{w[0]}-{w[1]}", S=np.mean(S_), S_gas=np.nanmean(Sg), S_dense=np.nanmean(Sd),
                c2=np.mean(c2), S_single=s1, c2_single=c1, aniso=np.mean(an), aniso_sd=np.std(an), folder=d.name)


def series(d):
    return H.series((tag(d), d))


def structure():
    out = []
    for b in sorted({d.parent for d in RUNS}):
        s = pd.read_csv(b / "structure_summary.csv")
        out.append(s[["run", "E_contact", "E_pot", "L_c", "L_c_box", "cl1_frac", "dense_frac"]])
    return pd.concat(out).rename(columns={"run": "folder"})


if __name__ == "__main__" and "--frames" not in sys.argv:
    SP = R / "validity_check"
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("runs:", [tag(d) for d in RUNS])
    D = [(d, rad, *w) for d in RUNS for rad in (3, 5) for w in windows(d)]
    with ProcessPoolExecutor(12) as ex:
        t = pd.DataFrame([x for o in ex.map(series, RUNS) for x in o],
                         columns="phi RT run window clmax clmean rho L mode_x mode_y".split())
        e = pd.DataFrame(list(ex.map(density, D)))
        o = pd.DataFrame(list(ex.map(order, RUNS)))
    e = e.merge(structure(), on="folder", how="left")
    t.to_csv(SP / "b14_time.csv", index=False); e.to_csv(SP / "b14_density.csv", index=False)
    o.to_csv(SP / "b14_order.csv", index=False)
    for v in ("clmax", "L"):
        print(f"\n## {v}"); print(t.pivot_table(index="window", columns="run", values=v, sort=False).round(2).to_string())
    print("\n## two-peak test + structure")
    print(e[["run", "window", "rad", "lo", "hi", "dip", "dip_halves", "f_dense", "E_contact", "E_pot", "L_c_box", "cl1_frac"]]
          .sort_values(["rad", "run", "window"]).round(2).to_string(index=False))
    print("\n## heading order and anisotropy"); print(o.drop(columns=["folder"]).round(3).to_string(index=False))


def frames(path, ts=(500, 1000, 1300, 1600, 1900, 2200, 2600, 2999)):
    """Snapshots of the linear runs at phi 0.5-0.6 against circular pol at phi 0.5, R_T 30 um, coloured by
    phi_loc -> path (b14_frames.png)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sel = [d for d in LIN if meta(d).get("rows") and meta(d)["phi"] >= 0.5] \
        + [d for d in REF if "phi0.50_RT30" in d.name]
    fig, ax = plt.subplots(len(sel), len(ts), figsize=(2.2 * len(ts), 2.3 * len(sel)))
    for i, d in enumerate(sel):
        X, TH, box, m = load(d)
        for j, f in enumerate(ts):
            x = wrap(X[f], box); a = ax[i, j]
            a.scatter(x[:, 0], x[:, 1], c=local_phi(x, box), s=0.3, cmap="viridis", vmin=0, vmax=1, rasterized=True)
            a.set_aspect(1); a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, box); a.set_ylim(0, box)
            if i == 0:
                a.set_title(f"t = {f} s")
        ax[i, 0].set_ylabel(tag(d), fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__" and "--frames" in sys.argv:
    frames(R / "validity_check" / "b14_frames.png")
