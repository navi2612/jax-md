"""L1: the linear-pol state diagram, stage 1 (four fitted designs; COLLECTIVE_PLAN.md, "Linear-pol state diagram").

    python validity_checks/L1.py            # measures (cached), prints, writes results/validity_check/L1_*.csv
    python validity_checks/L1.py --figure   # results/validity_check/L1_overview.png and L1_frames.png

Runs: results/collective_L1 (48 runs = d5, d2, d6, d1 x phi 0.1-0.6 x seeds 0, 1; 4x box, random start, same path).
Every measure is over the second half of the run unless stated.

L1_table.csv, one row per run:
  summary.csv            P, S, contact, cl_max, speed, lane, lane_rand, P_loc, P_loc_rand
  structure_summary.csv  E_contact, E_pot (+ quarters), L_c_box, cl1_frac (+ quarters), dense_frac
  stopped, head_on       state_diagrams.measure_run: path speed in 20 s windows below 0.25 v0 with v0 = F_N / gamma
                         (for the loops F_N is set so that F_N / gamma is the
                         time-averaged speed of the free loop, row_model.loop; for d1 F_N = A), and touching pairs facing each other
  E_rel                  E_contact / E_contact of the same design at phi 0.1 (mean of both seeds). E0 = F_N^2 / 2k
                         uses the loop-averaged force, while a loop pushes with up to A = FX_A at heading along x
                         ((A / F_N)^2 = 4.1, 3.3, 3.0, 1 for d5, d2, d6, d1), so the baseline of free collisions
                         differs between the designs, unlike under circular pol (constant force)
  E_A                    E_contact * (F_N / A)^2: the same in units of A^2 / 2k
  E_self                 E_contact * F_N^2 / <|F(theta)|^2>: in units of the mean squared push at the headings the
                         particles have in the second half (all particles, every frame). Equal to E_contact under
                         circular pol; F_rms = sqrt(<|F|^2>) / F_N
  dE_q34, dcl_q34        E_pot_q4 / E_pot_q3 - 1, cl1_q4 / cl1_q3 - 1 (drift at the end of the run)
  lo, hi, dip (3, 5 l)   two-peak test of the local area fraction (dens.one), second half
  S, c2, S_single, aniso nematic order, <cos 2 theta>, the single loop's value, domain anisotropy of S(k)
                         (as b14.order, 25 frames of the last quarter)
  state                  squares_map.classify_dense (P: stopped >= 0.25 and head-on >= 0.3; D: E_contact >= 1.3; F)
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np, pandas as pd
import dens
from b7 import load, R, l
from b12 import finished, local_phi, wrap
from state_diagrams import measure_run
from squares_map import classify_dense, TH_DENSE

B = R / "collective_L1"
RUNS = finished("collective_L1", "L1_*")
OUT = R / "validity_check"
MEAS = OUT / "L1_measures.csv"
ROWS = {"d5": 4, "d2": 8, "d6": 12, "d1": 16}


def meta(d):
    return json.loads((d / "metadata.json").read_text())


def push(d):
    """-> sqrt(<|F(theta)|^2>) / F_N over all particles and frames of the second half."""
    X, TH, box, m = load(d); a = m["phi_pol"] - TH[len(TH) // 2:]
    f = lambda c: c[0] * np.cos(a) ** 2 + c[1] * np.sin(a) ** 2 + c[2] * np.sin(a) * np.cos(a)
    return float(np.sqrt((f(m["FX_pN"]) ** 2 + f(m["FY_pN"]) ** 2).mean()) * 1e-12 / m["F_N"])


def order(d):
    X, TH, box, m = load(d); T = len(X)
    kmax = 2 * np.pi / (6 * l); n = int(np.ceil(kmax * box / (2 * np.pi)))
    g = np.arange(-n, n + 1)
    gx, gy = np.meshgrid(g, g, indexing="ij"); kx, ky = 2 * np.pi / box * gx.ravel(), 2 * np.pi / box * gy.ravel()
    k2 = kx ** 2 + ky ** 2; sel = (k2 > 0) & (k2 < kmax ** 2); kx, ky, k2 = kx[sel], ky[sel], k2[sel]
    S_, c2, an = [], [], []
    for f in np.linspace(3 * T // 4, T - 1, 25).astype(int):
        x = wrap(X[f], box); z = np.exp(2j * TH[f])
        S_.append(abs(z.mean())); c2.append(z.real.mean())
        rho = np.exp(-1j * (np.outer(kx, x[:, 0]) + np.outer(ky, x[:, 1]))).sum(1)
        s = np.abs(rho) ** 2 / len(x)
        an.append((s * (ky ** 2 - kx ** 2)).sum() / (s * k2).sum())
    return dict(S_last=np.mean(S_), c2=np.mean(c2), aniso=np.mean(an), aniso_sd=np.std(an),
                S_single=m.get("S_heading_single", np.nan))


def measure(d):
    T = meta(d)["n_samples"]
    st, ho = measure_run(d)
    r = dict(run=d.name, stopped=st, head_on=ho, F_rms=push(d), **order(d))
    for rad in (3, 5):
        p = dens.one((d, rad, T // 2, T - 1))
        r.update({f"lo{rad}": p["lo"], f"hi{rad}": p["hi"], f"dip{rad}": p["dip"]})
    return r


def measures():
    old = pd.read_csv(MEAS) if MEAS.exists() else pd.DataFrame(columns=["run"])
    if len(old) and "F_rms" not in old:                       # added after the first measurement
        with ProcessPoolExecutor(8) as ex:
            old["F_rms"] = list(ex.map(push, [B / r for r in old.run]))
        old.to_csv(MEAS, index=False)
    new = [d for d in RUNS if d.name not in set(old.run)]
    if new:
        with ProcessPoolExecutor(8) as ex:
            old = pd.concat([old, pd.DataFrame(list(ex.map(measure, new)))], ignore_index=True)
        old.to_csv(MEAS, index=False)
    return old


def table():
    s = pd.read_csv(B / "summary.csv")
    st = pd.DataFrame([json.loads((B / r / "structure.json").read_text()) for r in s.run])
    keep = ["run", "E_contact", "E_pot", "E_pot_q3", "E_pot_q4", "L_c_box", "cl1_frac", "cl1_q3", "cl1_q4", "dense_frac", "z_loaded"]
    t = s.merge(st[keep], on="run").merge(measures(), on="run")
    t["design"] = t.run.str.extract(r"_(d\d)_lin")[0]; t["rows"] = t.design.map(ROWS)
    t["seed"] = t.run.str.contains("_s1_").astype(int)
    base = t[t.phi.round(2) == 0.1].groupby("design").E_contact.mean()
    t["E_rel"] = t.E_contact / t.design.map(base)
    t["E_A"] = [r.E_contact * (meta(B / r.run)["F_N"] / (meta(B / r.run)["FX_pN"][0] * 1e-12)) ** 2 for _, r in t.iterrows()]
    t["E_self"] = t.E_contact / t.F_rms ** 2
    t["dE_q34"] = t.E_pot_q4 / t.E_pot_q3 - 1; t["dcl_q34"] = t.cl1_q4 / t.cl1_q3 - 1
    t["state"] = [classify_dense(r) for _, r in t.iterrows()]
    return t.sort_values(["rows", "phi", "seed"]).reset_index(drop=True)


if __name__ == "__main__" and "--figure" not in sys.argv:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    t = table(); t.to_csv(OUT / "L1_table.csv", index=False)
    print(t[["design", "phi", "seed", "stopped", "head_on", "E_contact", "E_rel", "E_A", "E_self", "E_pot", "cl1_frac",
             "dense_frac", "dE_q34", "dcl_q34", "lo3", "hi3", "dip3", "dip5", "state"]].round(3).to_string(index=False))
    print(t[["design", "phi", "seed", "P", "S", "S_last", "S_single", "c2", "aniso", "aniso_sd", "lane", "lane_rand",
             "P_loc", "P_loc_rand", "speed", "contact"]].round(3).to_string(index=False))
    for v in ("E_contact", "E_self", "cl1_frac"):
        print(f"\n{v} (mean of the seeds):"); print(t.pivot_table(index="phi", columns="rows", values=v).iloc[::-1].round(2).to_string())
    print("\nstate per point (seed 0 / seed 1):")
    print(t.pivot_table(index="phi", columns="rows", values="state", aggfunc="/".join).iloc[::-1].to_string())


def figure():
    """(a) E_contact against phi per design, both seeds, with the circular-pol large-box map at the nearest R_T;
    (b) largest cluster; (c) stopped; snapshots in L1_frames.png."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = pd.read_csv(OUT / "L1_table.csv")
    c = pd.read_csv(R / "state_diagrams" / "squares_large_box_table.csv")
    col = {"d5": "#257de0", "d2": "#1baf7a", "d6": "#f47230", "d1": "#52514e"}
    ref = {"d5": 5.0, "d2": 7.5, "d6": 15.0}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for dsg, g in t.groupby("design", sort=False):
        lab = f"{dsg} ({ROWS[dsg]} rows)"
        for k, (y, a) in enumerate([("E_contact", ax[0]), ("cl1_frac", ax[1]), ("stopped", ax[2])]):
            m = g.groupby("phi")[y].agg(["mean", "min", "max"])
            a.plot(m.index, m["mean"], "-o", c=col[dsg], label=lab, ms=4)
            a.fill_between(m.index, m["min"], m["max"], color=col[dsg], alpha=0.25)
            if dsg in ref:
                u = c[c.R_T == ref[dsg]].sort_values("phi")
                a.plot(u.phi, u[y], ":", c=col[dsg], lw=1.3, label=f"circular R_T {ref[dsg]:g} um, 1500 s" if k == 0 else None)
    ax[0].axhline(TH_DENSE["E_contact"], c="k", lw=0.8); ax[0].set_yscale("log"); ax[0].set_ylabel("E_contact [F^2/2k]")
    ax[1].set_ylabel("largest cluster / N"); ax[2].axhline(0.25, c="k", lw=0.8)
    ax[2].set_ylabel("stopped")
    for a in ax:
        a.set_xlabel("phi")
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "L1_overview.png", dpi=120); plt.close(fig)

    sel = t[t.seed == 0]
    fig, ax = plt.subplots(4, 6, figsize=(15, 10.4))
    for i, dsg in enumerate(ROWS):
        for j, phi in enumerate(sorted(t.phi.unique())):
            r = sel[(sel.design == dsg) & (sel.phi.round(2) == round(phi, 2))].iloc[0]
            X, TH, box, m = load(B / r.run); x = wrap(X[-1], box); a = ax[i, j]
            a.scatter(x[:, 0], x[:, 1], c=np.mod(TH[-1], 2 * np.pi), s=0.4, cmap="hsv", vmin=0, vmax=2 * np.pi, rasterized=True)
            a.set_aspect(1); a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, box); a.set_ylim(0, box)
            a.set_title(f"{dsg} phi {phi:.1f}  E {r.E_contact:.2f}  {r.state}", fontsize=8)
    fig.suptitle("L1 seed 0, last frame, colour = heading (hsv); polarization along x")
    plt.tight_layout(); plt.savefig(OUT / "L1_frames.png", dpi=110); plt.close(fig)


if __name__ == "__main__" and "--figure" in sys.argv:
    figure()
