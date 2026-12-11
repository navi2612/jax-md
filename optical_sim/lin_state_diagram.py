"""State diagram of squares under linear polarization: filled rows of the metasurface against the area fraction,
from the L1 runs (no simulations).

    python lin_state_diagram.py   # -> results/state_diagrams/lin_state_diagram.{png,pdf}, lin_state_table.csv

Points: the four fitted designs d5, d2, d6, d1 (4, 8, 12, 16 of 16 rows; loop radius 4.7, 7.4, 14.2 um, the last
locked to the polarization) x phi 0.1-0.6 x seeds 0, 1; 4x box, random start, the same path length
(``sweep_collective.GRIDS["L1"]``). One cell per point, nothing interpolated.

States (``squares_map.classify_phase``, per seed): head-on pairs (stopped >= 0.25 and head-on >= 0.3), phase
separated (two densities: dip <= 0.5 of the local area fraction in the last sixth of the run), fluid otherwise.
Where the seeds differ, both are shown. A small arrow marks a run whose dip falls by more than 0.1 from the
fifth to the last sixth (still coarsening). The colour is the number of touching neighbours per particle z
(mean of seeds), which needs no unit of force; it shows how clustered the fluid is, without a line.
stopped and head-on come from ``validity_checks/L1.py`` (results/validity_check/L1_table.csv).
"""
import os
import sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPTSIM_X64", "0")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "validity_checks"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

from runs import RESULTS_DIR, load_run
from squares_map import OUT, STATES_PHASE, TH_PHASE, classify_phase
from squares_phase_diagram import LINE, heading_wheel, snapshot
from state_diagrams import GRID, INK, MUTED

BATCH = "collective_L1"
TABLE = RESULTS_DIR / "validity_check" / "L1_table.csv"
DIPS = OUT / "L1_dips.csv"
DESIGNS = ["d5", "d2", "d6", "d1"]
LOOP = {"d5": "4.7 µm", "d2": "7.4 µm", "d6": "14.2 µm", "d1": "locked"}
PHIS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
MK = {"F": dict(marker="o", ms=11, mfc="#ffffff", mec=INK), "P": dict(marker="^", ms=12.5, mfc=LINE["P"], mec="#ffffff"),
      "S": dict(marker="s", ms=11, mfc=INK, mec="#ffffff")}
EDGE = {"P": LINE["P"], "S": INK}
Z_CMAP = LinearSegmentedColormap.from_list(
    "z", ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"])
Z_NORM = Normalize(0.0, 4.0)
STILL = 0.1          # fall of the dip from the fifth to the last sixth that counts as still coarsening
SNAPS = [("d5", 0.6, "F", "Fluid, even"), ("d2", 0.2, "P", "Head-on pairs"),
         ("d6", 0.6, "F", "Fluid, large domains"), ("d1", 0.6, "S", "Phase separated")]


def dips(run):
    """Two-density dip (radius 3 sides) in the fifth and the last sixth of a run."""
    import dens
    d = RESULTS_DIR / BATCH / run
    T = np.asarray(load_run(d)["centers"]).shape[0]
    e = np.linspace(0, T - 1, 7).astype(int)
    return dict(run=run, dip_prev=dens.one((d, 3, e[4], e[5]))["dip"], dip_last=dens.one((d, 3, e[5], e[6]))["dip"])


def table():
    t = pd.read_csv(TABLE)
    old = pd.read_csv(DIPS) if DIPS.exists() else pd.DataFrame(columns=["run", "dip_prev", "dip_last"])
    new = t.run[~t.run.isin(old.run)]
    if len(new):
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(10) as ex:
            old = pd.concat([old, pd.DataFrame(list(ex.map(dips, new)))], ignore_index=True)
        old.to_csv(DIPS, index=False)
    t = t.merge(old, on="run")
    t["state"] = [classify_phase(r) for _, r in t.iterrows()]
    t["still"] = (t.dip_prev - t.dip_last > STILL) & (t.dip_last < 0.95)
    return t[["design", "rows", "phi", "seed", "N", "stopped", "head_on", "z_loaded", "cl1_frac", "dip_prev",
              "dip_last", "still", "state", "run"]].sort_values(["rows", "phi", "seed"]).reset_index(drop=True)


def cell_states(t):
    """(design, phi) -> sorted states of the seeds."""
    return {k: sorted(g.state) for k, g in t.groupby(["design", "phi"])}


def diagram(ax, t):
    nx, ny = len(DESIGNS), len(PHIS)
    z = t.groupby(["design", "phi"]).z_loaded.mean()
    Z = np.array([[z[(d, p)] for d in DESIGNS] for p in PHIS])
    mesh = ax.pcolormesh(np.arange(nx + 1) - 0.5, np.arange(ny + 1) - 0.5, Z, cmap=Z_CMAP, norm=Z_NORM,
                         edgecolors="#ffffff", linewidth=1.5, zorder=0)
    st = cell_states(t)
    for i, d in enumerate(DESIGNS):
        for j, p in enumerate(PHIS):
            s = st[(d, p)]
            if len(set(s)) == 1:
                ax.plot(i, j, ls="none", mew=1.2, zorder=3, **MK[s[0]])
            else:                                            # seeds differ: both, side by side
                for dx, k in zip((-0.14, 0.14), s):
                    ax.plot(i + dx, j, ls="none", mew=1.1, zorder=3, **{**MK[k], "ms": MK[k]["ms"] * 0.75})
            if t[(t.design == d) & (t.phi == p)].still.any():
                ax.plot(i + 0.33, j + 0.3, "v", ms=5.5, mfc=INK, mec="none", zorder=4)
    # borders of the P and S regions along the cell edges (a cell where the seeds differ counts as neither)
    one = {k: (v[0] if len(set(v)) == 1 else "?") for k, v in st.items()}
    for i, d in enumerate(DESIGNS):
        for j, p in enumerate(PHIS):
            a = one[(d, p)]
            for di, dj in ((1, 0), (0, 1)):
                if i + di >= nx or j + dj >= ny:
                    continue
                b = one[(DESIGNS[i + di], PHIS[j + dj])]
                if a == b:
                    continue
                c = next((EDGE[k] for k in (a, b) if k in EDGE), None)
                if c is None:
                    continue
                if di:
                    ax.plot([i + 0.5, i + 0.5], [j - 0.5, j + 0.5], color=c, lw=2.4, zorder=2, solid_capstyle="round")
                else:
                    ax.plot([i - 0.5, i + 0.5], [j + 0.5, j + 0.5], color=c, lw=2.4, zorder=2, solid_capstyle="round")
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_xticks(range(nx), [f"{t[t.design == d].rows.iloc[0]}" for d in DESIGNS])
    ax.set_yticks(range(ny), [f"{p:g}" for p in PHIS])
    ax.set_xlabel("Filled rows of the metasurface (of 16)", fontsize=11, color=INK)
    ax.set_ylabel("Area fraction φ", fontsize=11, color=INK)
    ax.tick_params(labelsize=10, colors=MUTED, length=0)
    top = ax.secondary_xaxis("top")
    top.set_xticks(range(nx), [LOOP[d] for d in DESIGNS])
    top.tick_params(labelsize=9.5, colors=MUTED, length=0)
    top.set_xlabel("Loop radius of a single particle", fontsize=10.5, color=INK)
    for sp in (*ax.spines.values(), *top.spines.values()):
        sp.set_visible(False)
    return mesh


def figure(t):
    W, H = 13.2, 8.4
    fig = plt.figure(figsize=(W, H), facecolor="white")
    box_ = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    mesh = diagram(box_(0.9, 1.45, 4.6, 5.4), t)
    cax = box_(5.75, 1.45, 0.16, 5.4)
    cb = fig.colorbar(mesh, cax=cax, ticks=[0, 1, 2, 3, 4])
    cb.set_label("Touching neighbours per particle $z$ (mean of seeds)", fontsize=10, color=INK)
    cb.ax.tick_params(labelsize=9, colors=MUTED, length=2)
    cb.outline.set_visible(False)
    S_ = 2.3
    for i, (d, p, st, title) in enumerate(SNAPS):
        col, row = i % 2, i // 2
        ax = box_(7.35 + col * (S_ + 0.35), 4.45 - row * 3.15, S_, S_)
        r = t[(t.design == d) & (t.phi == p) & (t.seed == 0)].iloc[0]
        if r.state != st:
            raise RuntimeError(f"snapshot {d} phi {p}: state {r.state}, expected {st}")
        box = snapshot(ax, st, p, 0, title, RESULTS_DIR / BATCH / r.run)
        ax.set_title(f"{title}\n{r.rows} rows, φ {p:g}", loc="left", fontsize=9.5, color=INK, pad=4,
                     linespacing=1.15)
        for sp in ax.spines.values():
            sp.set_color(EDGE.get(st, MUTED))
        if i == 3:
            ax.plot([box * 1e6 - 60, box * 1e6 - 10], [-12, -12], color=INK, lw=2, clip_on=False)
            ax.text(box * 1e6 - 35, -18, "50 µm", ha="center", va="top", fontsize=9, color=INK)
    heading_wheel(fig, 12.25 / W, 0.885)
    fig.text(11.3 / W, 0.905, "polarization", ha="center", va="center", fontsize=9, color=MUTED)
    fig.add_artist(matplotlib.patches.FancyArrowPatch((10.85 / W, 0.88), (11.75 / W, 0.88), arrowstyle="<|-|>",
                                                      mutation_scale=12, color=INK, lw=1.4,
                                                      transform=fig.transFigure))
    fig.text(0.3 / W, 0.965, "State diagram of squares under linear polarization", fontsize=15, fontweight="bold",
             color=INK, va="center")
    T = t.groupby("design").run.first().str.extract(r"_T(\d+)$")[0].astype(int)
    fig.text(0.3 / W, 0.935, "Fitted metasurface designs, polarization along x. Periodic box of 4x the light-field "
             "area, random start, seeds 0 and 1,\n"
             f"the same path length ({', '.join(f'{T[d]} s' for d in DESIGNS)}). Head-on pairs: stopped ≥ "
             f"{TH_PHASE['stopped']} and head-on ≥ {TH_PHASE['head_on']}.\n"
             f"Phase separated: two densities, dip ≤ {TH_PHASE['dip']} in the last sixth of the run. Fluid otherwise.",
             fontsize=9.5, color=MUTED, va="top", linespacing=1.3)
    h = [plt.Line2D([], [], ls="none", label=STATES_PHASE[k], mew=1.2, **{**MK[k], "mec": INK if k == "F" else MK[k]["mec"]})
         for k in ("F", "P", "S")]
    h.append(plt.Line2D([], [], ls="none", marker="v", ms=5.5, mfc=INK, mec="none",
                        label="Dip still falling (still coarsening)"))
    h.append(plt.Line2D([], [], ls="none", marker="o", ms=0, label="Two symbols: seeds differ"))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.9 / W, 0.01), ncol=3, frameon=False, fontsize=10,
               labelcolor=INK, handletextpad=0.4, columnspacing=1.4)
    return fig


if __name__ == "__main__":
    t = table()
    t.to_csv(OUT / "lin_state_table.csv", index=False)
    fig = figure(t)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"lin_state_diagram.{ext}", dpi=200)
    plt.close(fig)
    pd.set_option("display.width", 200)
    print(t.pivot_table(index="phi", columns="design", values="state", aggfunc="/".join).iloc[::-1][DESIGNS].to_string())
    print(t[t.still][["design", "phi", "seed", "dip_prev", "dip_last"]].round(2).to_string(index=False))
