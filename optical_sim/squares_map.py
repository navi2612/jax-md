"""Squares under circular polarization: the R_T-phi map from existing runs (no simulations).

    python squares_map.py              # -> results/state_diagrams/squares_map.{png,pdf}, squares_map_table.csv

Maps (one cell per simulated point, nothing interpolated), 1500 s, box of the light-field area:
means over seeds 0-2 at the 14 repeated points, seed 0 elsewhere (``continuous_map_draft.load``).

States, deliberately only three:
  P  head-on pairs   >= 25 % stopped and >= 30 % of touching pairs face each other
  C  clustered       variance / mean of the particle count per cell (about 3 sides) >= 1
                     (1 = random placement). S(k->0) was dropped 2026-12-02: it never decided alone
  E  even            neither
The old "giant cluster" (largest cluster >= 50 % of N) and "percolated" states are not used: the
first depends on the box size. Whether a cluster grows with the box is shown in panel (e) instead,
from runs at 1x, 4x and 16x the area (b1, b4, b5, b6, b7). Panel (f) is the 6000 s runs (b7).
A dot marks cells where moving one threshold by 15 % changes the state, or where seeds disagree.

The main diagram (``squares_phase_diagram.py``, larger boxes) uses another rule since 2026-12-07,
``classify_dense``: head-on pairs as above, a dense phase where the contact energy per loaded contact
is >= 1.3 F^2 / (2k), fluid otherwise. The rule above (``classify``, ``TH``) is kept for this 1x
figure and ``states_explained.py``.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPTSIM_X64", "0")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle

import analysis as A
import spheropolygon as S
from continuous_map_draft import BLUE, ORANGE, PHIS, RTS, S_CMAP, load
from runs import RESULTS_DIR, load_run
from state_diagrams import GRID, INK, MUTED, STOPPED, WINDOW_S

OUT = RESULTS_DIR / "state_diagrams"
TH = {"stopped": 0.25, "head_on": 0.3, "rho_disp": 1.0}
MARGIN = 0.15
STATES = {"E": ("Even", "#e4e3de", INK), "P": ("Head-on pairs", "#b52a2a", "#ffffff"),
          "C": ("Clustered", "#86b6ef", INK)}
DESIGNS = {"d2": 5.2, "d1": 11.4}          # fitted turning radii at 30 uW [um]
# lines of panel (e): (phi, R_T um) with runs in at least two box sizes
BOX_POINTS = [(0.4, 20.0), (0.4, 40.0), (0.4, np.inf), (0.5, 15.0), (0.5, 40.0)]
PHI_COLOUR = {0.4: "#257de0", 0.5: "#f47230", 0.1: "#257de0", 0.175: "#f47230"}  # blue, orange
BOX_MARKER = {15.0: "v", 20.0: "o", 40.0: "s", np.inf: "D"}


def classify(r, th=TH):
    if r["stopped"] >= th["stopped"] and r["head_on"] >= th["head_on"]:
        return "P"
    return "C" if r["rho_disp"] >= th["rho_disp"] else "E"


def soft(r, rule=classify, th=TH):
    """True if moving one threshold by MARGIN (15 %) changes the state."""
    s = rule(r, th)
    return any(rule(r, {**th, k: th[k] * (1 + sg * MARGIN)}) != s for k in th for sg in (-1, 1))


# Rule of the main diagram since 2026-12-07. The contact energy follows Bickmann et al.
# (arXiv:2010.05262), who mark motility-induced phase separation of circle swimmers by the potential
# energy per particle. Taken per loaded contact, it does not grow with the density through the number
# of contacts; in units of E0 = F^2 / (2k), one contact term holding one particle's push, the run with
# 4x stiffer contacts lies within the seed scatter. Free collisions give about 0.5. 1.3 lies in the jump:
# no map point has a value between 1.20 and 1.40. In dense domains it grows with the box and with time,
# so the dense region of the 1500 s map is a lower bound.
TH_DENSE = {"stopped": 0.25, "head_on": 0.3, "E_contact": 1.3}
STATES_DENSE = {"F": "Fluid", "P": "Head-on pairs", "D": "Dense phase"}
STRUCT_COLS = ["L_c", "L_c_box", "E_pot", "E_contact", "z_loaded", "E_pot_q1", "E_pot_q4", "cl1_frac"]


def classify_dense(r, th=TH_DENSE):
    if r["stopped"] >= th["stopped"] and r["head_on"] >= th["head_on"]:
        return "P"
    return "D" if r["E_contact"] >= th["E_contact"] else "F"


# Since 2026-12-11 (after L1, where E_contact failed): three states with physical definitions and no unit of
# force, the same for circular and linear pol. P head-on pairs as above; S phase separated where the local area
# fraction (disks of radius 3 sides) has two peaks with a dip <= 0.5 in the last sixth of the run
# (``dip_last``, from validity_checks/dens.one); F fluid otherwise. How clustered a fluid is has no line.
# The dip only settles once domains stop coarsening: 1500 s runs are too short (only phi 0.6, R_T 80 um gets
# below 0.5), at 3000 s separated runs end at <= 0.44 and the others at >= 0.79 (COLLECTIVE_FINDINGS.md).
TH_PHASE = {"stopped": 0.25, "head_on": 0.3, "dip": 0.5}
STATES_PHASE = {"F": "Fluid", "P": "Head-on pairs", "S": "Phase separated"}


def classify_phase(r, th=TH_PHASE):
    if r["stopped"] >= th["stopped"] and r["head_on"] >= th["head_on"]:
        return "P"
    return "S" if r["dip_last"] <= th["dip"] else "F"


def structure_of(run_dir):
    """The STRUCT_COLS of a run's structure.json (``python analysis.py --structure <batch>``)."""
    s = json.loads((Path(run_dir) / "structure.json").read_text())
    if s.get("version") != A.STRUCT_VERSION:
        raise RuntimeError(f"{Path(run_dir).name}: structure.json is version {s.get('version')}, "
                           f"run python analysis.py --structure on its batch")
    return {k: s[k] for k in STRUCT_COLS}


def table():
    t = load()
    t["state"] = [classify(r) for _, r in t.iterrows()]
    t["borderline"] = [soft(r) for _, r in t.iterrows()]
    # seeds: re-classify each seed with these rules
    b5 = pd.read_csv(OUT / "phase1_seeds.csv")
    b5 = b5[b5.area == 1]
    for i, r in t.iterrows():
        s = b5[(b5.phi.round(3) == round(r.phi, 3)) & (b5.R_T.round(2) == r.R_T)]
        if len(s) and len({classify(x) for _, x in s.iterrows()} | {r["state"]}) > 1:
            t.loc[i, "borderline"] = True
    return t


# The diagram in larger boxes (2026-12-04): 16x the light-field area up to phi 0.25, 4x above, as in b9.
# Random start, 1500 s, seed 0. b9 holds 40 of the 56 grid points and 18 points next to the lines; the
# other 16 grid points and phi 0.45 are in b5-b7. Straight squares (R_T = inf) are not on the log axis.
LARGE_BATCHES = ("collective_b5", "collective_b6", "collective_b7", "collective_b9")
LARGE_MEASURES = OUT / "large_box_measures.csv"     # every _A<n> run of these batches, both box sizes


def map_area(phi):
    return 16 if phi <= 0.25 + 1e-9 else 4


def large_table():
    """-> one row per (phi, R_T) in the box of map_area(phi): the summary.csv values (means over
    750-1500 s), stopped and head_on from state_diagrams.measure_run, STRUCT_COLS from structure.json,
    state and borderline of ``classify_dense`` (15 % threshold rule only: one seed per point) and
    ``state_rho``, the state of the old rule. measure_run is slow, so its results are kept in
    LARGE_MEASURES and only runs missing there are measured."""
    from concurrent.futures import ProcessPoolExecutor
    from state_diagrams import measure_run
    s = pd.concat([pd.read_csv(RESULTS_DIR / b / "summary.csv").assign(batch=b) for b in LARGE_BATCHES],
                  ignore_index=True)
    s = s[s.run.str.contains(r"_A\d+$") & (s.kind == "square") & (s.drive_kind == "circle")].copy()
    old = pd.read_csv(LARGE_MEASURES) if LARGE_MEASURES.exists() else pd.DataFrame(columns=["run", "stopped", "head_on"])
    new = s[~s.run.isin(old.run)]
    if len(new):
        with ProcessPoolExecutor(8) as ex:
            q = list(ex.map(measure_run, [RESULTS_DIR / b / r for b, r in zip(new.batch, new.run)]))
        old = pd.concat([old, pd.DataFrame({"run": new.run.values, "stopped": [a for a, _ in q],
                                            "head_on": [b for _, b in q]})], ignore_index=True)
        old.to_csv(LARGE_MEASURES, index=False)
    s = s.merge(old[["run", "stopped", "head_on"]], on="run")
    s["area"] = s.run.str.extract(r"_A(\d+)$")[0].astype(int)
    s["phi"] = s.phi.astype(float).round(3)
    s["R_T"] = s.R_T_um.astype(float).round(2)
    s = s[np.isfinite(s.R_T) & (s.area == s.phi.map(map_area))]
    if s.duplicated(["phi", "R_T"]).any():
        raise RuntimeError(f"two runs for one point: {s[s.duplicated(['phi', 'R_T'], keep=False)].run.tolist()}")
    s = pd.concat([s, pd.DataFrame([structure_of(RESULTS_DIR / b / r) for b, r in zip(s.batch, s.run)],
                                   index=s.index)], axis=1)
    t = s[["phi", "R_T", "area", "N", "rho_disp", "stopped", "head_on", "cl_max", "S_k0", *STRUCT_COLS,
           "batch", "run"]]
    t = t.sort_values(["phi", "R_T"]).reset_index(drop=True)
    t["state"] = [classify_dense(r) for _, r in t.iterrows()]
    t["borderline"] = [soft(r, classify_dense, TH_DENSE) for _, r in t.iterrows()]
    t["state_rho"] = [classify(r) for _, r in t.iterrows()]
    return t


LONG_BATCHES = ("collective_b10", "collective_b11")


def long_table():
    """The 3000 s random starts at points of the map box (b10, b11; standard contacts): the same
    measures over 1500-3000 s and the state of ``classify_dense``, one row per run."""
    from concurrent.futures import ProcessPoolExecutor
    from state_diagrams import measure_run
    rows = []
    for b in LONG_BATCHES:
        for d in sorted((RESULTS_DIR / b).glob("*/structure.json")):
            s = json.loads(d.read_text())
            rt = s["R_T_um"]
            if (s["kind"] != "square" or "slab" in s["run"] or "_k4" in s["run"] or rt is None
                    or not np.isfinite(rt) or s["area_factor"] != map_area(s["phi"])):
                continue
            rows.append({"phi": round(s["phi"], 3), "R_T": round(rt, 2), "seed": s["seed"], "batch": b,
                         "run": s["run"], **structure_of(d.parent)})
    t = pd.DataFrame(rows)
    with ProcessPoolExecutor(8) as ex:
        q = list(ex.map(measure_run, [RESULTS_DIR / b / r for b, r in zip(t.batch, t.run)]))
    t["stopped"], t["head_on"] = [a for a, _ in q], [b for _, b in q]
    t["state"] = [classify_dense(r) for _, r in t.iterrows()]
    return t.sort_values(["phi", "R_T", "seed"]).reset_index(drop=True)


def box_scaling():
    """Largest contact cluster [particles] (second half) against box area, per (phi, R_T)."""
    d = pd.concat([pd.read_csv(p) for p in sorted(RESULTS_DIR.glob("collective_b[14567]/structure_summary.csv"))])
    d = d[(d.kind == "square") & (d.drive_kind == "circle") & d.design.isna() & ~d.run.str.contains("_T6000")]
    d["R_T"] = d.R_T_um.astype(float).round(2)
    g = d.groupby(["phi", "R_T", "area_factor"])
    return pd.DataFrame({"cl1": g.cl1.mean(), "cl1_sd": g.cl1.std(), "n": g.size()}).reset_index()


def arrest_series():
    """Stopped fraction (20 s path speed < 0.25 v0) over time for the 6000 s runs, 250 s bins."""
    out = {}
    for d in sorted(RESULTS_DIR.glob("collective_b7/*_T6000")):
        run = load_run(d)
        m = run["meta"]
        X, box = np.asarray(run["centers"]), float(run["box"])
        v0 = float(m["F_N"]) / float(m["resistance_body"][0][0])
        dd = np.diff(X, axis=0)
        dd -= box * np.round(dd / box)
        sp = np.linalg.norm(dd, axis=-1) / v0
        n = len(sp) // WINDOW_S
        st = (sp[:n * WINDOW_S].reshape(n, WINDOW_S, -1).mean(1) < STOPPED).mean(1)
        w = int(round(250 / WINDOW_S))
        k = len(st) // w
        out[(float(m["phi"]), round(float(m["R_T_m"]) * 1e6, 2))] = (
            (np.arange(k) + 0.5) * w * WINDOW_S, st[:k * w].reshape(k, w).mean(1))
    return out


# --------------------------------------------------------------------------
def cells(ax, t, col=None, cmap=None, norm=None):
    """One square per simulated point. Columns are evenly spaced; the axis says so."""
    for _, r in t.iterrows():
        i, j = RTS.index(r.R_T), PHIS.index(round(r.phi, 3))
        fc = STATES[r.state][1] if col is None else cmap(norm(r[col]))
        ax.add_patch(Rectangle((i + 0.03, j + 0.03), 0.94, 0.94, fc=fc, ec="none"))
        if col is None:
            ax.text(i + 0.5, j + 0.48, r.state, ha="center", va="center", fontsize=11,
                    fontweight="bold", color=STATES[r.state][2])
            if r.borderline:
                ax.plot(i + 0.82, j + 0.82, "o", ms=4.5, mfc="white", mec=INK, mew=0.9)
    ax.set_xlim(0, len(RTS))
    ax.set_ylim(0, len(PHIS))
    ax.set_xticks(np.arange(len(RTS)) + 0.5, [f"{x:g}" for x in RTS])
    ax.set_yticks(np.arange(len(PHIS)) + 0.5, [f"{p:g}" for p in PHIS])
    ax.set_xlabel("Turning radius $R_T$ (µm); top: $R_T$ / particle side", fontsize=9.5, color=INK)
    ax.set_ylabel("Area fraction φ", fontsize=10, color=INK)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    top = ax.secondary_xaxis("top")
    top.set_xticks(np.arange(len(RTS)) + 0.5, [f"{x * 1e-6 / S.SIDE:.2g}" for x in RTS])
    top.tick_params(length=0, labelsize=8, colors=MUTED)
    top.spines["top"].set_visible(False)


def designs(ax):
    for name, rt in DESIGNS.items():
        x = np.interp(np.log(rt), np.log(RTS), np.arange(len(RTS)) + 0.5)
        ax.text(x, 1.075, f"{name}\n▼", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8.5, color=INK, linespacing=0.95)


def style_axes(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.tick_params(labelsize=9, colors=MUTED, length=3, color=GRID)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def figure(t, box, arr):
    fig, axs = plt.subplots(2, 3, figsize=(16, 10.4), facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.955, top=0.82, bottom=0.09, hspace=0.5, wspace=0.3)
    A = axs.ravel()
    kw = dict(loc="left", fontsize=11, color=INK, pad=40)

    cells(A[0], t)
    designs(A[0])
    A[0].set_title("(a)  States, mean over 750-1500 s", **kw)

    specs = [(A[1], "rho_disp", S_CMAP, TwoSlopeNorm(1.0, 0.2, 2.6), "cell variance / mean; 1 = random placement",
              "(b)  Unevenness of the density", [0.2, 0.6, 1, 1.5, 2, 2.5]),
             (A[2], "stopped", ORANGE, Normalize(0, 0.7), "stopped fraction, 750-1500 s",
              "(c)  Stopped particles", [0, 0.2, 0.4, 0.6]),
             (A[3], "cl_max", BLUE, Normalize(0, 1), "largest cluster / N, 1x box",
              "(d)  Largest contact cluster (box-dependent)", [0, 0.25, 0.5, 0.75, 1])]
    for ax, col, cmap, norm, label, title, ticks in specs:
        cells(ax, t, col, cmap, norm)
        designs(ax)
        ax.set_title(title, **kw)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, pad=0.02, fraction=0.05, ticks=ticks)
        cb.set_label(label, fontsize=9, color=INK)
        cb.ax.tick_params(labelsize=8.5, colors=MUTED)
        cb.outline.set_visible(False)

    ax = A[4]
    style_axes(ax, "(e)  Largest cluster against box area")
    nudge = {(0.4, 40.0): 1.06, (0.4, np.inf): 0.92}      # the two ends nearly coincide
    for p, rt in BOX_POINTS:
        d = box[(box.phi.round(3) == p) & (box.R_T == rt)].sort_values("area_factor")
        name = "straight" if np.isinf(rt) else f"{rt:g} µm"
        ax.errorbar(d.area_factor, d.cl1, yerr=d.cl1_sd.fillna(0), fmt=BOX_MARKER[rt] + "-",
                    color=PHI_COLOUR[p], lw=2, ms=7, mec="white", mew=0.9, capsize=2.5)
        e = d.iloc[-1]
        ax.text(e.area_factor * 1.09, e.cl1 * nudge.get((p, rt), 1), f"φ {p:g}, {name}", fontsize=8.5,
                color=INK, va="center")
    ax.set_xlim(0.9, 38)
    x = np.array([1, 16.0])
    ax.plot(x, 180 * x, color=MUTED, lw=1, zorder=1)
    ax.text(5.2, 180 * 5.2 * 1.25, "grows with the box", fontsize=8.5, color=MUTED, rotation=33, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16], ["1x", "4x", "16x"])
    ax.set_xlabel("Box area (1x = light field); 750-1500 s, some runs still growing", fontsize=9.5, color=INK)
    ax.set_ylabel("Largest cluster, particles", fontsize=10, color=INK)

    ax = A[5]
    style_axes(ax, "(f)  Stopped particles over time, 6000 s runs")
    for key, (tt, st) in sorted(arr.items()):
        ax.plot(tt, st, ls="-" if key[1] < 10 else (0, (4, 1.5)), color=PHI_COLOUR[key[0]], lw=2)
        ax.text(tt[-1] + 80, st[-1], f"φ {key[0]:g}, {key[1]:g} µm", fontsize=8.5, color=INK, va="center")
    ax.axvline(1500, color=MUTED, lw=0.9)
    ax.text(1530, 0.02, "1500 s: length of the map runs", fontsize=8.5, color=MUTED, va="bottom")
    ax.set_xlim(0, 7300)
    ax.set_xticks(range(0, 6001, 1500))
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Time (s)", fontsize=9.5, color=INK)
    ax.set_ylabel("Stopped fraction", fontsize=10, color=INK)

    fig.suptitle("Squares under circular polarization: turning radius against area fraction", x=0.02,
                 ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 0.945, "Chosen force 1.135 pN, torque set by $R_T$; not a fitted design. Periodic box, no "
             "hydrodynamics or friction, almost no noise. Seed mean at 14 points, one seed elsewhere.\n"
             "White dot: borderline (a threshold moved 15 % or a seed changes the state). d1, d2: "
             "fitted turning radii, shown for position only.", fontsize=9.5, color=MUTED, va="top")
    handles = [Rectangle((0, 0), 1, 1, fc=f, ec="none", label=f"{k}  {n}") for k, (n, f, _) in STATES.items()]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.04, 0.005), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK)
    return fig


if __name__ == "__main__":
    t, box, arr = table(), box_scaling(), arrest_series()
    t.drop(columns=["seed_states"]).to_csv(OUT / "squares_map_table.csv", index=False)
    fig = figure(t, box, arr)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"squares_map.{ext}", dpi=160)
    print(t.state.value_counts().to_string())
    print(t.pivot(index="phi", columns="R_T", values="state").iloc[::-1].to_string())
    print(t.pivot(index="phi", columns="R_T", values="rho_disp").iloc[::-1].round(2).to_string())
    print(t.pivot(index="phi", columns="R_T", values="borderline").iloc[::-1].to_string())
    print(box[box.area_factor > 1].round(1).to_string(index=False))
