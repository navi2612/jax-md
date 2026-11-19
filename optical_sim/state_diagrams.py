"""State diagrams of the collective runs (COLLECTIVE_PLAN.md).

Every run of results/collective_b1 to b4 gets one state from the rules in ``classify``
(first match wins). b3 holds the fitted designs d1 and d2 (column ``design``):

``G`` giant cluster    one contact cluster holds at least half of the particles and the
                       density is uneven (variance/mean of the cell counts >= 1)
``P`` percolated fluid such a contact cluster, but the density stays even
``A`` head-on arrest   >= 25 % of the particles are stopped and >= 30 % of the
                       touching pairs face each other
``Y`` synchronized     rotating polarization: mean turning rate >= 90 % of the light's
``D`` desynchronized   rotating polarization: turning rate below that
``H`` heading-sorted   local polar order exceeds the shuffled baseline by >= 0.1
``C`` finite clusters  S(k -> 0) >= 1: density fluctuates more than in an ideal gas
``U`` uniform fluid    none of the above

A run is marked borderline when moving one threshold changes its state (by 15 %, or
5 % for the turning rate). Writes results/state_diagrams/: state_table.csv and the
figures as png and pdf.

    python state_diagrams.py            # uses the cached table when it exists
    python state_diagrams.py --measure  # measures the trajectories again
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPTSIM_X64", "0")

import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import analysis as A
import spheropolygon as S
from runs import RESULTS_DIR, load_run

OUT = RESULTS_DIR / "state_diagrams"
BATCHES = ["collective_b1", "collective_b2", "collective_b3", "collective_b4"]

THRESHOLDS = {"giant": 0.5, "uneven": 1.0, "arrest": 0.25, "head_on": 0.3, "sync": 0.9,
              "sorted": 0.1, "S_k0": 1.0}
MARGIN = {"giant": 0.15, "uneven": 0.15, "arrest": 0.15, "head_on": 0.15, "sync": 0.05,
          "sorted": 0.15, "S_k0": 0.15}
STOPPED = 0.25          # path speed / v0 below which a particle counts as stopped
WINDOW_S = 20           # window of that path speed [s]

STATES = {  # code: (name, fill, letter colour)
    "U": ("Uniform fluid", "#e4e3de", "#0b0b0b"),
    "P": ("Percolated uniform fluid", "#6f6e68", "#ffffff"),
    "C": ("Finite clusters", "#86b6ef", "#0b0b0b"),
    "G": ("Giant cluster", "#0d366b", "#ffffff"),
    "H": ("Heading-sorted patches", "#1baf7a", "#0b0b0b"),
    "A": ("Head-on arrest", "#b52a2a", "#ffffff"),
    "Y": ("Synchronized circling", "#eda100", "#0b0b0b"),
    "D": ("Desynchronized circling", "#6250d6", "#ffffff"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"


# --------------------------------------------------------------------------
# measurements that summary.csv does not have
# --------------------------------------------------------------------------
def measure_run(run_dir):
    """-> (fraction of stopped particles, fraction of touching pairs facing each other),
    both over the second half of the run."""
    run = load_run(run_dir)
    meta = run["meta"]
    X, TH, box = np.asarray(run["centers"]), np.asarray(run["angles"]), float(run["box"])
    dt = float(meta.get("T_sample_s", 1.0))
    v0 = float(meta["F_N"]) / float(meta["resistance_body"][0][0])
    half = len(X) // 2

    # path length of 1 s steps: unlike the net displacement it does not vanish for a
    # particle that closes a circle within the window
    step = max(1, int(round(1.0 / dt)))
    d = np.diff(X[half::step], axis=0)
    d -= box * np.round(d / box)
    speed = np.linalg.norm(d, axis=-1) / v0
    n = len(speed) // WINDOW_S
    path = speed[:n * WINDOW_S].reshape(n, WINDOW_S, -1).mean(1)
    stopped = float((path < STOPPED).mean())

    core, r = S.core_of(meta["kind"], meta.get("heading", "tip"))
    facing, total = 0, 0
    for f in range(half, len(X), max(1, int(round(10.0 / dt)))):
        pairs = A.contacts(X[f], TH[f], box, core, r, 0.02e-6)
        if len(pairs) == 0:
            continue
        i, j = pairs.T
        u = X[f][j] - X[f][i]
        u -= box * np.round(u / box)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        ei = np.c_[np.cos(TH[f][i]), np.sin(TH[f][i])]
        ej = np.c_[np.cos(TH[f][j]), np.sin(TH[f][j])]
        facing += int((((ei * u).sum(1) > 0.8) & ((ej * u).sum(1) < -0.8)).sum())
        total += len(pairs)
    return stopped, facing / max(total, 1)


def classify(r, th=THRESHOLDS):
    if r["cl_max"] >= th["giant"]:
        return "G" if r["rho_disp"] >= th["uneven"] else "P"
    if r["stopped"] >= th["arrest"] and r["head_on"] >= th["head_on"]:
        return "A"
    if r["drive_kind"] == "rotating":
        return "Y" if r["omega_ratio"] >= th["sync"] else "D"
    if r["P_loc"] - r["P_loc_rand"] >= th["sorted"]:
        return "H"
    return "C" if r["S_k0"] >= th["S_k0"] else "U"


def is_borderline(r):
    state = classify(r)
    for key, margin in MARGIN.items():
        for sign in (-1, 1):
            if classify(r, {**THRESHOLDS, key: THRESHOLDS[key] * (1 + sign * margin)}) != state:
                return True
    return False


def build_table():
    rows = []
    for batch in BATCHES:
        t = pd.read_csv(RESULTS_DIR / batch / "summary.csv", sep=None, engine="python")
        t["batch"] = batch
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t["drive_kind"] = t["drive_kind"].fillna("circle")
    t["design"] = t["run"].str.extract(r"_(d\d)_circ$", expand=False)   # fitted designs (b3)
    dirs =[RESULTS_DIR / b / r for b, r in zip(t["batch"], t["run"])]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(measure_run, dirs))
    t["stopped"], t["head_on"] = zip(*res)
    t["state"] = [classify(r) for _, r in t.iterrows()]
    t["state_name"] = t["state"].map(lambda c: STATES[c][0])
    t["borderline"] = [is_borderline(r) for _, r in t.iterrows()]
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "state_table.csv", index=False)
    return t


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def tile_panel(ax, cells, xs, ys, xlabels, ylabels, title, xlabel, ylabel=None):
    """cells: {(x, y): (state, borderline)}; absent cells were not simulated."""
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            box = dict(boxstyle="round,pad=0,rounding_size=0.07")
            if (x, y) not in cells:
                ax.add_patch(FancyBboxPatch((i + 0.05, j + 0.05), 0.9, 0.9, fc="none", ec=GRID,
                                            lw=0.9, ls=(0, (2, 2)), **box))
                continue
            state, border = cells[(x, y)]
            _, fill, letter = STATES[state]
            ax.add_patch(FancyBboxPatch((i + 0.05, j + 0.05), 0.9, 0.9, fc=fill, ec="none", **box))
            ax.text(i + 0.5, j + 0.47, state, ha="center", va="center", color=letter,
                    fontsize=13, fontweight="bold")
            if border:
                ax.plot(i + 0.8, j + 0.8, "o", ms=5.5, mfc="white", mec=INK, mew=1.1)
    ax.set_xlim(0, len(xs))
    ax.set_ylim(0, len(ys))
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(len(xs)) + 0.5, xlabels)
    ax.set_yticks(np.arange(len(ys)) + 0.5, ylabels)
    ax.tick_params(length=0, labelsize=11, colors=MUTED, pad=4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=9)
    ax.set_xlabel(xlabel, fontsize=11.5, color=INK, labelpad=7)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11.5, color=INK, labelpad=7)


def legend(fig, codes, y, ncol, missing=True):
    handles = [plt.Line2D([], [], ls="none", marker="s", ms=13, mfc=STATES[c][1], mec="none",
                          label=f"{c}   {STATES[c][0]}") for c in codes]
    handles.append(plt.Line2D([], [], ls="none", marker="o", ms=6.5, mfc="white", mec=INK, mew=1.1,
                              label="Borderline: state flips with a small threshold change"))
    if missing:
        handles.append(plt.Line2D([], [], ls="none", marker="s", ms=12, mfc="none", mec="#a9a8a2",
                                  mew=0.9, label="Not simulated"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
               frameon=False, fontsize=11, labelcolor=INK, handletextpad=0.5, columnspacing=2.0)


def cells_of(t, xcol):
    return {(r[xcol], r["phi"]): (r["state"], r["borderline"]) for _, r in t.iterrows()}


PHIS = [0.1, 0.25, 0.4, 0.6]
PHI_LABELS = ["0.10", "0.25", "0.40", "0.60"]


def fig_circular(t):
    t = t[(t["drive_kind"] == "circle") & t["design"].isna()]
    xs = [5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 80.0, np.inf]
    labels = ["5", "7.5", "10", "12.5", "15", "20", "80", "∞"]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.3), facecolor="white")
    for k, (ax, kind, name) in enumerate(zip(axs, ["disk", "square", "triangle"],
                                             ["Disks (assumes the square's force)", "Squares",
                                              "Triangles (assumes the square's force)"])):
        tile_panel(ax, cells_of(t[t["kind"] == kind], "R_T_um"), xs, PHIS, labels, PHI_LABELS, name,
                   "Circle radius $R_T$ (µm)", "Area fraction φ" if k == 0 else None)
    fig.suptitle("Circular polarization: state by shape, density and circle radius", x=0.012,
                 ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.012, 0.865, "Force and torque are chosen values, not a fitted design. The turning radius "
             "can be set through the metasurface.", fontsize=12, color=MUTED)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.79, bottom=0.28, wspace=0.1)
    legend(fig, ["U", "P", "C", "G", "H", "A"], 0.015, 4)
    return fig


def fig_polarization(t):
    t = t[t["kind"] == "square"]
    lin = t[t["drive_kind"] == "linear"]
    rot = t[t["drive_kind"] == "rotating"]
    fig = plt.figure(figsize=(15.5, 6.6), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[4, 1], width_ratios=[3, 3, 7],
                          left=0.05, right=0.99, top=0.8, bottom=0.27, wspace=0.28, hspace=0.75)

    ax = fig.add_subplot(gs[:, 0])
    tile_panel(ax, cells_of(lin[lin["kappa"] == 0], "Lambda"), [0.02, 0.2, 1.0], PHIS,
               ["0.02", "0.2", "1"], PHI_LABELS, "Static linear", "Alignment strength Λ", "Area fraction φ")

    ax = fig.add_subplot(gs[:, 1])
    tile_panel(ax, cells_of(rot, "R_T_um"), [5.0, 20.0, 80.0], PHIS, ["5", "20", "80"], PHI_LABELS,
               "Rotating linear", "Circle radius R = v/Ω (µm)")

    ax = fig.add_subplot(gs[0, 2])
    ks = [0.0, 0.5, 0.8, 0.95, 1.2, 1.5, 2.0]
    scan = lin[(lin["Lambda"] == 0.2) & (lin["phi"] == 0.25)]
    tile_panel(ax, cells_of(scan, "kappa"), ks, [0.25], [f"{k:g}" for k in ks], ["0.25"],
               "Static linear, locked → rotating (Λ = 0.2)", "Torque ratio κ  (κ > 1: particles keep rotating)",
               "φ")
    ax.yaxis.label.set_rotation(0)
    ax.yaxis.label.set_verticalalignment("center")
    fig.suptitle("Polarization control of squares: state by drive and density", x=0.012, ha="left",
                 fontsize=16, fontweight="bold", color=INK)
    fig.text(0.012, 0.885, "Hypothetical particles: the alignment torque is chosen for the simulation "
             "and no fitted design provides it.", fontsize=12, color=MUTED)
    legend(fig, ["P", "C", "G", "A", "Y", "D"], 0.015, 4, missing=False)
    return fig


MAP_RTS = [5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 40.0, 80.0]
MAP_PHIS = [0.1, 0.175, 0.25, 0.325, 0.4, 0.5, 0.6]
MAP_PHI_LABELS = ["0.10", "0.175", "0.25", "0.325", "0.40", "0.50", "0.60"]


def fig_squares_radius(t):
    """Squares under circular polarization: the turning radius is the realizable control.
    Left: chosen force, torque set for each radius. Right: fitted designs d2 and d1."""
    sq = t[(t["drive_kind"] == "circle") & (t["kind"] == "square")]
    ref = sq[sq["design"].isna() & np.isfinite(sq["R_T_um"])]
    fit = sq[sq["design"].notna()]
    fig = plt.figure(figsize=(12.6, 8.8), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[len(MAP_RTS), 2], left=0.09, right=0.985,
                          top=0.8, bottom=0.2, wspace=0.08)
    ax = fig.add_subplot(gs[0])
    tile_panel(ax, cells_of(ref, "R_T_um"), MAP_RTS, MAP_PHIS, [f"{x:g}" for x in MAP_RTS],
               MAP_PHI_LABELS, "", "Turning radius $R_T$ (µm)", "Area fraction φ")
    # fitted designs reach R_T <= 11.4 um and |tau| >= 1708 pN nm; at the chosen force the
    # columns up to 10 um stay inside that range, 12.5 um and above lie beyond it
    top = len(MAP_PHIS)
    ax.plot([3.0, 3.0], [0.0, top + 0.12], color=INK, lw=1.2, ls=(0, (4, 3)), clip_on=False)
    for x0, x1, text in [(0.08, 2.92, "Within design range"),
                         (3.08, len(MAP_RTS) - 0.08, "Beyond design range: weaker torque than any design")]:
        ax.plot([x0, x1], [top + 0.12, top + 0.12], color=MUTED, lw=1.0, clip_on=False)
        ax.text((x0 + x1) / 2, top + 0.22, text, ha="center", va="bottom", fontsize=11.5,
                color=INK, clip_on=False)
    ax2 = fig.add_subplot(gs[1])
    tile_panel(ax2, cells_of(fit, "design"), ["d2", "d1"], MAP_PHIS, ["d2\n5.2 µm", "d1\n11.4 µm"],
               [""] * len(MAP_PHIS), "", "Fitted design")
    ax2.plot([0.08, 1.92], [top + 0.12, top + 0.12], color=MUTED, lw=1.0, clip_on=False)
    ax2.text(1.0, top + 0.22, "Fitted force and torque", ha="center", va="bottom", fontsize=11.5,
             color=INK, clip_on=False)
    fig.suptitle("Squares under circular polarization: the turning radius sets the collective state",
                 x=0.02, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.02, 0.9, "Left: 56 runs with a chosen force of 1.135 pN and the torque set for each "
             "radius. Right: 8 runs of designs d2 and d1.\nOne seed each, 1500 s, periodic box with "
             "the area of the 200 µm light field.", fontsize=11.5, color=MUTED, va="top")
    legend(fig, ["U", "P", "C", "G", "A"], 0.015, 4)
    return fig


MARKERS = {"U": ("o", 9.5), "P": ("h", 11.5), "C": ("s", 8.5), "G": ("D", 8.0), "A": ("^", 10.5)}
R_FITTED_MAX = 11.4      # largest turning radius of a fitted design (d1) [um]


def _state_markers(ax, xs, phis, states, borders):
    for x, p, s, b in zip(xs, phis, states, borders):
        m, ms = MARKERS[s]
        ax.plot(x, p, m, ms=ms, mfc=STATES[s][1], mec=INK, mew=0.9, zorder=3,
                fillstyle="left" if b else "full", markerfacecoloralt="white")


def fig_squares_radius_markers(t):
    """The same data as fig_squares_radius in the style of published active-matter state
    diagrams: one marker shape per state at the simulated points, turning radius on a log axis."""
    sq = t[(t["drive_kind"] == "circle") & (t["kind"] == "square")]
    ref = sq[sq["design"].isna() & np.isfinite(sq["R_T_um"])]
    lx = np.log10
    fig, ax = plt.subplots(figsize=(9.5, 7.0), facecolor="white")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.79, bottom=0.21)

    # torque range of the fitted designs
    ax.axvspan(lx(R_FITTED_MAX), lx(120), color="#efeee9", lw=0, zorder=0)
    top = ax.get_xaxis_transform()
    ax.text(lx(R_FITTED_MAX) - 0.02, 1.015, "Within design range", transform=top, ha="right",
            va="bottom", fontsize=10.5, color=MUTED)
    ax.text(lx(R_FITTED_MAX) + 0.02, 1.015, "Beyond design range: weaker torque than any design",
            transform=top, ha="left", va="bottom", fontsize=10.5, color=MUTED)

    _state_markers(ax, lx(ref["R_T_um"].values), ref["phi"].values, ref["state"], ref["borderline"])
    ticks = [5, 7.5, 10, 15, 20, 40, 80]
    ax.set_xticks(lx(ticks), [f"{x:g}" for x in ticks])
    ax.set_xlim(lx(4.2), lx(100))
    ax.set_ylim(0.04, 0.66)
    ax.set_yticks(MAP_PHIS, MAP_PHI_LABELS)
    ax.set_xlabel("Turning radius $R_T$ (µm), log scale", fontsize=11.5, color=INK, labelpad=7)
    ax.set_ylabel("Area fraction φ", fontsize=11.5, color=INK, labelpad=7)

    ax.tick_params(labelsize=10.5, colors=MUTED, length=3, color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)

    fig.suptitle("Squares under circular polarization: the turning radius sets the collective state",
                 x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.02, 0.905, "56 runs with a chosen force of 1.135 pN and the torque set for each radius.\n"
             "One seed each, 1500 s, periodic box with the area of the 200 µm light field.",
             fontsize=11, color=MUTED, va="top")
    handles = [plt.Line2D([], [], ls="none", marker=MARKERS[c][0], ms=MARKERS[c][1], mfc=STATES[c][1],
                          mec=INK, mew=0.9, label=STATES[c][0]) for c in ["U", "P", "C", "G", "A"]]
    handles += [plt.Line2D([], [], ls="none", marker="o", ms=9.5, mfc=MUTED, mec=INK, mew=0.9,
                           fillstyle="left", markerfacecoloralt="white",
                           label="Half filled: borderline")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3,
               frameon=False, fontsize=10.5, labelcolor=INK, handletextpad=0.4, columnspacing=1.6)
    return fig


if __name__ == "__main__":
    cache = OUT / "state_table.csv"
    table = pd.read_csv(cache) if cache.exists() and "--measure" not in sys.argv else build_table()
    table["R_T_um"] = table["R_T_um"].astype(float).round(3)      # stored as float32 metres
    if "--table" in sys.argv:
        pd.set_option("display.width", 220, "display.max_rows", 200)
        print(table.sort_values(["drive_kind", "kind", "phi", "R_T_um", "Lambda", "kappa"])[
            ["drive_kind", "kind", "phi", "R_T_um", "Lambda", "kappa", "cl_max", "stopped", "head_on",
             "omega_ratio", "S_k0", "state", "borderline"]].round(3).to_string(index=False))
    for name, fig in [("states_circular", fig_circular(table)),
                      ("states_polarization", fig_polarization(table)),
                      ("states_squares_radius", fig_squares_radius(table)),
                      ("states_squares_radius_markers", fig_squares_radius_markers(table))]:
        fig.savefig(OUT / f"{name}.png", dpi=170)
        fig.savefig(OUT / f"{name}.pdf")
    print("wrote", OUT)
