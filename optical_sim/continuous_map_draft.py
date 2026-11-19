"""DRAFT: squares under circular polarization, the measured quantities as continuous maps over
turning radius and area fraction, with the states on top.

Data: results/state_diagrams/state_table.csv (seed 0, 56 runs) and the phase 1 repeats in
results/collective_b5 (seeds 1 and 2 at 14 points). Where three seeds exist, the map shows their
mean, and panel (b) shows their standard deviation. The 4x box runs are not used.
The percolated state is dropped: those runs fall back to the remaining rules.

    python continuous_map_draft.py      # needs b5 seeds measured (stopped, head_on) -> b5_table
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize

import state_diagrams as SD
from runs import RESULTS_DIR

OUT = RESULTS_DIR / "state_diagrams"
INK, MUTED, GRID = SD.INK, SD.MUTED, SD.GRID
RTS = [5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 40.0, 80.0]
PHIS = [0.1, 0.175, 0.25, 0.325, 0.4, 0.5, 0.6]
STATE_NAMES = {"U": "Uniform fluid", "C": "Finite clusters", "G": "Giant cluster", "A": "Head-on arrest"}
MARKERS = {"U": ("o", 8.5), "C": ("s", 7.5), "G": ("D", 7.0), "A": ("^", 9.0)}

# diverging blue <-> red with a gray midpoint at S = 1 (randomly placed particles)
S_CMAP = LinearSegmentedColormap.from_list(
    "S", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f5b8b3", "#e34948", "#8a1c1c"])
BLUE = LinearSegmentedColormap.from_list("blue", ["#f0efec", "#cde2fb", "#86b6ef", "#2a78d6", "#104281"])
ORANGE = LinearSegmentedColormap.from_list("orange", ["#f0efec", "#fbd5c2", "#f29a6f", "#eb6834", "#a8401a"])
LINE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#1c5cab", "#104281", "#0d366b"]


def classify(r, th=SD.THRESHOLDS):
    """state_diagrams.classify for circular drive, without the percolated state."""
    if r["cl_max"] >= th["giant"] and r["rho_disp"] >= th["uneven"]:
        return "G"
    if r["stopped"] >= th["arrest"] and r["head_on"] >= th["head_on"]:
        return "A"
    return "C" if r["S_k0"] >= th["S_k0"] else "U"


def borderline(r):
    s = classify(r)
    for k in ["giant", "uneven", "arrest", "head_on", "S_k0"]:
        for sign in (-1, 1):
            if classify(r, {**SD.THRESHOLDS, k: SD.THRESHOLDS[k] * (1 + sign * SD.MARGIN[k])}) != s:
                return True
    return False


def load():
    q = ["cl_max", "rho_disp", "S_k0", "stopped", "head_on"]
    ref = pd.read_csv(OUT / "state_table.csv")
    ref = ref[(ref.kind == "square") & (ref.drive_kind == "circle") & ref.design.isna()].copy()
    ref["R_T"] = ref.R_T_um.astype(float).round(2)
    ref = ref[np.isfinite(ref.R_T)]
    ref["seed"] = 0
    b5 = pd.read_csv(OUT / "phase1_seeds.csv")
    b5 = b5[b5.area == 1]
    allr = pd.concat([ref[["phi", "R_T", "seed"] + q], b5[["phi", "R_T", "seed"] + q]], ignore_index=True)
    g = allr.groupby(["phi", "R_T"])
    m = g[q].mean()
    sd = g[q].std().add_suffix("_sd")
    n = g.size().rename("n_seeds")
    seed_states = g.apply(lambda d: "".join(classify(r) for _, r in d.sort_values("seed").iterrows()),
                          include_groups=False).rename("seed_states")
    t = pd.concat([m, sd, n, seed_states], axis=1).reset_index()
    t["state"] = [classify(r) for _, r in t.iterrows()]
    t["borderline"] = [borderline(r) or len(set(s)) > 1 for (_, r), s in zip(t.iterrows(), t.seed_states)]
    return t


def grid(t, col):
    return t.pivot(index="phi", columns="R_T", values=col).loc[PHIS, RTS].values


def style(ax, ylabel=True):
    ticks = [5, 7.5, 10, 15, 20, 40, 80]
    ax.set_xticks(np.log10(ticks), [f"{x:g}" for x in ticks])
    ax.set_xlim(np.log10(5), np.log10(80))
    ax.set_ylim(0.1, 0.6)
    ax.set_yticks(PHIS, ["0.10", "0.175", "0.25", "0.325", "0.40", "0.50", "0.60"])
    ax.set_xlabel("Turning radius $R_T$ (µm), log scale", fontsize=10.5, color=INK)
    if ylabel:
        ax.set_ylabel("Area fraction φ", fontsize=10.5, color=INK)
    ax.tick_params(labelsize=9.5, colors=MUTED, length=3, color=GRID)
    for s in ax.spines.values():
        s.set_color(GRID)


def design_mark(ax):
    x = np.log10(SD.R_FITTED_MAX)
    ax.plot([x, x], [1.0, 1.035], transform=ax.get_xaxis_transform(), color=MUTED, lw=1, clip_on=False)
    ax.text(x - 0.015, 1.04, "◀ design range", transform=ax.get_xaxis_transform(), ha="right",
            va="bottom", fontsize=8.5, color=MUTED)


def colour_map(ax, t, col, cmap, norm, levels):
    X, Y = np.meshgrid(np.log10(RTS), PHIS)
    return ax.contourf(X, Y, grid(t, col), levels=levels, cmap=cmap, norm=norm, extend="both")


def markers(ax, t, small=False):
    for _, r in t.iterrows():
        m, ms = MARKERS[r.state]
        ax.plot(np.log10(r.R_T), r.phi, m, ms=ms * (0.75 if small else 1), mfc=INK, mec="white" if not
                r.borderline else INK, mew=0.8, fillstyle="left" if r.borderline else "full",
                markerfacecoloralt="white", zorder=3, clip_on=False)


def figure(t):
    fig = plt.figure(figsize=(12, 9.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.97, top=0.86, bottom=0.12, hspace=0.42, wspace=0.2)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # (a) S(k->0) map with states
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.2, vmax=2.0)
    cs = colour_map(axa, t, "S_k0", S_CMAP, norm, np.linspace(0.2, 2.0, 19))
    markers(axa, t)
    style(axa)
    design_mark(axa)
    cb = fig.colorbar(cs, ax=axa, pad=0.02, ticks=[0.2, 0.6, 1.0, 1.4, 1.8])
    cb.set_label("Density fluctuations S(k→0)", fontsize=9.5, color=INK)
    cb.ax.tick_params(labelsize=9, colors=MUTED)
    axa.set_title("(a)  Density fluctuations and states", loc="left", fontsize=11.5, color=INK, pad=18)

    # (b) S(k->0) against R_T, one line per phi, seed spread as error bars
    for p, c in zip(PHIS, LINE_RAMP):
        d = t[t.phi == p].sort_values("R_T")
        axb.plot(np.log10(d.R_T), d.S_k0, "-", color=c, lw=2, zorder=2, label=f"φ = {p:g}")
        e = d[d.n_seeds > 1]
        axb.errorbar(np.log10(e.R_T), e.S_k0, yerr=e.S_k0_sd, fmt="o", ms=4.5, color=c, mec="white",
                     mew=0.8, capsize=2.5, lw=1.2, zorder=3)
    axb.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK, ncol=2,
               handlelength=1.6, columnspacing=1.0)
    axb.axhline(1.0, color=MUTED, lw=0.8, zorder=1)
    axb.text(np.log10(5.1), 1.03, "random placement", fontsize=8.5, color=MUTED, va="bottom")
    style(axb, ylabel=False)
    axb.set_ylim(0.2, 2.05)
    axb.set_yticks([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0], ["0.25", "0.50", "0.75", "1.00", "1.25",
                   "1.50", "1.75", "2.00"])
    axb.set_ylabel("S(k→0)", fontsize=10.5, color=INK)
    axb.grid(axis="y", color=GRID, lw=0.6)
    axb.set_axisbelow(True)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    design_mark(axb)
    axb.set_title("(b)  The same quantity per area fraction; bars: spread of 3 seeds", loc="left",
                  fontsize=11.5, color=INK, pad=18)

    # (c) largest cluster, (d) stopped fraction
    for ax, col, cmap, vmax, label, title in [
            (axc, "cl_max", BLUE, 1.0, "Largest cluster / N", "(c)  Largest contact cluster"),
            (axd, "stopped", ORANGE, 0.6, "Stopped fraction", "(d)  Stopped particles")]:
        cs = colour_map(ax, t, col, cmap, Normalize(0, vmax), np.linspace(0, vmax, 13))
        markers(ax, t, small=True)
        style(ax, ylabel=ax is axc)
        cb = fig.colorbar(cs, ax=ax, pad=0.02, ticks=np.linspace(0, vmax, 5))
        cb.set_label(label, fontsize=9.5, color=INK)
        cb.ax.tick_params(labelsize=9, colors=MUTED)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=8)

    fig.suptitle("DRAFT  Squares under circular polarization: what the states are made of",
                 x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.02, 0.935, "56 points, chosen force 1.135 pN, torque set by R_T. Three seeds at 14 points "
             "(mean shown), one elsewhere. 1500 s, periodic box of the light-field area.\n"
             "Colours are interpolated between the simulated points (markers).",
             fontsize=10, color=MUTED, va="top")
    handles = [plt.Line2D([], [], ls="none", marker=MARKERS[c][0], ms=MARKERS[c][1], mfc=INK, mec="white",
                          mew=0.8, label=STATE_NAMES[c]) for c in ["U", "C", "G", "A"]]
    handles += [plt.Line2D([], [], ls="none", marker="o", ms=8.5, mfc=INK, mec=INK, mew=0.8,
                           fillstyle="left", markerfacecoloralt="white",
                           label="Half filled: borderline or seeds disagree")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5, frameon=False,
               fontsize=10, labelcolor=INK, handletextpad=0.4, columnspacing=1.5)
    return fig


def seeds_table():
    """stopped and head_on for the phase 1 runs, same measurement as state_table.csv."""
    s = pd.read_csv(RESULTS_DIR / "collective_b5" / "summary.csv")
    s = s[s.run.str.contains("_s1|_s2|_A4", regex=True)].copy()
    q = s.run.str.extract(r"phi([\d.]+)_RT([\d.]+)(?:_s(\d))?(?:_A(\d))?$")
    s["phi"], s["R_T"] = q[0].astype(float), q[1].astype(float).round(2)
    s["seed"], s["area"] = q[2].fillna(0).astype(int), q[3].fillna(1).astype(int)
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(SD.measure_run, [RESULTS_DIR / "collective_b5" / r for r in s.run]))
    s["stopped"], s["head_on"] = zip(*res)
    s.to_csv(OUT / "phase1_seeds.csv", index=False)


if __name__ == "__main__":
    if not (OUT / "phase1_seeds.csv").exists() or "--measure" in sys.argv:
        seeds_table()
    t = load()
    t.to_csv(OUT / "continuous_map_table.csv", index=False)
    fig = figure(t)
    fig.savefig(OUT / "states_squares_continuous_DRAFT.png", dpi=150)
    print(t[["phi", "R_T", "n_seeds", "S_k0", "S_k0_sd", "seed_states", "state", "borderline"]]
          .round(3).to_string(index=False))
