"""State diagram of squares under circular polarization, in the usual form: one symbol per simulated
point, boundary lines, one snapshot per state. No simulations; uses the table of ``squares_map.py``.

    python squares_phase_diagram.py   # -> results/state_diagrams/squares_phase_diagram.{png,pdf}

States and thresholds are those of ``squares_map.classify`` (E even, P head-on pairs, C clustered).
The lines are where the thresholds are crossed, with the measured quantities interpolated linearly in
(log R_T, phi) between the 56 points: P where stopped >= 0.25 and head-on >= 0.3, C where the
variance / mean of the count per cell >= 1. "C" does not distinguish finite clusters from phase
separation. The strip on the right holds the 8 runs with the fitted force and torque of d1 and d2 (b3).
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPTSIM_X64", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap
from scipy.interpolate import RegularGridInterpolator

import spheropolygon as S
from runs import RESULTS_DIR, load_run
from squares_map import DESIGNS, OUT, PHIS, RTS, TH, classify, table
from state_diagrams import GRID, INK, MUTED

# state: name, colour, region tint, marker, size
ST = {"E": ("Even", "#6f6e68", "#f0efec", "o", 9.5),
      "P": ("Head-on pairs", "#b52a2a", "#f7dcd9", "^", 10.5),
      "C": ("Clustered", "#257de0", "#dbe9fb", "s", 9.0)}
SNAPS = [("E", 0.4, 5.0), ("P", 0.175, 7.5), ("C", 0.325, 20.0)]      # clear, not borderline


def heading_colour(th):
    """Cyclic colours of constant OKLCH lightness and chroma."""
    L, C = 0.68, 0.125
    a, b = C * np.cos(th), C * np.sin(th)
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = np.stack([4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
                    -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
                    -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_], -1)
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


def regions(ax, t):
    g = lambda c: t.pivot(index="phi", columns="R_T", values=c).loc[PHIS, RTS].values
    lr = np.log10(RTS)
    X, Y = np.meshgrid(np.linspace(lr[0], lr[-1], 600), np.linspace(PHIS[0], PHIS[-1], 400))
    f = lambda c: RegularGridInterpolator((PHIS, lr), g(c))((Y, X))
    pair = np.minimum(f("stopped") / TH["stopped"], f("head_on") / TH["head_on"])
    clus = f("rho_disp") / TH["rho_disp"]
    Z = np.where(pair >= 1, 1, np.where(clus >= 1, 2, 0))
    ax.pcolormesh(10 ** X, Y, Z, cmap=ListedColormap([ST[k][2] for k in "EPC"]), vmin=-0.5, vmax=2.5,
                  shading="nearest", rasterized=True, zorder=0)
    ax.contour(10 ** X, Y, pair, levels=[1], colors=ST["P"][1], linewidths=1.6, zorder=1)
    ax.contour(10 ** X, Y, np.where(pair >= 1, np.nan, clus), levels=[1], colors=ST["C"][1],
               linewidths=1.6, zorder=1)


def point(ax, x, y, state, borderline=False):
    _, c, _, m, ms = ST[state]
    ax.plot(x, y, m, ms=ms, mfc="white" if borderline else c, mec=c if borderline else "white",
            mew=1.8 if borderline else 0.9, zorder=3, clip_on=False)


def diagram(ax, t):
    regions(ax, t)
    for _, r in t.iterrows():
        point(ax, r.R_T, r.phi, r.state, r.borderline)
    ax.set_xscale("log")
    ax.set_xlim(RTS[0] / 1.07, RTS[-1] * 1.07)
    ax.set_ylim(0.075, 0.625)
    ax.set_xticks([5, 7.5, 10, 12.5, 15, 20, 40, 80], ["5", "7.5", "10", "12.5", "15", "20", "40", "80"])
    ax.minorticks_off()
    ax.set_yticks(PHIS, [f"{p:g}" for p in PHIS])
    ax.set_xlabel("Turning radius $R_T$ (µm)", fontsize=11, color=INK)
    ax.set_ylabel("Area fraction φ", fontsize=11, color=INK)
    ax.tick_params(labelsize=9.5, colors=MUTED, length=3, color=GRID)
    top = ax.secondary_xaxis("top", functions=(lambda x: x * 1e-6 / S.SIDE, lambda x: x * S.SIDE / 1e-6))
    top.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    top.minorticks_off()
    top.tick_params(labelsize=9.5, colors=MUTED, length=3, color=GRID)
    top.set_xlabel("$R_T$ / particle side", fontsize=10.5, color=INK)
    for s in (*ax.spines.values(), *top.spines.values()):
        s.set_color(GRID)
    for name, rt in DESIGNS.items():                        # where the fitted radii lie on this axis
        ax.axvline(rt, color=INK, lw=0.9, ls=(0, (1, 2)), zorder=2)
        ax.text(rt * 1.015, 0.612, name, fontsize=9.5, fontweight="bold", color=INK, va="center")


def design_strip(ax):
    d = pd.read_csv(OUT / "state_table.csv")
    d = d[(d.kind == "square") & d.design.notna()]
    for i, name in enumerate(DESIGNS):
        for _, r in d[d.design == name].iterrows():
            point(ax, i, r.phi, classify(r))
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.075, 0.625)
    ax.set_xticks([0, 1], list(DESIGNS))
    ax.set_yticks([])
    ax.tick_params(labelsize=9.5, colors=INK, length=0)
    ax.set_title("Fitted\ndesigns", fontsize=10, color=INK)
    for s in ax.spines.values():
        s.set_color(GRID)
    return d


def snapshot(ax, state, phi, rt):
    lab = f"square_phi{phi:.2f}_RT{rt:g}" if round(phi, 2) == phi else f"square_phi{phi:.3f}_RT{rt:g}"
    d = [p for b in ("collective_b1", "collective_b4") for p in (RESULTS_DIR / b).glob(f"*_{lab}")]
    if len(d) != 1:
        raise RuntimeError(f"{lab}: {len(d)} runs found")
    run = load_run(d[0])
    x, th, box = np.asarray(run["centers"])[-1], np.asarray(run["angles"])[-1], float(run["box"])
    x = np.mod(x, box)
    o = np.asarray(run["body_outline"])
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    body = np.stack([c * o[:, 0] - s * o[:, 1], s * o[:, 0] + c * o[:, 1]], -1)
    polys, cols, ticks = [], [], []
    col = heading_colour(th)
    for sx in (-box, 0, box):                               # periodic images, clipped by the axes
        for sy in (-box, 0, box):
            p = x + [sx, sy]
            k = ((p > -S.SIDE) & (p < box + S.SIDE)).all(1)
            polys += list((p[k, None] + body[k]) * 1e6)
            cols.append(col[k])
            tip = p[k] + 0.42 * S.SIDE * np.c_[np.cos(th[k]), np.sin(th[k])]
            ticks += [np.array([a, b]) * 1e6 for a, b in zip(p[k], tip)]
    ax.add_collection(PolyCollection(polys, facecolors=np.vstack(cols), edgecolors="white", linewidths=0.25))
    for a in ticks:
        ax.plot(*a.T, color=INK, lw=0.7, solid_capstyle="round")
    ax.set_xlim(0, box * 1e6)
    ax.set_ylim(0, box * 1e6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(ST[state][1])
        sp.set_linewidth(1.8)
    ax.set_title(f"{ST[state][0]}:  φ {phi:g}, $R_T$ {rt:g} µm", loc="left", fontsize=10, color=INK, pad=4)
    return box


def figure(t):
    fig = plt.figure(figsize=(13.2, 9.6), facecolor="white")
    axd = fig.add_axes([0.06, 0.2, 0.5, 0.64])
    diagram(axd, t)
    axf = fig.add_axes([0.575, 0.2, 0.075, 0.64])
    design_strip(axf)
    for i, (st, p, rt) in enumerate(SNAPS):
        ax = fig.add_axes([0.695, 0.665 - i * 0.3, 0.27 * 9.6 / 13.2 * 1.0, 0.265])
        box = snapshot(ax, st, p, rt)
        if i == 2:
            ax.plot([box * 1e6 - 60, box * 1e6 - 10], [-12, -12], color=INK, lw=2, clip_on=False)
            ax.text(box * 1e6 - 35, -18, "50 µm", ha="center", va="top", fontsize=9, color=INK)
    wheel = fig.add_axes([0.915, 0.83, 0.06, 0.08], projection="polar")      # heading colour key
    a = np.linspace(0, 2 * np.pi, 121)
    wheel.bar(a[:-1], 0.35, width=a[1] * 1.02, bottom=0.65, color=heading_colour(a[:-1]), align="edge")
    wheel.set_axis_off()
    fig.text(0.945, 0.82, "heading", ha="center", va="top", fontsize=9, color=MUTED)

    fig.text(0.02, 0.965, "State diagram of squares under circular polarization", fontsize=15,
             fontweight="bold", color=INK, va="center")
    fig.text(0.02, 0.937, "Chosen force 1.135 pN, torque set by $R_T$. Periodic box of the light-field area "
             "(126-754 particles), mean over 750-1500 s.\nNo hydrodynamics or friction, almost no noise. "
             "Three seeds at 14 points, one elsewhere.", fontsize=9.5, color=MUTED, va="top")
    h = [plt.Line2D([], [], ls="none", marker=m, ms=ms, mfc=c, mec="white", label=n)
         for n, c, _, m, ms in ST.values()]
    h.append(plt.Line2D([], [], ls="none", marker="o", ms=9, mfc="white", mec=ST["E"][1], mew=1.8,
                        label="Hollow: borderline or seeds differ"))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.05, 0.09), ncol=4, frameon=False, fontsize=10,
               labelcolor=INK, handletextpad=0.3, columnspacing=1.4)
    fig.text(0.06, 0.075, "Lines: thresholds crossed, interpolated between points (guides, not sharp "
             "transitions). \"Clustered\" does not separate finite\nclusters from phase separation. Dotted: "
             "fitted turning radii of d2 (5.2 µm) and d1 (11.4 µm); their own runs are in the strip.", fontsize=9, color=MUTED,
             va="top")
    return fig


if __name__ == "__main__":
    t = table()
    fig = figure(t)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"squares_phase_diagram.{ext}", dpi=200)
    print(t.state.value_counts().to_dict(), "borderline", int(t.borderline.sum()))
    d = pd.read_csv(OUT / "state_table.csv")
    d = d[(d.kind == "square") & d.design.notna()]
    print({(r.design, r.phi): classify(r) for _, r in d.iterrows()})
