"""State diagram of squares under circular polarization, in the usual form: one symbol per simulated
point, boundary lines, one snapshot per state. No simulations.

    python squares_phase_diagram.py   # -> results/state_diagrams/squares_phase_diagram.{png,pdf}   larger boxes
                                      #    results/state_diagrams/squares_phase_diagram_1x.{png,pdf} 1x box
                                      #    results/state_diagrams/squares_large_box_table.csv

Main figure (since 2026-12-04): the larger boxes of ``squares_map.large_table`` (16x the light-field area
for phi <= 0.25, 4x above; b5-b7 and b9, one seed), 77 points: the 56 grid points plus 21 next to the
lines. The 1x figure is the earlier version (``squares_map.table``, 56 points, seed mean at 14 points),
kept for comparison.

States and thresholds are those of ``squares_map.classify`` (E even, P head-on pairs, C clustered).
The lines are where the thresholds are crossed, with the measured quantities interpolated linearly in
(log R_T, phi) on a triangulation of the points: P where stopped >= 0.25 and head-on >= 0.3, C where the
variance / mean of the count per cell >= 1. "C" does not distinguish finite clusters from phase
separation.
The panel next to the diagram gives the definitions and the decision.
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
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

import spheropolygon as S
from runs import RESULTS_DIR, load_run
from squares_map import OUT, PHIS, RTS, TH, classify, large_table, table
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
    """Shading and lines. The measured values are interpolated linearly on a Delaunay triangulation of the
    points in (log R_T, phi), both scaled to [0, 1], so points off the regular grid count as well. The
    corners of the grid must be among the points."""
    x0, x1, y0, y1 = np.log10(RTS[0]), np.log10(RTS[-1]), PHIS[0], PHIS[-1]
    tri = Delaunay(np.c_[(np.log10(t.R_T.values) - x0) / (x1 - x0), (t.phi.values - y0) / (y1 - y0)])
    X, Y = np.meshgrid(np.linspace(x0, x1, 600), np.linspace(y0, y1, 400))
    q = np.clip(np.c_[((X - x0) / (x1 - x0)).ravel(), ((Y - y0) / (y1 - y0)).ravel()], 1e-9, 1 - 1e-9)
    f = lambda c: LinearNDInterpolator(tri, t[c].values.astype(float))(q).reshape(X.shape)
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


def run_1x(phi, rt):
    lab = f"square_phi{phi:.2f}_RT{rt:g}" if round(phi, 2) == phi else f"square_phi{phi:.3f}_RT{rt:g}"
    d = [p for b in ("collective_b1", "collective_b4") for p in (RESULTS_DIR / b).glob(f"*_{lab}")]
    if len(d) != 1:
        raise RuntimeError(f"{lab}: {len(d)} runs found")
    return d[0]


def snapshot(ax, state, phi, rt, run_dir):
    """Last frame. A box larger than the light field is shown as a window of the light-field size (the
    1x box), so all snapshots have the same scale."""
    run = load_run(run_dir)
    x, th, box = np.asarray(run["centers"])[-1], np.asarray(run["angles"])[-1], float(run["box"])
    x = np.mod(x, box)
    w = box / np.sqrt(float(run["meta"].get("area_factor", 1)))
    o = np.asarray(run["body_outline"])
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    body = np.stack([c * o[:, 0] - s * o[:, 1], s * o[:, 0] + c * o[:, 1]], -1)
    polys, cols, ticks = [], [], []
    col = heading_colour(th)
    for sx in (-box, 0, box):                               # periodic images, clipped by the axes
        for sy in (-box, 0, box):
            p = x + [sx, sy]
            k = ((p > -S.SIDE) & (p < w + S.SIDE)).all(1)
            polys += list((p[k, None] + body[k]) * 1e6)
            cols.append(col[k])
            tip = p[k] + 0.42 * S.SIDE * np.c_[np.cos(th[k]), np.sin(th[k])]
            ticks += [np.array([a, b]) * 1e6 for a, b in zip(p[k], tip)]
    ax.add_collection(PolyCollection(polys, facecolors=np.vstack(cols), edgecolors="white", linewidths=0.25))
    for a in ticks:
        ax.plot(*a.T, color=INK, lw=0.7, solid_capstyle="round")
    ax.set_xlim(0, w * 1e6)
    ax.set_ylim(0, w * 1e6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(ST[state][1])
        sp.set_linewidth(1.8)
    ax.set_title(f"{ST[state][0]}:  φ {phi:g}, $R_T$ {rt:g} µm", loc="left", fontsize=10, color=INK, pad=4)
    return w


def rules(ax, hollow_rule):
    """How a point gets its state: the three measures and the decision, in the order it is applied."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0, 1, "How each state is defined", fontsize=12, fontweight="bold", color=INK, va="top")
    ax.text(0, 0.945, "Measured per run, mean over 750-1500 s:", fontsize=9.5, color=INK, va="top")
    defs = [("stopped", "fraction of particles whose path speed\nover 20 s is below 0.25 $v_0$"),
            ("head-on", "fraction of touching pairs that face\neach other (both within about 37°)"),
            ("$\\rho_{disp}$", "variance / mean of the particle count in\ncells of about 3 sides (1 = random)")]
    for i, (k, v) in enumerate(defs):
        y = 0.895 - i * 0.085
        ax.text(0, y, k, fontsize=9.5, fontweight="bold", color=INK, va="top")
        ax.text(0.27, y, v, fontsize=9, color=MUTED, va="top", linespacing=1.25)

    ax.text(0, 0.62, "Decision, applied in this order:", fontsize=9.5, color=INK, va="top")
    q = dict(boxstyle="round,pad=0.45", fc="white", ec=MUTED, lw=1)
    def state(x, y, k):
        ax.text(x, y, ST[k][0].replace(" ", "\n"), ha="center", va="center", fontsize=10, fontweight="bold",
                color="white" if k != "E" else INK,
                bbox=dict(boxstyle="round,pad=0.45", fc=ST[k][1] if k != "E" else ST[k][2], ec=ST[k][1], lw=1.2))
    def arrow(x0, y0, x1, y1, lab, lx, ly):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
        ax.text(lx, ly, lab, fontsize=9, color=MUTED, ha="center", va="center")
    ax.text(0.3, 0.52, "stopped ≥ 0.25\nand head-on ≥ 0.30 ?", ha="center", va="center", fontsize=9.5,
            color=INK, bbox=q)
    state(0.85, 0.52, "P")
    arrow(0.56, 0.52, 0.72, 0.52, "yes", 0.64, 0.545)
    ax.text(0.3, 0.33, "$\\rho_{disp}$ ≥ 1 ?", ha="center", va="center", fontsize=9.5, color=INK, bbox=q)
    arrow(0.3, 0.465, 0.3, 0.37, "no", 0.34, 0.42)
    state(0.85, 0.33, "C")
    arrow(0.43, 0.33, 0.73, 0.33, "yes", 0.58, 0.355)
    state(0.3, 0.15, "E")
    arrow(0.3, 0.295, 0.3, 0.195, "no", 0.34, 0.245)
    ax.text(0, 0.06, "Lines: where a threshold is crossed, interpolated\nbetween the points (guides, not sharp "
            "transitions).\n" + hollow_rule, fontsize=8.5, color=MUTED, va="top", linespacing=1.25)


def figure(t, large):
    """large: t is squares_map.large_table() (one run per point, columns batch and run), else the 1x table."""
    W, H = 15.4, 9.6
    fig = plt.figure(figsize=(W, H), facecolor="white")
    box_ = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])       # in inches
    axd = box_(0.8, 0.2 * H, 6.6, 0.64 * H)
    diagram(axd, t)
    hollow_rule = ("Hollow: moving one threshold by 15 % changes the state." if large else
                   "Hollow: moving one threshold by 15 % changes\nthe state, or the seeds differ.")
    rules(box_(7.85, 0.2 * H, 3.2, 0.64 * H), hollow_rule)
    for i, (st, p, rt) in enumerate(SNAPS):
        ax = box_(11.45, (0.665 - i * 0.3) * H, 0.265 * H, 0.265 * H)
        if large:
            r = t[(t.phi == p) & (t.R_T == rt)].iloc[0]
            d = RESULTS_DIR / r.batch / r.run
        else:
            d = run_1x(p, rt)
        box = snapshot(ax, st, p, rt, d)
        if i == 2:
            ax.plot([box * 1e6 - 60, box * 1e6 - 10], [-12, -12], color=INK, lw=2, clip_on=False)
            ax.text(box * 1e6 - 35, -18, "50 µm", ha="center", va="top", fontsize=9, color=INK)
    wheel = fig.add_axes([14.25 / W, 0.83, 0.8 / W, 0.08], projection="polar")
    a = np.linspace(0, 2 * np.pi, 121)
    wheel.bar(a[:-1], 0.35, width=a[1] * 1.02, bottom=0.65, color=heading_colour(a[:-1]), align="edge")
    wheel.set_axis_off()
    fig.text(14.65 / W, 0.82, "heading", ha="center", va="top", fontsize=9, color=MUTED)

    fig.text(0.02, 0.965, "State diagram of squares under circular polarization", fontsize=15,
             fontweight="bold", color=INK, va="center")
    if large:
        n = {a: (g.N.min(), g.N.max()) for a, g in t.groupby("area")}
        sub = (f"Chosen force 1.135 pN, torque set by $R_T$. Periodic box of 16x the light-field area for φ ≤ 0.25 "
               f"({n[16][0]}-{n[16][1]} particles) and 4x above ({n[4][0]}-{n[4][1]}).\n"
               "No hydrodynamics or friction, almost no noise. One seed per point. Snapshots: last frame, a window "
               "of light-field size.")
        hollow = "Hollow: borderline"
    else:
        sub = ("Chosen force 1.135 pN, torque set by $R_T$. Periodic box of the light-field area "
               "(126-754 particles).\nNo hydrodynamics or friction, almost no noise. "
               "Three seeds at 14 points, one elsewhere.")
        hollow = "Hollow: borderline or seeds differ"
    fig.text(0.02, 0.937, sub, fontsize=9.5, color=MUTED, va="top")
    h = [plt.Line2D([], [], ls="none", marker=m, ms=ms, mfc=c, mec="white", label=n)
         for n, c, _, m, ms in ST.values()]
    h.append(plt.Line2D([], [], ls="none", marker="o", ms=9, mfc="white", mec=ST["E"][1], mew=1.8,
                        label=hollow))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.8 / W, 0.09), ncol=4, frameon=False, fontsize=10,
               labelcolor=INK, handletextpad=0.3, columnspacing=1.4)
    return fig


if __name__ == "__main__":
    big, small = large_table(), table()
    big.to_csv(OUT / "squares_large_box_table.csv", index=False)
    for name, t, large in (("squares_phase_diagram", big, True), ("squares_phase_diagram_1x", small, False)):
        fig = figure(t, large)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=200)
        plt.close(fig)
        print(name, len(t), "points", t.state.value_counts().to_dict(), "borderline", int(t.borderline.sum()))
    m = big.merge(small[["phi", "R_T", "state"]], on=["phi", "R_T"], suffixes=("", "_1x"))
    print("state differs from the 1x box:", m[m.state != m.state_1x][["phi", "R_T", "state_1x", "state"]].to_dict("records"))
