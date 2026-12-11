"""State diagram of squares under circular polarization, in the usual form: one symbol per simulated
point, boundary lines, one snapshot per state. No simulations.

    python squares_phase_diagram.py   # -> results/state_diagrams/squares_phase_diagram{,_clean}.{png,pdf}
                                      #    results/state_diagrams/squares_large_box_table.csv
                                      #    results/state_diagrams/squares_long_runs.csv

Points: the larger boxes of ``squares_map.large_table`` (16x the light-field area for phi <= 0.25, 4x above;
b5-b7 and b9, random start, 1500 s, seed 0), 77 points: the 56 grid points plus 21 next to the lines.

States since 2026-12-07 (``squares_map.classify_dense``): P head-on pairs (stopped >= 0.25 and head-on
>= 0.3), D dense phase (contact energy per loaded contact >= 1.3 F^2 / 2k), F fluid otherwise. The
colour is the contact energy per loaded contact E_contact itself (log scale, E_NORM 0.4-6, shared with the
linear-pol diagram), so the D line is the 1.3 contour of the colour; free collisions give about 0.5. Until
2026-12-11 the colour was the characteristic length L_c (git history).
The lines are where the thresholds are crossed, with the measured quantities interpolated linearly in
(log R_T, phi) on a triangulation of the points. A small square next to a point marks a 3000 s run
(b10, b11) whose state differs from the 1500 s run. Inside "D", diamonds mark the dense points tested for
phase separation with 16x slab starts and random starts (TESTED_16X, b11-b13): phase separated, finite domains,
or dependent on the start; a dashed line (PS_EDGE) marks where phase separation ends, between phi 0.5 and 0.6
(R_T 20-25 um at phi 0.5, 15-20 um at phi 0.6). The panel next to the diagram gives the definitions and the decision.

Two outputs: squares_phase_diagram (working version, everything above) and squares_phase_diagram_clean (article
version: state symbols, dense points by kind, colour, lines, labels and four snapshots; no borderline rings, 3000 s
markers, 16x diamonds or definitions panel; ``figure_clean``).

The figure of the earlier rule (rho_disp >= 1, states even and clustered) is in git history
(commit 4b5dde0); its 1x version is kept in figures/state_diagrams/squares_phase_diagram_1x.png.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPTSIM_X64", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

import spheropolygon as S
from runs import RESULTS_DIR, load_run
from squares_map import OUT, PHIS, RTS, STATES_DENSE, TH_DENSE, large_table, long_table
from state_diagrams import GRID, INK, MUTED

# state: marker, size, fill, edge (shape and fill carry the state; the background colour is E_contact)
MK = {"F": ("o", 9.5, "#ffffff", INK), "P": ("^", 11.0, "#b52a2a", "#ffffff"),
      "D": ("s", 9.0, INK, "#ffffff")}
LINE = {"P": "#b52a2a", "D": INK}
# blue sequential ramp of the project palette, lightest = free collisions only
E_CMAP = LinearSegmentedColormap.from_list(
    "econtact", ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"])
# E_contact in F^2/2k on a log scale. 0.4-6 covers this map (0.42-3.76) and the 4x linear-pol runs at 3000 s
# (b14: up to 5.1), so the circular and the linear-pol diagram share one scale.
E_NORM = LogNorm(0.4, 6.0)
E_TICKS = [0.5, 0.7, 1, 1.3, 2, 3, 5]
# Dense points tested for phase separation in the 16x box with longer runs (COLLECTIVE_FINDINGS.md, "b11"-"b13").
# Not measured from the map runs, so written here by hand:
#   "S" phase separated: a 16x slab stays one box-filling domain for 3000 s (cl = dense share, dip <= 0.5, exchange
#       with the gas), and a random start reaches two densities (40 um: 16x, 9000 s seed 0 and 6000 s seed 1;
#       25, 30 um: 4x; phi 0.6 at 20 um: 4x, dip 0.69 and still falling, weak)
#   "U" depends on the start: the slab stays, the random start never shows two densities (phi 0.5, 20 um: b11
#       16x random 3000 s, b13 16x slab)
#   "F" finite domains: the slab breaks up to the domain size of the random start, no two densities
# R_T 25 and 30 um are not map points; their diamonds stand alone.
TESTED_16X = {(0.5, 20.0): "U", (0.5, 25.0): "S", (0.5, 30.0): "S", (0.5, 40.0): "S",
              (0.6, 12.5): "F", (0.6, 15.0): "F", (0.6, 20.0): "S"}
# Where phase separation ends inside D (b13): between the last "F"/"U" and the first "S" point, geometric mean,
# drawn only over the tested phi range (0.5-0.6).
PS_EDGE = [(np.sqrt(20.0 * 25.0), 0.5), (np.sqrt(15.0 * 20.0), 0.6)]
EDGE_STYLE = dict(color="#ffffff", lw=1.6, ls=(0, (4, 2.5)),
                  path_effects=[patheffects.Stroke(linewidth=3.2, foreground=INK), patheffects.Normal()])
DIAMOND = {"S": dict(mfc=INK, fillstyle="full"), "F": dict(mfc="white", fillstyle="full"),
           "U": dict(mfc=INK, fillstyle="left", markerfacecoloralt="white")}
SNAPS = [("F", 0.4, 5.0, "Fluid, even"), ("F", 0.325, 20.0, "Fluid, finite clusters"),
         ("P", 0.175, 7.5, "Head-on pairs"), ("D", 0.6, 40.0, "Dense phase")]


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
    """E_contact as colour, and the lines. The measured values are interpolated linearly on a Delaunay
    triangulation of the points in (log R_T, phi), both scaled to [0, 1], so points off the regular grid
    count as well (E_contact in log for the colour). The corners of the grid must be among the points.
    -> the colour mesh."""
    x0, x1, y0, y1 = np.log10(RTS[0]), np.log10(RTS[-1]), PHIS[0], PHIS[-1]
    tri = Delaunay(np.c_[(np.log10(t.R_T.values) - x0) / (x1 - x0), (t.phi.values - y0) / (y1 - y0)])
    X, Y = np.meshgrid(np.linspace(x0, x1, 600), np.linspace(y0, y1, 400))
    q = np.clip(np.c_[((X - x0) / (x1 - x0)).ravel(), ((Y - y0) / (y1 - y0)).ravel()], 1e-9, 1 - 1e-9)
    f = lambda v: LinearNDInterpolator(tri, np.asarray(v, float))(q).reshape(X.shape)
    pair = np.minimum(f(t.stopped) / TH_DENSE["stopped"], f(t.head_on) / TH_DENSE["head_on"])
    dense = f(t.E_contact) / TH_DENSE["E_contact"]
    mesh = ax.pcolormesh(10 ** X, Y, 10 ** f(np.log10(t.E_contact)), cmap=E_CMAP, norm=E_NORM,
                         shading="nearest", rasterized=True, zorder=0)
    ax.contour(10 ** X, Y, pair, levels=[1], colors=LINE["P"], linewidths=2.0, zorder=1)
    ax.contour(10 ** X, Y, np.where(pair >= 1, np.nan, dense), levels=[1], colors=LINE["D"],
               linewidths=2.0, zorder=1)
    return mesh


def point(ax, x, y, state, borderline=False):
    m, ms, fc, ec = MK[state]
    if borderline:
        ax.plot(x, y, "o", ms=ms + 7.5, mfc="none", mec=INK, mew=1.0, ls="none", zorder=2.9, clip_on=False)
    ax.plot(x, y, m, ms=ms, mfc=fc, mec=ec, mew=1.0, zorder=3, clip_on=False)


def dense_kind(p, rt):
    """Sub-state of a dense point for the clean figure: the 16x test where there is one (TESTED_16X); in the tested
    phi range 0.5-0.6 otherwise the side of the dashed line (PS_EDGE, in log R_T); outside it None (not split)."""
    if (p, rt) in TESTED_16X:
        return TESTED_16X[(p, rt)]
    (x0, y0), (x1, y1) = PS_EDGE
    if not y0 <= p <= y1:
        return None
    edge = 10 ** (np.log10(x0) + (np.log10(x1) - np.log10(x0)) * (p - y0) / (y1 - y0))
    return "S" if rt > edge else "F"


# clean figure: one symbol per point; the dense square says which kind of dense phase
DENSE_MK = {"S": dict(mfc=INK, mec="#ffffff"), "F": dict(mfc="#ffffff", mec=INK),
            "U": dict(mfc=INK, mec=INK, fillstyle="left", markerfacecoloralt="#ffffff"),
            None: dict(mfc=MUTED, mec="#ffffff")}
DENSE_NAME = {"F": "Dense, finite domains", "U": "Dense, depends on start", "S": "Dense, phase separated",
              None: "Dense, not split (φ < 0.5)"}
SNAPS_CLEAN = [("F", 0.4, 5.0, "Fluid"), ("P", 0.175, 7.5, "Head-on pairs"),
               ("D", 0.6, 12.5, "Dense, finite domains"), ("D", 0.6, 40.0, "Dense, phase separated")]


def clean_point(ax, x, y, state):
    m, ms, fc, ec = MK[state]
    style = dict(mfc=fc, mec=ec) if state != "D" else DENSE_MK[dense_kind(y, x)]
    ax.plot(x, y, m, ms=ms, mew=1.2, zorder=3, clip_on=False, **style)


def diagram(ax, t, long, clean=False):
    """The state diagram. clean=True: only the state symbols (dense points by kind), the colour, the lines and
    the labels; no borderline rings, 3000 s markers or 16x diamonds (the working version keeps them)."""
    mesh = regions(ax, t)
    for _, r in t.iterrows():
        if clean:
            clean_point(ax, r.R_T, r.phi, r.state)
        else:
            point(ax, r.R_T, r.phi, r.state, r.borderline)
    # 3000 s runs whose state differs from the 1500 s point (one marker per point, seeds agree)
    for (p, rt), g in ([] if clean else long.groupby(["phi", "R_T"])):
        m = t[(t.phi == p) & (t.R_T == rt)]
        if len(m) and g.state.nunique() == 1 and g.state.iloc[0] != m.state.iloc[0]:
            mk, ms, fc, ec = MK[g.state.iloc[0]]
            ax.plot(rt / 1.075, p + 0.016, mk, ms=5.5, mfc=fc, mec=ec, mew=0.8, zorder=4, clip_on=False)
    for (p, rt), s in ([] if clean else TESTED_16X.items()):
        on_map = ((t.phi == p) & (t.R_T == rt)).any()
        ax.plot(rt, p + (0.022 if on_map else 0.0), "D", ms=6.0, mec=INK, mew=1.0,
                zorder=4, clip_on=False, **DIAMOND[s])
    ax.plot(*zip(*PS_EDGE), **EDGE_STYLE, zorder=2.5)
    lab = dict(fontsize=11, fontweight="bold", color=INK, zorder=5, ha="center", va="center")
    ax.text(6.7, 0.47, "Fluid", **lab)
    ax.text(9.0, 0.125, "Head-on\npairs", **{**lab, "color": LINE["P"]}, linespacing=1.0)
    ax.text(45, 0.555, "Phase separated", **lab)
    ax.text(15.3, 0.572, "Finite\ndomains", **{**lab, "fontsize": 8.5}, linespacing=1.0)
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
    return mesh


def snapshot(ax, state, phi, rt, title, run_dir):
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
        ax.plot(*a.T, color=INK, lw=0.6, solid_capstyle="round")
    ax.set_xlim(0, w * 1e6)
    ax.set_ylim(0, w * 1e6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(LINE.get(state, MUTED))
        sp.set_linewidth(1.8)
    ax.set_title(f"{title}\nφ {phi:g}, $R_T$ {rt:g} µm", loc="left", fontsize=9.5, color=INK, pad=4,
                 linespacing=1.15)
    return w


def rules(ax):
    """How a point gets its state: the measures and the decision, in the order it is applied."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0, 1, "How each state is defined", fontsize=12, fontweight="bold", color=INK, va="top")
    ax.text(0, 0.95, "Measured per run, mean over 750-1500 s:", fontsize=9.5, color=INK, va="top")
    defs = [("stopped", "fraction of particles whose path speed\nover 20 s is below 0.25 $v_0$"),
            ("head-on", "fraction of touching pairs that face\neach other (both within about 37°)"),
            ("$E_{contact}$", "contact energy per loaded contact, in\n$F^2/2k$ (one contact holding one\n"
                              "particle's push). Free collisions: ~0.5.\nShown as the colour; the bar marks 1.3")]
    ys = [0.905, 0.835, 0.765]
    for (k, v), y in zip(defs, ys):
        ax.text(0, y, k, fontsize=9.5, fontweight="bold", color=INK, va="top")
        ax.text(0.27, y, v, fontsize=9, color=MUTED, va="top", linespacing=1.25)

    ax.text(0, 0.555, "Decision, applied in this order:", fontsize=9.5, color=INK, va="top")
    q = dict(boxstyle="round,pad=0.45", fc="white", ec=MUTED, lw=1)

    def state(x, y, k):
        fc = {"F": "#ffffff", "P": LINE["P"], "D": INK}[k]
        ax.text(x, y, STATES_DENSE[k].replace(" ", "\n"), ha="center", va="center", fontsize=10,
                fontweight="bold", color=INK if k == "F" else "white",
                bbox=dict(boxstyle="round,pad=0.45", fc=fc, ec=INK if k == "F" else fc, lw=1.2))

    def arrow(x0, y0, x1, y1, lab, lx, ly):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
        ax.text(lx, ly, lab, fontsize=9, color=MUTED, ha="center", va="center")
    ax.text(0.3, 0.465, "stopped ≥ 0.25\nand head-on ≥ 0.30 ?", ha="center", va="center", fontsize=9.5,
            color=INK, bbox=q)
    state(0.85, 0.465, "P")
    arrow(0.56, 0.465, 0.72, 0.465, "yes", 0.64, 0.49)
    ax.text(0.3, 0.3, "$E_{contact}$ ≥ 1.3 ?", ha="center", va="center", fontsize=9.5, color=INK, bbox=q)
    arrow(0.3, 0.41, 0.3, 0.335, "no", 0.34, 0.372)
    state(0.85, 0.3, "D")
    arrow(0.46, 0.3, 0.73, 0.3, "yes", 0.6, 0.325)
    state(0.3, 0.145, "F")
    arrow(0.3, 0.265, 0.3, 0.19, "no", 0.34, 0.228)
    ax.text(0, 0.085, "Lines: where a threshold is crossed, interpolated\nbetween the points. Ringed: moving one "
            "threshold\nby 15 % changes the state. Small marker: state of a\n3000 s run (1500-3000 s) where it "
            "differs.\nDiamonds: dense points tested with a 16x slab start\n(3000 s) and a random start. "
            "Filled: the slab stays\none domain and the random start separates. Open:\nthe slab breaks up "
            "(finite domains). Half: the slab\nstays, the random start does not separate. Dashed:\nwhere "
            "phase separation ends, φ 0.5-0.6.", fontsize=8.5, color=MUTED, va="top", linespacing=1.25)


def colourbar(fig, mesh, cax):
    cb = fig.colorbar(mesh, cax=cax, ticks=E_TICKS)
    cb.ax.set_yticklabels([f"{v:g}" for v in E_TICKS])
    cb.ax.minorticks_off()
    cb.ax.axhline(TH_DENSE["E_contact"], color=INK, lw=1.6)                  # the cut of the dense phase
    cb.set_label("Energy per loaded contact $E_{contact}$ ($F^2/2k$)", fontsize=10, color=INK)
    cb.ax.tick_params(labelsize=9, colors=MUTED, length=2)
    cb.outline.set_visible(False)


def heading_wheel(fig, x, y):
    wheel = fig.add_axes([x, y, 0.05, 0.07], projection="polar")
    a = np.linspace(0, 2 * np.pi, 121)
    wheel.bar(a[:-1], 0.35, width=a[1] * 1.02, bottom=0.65, color=heading_colour(a[:-1]), align="edge")
    wheel.set_axis_off()
    fig.text(x + 0.025, y - 0.008, "heading", ha="center", va="top", fontsize=9, color=MUTED)


def figure_clean(t):
    """Article version: diagram, colour bar, four snapshots, legend. Definitions go into the caption."""
    W, H = 14.3, 8.8
    fig = plt.figure(figsize=(W, H), facecolor="white")
    box_ = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])       # in inches
    axd = box_(0.8, 1.45, 6.6, 5.75)
    mesh = diagram(axd, t, None, clean=True)
    colourbar(fig, mesh, box_(7.55, 1.45, 0.16, 5.75))
    S_ = 2.3
    for i, (st, p, rt, title) in enumerate(SNAPS_CLEAN):
        col, row = i % 2, i // 2
        ax = box_(9.0 + col * (S_ + 0.35), 4.6 - row * 3.15, S_, S_)
        r = t[(t.phi == p) & (t.R_T == rt)].iloc[0]
        if r.state != st:
            raise RuntimeError(f"snapshot phi {p}, R_T {rt}: state {r.state}, expected {st}")
        box = snapshot(ax, st, p, rt, title, RESULTS_DIR / r.batch / r.run)
        if i == 3:
            ax.plot([box * 1e6 - 60, box * 1e6 - 10], [-12, -12], color=INK, lw=2, clip_on=False)
            ax.text(box * 1e6 - 35, -18, "50 µm", ha="center", va="top", fontsize=9, color=INK)
    heading_wheel(fig, 13.3 / W, 0.885)
    fig.text(0.3 / W, 0.965, "State diagram of squares under circular polarization", fontsize=15,
             fontweight="bold", color=INK, va="center")
    fig.text(0.3 / W, 0.935, "Colour: energy per loaded contact, dense from 1.3 (bar). Dense points split by 16x "
             "slab and random starts; at φ 0.5-0.6 untested points\ntake the side of the dashed line. One seed, "
             "random start, 1500 s; 16x box for φ ≤ 0.25, 4x above. Snapshots: last frame, light-field-size window.",
             fontsize=9.5, color=MUTED, va="top")
    h = [plt.Line2D([], [], ls="none", marker=MK[k][0], ms=MK[k][1], mfc=MK[k][2], mec=INK if k == "F" else MK[k][3],
                    mew=1.2, label=STATES_DENSE[k]) for k in ("F", "P")]
    h += [plt.Line2D([], [], ls="none", marker="s", ms=9.0, mew=1.2, label=DENSE_NAME[k],
                     **{**DENSE_MK[k], **({"mec": INK} if k in ("S", None) else {})}) for k in ("F", "U", "S", None)]
    h.append(plt.Line2D([], [], **EDGE_STYLE, label="End of phase separation"))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.8 / W, 0.01), ncol=4, frameon=False,
               fontsize=10, labelcolor=INK, handletextpad=0.3, columnspacing=1.4)
    return fig


def figure(t, long):
    W, H = 17.4, 9.6
    fig = plt.figure(figsize=(W, H), facecolor="white")
    box_ = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])       # in inches
    axd = box_(0.8, 0.2 * H, 6.6, 0.64 * H)
    mesh = diagram(axd, t, long)
    cax = box_(7.55, 0.2 * H, 0.16, 0.64 * H)
    cb = fig.colorbar(mesh, cax=cax, ticks=E_TICKS)
    cb.ax.set_yticklabels([f"{v:g}" for v in E_TICKS])
    cb.ax.minorticks_off()
    cb.ax.axhline(TH_DENSE["E_contact"], color=INK, lw=1.6)                  # the cut of the dense phase
    cb.set_label("Energy per loaded contact $E_{contact}$ ($F^2/2k$)", fontsize=10, color=INK)
    cb.ax.tick_params(labelsize=9, colors=MUTED, length=2)
    cb.outline.set_visible(False)
    rules(box_(8.6, 0.2 * H, 3.3, 0.64 * H))
    S_ = 2.3                                                                   # snapshot size [in]
    for i, (st, p, rt, title) in enumerate(SNAPS):
        col, row = i % 2, i // 2
        ax = box_(12.15 + col * (S_ + 0.3), 5.35 - row * 3.43, S_, S_)
        r = t[(t.phi == p) & (t.R_T == rt)].iloc[0]
        if r.state != st:
            raise RuntimeError(f"snapshot phi {p}, R_T {rt}: state {r.state}, expected {st}")
        box = snapshot(ax, st, p, rt, title, RESULTS_DIR / r.batch / r.run)
        if i == 3:
            ax.plot([box * 1e6 - 60, box * 1e6 - 10], [-12, -12], color=INK, lw=2, clip_on=False)
            ax.text(box * 1e6 - 35, -18, "50 µm", ha="center", va="top", fontsize=9, color=INK)
    wheel = fig.add_axes([16.55 / W, 0.865, 0.7 / W, 0.07], projection="polar")
    a = np.linspace(0, 2 * np.pi, 121)
    wheel.bar(a[:-1], 0.35, width=a[1] * 1.02, bottom=0.65, color=heading_colour(a[:-1]), align="edge")
    wheel.set_axis_off()
    fig.text(16.9 / W, 0.857, "heading", ha="center", va="top", fontsize=9, color=MUTED)

    fig.text(0.02 * 15.4 / W, 0.965, "State diagram of squares under circular polarization", fontsize=15,
             fontweight="bold", color=INK, va="center")
    n = {a: (g.N.min(), g.N.max()) for a, g in t.groupby("area")}
    sub = (f"Chosen force 1.135 pN, torque set by $R_T$. Periodic box of 16x the light-field area for φ ≤ 0.25 "
           f"({n[16][0]}-{n[16][1]} particles) and 4x above ({n[4][0]}-{n[4][1]}).\n"
           "No hydrodynamics or friction, almost no noise. One seed per point, random start, 1500 s. "
           "Snapshots: last frame, a window of light-field size.")
    fig.text(0.02 * 15.4 / W, 0.937, sub, fontsize=9.5, color=MUTED, va="top")
    h = [plt.Line2D([], [], ls="none", marker=m, ms=ms, mfc=fc, mec=INK if k == "F" else ec,
                    label=STATES_DENSE[k]) for k, (m, ms, fc, ec) in MK.items()]
    h.append(plt.Line2D([], [], ls="none", marker="o", ms=16, mfc="none", mec=INK, mew=1.0, label="Ringed: borderline"))
    h.append(plt.Line2D([], [], ls="none", marker="s", ms=5.5, mfc=INK, mec="white",
                        label="Small: 3000 s run differs"))
    h.append(plt.Line2D([], [], **EDGE_STYLE, label="End of phase separation"))
    for s, name in (("S", "phase separated"), ("U", "depends on start"), ("F", "finite domains")):
        h.append(plt.Line2D([], [], ls="none", marker="D", ms=6.0, mec=INK, mew=1.0, label=f"16x box: {name}",
                            **DIAMOND[s]))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.8 / W, 0.03), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK, handletextpad=0.3, columnspacing=1.3)
    return fig


if __name__ == "__main__":
    t, long = large_table(), long_table()
    t.to_csv(OUT / "squares_large_box_table.csv", index=False)
    long.to_csv(OUT / "squares_long_runs.csv", index=False)
    for name, fig in (("squares_phase_diagram", figure(t, long)), ("squares_phase_diagram_clean", figure_clean(t))):
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=200)
        plt.close(fig)
    print(len(t), "points", t.state.value_counts().to_dict(), "borderline", int(t.borderline.sum()))
    print("old rule:", t.state_rho.value_counts().to_dict())
    print(pd.crosstab(t.state_rho, t.state).to_string())
    print(t.pivot(index="phi", columns="R_T", values="state").iloc[::-1].fillna("").to_string())
    print(long[["phi", "R_T", "seed", "E_contact", "E_pot", "L_c", "stopped", "head_on", "state"]].round(3)
          .to_string(index=False))
