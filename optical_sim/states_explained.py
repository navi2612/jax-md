"""How the three states of the squares diagram are measured, drawn on real runs.

    python states_explained.py      # -> results/state_diagrams/states_explained.png
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPTSIM_X64", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, Wedge

import analysis as A
import spheropolygon as S
from runs import RESULTS_DIR, load_run
from squares_map import OUT, RTS, TH, table
from state_diagrams import GRID, INK, MUTED, STOPPED, WINDOW_S

# states of the old rule (squares_map.classify, rho_disp >= 1): name and colour
ST = {"E": ("Even", "#6f6e68"), "P": ("Head-on pairs", "#b52a2a"), "C": ("Clustered", "#257de0")}
UM = 1e6
CELL = 3 * S.SIDE


def load(phi, rt):
    lab = f"square_phi{phi:.2f}_RT{rt:g}" if round(phi, 2) == phi else f"square_phi{phi:.3f}_RT{rt:g}"
    d, = [p for b in ("collective_b1", "collective_b4") for p in (RESULTS_DIR / b).glob(f"*_{lab}")]
    q = load_run(d)
    m = q["meta"]
    v0 = float(m["F_N"]) / float(m["resistance_body"][0][0])
    return np.asarray(q["centers"]), np.asarray(q["angles"]), float(q["box"]), v0, np.asarray(q["body_outline"])


def bodies(x, th, o):
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    return (x[:, None] + np.stack([c * o[:, 0] - s * o[:, 1], s * o[:, 0] + c * o[:, 1]], -1)) * UM


def clean(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=7, fontweight="bold")
    ax.tick_params(labelsize=9, colors=MUTED, length=3, color=GRID)
    for s in ax.spines.values():
        s.set_color(GRID)


def box_axes(ax, box, title):
    clean(ax, title)
    ax.set_xlim(0, box * UM)
    ax.set_ylim(0, box * UM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def panel_stopped(ax):
    X, TH_, box, v0, o = load(0.175, 7.5)
    d = np.diff(X[-WINDOW_S - 1:], axis=0)
    d -= box * np.round(d / box)
    q = np.linalg.norm(d, axis=-1).mean(0) / v0                # path speed over the last 20 s, / v0
    st = q < STOPPED
    x = np.mod(X[-1], box)
    box_axes(ax, box, "1  Is a particle stopped?")
    ax.add_collection(PolyCollection(bodies(x, TH_[-1], o), facecolors=np.where(st, "#b52a2a", "#c9c7c0").tolist(),
                                     edgecolors="white", linewidths=0.3))
    ax.set_xlabel(f"red: average speed below {STOPPED:g} v₀ over 20 s\nhere {st.mean():.0%}  (φ 0.175, $R_T$ 7.5 µm)",
                  fontsize=9.5, color=INK)
    return float(st.mean())


def panel_headon(ax):
    clean(ax, "2  Do touching squares face each other?")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    sq = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    for cx, th, sgn in ((-.62, 12, 1), (.62, -10, -1)):
        a = np.deg2rad(th)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        ax.add_patch(plt.Polygon(sq @ R.T * 0.98 + [cx, 0], fc="#f0c9c5", ec="#b52a2a", lw=1.4, zorder=1))
        base = 0 if sgn > 0 else 180
        ax.add_patch(Wedge((cx, 0), 0.6, base - np.degrees(np.arccos(.8)), base + np.degrees(np.arccos(.8)),
                           fc="#b52a2a", alpha=0.14, ec="none", zorder=2))
        e = np.array([np.cos(a), np.sin(a)]) * sgn
        ax.annotate("", (cx + .42 * e[0], .42 * e[1]), (cx, 0),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8), zorder=4)
    ax.annotate("", (0.62, -.82), (-.62, -.82), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3))
    ax.text(0, -.9, "û  (from i to j)", ha="center", va="top", fontsize=10, color=MUTED)
    ax.text(-.75, .75, "i,  heading êᵢ", ha="center", fontsize=10, color=INK)
    ax.text(.75, .75, "j,  heading êⱼ", ha="center", fontsize=10, color=INK)
    ax.set_xlabel("head-on if both headings point at the other within 37°", fontsize=9.5, color=INK)


def panel_cells(ax, phi, rt, title):
    X, TH_, box, _, o = load(phi, rt)
    nc = max(int(box // CELL), 2)
    x = np.mod(X[-1], box)
    h, _, _ = np.histogram2d(*x.T, bins=nc, range=[[0, box], [0, box]])
    box_axes(ax, box, title)
    ax.imshow(h.T, origin="lower", extent=[0, box * UM] * 2, cmap="Blues", vmin=0, vmax=14, zorder=0)
    ax.add_collection(PolyCollection(bodies(x, TH_[-1], o), facecolors="#0b0b0b66", edgecolors="none", zorder=2))
    for i in range(1, nc):
        ax.axhline(i * box * UM / nc, color="white", lw=0.9, zorder=1)
        ax.axvline(i * box * UM / nc, color="white", lw=0.9, zorder=1)
    ax.set_xlabel(f"φ {phi:g}, $R_T$ {rt:g} µm.  This frame: variance / mean = {h.var() / h.mean():.2f}",
                  fontsize=9.5, color=INK)
    return h.var() / h.mean(), nc


def panel_hist(ax, pts):
    """Particles per cell over the second half, against random (Poisson) counts with the same mean."""
    clean(ax, "3c  The counts behind 3a and 3b")
    for (phi, rt), c in pts:
        X, _, box, _, _ = load(phi, rt)
        nc = max(int(box // CELL), 2)
        n = np.concatenate([np.histogram2d(*np.mod(X[f], box).T, bins=nc, range=[[0, box], [0, box]])[0].ravel()
                            for f in range(len(X) // 2, len(X), 25)]).astype(int)
        k = np.arange(0, 15)
        ax.plot(k, np.bincount(n, minlength=15)[:15] / len(n), "o-", color=c, lw=2, ms=5, mec="white",
                label=f"φ {phi:g}, {rt:g} µm: var / mean {DISP[(phi, rt)]:.2f}")
        p = np.exp(-n.mean()) * np.cumprod(np.r_[1, n.mean() / k[1:]])
        ax.plot(k, p, ls=(0, (2, 2)), color=c, lw=1.3)
    ax.plot([], [], ls=(0, (2, 2)), color=MUTED, lw=1.3, label="random placement, same mean")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, None)
    ax.set_xlabel("Particles in a cell", fontsize=9.5, color=INK)
    ax.set_ylabel("Fraction of cells", fontsize=10, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")


def panel_rule(ax):
    clean(ax, "4  The rule, in this order")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def b(y, txt, fc, c, x=0.1, w=5.9, h=2.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.25", fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.5, color=c)

    b(7.5, "stopped ≥ 25 %  and\nhead-on pairs ≥ 30 %", "#e4e3de", INK)
    b(4.2, "cell variance / mean ≥ 1", "#e4e3de", INK)
    for y, s in ((7.5, "P"), (4.2, "C"), (0.9, "E")):
        n, c = ST[s][0], ST[s][1]
        b(y, n, c, "white", x=7.2, w=2.7) if s != "E" else b(y, n, c, "white", x=0.1, w=5.9)
    for y in (8.5, 5.2):
        ax.annotate("", (7.1, y), (6.1, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
        ax.text(6.6, y + 0.2, "yes", ha="center", fontsize=8.5, color=INK)
    for y0, y1 in ((7.4, 6.35), (4.1, 3.05)):
        ax.annotate("", (3.05, y1), (3.05, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
        ax.text(3.25, (y0 + y1) / 2, "no", va="center", fontsize=8.5, color=INK)


def crossing(x, y):
    """log-interpolated x values where y passes 1."""
    lx = np.log10(x)
    return [10 ** (lx[i] + (1 - y[i]) / (y[i + 1] - y[i]) * (lx[i + 1] - lx[i]))
            for i in range(len(x) - 1) if (y[i] - 1) * (y[i + 1] - 1) < 0]


def panel_line(ax, t, phi, curves, title, note):
    clean(ax, title)
    d = t[t.phi.round(3) == phi].sort_values("R_T")
    x = d.R_T.values
    ys = {}
    for lab, f, c in curves:
        y = f(d)
        ys[lab] = y
        ax.plot(x, y, "o-", color=c, lw=2, ms=6, mec="white", label=lab)
    ax.axhline(1, color=INK, lw=1)
    cr = crossing(x, np.minimum.reduce(list(ys.values())) if note == "P" else np.maximum.reduce(list(ys.values())))
    for v in cr:
        ax.axvline(v, color=ST[note][1], lw=1.6, ls=(0, (4, 2)))
        ax.text(v * 1.03, 0.06, f"{v:.1f} µm", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([5, 7.5, 10, 15, 20, 40, 80], ["5", "7.5", "10", "15", "20", "40", "80"])
    ax.minorticks_off()
    ax.set_ylim(0, 3.1)
    ax.set_xlabel("Turning radius $R_T$ (µm)", fontsize=9.5, color=INK)
    ax.set_ylabel("measured value / its threshold", fontsize=9.5, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right" if note == "C" else "upper right")
    return cr


if __name__ == "__main__":
    t = table()
    fig, axs = plt.subplots(2, 4, figsize=(19, 10.2), facecolor="white")
    fig.subplots_adjust(left=0.035, right=0.985, top=0.87, bottom=0.07, hspace=0.32, wspace=0.24)
    a = axs.ravel()
    s = panel_stopped(a[0])
    panel_headon(a[1])
    e, nc = panel_cells(a[2], 0.4, 5.0, "3a  Count per cell: even")
    c, _ = panel_cells(a[3], 0.325, 20.0, "3b  Count per cell: clustered")
    g = t.set_index([t.phi.round(3), "R_T"])
    DISP = {k: float(g.loc[k, "rho_disp"]) for k in ((0.4, 5.0), (0.325, 20.0))}
    panel_hist(a[4], [((0.4, 5.0), ST["E"][1]), ((0.325, 20.0), ST["C"][1])])
    panel_rule(a[5])
    cr = panel_line(a[6], t, 0.4, [("cell variance / mean", lambda d: d.rho_disp.values / TH["rho_disp"], "#257de0")],
                    "5a  Blue line at φ 0.4", "C")
    pr = panel_line(a[7], t, 0.175, [("stopped / 0.25", lambda d: d.stopped.values / TH["stopped"], "#b52a2a"),
                                     ("head-on / 0.30", lambda d: d.head_on.values / TH["head_on"], "#f47230")],
                    "5b  Red line at φ 0.175", "P")
    fig.suptitle("How the three states and their boundaries are defined", x=0.02, ha="left", fontsize=16,
                 fontweight="bold", color=INK)
    fig.text(0.02, 0.935, "Real runs, 1500 s, box of the light-field area. Panels 1 and 3 show the last frame; the "
             "diagram uses averages over 750-1500 s and, at 14 points, over three seeds.", fontsize=10.5, color=MUTED,
             va="top")
    fig.savefig(OUT / "states_explained.png", dpi=130)
    print("cells per side", nc, "| stopped last window", round(s, 2), "table", round(g.loc[(0.175, 7.5), "stopped"], 2))
    print("frame var/mean", round(e, 2), round(c, 2), "table", *(round(g.loc[k, "rho_disp"], 2) for k in ((.4, 5.0), (.325, 20.0))))
    print("crossings C phi .4", np.round(cr, 2), "P phi .175", np.round(pr, 2))
