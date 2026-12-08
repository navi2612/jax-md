"""Figure of the two-peak test at the phase-separated point (phi 0.5, R_T 40 um, 16x box).

    python validity_checks/b12_density_plot.py   # -> results/validity_check/b12_density_plot.{png,pdf}

A: a window of the last frame (9000 s) with a few measuring circles of radius 3 l and the local area fraction in
   each: squares whose centre lies inside x area of one square / area of the circle.
B: histogram of that local area fraction (4000 random circles x 25 frames, as dens.one) at the phase-separated point
   against R_T 20 um in the same box (finite clusters): two peaks against one.
C: the same point over time (3000, 6000, 9000 s from the random start) and the slab start at 3000 s.
The histogram is the one dens.one tests (same sampling, seed and smoothing), shown as a density in area fraction.
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import spheropolygon as S
from runs import load_run
from state_diagrams import GRID, INK, MUTED
from b7 import R, l

RAD = 3
B11 = R / "collective_b11"; B12 = R / "collective_b12"
RT40 = next(B11.glob("b11_*_square_phi0.50_RT40_A16_T3000"))
RT20 = next(B11.glob("b11_*_square_phi0.50_RT20_A16_T3000"))
CONT = next(B12.glob("b12_*_square_phi0.50_RT40_A16_T6000_cont"))
SLAB = next(B12.glob("b12_*_square_phi0.50_RT40_A16_T3000_slab"))
BLUE = {3000: "#9dc8f7", 6000: "#338ced", 9000: "#1757ac"}     # blue ramp of the diagram: later = darker


def histogram(a):
    """Smoothed histogram of the local area fraction, as in dens.one: -> (area fraction, density, peaks, dip)."""
    d, f0, f1 = a
    q = load_run(d); X = np.asarray(q["centers"]); box = float(q["box"])
    rng = np.random.default_rng(0); v = []
    for f in np.linspace(f0, f1, 25).astype(int):
        x = np.mod(X[f], box); x[x >= box] = 0
        p = rng.random((4000, 2)) * box
        v.append(cKDTree(x, boxsize=box).query_ball_point(p, RAD * l, return_length=True))
    v = np.concatenate(v); u = S.AREA / (np.pi * (RAD * l) ** 2)
    h = np.bincount(v, minlength=int(1.2 / u) + 1).astype(float); h /= h.sum()
    g = gaussian_filter1d(h, 0.04 / u, mode="nearest")
    return np.arange(len(h)) * u, g / u


def window(d, frame, side=40):
    """Squares of one frame in a window of side x side l centred on the interface, and measuring circles."""
    q = load_run(d); X = np.asarray(q["centers"])[frame]; th = np.asarray(q["angles"])[frame]; box = float(q["box"])
    x = np.mod(X, box); x[x >= box] = 0
    tree = cKDTree(x, boxsize=box)
    phi = lambda p: tree.query_ball_point(p, RAD * l, return_length=True) * S.AREA / (np.pi * (RAD * l) ** 2)
    # centre: the grid point whose window has its dense share closest to one half
    g = np.linspace(0, box, 24, endpoint=False)
    G = np.array([(a, b) for a in g for b in g])
    rng = np.random.default_rng(1); off = (rng.random((400, 2)) - 0.5) * side * l
    share = [np.mean(phi(np.mod(c + off, box)) > 0.55) for c in G]
    c = G[int(np.argmin(np.abs(np.array(share) - 0.5)))]
    rel = (x - c + box / 2) % box - box / 2                   # positions relative to the centre, periodic
    k = (np.abs(rel) < side * l / 2 + l).all(1)
    o = np.asarray(q["body_outline"])
    cs, sn = np.cos(th[k])[:, None], np.sin(th[k])[:, None]
    body = np.stack([cs * o[:, 0] - sn * o[:, 1], sn * o[:, 0] + cs * o[:, 1]], -1)
    polys = (rel[k, None] + body) / l
    # measuring circles inside the window, chosen to span the range of local area fractions
    cand = rng.random((3000, 2)) * (side - 2 * RAD - 2) * l - (side / 2 - RAD - 1) * l
    pc = phi(np.mod(cand + c, box))
    circles = []
    for target in (0.05, 0.3, 0.6, 0.95):
        for i in np.argsort(np.abs(pc - target)):
            if all(np.hypot(*(cand[i] - cc)) > 2 * RAD * l + 1.5 * l for cc, _ in circles):
                circles.append((cand[i], pc[i])); break
    return polys, [(cc / l, p) for cc, p in circles], side


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=3, color=GRID)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Local area fraction in a circle of radius 3 sides", fontsize=10, color=INK)
    ax.set_ylabel("Share of circles (density)", fontsize=10, color=INK)
    ax.axvline(0.5, color=GRID, lw=1.0, zorder=0)
    ax.text(0.5, 1.0, "overall φ 0.5", transform=ax.get_xaxis_transform(), fontsize=8.5, color=MUTED,
            ha="center", va="bottom")


if __name__ == "__main__":
    jobs = {"40_9000": (CONT, 5500, 5999), "20_3000": (RT20, 2500, 2999), "40_3000": (RT40, 2500, 2999),
            "40_6000": (CONT, 2500, 2999), "slab": (SLAB, 2500, 2999)}
    with ProcessPoolExecutor(5) as ex:
        H = dict(zip(jobs, ex.map(histogram, jobs.values())))
    polys, circles, side = window(CONT, -1)

    fig = plt.figure(figsize=(15, 5.2), facecolor="white")
    axA = fig.add_axes([0.03, 0.12, 0.27, 0.72]); axB = fig.add_axes([0.37, 0.14, 0.27, 0.68])
    axC = fig.add_axes([0.71, 0.14, 0.27, 0.68])

    axA.add_collection(PolyCollection(polys, facecolors="#c9c8c3", edgecolors="white", linewidths=0.3))
    for (cx, cy), p in circles:
        axA.add_patch(Circle((cx, cy), RAD, fc="none", ec="#1757ac", lw=2.0, zorder=3))
        axA.text(cx, cy, f"{p:.2f}", ha="center", va="center", fontsize=10, fontweight="bold", color=INK, zorder=4,
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    axA.set_xlim(-side / 2, side / 2); axA.set_ylim(-side / 2, side / 2); axA.set_aspect("equal")
    axA.set_xticks([]); axA.set_yticks([])
    for s in axA.spines.values():
        s.set_color(GRID)
    axA.plot([side / 2 - 11, side / 2 - 1], [-side / 2 - 1.2] * 2, color=INK, lw=2, clip_on=False)
    axA.text(side / 2 - 6, -side / 2 - 1.8, "10 sides (100 µm)", ha="center", va="top", fontsize=8.5, color=INK)
    axA.set_title("A  Measuring circles on one frame\n(φ 0.5, $R_T$ 40 µm, 9000 s; part of the 16x box)",
                  loc="left", fontsize=10.5, color=INK)

    c, g = H["40_9000"]; axB.plot(c, g, color=BLUE[9000], lw=2.2, label="$R_T$ 40 µm, 9000 s: two peaks, dip 0.14")
    c20, g20 = H["20_3000"]
    axB.plot(c20, g20, color=MUTED, lw=2.2, label="$R_T$ 20 µm, 3000 s: one peak and a shoulder, dip 0.93")
    i = np.argmax(np.where(c < 0.5, g, 0)); j = np.argmax(np.where(c > 0.5, g, 0))
    axB.annotate("gas", (c[i], g[i]), (c[i] + 0.06, g[i] + 0.25), fontsize=9.5, color=INK, ha="left",
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axB.annotate("dense phase", (c[j], g[j]), (c[j] - 0.1, g[j] - 0.42), fontsize=9.5, color=INK, ha="right",
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axB.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center")
    style(axB); axB.set_ylim(0, 2.6)
    axB.set_title("B  Two peaks against one (16x box, φ 0.5)", loc="left", fontsize=10.5, color=INK, pad=16)

    for t, key in ((3000, "40_3000"), (6000, "40_6000"), (9000, "40_9000")):
        c, g = H[key]; axC.plot(c, g, color=BLUE[t], lw=2.0, label=f"random start, {t} s")
    c, g = H["slab"]; axC.plot(c, g, color=INK, lw=1.6, ls=(0, (4, 2)), label="slab start, 3000 s")
    style(axC); axC.set_ylim(0, 2.6)
    axC.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center")
    axC.set_title("C  Same point over time and from the slab", loc="left", fontsize=10.5, color=INK, pad=16)
    for ext in ("png", "pdf"):
        fig.savefig(R / "validity_check" / f"b12_density_plot.{ext}", dpi=170)
    print("written", R / "validity_check" / "b12_density_plot.png")
    print("circles:", [round(p, 2) for _, p in circles])
