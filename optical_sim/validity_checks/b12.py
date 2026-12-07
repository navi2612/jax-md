"""b12: full or arrested phase separation at phi 0.5, R_T 40 um, 16x box (COLLECTIVE_PLAN.md, "b12").

    python validity_checks/b12.py     # prints, writes results/validity_check/b12_{time,density,exchange,motility}.csv

Runs: the b11 16x run (0-3000 s) and its continuation (b12 "_cont", 3000-9000 s) as one series, the b12 slab start,
and for the motility signatures also every b11 run. Missing runs are skipped, so the motility part already works
on b11 before b12 is back.

1. time (b12_time.csv): per 250 s window as in b11.py (hysteresis.series): largest cluster / N, rho_disp, L [l],
   box-scale modes. The windows of the continuation are shifted by its t_offset_s (3000 s).
2. density (b12_density.csv): two-peak test of dens.py at 3 and 5 l and the dense share (lever.f_dense), in
   2500-2999, 5500-5999 and 8500-8999 s of the combined series and 1000-1499 and 2500-2999 s of the slab.
3. exchange (b12_exchange.csv): do particles move between the phases? Local area fraction phi_loc of a particle:
   particles within 3 l of it x particle area / disk area. Deep in the dense phase: phi_loc > 0.75; deep in the gas:
   phi_loc < 0.35 (peaks at about 0.14 and 0.95; the margins keep particles that only flicker at the interface from
   counting). Every 10 s, against a reference frame t_ref: the start of the slab and of the continuation, and
   1500 s in the b11 run (its random start has no dense phase at t = 0):
     dense_now    share of all particles with phi_loc > 0.55 (lever.CUT)
     gas_now_d    of the particles deep in the dense phase at the start: share deep in the gas now
     ever_gas     the same, at any sampled time so far
     dense_now_g  of the particles deep in the gas at the start: share deep in the dense phase now
     ever_dense   the same, at any sampled time so far
     disp_med     median distance moved by the start-dense particles [l], unwrapped
   Exchange that goes on in the second half means the coexistence is dynamic, not stuck.
4. motility (b12_motility.csv), 25 frames in the last 500 s of every run, in bins of phi_loc (width 0.05):
     speed  mean |r(t + 2 s) - r(t)| / (2 s v0). A free swimmer gives about 1 (the chord of 4.8 um on a circle of
            R_T >= 20 um is within 0.2 % of the arc); blocked particles give about 0
     pol    mean u . grad(phi) / |grad(phi)|; u the heading (propulsion along the body x axis), phi the area
            fraction on a grid of l/2, smoothed by a Gaussian of 2 l. MIPS: > 0 at the interface (particles push
            into the dense phase), about 0 deep inside both phases
     share  fraction of the particles in the bin
   and per run (b12_motility_runs.csv) the polar order |<u>| of the deep-dense and the deep-gas particles. Random
   headings give about 1 / sqrt(n); alignment would show as a larger value.
"""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np, pandas as pd, spheropolygon as S
from scipy.spatial import cKDTree
from b7 import load, R, l
import hysteresis as H, dens, lever

RAD = 3 * l
DEEP_GAS, DEEP_DENSE = 0.35, 0.75
BINS = np.round(np.arange(0, 1.05, 0.05), 2)


def finished(folder, pattern):
    return [d for d in sorted((R / folder).glob(pattern)) if (d / "trajectory.npz").exists()]


def meta(d):
    return json.loads((d / "metadata.json").read_text())


def name(d):
    m = meta(d); n = d.name
    s = f"{d.parent.name[-3:]}:phi{m['phi']:.2f}_RT{round(m['R_T_m'] * 1e6, 1):g}_A{m.get('area_factor', 1)}"
    s += f"_s{m.get('seed', 0)}" if m.get("seed", 0) else ""
    s += "_stiff" if "_k4" in n else ""
    s += {"slab": "_slab", "continue": "_cont"}.get(m.get("start", "random"), "")
    return s


def offset(d):
    return float(meta(d).get("start_spec", {}).get("t_offset_s", 0.0))


SRC = finished("collective_b11", "b11_*_square_phi0.50_RT40_A16_T3000")
CONT = finished("collective_b12", "b12_*_square_phi0.50_RT40_A16_T6000_cont")
SLAB = finished("collective_b12", "b12_*_square_phi0.50_RT40_A16_T3000_slab")
# (series name, run, time offset): the continuation joins its source
SERIES = [("16x random", d, 0.0) for d in SRC] + [("16x random", d, offset(d)) for d in CONT] \
    + [("16x slab", d, 0.0) for d in SLAB]
MOTILITY = finished("collective_b11", "b11_*") + CONT + SLAB
# exchange against a reference frame: the start of the slab and of the continuation; 1500 s in the b11 run, whose
# random start has no dense phase at t = 0
EXCHANGE = [(s, d, t0, 1500 if (s == "16x random" and not t0) else 0) for s, d, t0 in SERIES]


def wrap(x, box):
    x = np.mod(x, box); x[x >= box] = 0
    return x


def local_phi(x, box):
    return cKDTree(x, boxsize=box).query_ball_point(x, RAD, return_length=True) * S.AREA / (np.pi * RAD ** 2)


def series(a):
    sname, d, t0 = a
    out = []
    for r in H.series((sname, d)):
        if r[3] == "t=0":
            if not t0:                                   # the continuation's first frame is the source's last
                out.append(r)
            continue
        w0, w1 = map(int, r[3].split("-"))
        out.append((*r[:3], f"{w0 + int(t0)}-{w1 + int(t0)}", *r[4:]))
    return out


def density(a):
    sname, d, t0, rad, w0, w1 = a
    r = dens.one((d, rad, w0, w1))
    r["f_dense"] = lever.f_dense(d, (w0, w1)) if rad == 3 else np.nan
    r.update(series=sname, window=f"{w0 + int(t0)}-{w1 + int(t0)}")
    return r


def exchange(a):
    sname, d, t0, ref = a
    X, TH, box, m = load(d); T, N = TH.shape
    p0 = local_phi(wrap(X[ref], box), box)
    dense0, gas0 = p0 > DEEP_DENSE, p0 < DEEP_GAS
    ever_gas, ever_dense = np.zeros(N, bool), np.zeros(N, bool)
    disp = np.zeros((N, 2)); prev = X[ref].astype(float); rows = []
    for f in range(ref + 1, T):
        x = X[f].astype(float); dx = x - prev; dx -= box * np.round(dx / box); disp += dx; prev = x
        if f % 10:
            continue
        p = local_phi(wrap(X[f], box), box)
        ever_gas |= dense0 & (p < DEEP_GAS); ever_dense |= gas0 & (p > DEEP_DENSE)
        rows.append(dict(series=sname, t_ref=ref + int(t0), t=f + int(t0), dense_now=(p > lever.CUT).mean(),
                         gas_now_d=(p[dense0] < DEEP_GAS).mean(), ever_gas=ever_gas[dense0].mean(),
                         dense_now_g=(p[gas0] > DEEP_DENSE).mean(), ever_dense=ever_dense[gas0].mean(),
                         disp_med=np.median(np.hypot(*disp[dense0].T)) / l, n_dense0=int(dense0.sum()),
                         n_gas0=int(gas0.sum())))
    return rows


def motility(d):
    X, TH, box, m = load(d); T, N = TH.shape
    assert m["T_sample_s"] == 1.0
    v0 = m["F_N"] / m["resistance_body"][0][0]
    n = int(round(box / (l / 2))); h = box / n
    k = 2 * np.pi * np.fft.fftfreq(n, d=h); kx, ky = np.meshgrid(k, k, indexing="ij")
    G = np.exp(-0.5 * (kx ** 2 + ky ** 2) * (2 * l) ** 2)
    P, V, Q, pol_d, pol_g = [], [], [], [], []
    for f in np.linspace(T - 500, T - 3, 25).astype(int):
        x = wrap(X[f], box); p = local_phi(x, box)
        dx = X[f + 2].astype(float) - X[f]; dx -= box * np.round(dx / box)
        i = np.floor(x / h).astype(int) % n
        rho = np.zeros((n, n)); np.add.at(rho, (i[:, 0], i[:, 1]), S.AREA / h ** 2)
        F = np.fft.fft2(rho) * G
        gx, gy = np.fft.ifft2(1j * kx * F).real[i[:, 0], i[:, 1]], np.fft.ifft2(1j * ky * F).real[i[:, 0], i[:, 1]]
        u = np.c_[np.cos(TH[f]), np.sin(TH[f])]
        g = np.hypot(gx, gy); ok = g > 1e-12 * g.max()
        q = np.full(N, np.nan); q[ok] = (u[ok, 0] * gx[ok] + u[ok, 1] * gy[ok]) / g[ok]
        P.append(p); V.append(np.hypot(*dx.T) / (2 * v0)); Q.append(q)
        for sel, out in ((p > DEEP_DENSE, pol_d), (p < DEEP_GAS, pol_g)):
            out.append((np.linalg.norm(u[sel].mean(0)) if sel.sum() else np.nan, sel.sum()))
    P, V, Q = map(np.concatenate, (P, V, Q))
    b = np.digitize(P, BINS) - 1; rows = []
    for j in range(len(BINS) - 1):
        s = b == j
        if s.sum():
            rows.append(dict(run=name(d), phi_loc=BINS[j] + 0.025, speed=V[s].mean(), pol=np.nanmean(Q[s]),
                             share=s.mean()))
    pd_, pg = np.array(pol_d), np.array(pol_g)
    per_run = dict(run=name(d), window=f"{T - 500}-{T - 1}", polar_dense=np.nanmean(pd_[:, 0]),
                   n_dense=pd_[:, 1].mean(), polar_gas=np.nanmean(pg[:, 0]), n_gas=pg[:, 1].mean(),
                   speed_dense=V[P > DEEP_DENSE].mean(), speed_gas=V[P < DEEP_GAS].mean())
    return rows, per_run


if __name__ == "__main__":
    SP = R / "validity_check"; SP.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    print("series runs:", [(s, d.name, t0) for s, d, t0 in SERIES])
    print("motility runs:", len(MOTILITY))
    windows = {0.0: [(2500, 2999)], 3000.0: [(2500, 2999), (5500, 5999)]}
    D = [(s, d, t0, rad, *w) for s, d, t0 in SERIES for rad in (3, 5)
         for w in ([(1000, 1499), (2500, 2999)] if "slab" in s else windows.get(t0, []))]
    with ProcessPoolExecutor(8) as ex:
        t = pd.DataFrame([x for o in ex.map(series, SERIES) for x in o],
                         columns="phi RT series window clmax clmean rho L mode_x mode_y".split())
        e = pd.DataFrame(list(ex.map(density, D)))
        x = pd.DataFrame([r for o in ex.map(exchange, EXCHANGE) for r in o])
        mo = list(ex.map(motility, MOTILITY))
    mb = pd.DataFrame([r for rows, _ in mo for r in rows]); mr = pd.DataFrame([p for _, p in mo])
    for df, f in ((t, "time"), (e, "density"), (x, "exchange"), (mb, "motility"), (mr, "motility_runs")):
        df.to_csv(SP / f"b12_{f}.csv", index=False)

    if not t.empty:
        for v in ("clmax", "L", "rho", "mode_x", "mode_y"):
            print(f"\n## {v}"); print(t.pivot_table(index="window", columns="series", values=v, sort=False).round(2).to_string())
    if not e.empty:
        print("\n## two-peak test"); print(e[["series", "window", "rad", "lo", "hi", "dip", "dip_halves", "f_dense"]]
                                        .sort_values(["rad", "series", "window"]).round(2).to_string(index=False))
    if not x.empty:
        print("\n## exchange (every 250 s)"); print(x[x.t % 250 == 0].round(3).to_string(index=False))
    print("\n## motility: speed / v0 against phi_loc"); print(mb.pivot_table(index="run", columns="phi_loc", values="speed").round(2).to_string())
    print("\n## motility: heading towards denser (pol) against phi_loc"); print(mb.pivot_table(index="run", columns="phi_loc", values="pol").round(2).to_string())
    print("\n## per run"); print(mr.round(3).to_string(index=False))
