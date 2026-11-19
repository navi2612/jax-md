"""Order parameters for the collective runs (COLLECTIVE_PLAN.md, section 5).

Works on any run folder written by ``runs.save_run`` from a spheropolygon swarm
(``centers`` (T,N,2), ``angles`` (T,N), ``box``, ``body_outline`` and ``meta``
with ``kind``/``heading``). Periodic runs only for now: distances use the
minimum image.

    python analysis.py results/collective_b1 [workers] # table of all runs -> summary.csv
    python analysis.py results/collective_b1/b1_...    # one run

Observables, each averaged over the second half of the run (``t_from=0.5``):

``P``            global polar order |<e^{i theta}>|
``S``            global nematic order |<e^{2 i theta}>|
``P_loc``        local polar order: |mean of e^{i theta} over the neighbours
                 within 3 l (self included)|, averaged over particles
``P_loc_rand``   the same with shuffled headings (baseline from small neighbourhoods);
                 P_loc >> P_loc_rand while P ~ 0 means micro-flocks
``contact``      fraction of particles touching another (force-bearing contact,
                 core distance < r_i + r_j + ``tol``)
``active``       fraction of particles that touched anyone in the last
                 ``window`` seconds: ~0 in an absorbing state
``cl_max``       largest contact cluster / N
``cl_mean``      number-weighted mean cluster size (sum n^2 / N)
``speed``        mean |displacement over one sample| / (v0 * dt_sample)
``S_k0``         structure factor averaged over the lowest k shells (|k| < 2 pi/(4 l));
                 -> 0 for a hyperuniform state, ~1 for an ideal gas
``rho_disp``     variance / mean of the count per cell of 3 body sizes: 1 for an
                 ideal gas, >> 1 clustering/MIPS, < 1 more uniform than random
``omega_ratio``  mean turning rate / the set rate (v0/R_T): < 1 when contacts block
                 the rotation (squares pressed face to face)
``lane``         lane order for headings locked along +-x: for each particle the
                 squared imbalance (n_same - n_opp)/(n_same + n_opp) of the particles
                 in a strip |dy| < 0.75 l, |dx| < 5 l, averaged; ``lane_rand`` the same
                 with shuffled directions. Meaningful for the ``linear`` drive only.

Sampling: observables every ``stride_s`` seconds, contacts for ``active`` every
second, whatever the run's sample interval.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import spheropolygon as S
from runs import load_run


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def _rot(P, th):
    """Body-frame points P (V,2) at headings th (M,) -> (M,V,2)."""
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    return np.stack([c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1]], -1)


def _point_seg(p, a, b):
    """Distance from points p (...,2) to segments ab (...,2)."""
    e = b - a
    ee = np.sum(e * e, -1)
    t = np.where(ee > 1e-30, np.clip(np.sum((p - a) * e, -1) / np.maximum(ee, 1e-30), 0, 1), 0)
    return np.linalg.norm(p - (a + t[..., None] * e), axis=-1)


def core_gap(core, xi, xj, ti, tj):
    """Distance between the convex cores of pairs: body i at xi (M,2), heading ti,
    against j at xj (nearest image already applied). Min over vertex-edge both ways."""
    Vi = xi[:, None] + _rot(core, ti)
    Vj = xj[:, None] + _rot(core, tj)
    if len(core) == 1:
        return np.linalg.norm(Vi[:, 0] - Vj[:, 0], axis=-1)
    Ei, Ej = np.roll(Vi, -1, axis=1), np.roll(Vj, -1, axis=1)
    d1 = _point_seg(Vi[:, :, None], Vj[:, None], Ej[:, None]).min((1, 2))
    d2 = _point_seg(Vj[:, :, None], Vi[:, None], Ei[:, None]).min((1, 2))
    return np.minimum(d1, d2)


def contacts(x, th, box, core, r, tol):
    """Pairs (i, j) in force-bearing contact at one frame."""
    reach = np.linalg.norm(core, axis=1).max() + r
    xw = np.mod(x, box)
    xw[xw >= box] = 0.0
    tree = cKDTree(xw, boxsize=box)
    pairs = tree.query_pairs(2 * reach + tol, output_type="ndarray")
    if len(pairs) == 0:
        return pairs
    i, j = pairs.T
    d = xw[j] - xw[i]
    d -= box * np.round(d / box)
    gap = core_gap(core, xw[i], xw[i] + d, th[i], th[j])
    return pairs[gap < 2 * r + tol]


def clusters(n, pairs):
    """Cluster label per particle from contact pairs."""
    if len(pairs) == 0:
        return np.arange(n)
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)[1]


# --------------------------------------------------------------------------
# observables
# --------------------------------------------------------------------------
def structure_factor_low_k(x, box, k_max):
    """S(k) averaged over all box wavevectors with 0 < |k| < k_max."""
    m = int(np.ceil(k_max * box / (2 * np.pi)))
    g = np.arange(-m, m + 1)
    kx, ky = np.meshgrid(g, g, indexing="ij")
    k = 2 * np.pi / box * np.c_[kx.ravel(), ky.ravel()]
    kn = np.linalg.norm(k, axis=1)
    k = k[(kn > 0) & (kn < k_max)]
    rho = np.exp(1j * x @ k.T).sum(0)
    return float(np.mean(np.abs(rho) ** 2) / len(x))


def local_polar(x, th, box, r_loc, rng):
    """(local polar order, the same with shuffled headings). Small neighbourhoods
    give a sizeable value even for random headings, hence the baseline."""
    xw = np.mod(x, box)
    xw[xw >= box] = 0.0
    tree = cKDTree(xw, boxsize=box)
    nb = tree.query_ball_point(xw, r_loc)
    z = np.exp(1j * th)
    zs = rng.permutation(z)
    return (float(np.mean([abs(z[idx].mean()) for idx in nb])),
            float(np.mean([abs(zs[idx].mean()) for idx in nb])))


def lane_order(x, th, box, l, rng):
    """(lane order, the same with shuffled directions); direction = sign(cos theta)."""
    xw = np.mod(x, box)
    xw[xw >= box] = 0.0
    tree = cKDTree(xw, boxsize=box)
    pairs = tree.query_pairs(5 * l, output_type="ndarray")
    sgn = np.where(np.cos(th) >= 0, 1, -1)
    if len(pairs) == 0:
        return 0.0, 0.0
    i, j = pairs.T
    d = xw[j] - xw[i]
    d -= box * np.round(d / box)
    keep = np.abs(d[:, 1]) < 0.75 * l
    i, j = i[keep], j[keep]

    def order(s):
        same = s[i] == s[j]
        n_s = np.bincount(i, same, len(s)) + np.bincount(j, same, len(s))
        n_o = np.bincount(i, ~same, len(s)) + np.bincount(j, ~same, len(s))
        n = n_s + n_o
        m = n > 0
        return float(np.mean(((n_s[m] - n_o[m]) / n[m]) ** 2)) if m.any() else 0.0

    return order(sgn), order(rng.permutation(sgn))


def density_dispersion(x, box, cell):
    """Variance / mean of the particle count per cell: 1 for an ideal gas,
    > 1 clustered, < 1 more uniform than random."""
    nc = max(int(box // cell), 2)
    h, _, _ = np.histogram2d(*(np.mod(x, box).T), bins=nc, range=[[0, box], [0, box]])
    return float(h.var() / max(h.mean(), 1e-12))


def analyze(run_dir, t_from=0.5, stride_s=5.0, window=50.0, tol=0.02e-6, verbose=False):
    """Time series and second-half means of all observables for one run."""
    run_dir = Path(run_dir)
    run = load_run(run_dir)
    meta = run["meta"]
    X, TH, box = run["centers"], run["angles"], float(run["box"])
    T, N = TH.shape
    dt_s = float(meta.get("T_sample_s", 1.0))
    core, r = S.core_of(meta["kind"], meta.get("heading", "tip"))
    l = S.SIDE
    v0 = float(meta.get("F_N", meta["drive"].get("F_body_N", [1.135e-12])[0])) \
        / float(meta["resistance_body"][0][0])

    stride = max(1, int(round(stride_s / dt_s)))          # frames between observables
    every = max(1, int(round(1.0 / dt_s)))                # frames between contact checks
    out = {k: [] for k in ("t", "P", "S", "P_loc", "contact", "cl_max", "cl_mean",
                           "S_k0", "rho_disp", "P_loc_rand", "lane", "lane_rand")}
    touched = np.zeros((T, N), bool)
    rng = np.random.default_rng(0)
    # contacts every sample in the late window so "active" is exact there
    t_late = int(t_from * T)
    for f in range(T):
        if f % stride and (f % every or f < t_late - int(window / dt_s)):
            continue
        pairs = contacts(X[f], TH[f], box, core, r, tol)
        if len(pairs):
            touched[f, pairs[:, 0]] = True
            touched[f, pairs[:, 1]] = True
        if f % stride:
            continue
        lab = clusters(N, pairs)
        sizes = np.bincount(lab)
        z = np.exp(1j * TH[f])
        out["t"].append(f * dt_s)
        out["P"].append(abs(z.mean()))
        out["S"].append(abs((z ** 2).mean()))
        pl, pl0 = local_polar(X[f], TH[f], box, 3 * l, rng)
        out["P_loc"].append(pl)
        out["P_loc_rand"].append(pl0)
        out["contact"].append(touched[f].mean())
        out["cl_max"].append(sizes.max() / N)
        out["cl_mean"].append(float((sizes ** 2).sum() / N))
        out["S_k0"].append(structure_factor_low_k(X[f], box, 2 * np.pi / (4 * l)))
        out["rho_disp"].append(density_dispersion(X[f], box, 3 * l))
        ln, ln0 = lane_order(X[f], TH[f], box, l, rng)
        out["lane"].append(ln)
        out["lane_rand"].append(ln0)
        if verbose and len(out["t"]) % 20 == 0:
            print(f"  t={f * dt_s:.0f} s", flush=True)

    ts = {k: np.asarray(v) for k, v in out.items()}
    disp = np.diff(X, axis=0)
    disp -= box * np.round(disp / box)
    speed = np.linalg.norm(disp, axis=-1).mean(1) / (v0 * dt_s)
    ts["speed"] = speed
    nw = max(int(window / dt_s), 1)
    active = np.array([touched[max(f - nw, 0):f + 1].any(0).mean()
                       for f in range(t_late, T, every)])

    late = ts["t"] >= t_from * T * dt_s
    summary = {k: float(ts[k][late].mean()) for k in out if k != "t"}
    summary["speed"] = float(speed[t_late:].mean())
    summary["active"] = float(active.mean())
    # drift: change between the 3rd and 4th quarter of the run, relative to the
    # observable's size; > ~0.1 means the run is not yet stationary
    q3 = (ts["t"] >= 0.5 * T * dt_s) & (ts["t"] < 0.75 * T * dt_s)
    q4 = ts["t"] >= 0.75 * T * dt_s
    drift = {k: abs(ts[k][q4].mean() - ts[k][q3].mean())
             / max(abs(ts[k][q4].mean()), 0.05)
             for k in ("contact", "cl_max", "rho_disp", "S_k0", "P_loc")}
    summary.update({f"drift_{k}": float(v) for k, v in drift.items()})
    summary["drift"] = float(max(drift.values()))
    rt = meta.get("R_T_m")
    turn = np.unwrap(TH, axis=0)
    omega = float(np.mean(turn[-1] - turn[t_late]) / ((T - 1 - t_late) * dt_s))
    w_set = None if rt is None else v0 / float(rt)
    summary.update({"run": run_dir.name, "kind": meta["kind"], "phi": meta.get("phi"),
                    "N": N, "R_T_um": None if rt is None else float(rt) * 1e6,
                    "boundary": meta.get("boundary"),
                    "drive_kind": meta.get("drive_kind", "circle"),
                    "Lambda": meta.get("Lambda"), "kappa": meta.get("kappa"),
                    "omega": omega,
                    "omega_ratio": None if not w_set else omega / w_set})
    return summary, ts


VERSION = 2          # bump when observables change: older caches are recomputed

KEYS = ["kind", "drive_kind", "phi", "R_T_um", "Lambda", "kappa", "N", "P", "S",
        "P_loc", "P_loc_rand", "contact", "active", "cl_max", "cl_mean", "speed",
        "omega_ratio", "S_k0", "rho_disp", "lane", "lane_rand", "drift", "run"]


def _analyze_and_cache(d, kw):
    """Worker: analyze one run folder and write its cache files."""
    print(f"analyzing {d.name}", flush=True)
    try:
        s, ts = analyze(d, **kw)
    except Exception as e:                        # one bad run must not stop the table
        print(f"ERROR analyzing {d.name}: {e!r}", flush=True)
        return None
    s["version"] = VERSION
    (d / "analysis.json").write_text(json.dumps(s, indent=2))
    np.savez_compressed(d / "analysis_timeseries.npz", **ts)
    print(f"done {d.name}", flush=True)
    return s


def summarize_dir(batch_dir, workers=1, **kw):
    """Analyze every run in ``batch_dir`` (cached in each run's analysis.json),
    ``workers`` runs in parallel, and write ``summary.csv``."""
    batch_dir = Path(batch_dir)
    # metadata.json is written after trajectory.npz, so its presence means the
    # run folder is complete
    dirs = sorted(p for p in batch_dir.iterdir() if (p / "metadata.json").exists())
    def fresh(d):
        c = d / "analysis.json"
        return c.exists() and json.loads(c.read_text()).get("version") == VERSION
    todo = [d for d in dirs if not fresh(d)]
    if workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            list(ex.map(_analyze_and_cache, todo, [kw] * len(todo)))
    else:
        for d in todo:
            _analyze_and_cache(d, kw)
    rows = [json.loads((d / "analysis.json").read_text())
            for d in dirs if (d / "analysis.json").exists()]
    with open(batch_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else str(v)


if __name__ == "__main__":
    p = Path(sys.argv[1])
    if (p / "trajectory.npz").exists():
        s, _ = analyze(p, verbose=True)
        for k in KEYS:
            print(f"{k:>8}: {_fmt(s.get(k))}")
    else:
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        rows = summarize_dir(p, workers=workers)
        print("\t".join(KEYS[:-1]))
        for s in rows:
            print("\t".join(_fmt(s.get(k)) for k in KEYS[:-1]))
