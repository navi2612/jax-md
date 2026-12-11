"""Order parameters for the collective runs (COLLECTIVE_PLAN.md, section 5).

Works on any run folder written by ``runs.save_run`` from a spheropolygon swarm
(``centers`` (T,N,2), ``angles`` (T,N), ``box``, ``body_outline`` and ``meta``
with ``kind``/``heading``). Periodic runs only for now: distances use the
minimum image.

    python analysis.py results/collective_b1 [workers] # table of all runs -> summary.csv
    python analysis.py results/collective_b1/b1_...    # one run
    python analysis.py --structure results/collective_b6 [workers]  # -> structure_summary.csv

``--structure`` adds the measures that tell finite clusters from phase separation, the contact
energy per particle and per contact, and the characteristic length L_c (see
``analyze_structure``). It has its own cache (``structure.json``, ``structure.npz``) and
version, so the observables below are not recomputed.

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


def particle_energy(x, th, box, core, r, k):
    """Contact energy of one frame as the model defines it (``spheropolygon.make_interaction``):
    1/2 k max(0, 2 r - d)^2 summed over vertex(i)-edge(j) and vertex(j)-edge(i) of every pair, a
    disk-disk pair counted once. Every particle gets half the energy of each of its pairs (the weighted
    degree of the contact graph of Bickmann et al., J. Chem. Phys. 156, 194904 (2022)).
    -> (energy per particle [J] (N,), number of pairs with energy > 0)."""
    x = np.asarray(x, float)
    th = np.asarray(th, float)
    n = len(th)
    reach = np.linalg.norm(core, axis=1).max() + r
    xw = np.mod(x, box)
    xw[xw >= box] = 0.0
    pairs = cKDTree(xw, boxsize=box).query_pairs(2 * reach, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(n), 0
    i, j = pairs.T
    d = xw[j] - xw[i]
    d -= box * np.round(d / box)
    Vi, Vj = _rot(core, th[i]), d[:, None] + _rot(core, th[j])
    Ei, Ej = np.roll(Vi, -1, axis=1), np.roll(Vj, -1, axis=1)
    gap = np.concatenate([_point_seg(Vi[:, :, None], Vj[:, None], Ej[:, None]).reshape(len(i), -1),
                          _point_seg(Vj[:, :, None], Vi[:, None], Ei[:, None]).reshape(len(i), -1)], 1)
    e = 0.5 * k * (np.maximum(2 * r - gap, 0.0) ** 2).sum(1)
    if len(core) == 1:                      # both directions see the same vertex-vertex term
        e *= 0.5
    return 0.5 * (np.bincount(i, e, n) + np.bincount(j, e, n)), int((e > 0).sum())


def pair_energy(x, th, box, core, r, k):
    """-> (total contact energy of one frame [J], number of pairs with energy > 0); see ``particle_energy``."""
    e, n_loaded = particle_energy(x, th, box, core, r, k)
    return float(e.sum()), n_loaded


def push_rms(meta, TH):
    """sqrt(<|F(theta)|^2>) / F_N over the headings TH (frames, N): the push at the headings the particles
    take. 1 for a push of constant size (circular pol); for linear pol the force of
    ``active_optical.active_force_torque_body`` from FX_pN, FY_pN, phi_pol of the metadata."""
    if meta.get("FX_pN") is None:
        return 1.0
    FX, FY, phi_pol = meta["FX_pN"], meta["FY_pN"], float(meta.get("phi_pol") or 0.0)
    acc = 0.0
    for th in TH:                           # frame by frame: no (frames, N) temporaries
        c, sn = np.cos(phi_pol - th, dtype=float), np.sin(phi_pol - th, dtype=float)
        fx = FX[0] * c * c + FX[1] * sn * sn + FX[2] * sn * c
        fy = FY[0] * c * c + FY[1] * sn * sn + FY[2] * sn * c
        acc += float((fx * fx + fy * fy).sum())
    return float(np.sqrt(acc / TH.size) * 1e-12 / float(meta["F_N"]))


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
    # set rate with the sense of the torque (clockwise for the fitted circular designs), so that the ratio is
    # positive for either sense (2026-12-11; caches written before hold a negative ratio for clockwise runs: b3)
    w_set = None if rt is None else float(np.sign(float(meta.get("tau_Nm") or 1.0))) * v0 / float(rt)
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


# --------------------------------------------------------------------------
# structure: finite clusters vs phase separation (2026-11-25/26), contact energy and L_c (2026-12-07),
# sigma_E (2026-12-11)
# --------------------------------------------------------------------------
STRUCT_VERSION = 3
BIG_CLUSTER = 50                 # particles; "big" cluster for the cluster count
PHI_BINS = np.linspace(0.0, 1.2, 61)


def voronoi_local_phi(x, box, area):
    """Local area fraction of every particle: body area / area of its Voronoi cell,
    with periodic images within a quarter box of the edges."""
    from scipy.spatial import Voronoi
    x = np.mod(x, box)
    m = 0.25 * box
    pts = [x]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                y = x + box * np.array([dx, dy])
                k = (y[:, 0] > -m) & (y[:, 0] < box + m) & (y[:, 1] > -m) & (y[:, 1] < box + m)
                pts.append(y[k])
    v = Voronoi(np.vstack(pts))
    cell = np.empty(len(x))
    for i in range(len(x)):
        P = v.vertices[v.regions[v.point_region[i]]]
        cell[i] = 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
    return area / cell


def structure_factor_radial(x, box, k_max):
    """(|k|, S(k)) for every box wavevector with 0 < |k| < k_max, not yet binned."""
    m = int(np.ceil(k_max * box / (2 * np.pi)))
    g = np.arange(-m, m + 1)
    kx, ky = np.meshgrid(g, g, indexing="ij")
    k = 2 * np.pi / box * np.c_[kx.ravel(), ky.ravel()]
    kn = np.linalg.norm(k, axis=1)
    keep = (kn > 0) & (kn < k_max)
    k, kn = k[keep], kn[keep]
    s = np.empty(len(k))
    for i in range(0, len(k), 2000):                      # chunks keep the memory small
        s[i:i + 2000] = np.abs(np.exp(1j * x @ k[i:i + 2000].T).sum(0)) ** 2 / len(x)
    return kn, s


def characteristic_length(kn, sk, box):
    """L_c = 2 pi int S dk / int k S dk (Stenhammar et al., Soft Matter 10, 1489 (2014)) from S at the
    box wavevectors of norm kn (frames may be pooled), averaged in shells of width 2 pi / box. The
    integral runs from 2 pi / box to the largest kn given (pi / l in analyze_structure, about the first
    minimum of S). A flat S(k) gives 4 pi / (k_max + k_min), about 4 l."""
    dk = 2 * np.pi / box
    n = np.rint(np.asarray(kn) / dk).astype(int)
    cnt = np.bincount(n)
    m = cnt > 0
    s = np.bincount(n, sk)[m] / cnt[m]
    k = np.bincount(n, kn)[m] / cnt[m]
    return float(2 * np.pi * s.sum() / (k * s).sum())


def analyze_structure(run_dir, t_from=0.5, stride_s=25.0, sk_stride_s=75.0, tol=0.02e-6):
    """Measures that separate finite clusters from phase separation. They need no
    threshold of ours except BIG_CLUSTER and are compared between box sizes:

    ``cl1``, ``cl2``   largest and second-largest contact cluster [particles], second half.
                       One dominant cluster (cl1 >> cl2) in phase separation; several of
                       similar size for finite clusters
    ``n_big``          clusters with >= BIG_CLUSTER particles. For finite clusters it grows
                       in proportion to the box area
    ``cl1_q1..q4``     largest cluster in each quarter of the run: still growing at the
                       end means the run is still coarsening
    ``dense_frac``     fraction of particles with Voronoi local area fraction > 0.7
    ``phi_hist``       histogram of the Voronoi local area fraction (particle weighted,
                       bins PHI_BINS), second half; divide by the bin centre for the area
                       weighted one
    ``k``, ``S_k``     radial S(k), log bins, |k| < 2 pi / (2 l), second half
    ``ell_peak``       2 pi / k at the maximum of S(k), in body sizes l; ``S_peak`` its value;
                       ``S_kmin`` S at the smallest k. A peak inside the box
                       (S_kmin < S_peak) means a cluster size of its own
    ``L_c``            characteristic length 2 pi int S dk / int k S dk [l] (Stenhammar et al.
                       2014), from S(k) of the second half, |k| from 2 pi / box to pi / l. About
                       4 l for a flat S(k); levels off at the cluster spacing for finite clusters,
                       grows with the box for phase separation. ``L_c_box`` = L_c / box;
                       ``L_c_q1..q4`` mean of single-frame values in each quarter of the run
    ``E_pot``          contact energy per particle, second half, in units of E0 = F^2 / (2 k): the
                       energy of one vertex-edge term holding the active force F. It is the
                       summed edge weight of the contact graph of Bickmann et al. (arXiv:2010.05262)
                       divided by N. ``E_pot_q1..q4`` per quarter of the run
    ``E_contact``      energy per loaded contact (pair with energy > 0) [E0]. Free collisions give
                       about 0.5; above 1 a contact holds more than one particle's push, i.e.
                       pressure inside dense domains. Box-independent in the fluid; in dense
                       domains it grows with the box and with time
    ``z_loaded``       loaded contacts per particle
    ``sigma_E``        standard deviation of the contact energy per particle [E0]: every particle gets half the
                       energy of each of its contacts, the values of all particles and of the sampled frames of
                       the second half are pooled. The order parameter of Bickmann et al., J. Chem. Phys. 156,
                       194904 (2022), and Bröker et al., Phys. Rev. Lett. 131, 168203 (2023); its mean is
                       ``E_pot``. In phase-separated runs it grows with the domain and with time
                       (COLLECTIVE_FINDINGS.md, "Trial of sigma_E"). Per sampled frame in ``structure.npz``
    ``F_rms``          sqrt(<|F(theta)|^2>) / F_N at the headings the particles take, all frames of the second
                       half (``push_rms``): 1 for circular pol, design dependent for linear pol
    ``sigma_E_push``   sigma_E / F_rms^2: sigma_E in units of the mean squared push / (2 k). Equal to sigma_E
                       for circular pol; the one to compare between linear-pol designs, which push with
                       different strength
    """
    run_dir = Path(run_dir)
    run = load_run(run_dir)
    meta = run["meta"]
    X, TH, box = np.asarray(run["centers"]), np.asarray(run["angles"]), float(run["box"])
    T, N = TH.shape
    dt_s = float(meta.get("T_sample_s", 1.0))
    core, r = S.core_of(meta["kind"], meta.get("heading", "tip"))
    l = S.SIDE
    stride = max(1, int(round(stride_s / dt_s)))
    late = int(t_from * T)
    k_spring = float(meta.get("interaction", {}).get("k_N_per_m", S.K_CONTACT))
    E0 = float(meta["F_N"]) ** 2 / (2 * k_spring)

    t, cmax, c1, c2, nbig, hist = [], [], [], [], [], np.zeros(len(PHI_BINS) - 1)
    epot, sig_t, e_late, n_late, ep_late = [], [], [], [], []
    for f in range(0, T, stride):
        sz = np.sort(np.bincount(clusters(N, contacts(X[f], TH[f], box, core, r, tol))))[::-1]
        ep, n_loaded = particle_energy(X[f], TH[f], box, core, r, k_spring)
        e = float(ep.sum())
        t.append(f * dt_s)
        cmax.append(int(sz[0]))
        epot.append(e / (N * E0))
        sig_t.append(float(ep.std()) / E0)
        if f >= late:
            e_late.append(e)
            n_late.append(n_loaded)
            ep_late.append(ep)
            c1.append(sz[0])
            c2.append(sz[1] if len(sz) > 1 else 0)
            nbig.append(int((sz >= BIG_CLUSTER).sum()))
            phi_loc = voronoi_local_phi(X[f], box, S.AREA)
            hist += np.histogram(np.clip(phi_loc, 0, PHI_BINS[-1] - 1e-9), PHI_BINS)[0]

    kn, sk, t_sk, lc_t = [], [], [], []
    for f in range(0, T, max(1, int(round(sk_stride_s / dt_s)))):
        a, b = structure_factor_radial(np.mod(X[f], box), box, 2 * np.pi / (2 * l))
        t_sk.append(f * dt_s)
        lc_t.append(characteristic_length(a, b, box) / l)
        if f >= late:
            kn.append(a)
            sk.append(b)
    kn, sk = np.concatenate(kn), np.concatenate(sk)
    L_c = characteristic_length(kn, sk, box)
    edges = np.geomspace(kn.min() * 0.99, kn.max() * 1.001, 30)
    idx = np.digitize(kn, edges)
    filled = [i for i in range(1, len(edges)) if (idx == i).any()]
    k_b = np.array([kn[idx == i].mean() for i in filled])
    s_b = np.array([sk[idx == i].mean() for i in filled])
    ip = int(np.argmax(s_b))

    cmax = np.asarray(cmax)
    q = np.array_split(cmax, 4)
    centres = 0.5 * (PHI_BINS[1:] + PHI_BINS[:-1])
    rt = meta.get("R_T_m")
    sigma_E = float(np.concatenate(ep_late).std()) / E0
    f_rms = push_rms(meta, TH[late:])
    summary = {
        "run": run_dir.name, "batch": run_dir.parent.name, "kind": meta["kind"],
        "drive_kind": meta.get("drive_kind") or "circle", "design": meta.get("design"),
        "phi": meta.get("phi"), "R_T_um": None if rt is None else float(rt) * 1e6,
        "seed": meta.get("seed", 0), "area_factor": meta.get("area_factor", 1), "N": N,
        "box_l": box / l,
        "cl1": float(np.mean(c1)), "cl2": float(np.mean(c2)),
        "cl1_frac": float(np.mean(c1)) / N, "cl1_cl2": float(np.mean(c1) / max(np.mean(c2), 1)),
        "n_big": float(np.mean(nbig)),
        **{f"cl1_q{i + 1}": float(v.mean()) for i, v in enumerate(q)},
        "dense_frac": float(hist[centres > 0.7].sum() / hist.sum()),
        "ell_peak": float(2 * np.pi / (k_b[ip] * l)), "S_peak": float(s_b[ip]),
        "S_kmin": float(s_b[0]), "ell_box": box / l,
        "L_c": L_c / l, "L_c_box": L_c / box,
        **{f"L_c_q{i + 1}": float(v.mean()) for i, v in enumerate(np.array_split(np.asarray(lc_t), 4))},
        "E_pot": float(np.mean(e_late)) / (N * E0),
        "E_contact": float(np.sum(e_late)) / max(int(np.sum(n_late)), 1) / E0,
        "z_loaded": 2 * float(np.mean(n_late)) / N,
        "sigma_E": sigma_E, "F_rms": f_rms, "sigma_E_push": sigma_E / f_rms ** 2,
        **{f"E_pot_q{i + 1}": float(v.mean()) for i, v in enumerate(np.array_split(np.asarray(epot), 4))},
        "version": STRUCT_VERSION,
    }
    series = {"t": np.asarray(t), "cl_max_abs": cmax, "phi_bins": PHI_BINS, "phi_hist": hist,
              "k": k_b, "S_k": s_b, "E_pot": np.asarray(epot), "sigma_E": np.asarray(sig_t),
              "t_sk": np.asarray(t_sk),
              "L_c": np.asarray(lc_t)}
    return summary, series


STRUCT_KEYS = ["batch", "kind", "drive_kind", "design", "phi", "R_T_um", "seed", "area_factor",
               "N", "box_l", "cl1", "cl2", "cl1_frac", "cl1_cl2", "n_big", "cl1_q1", "cl1_q2",
               "cl1_q3", "cl1_q4", "dense_frac", "ell_peak", "S_peak", "S_kmin", "L_c", "L_c_box",
               "L_c_q1", "L_c_q4", "E_pot", "E_contact", "z_loaded", "E_pot_q1", "E_pot_q4", "sigma_E", "F_rms",
               "sigma_E_push", "run"]


def _structure_and_cache(d):
    try:
        s, ts = analyze_structure(d)
    except Exception as e:                        # one bad run must not stop the table
        print(f"ERROR in structure of {d.name}: {e!r}", flush=True)
        return None
    (d / "structure.json").write_text(json.dumps(s, indent=2))
    np.savez_compressed(d / "structure.npz", **ts)
    print(f"structure done {d.name}", flush=True)
    return s


def summarize_structure(batch_dir, workers=1):
    """analyze_structure for every run in ``batch_dir`` (cached) -> structure_summary.csv."""
    batch_dir = Path(batch_dir)
    dirs = sorted(p for p in batch_dir.iterdir() if (p / "metadata.json").exists())
    def fresh(d):
        c = d / "structure.json"
        return c.exists() and json.loads(c.read_text()).get("version") == STRUCT_VERSION
    todo = [d for d in dirs if not fresh(d)]
    if workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            list(ex.map(_structure_and_cache, todo))
    else:
        for d in todo:
            _structure_and_cache(d)
    rows = [json.loads((d / "structure.json").read_text())
            for d in dirs if (d / "structure.json").exists()]
    with open(batch_dir / "structure_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STRUCT_KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else str(v)


if __name__ == "__main__":
    if sys.argv[1] == "--structure":
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        rows = summarize_structure(sys.argv[2], workers=workers)
        print(f"{len(rows)} runs -> {Path(sys.argv[2]) / 'structure_summary.csv'}")
        sys.exit(0)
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
