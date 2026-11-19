"""Equilibrium baseline: S(k) of passive equal-area hard disks, with the same low-k band
and box as analysis.structure_factor_low_k. Metropolis Monte Carlo."""
import json, math, random, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

L = math.sqrt(math.pi) * 200.0            # um
AREA = 100.0                              # um^2 per particle
D = 2 * math.sqrt(AREA / math.pi)
KMAX = 2 * math.pi / 40.0


def sk(x):
    m = int(math.ceil(KMAX * L / (2 * math.pi)))
    g = np.arange(-m, m + 1)
    kx, ky = np.meshgrid(g, g, indexing="ij")
    k = 2 * np.pi / L * np.c_[kx.ravel(), ky.ravel()]
    n = np.linalg.norm(k, axis=1)
    k = k[(n > 0) & (n < KMAX)]
    return float(np.mean(np.abs(np.exp(1j * x @ k.T).sum(0)) ** 2) / len(x))


def run(args):
    phi, seed = args
    rng = random.Random(seed)
    N = int(round(phi * math.pi * 200.0 ** 2 / AREA))
    nx = math.ceil(math.sqrt(N))
    a = L / nx
    pos = [((i + .5) * a, (j + .5) * a) for i in range(nx) for j in range(nx)][:N]
    nc = int(L // D)
    h = L / nc
    cells = {}
    for i, (x, y) in enumerate(pos):
        cells.setdefault((int(x / h) % nc, int(y / h) % nc), set()).add(i)
    d2 = D * D
    step = {0.1: 8.0, 0.25: 5.0, 0.4: 3.0, 0.6: 1.2}[phi]
    eq, prod, every = 6000, 12000, 40
    samples = []
    for sweep in range(eq + prod):
        for _ in range(N):
            i = rng.randrange(N)
            x0, y0 = pos[i]
            x = (x0 + rng.uniform(-step, step)) % L
            y = (y0 + rng.uniform(-step, step)) % L
            cx, cy = int(x / h) % nc, int(y / h) % nc
            ok = True
            for ax in (cx - 1, cx, cx + 1):
                for ay in (cy - 1, cy, cy + 1):
                    for j in cells.get((ax % nc, ay % nc), ()):
                        if j == i: continue
                        dx = x - pos[j][0]; dy = y - pos[j][1]
                        dx -= L * round(dx / L); dy -= L * round(dy / L)
                        if dx * dx + dy * dy < d2:
                            ok = False; break
                    if not ok: break
                if not ok: break
            if ok:
                cells[(int(x0 / h) % nc, int(y0 / h) % nc)].discard(i)
                cells.setdefault((cx, cy), set()).add(i)
                pos[i] = (x, y)
        if sweep >= eq and (sweep - eq) % every == 0:
            samples.append(sk(np.array(pos)))
    s = np.array(samples)
    return {"phi": phi, "seed": seed, "S_band": float(s.mean()), "n": len(s),
            "S0_theory": (1 - phi) ** 3 / (1 + phi)}


if __name__ == "__main__":
    jobs = [(p, s) for p in (0.1, 0.25, 0.4, 0.6) for s in (1, 2)]
    with Pool(4) as pool:
        res = pool.map(run, jobs, chunksize=1)
    out = {}
    for p in (0.1, 0.25, 0.4, 0.6):
        v = [r["S_band"] for r in res if r["phi"] == p]
        out[p] = {"S_band_mean": float(np.mean(v)), "seeds": v, "S0_theory": (1 - p) ** 3 / (1 + p)}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
