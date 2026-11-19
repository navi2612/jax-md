"""Does head-on arrest survive the sideways force Fy of the fitted designs?

Isolated head-on pairs of squares, far apart in a periodic box, using the production
contact model, integrator, dt and float32. Each case differs only in the drive.
Stopped = path speed / v0 < 0.25 over 20 s windows, the rule of state_diagrams.py.
"""
import os, sys, json
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPTSIM_X64"] = "0"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from jax import random
from jax_md import rigid_body
import spheropolygon as S
import analysis as A
from swarm import make_runner, make_drive

GT, GR = 470e-9, 8000e-21
d1 = (2.5184482797252764e-12, 1.3188220444794978e-13, -3.779400108760942e-18)
d2 = (1.2546978139378631e-12, 2.0554512877499335e-13, -4.174598475994162e-18)
CASES = {
    "ref_RT5":        (1.135e-12, 0.0, 1.135e-12 * GR / (GT * 5e-6)),
    "d2_fitted":      d2,
    "d2_Fy0":         (float(np.hypot(d2[0], d2[1])), 0.0, d2[2]),
    "d1_fitted":      d1,
    "d1_Fy0":         (float(np.hypot(d1[0], d1[1])), 0.0, d1[2]),
}
PAIRS, CELL, T_S, DT = 36, 100e-6, 240, 4e-4
BOX = 6 * CELL


def init_pairs(n, box, seed):
    rng = np.random.default_rng(seed + 11)
    pos, th = [], []
    for k in range(PAIRS):
        c = CELL * (np.array([k % 6, k // 6]) + 0.5)
        dy = rng.uniform(-3.5e-6, 3.5e-6)
        tilt = np.deg2rad(rng.uniform(-6, 6, 2))
        gap = S.SIDE / 2 + 0.6e-6
        pos += [c + [-gap, -dy / 2], c + [gap, dy / 2]]
        th += [tilt[0], np.pi + tilt[1]]
    return rigid_body.RigidBody(jnp.asarray(np.array(pos)), jnp.asarray(np.array(th))), random.PRNGKey(seed)


def main(name):
    fx, fy, tau = CASES[name]
    core, r = S.core_of("square")
    runner = make_runner(n_particles=2 * PAIRS, sigma=S.SIDE / 3, box=BOX,
                         drive_fn=make_drive(F_body=(fx, fy), tau=tau),
                         interaction_fn=S.make_interaction(S.Shapes([core], [r]), None),
                         wall_fn=None, init=init_pairs, dt=DT,
                         steps_per_sample=int(round(1.0 / DT)), initial_extra_capacity=8)
    X, TH, box = runner(np.ones(T_S), seed=0)
    X, TH = np.asarray(X), np.asarray(TH)
    F = float(np.hypot(fx, fy)); v0 = F / GT
    d = np.diff(X, axis=0); d -= box * np.round(d / box)
    sp = np.linalg.norm(d, axis=-1) / v0
    n = len(sp) // 20
    win = sp[:n * 20].reshape(n, 20, -1).mean(1)              # (windows, particles)
    touching = np.zeros((len(X), PAIRS), bool)
    for f in range(len(X)):
        p = A.contacts(X[f], TH[f], box, core, r, 0.02e-6)
        if len(p):
            same = p[p[:, 0] // 2 == p[:, 1] // 2]
            touching[f, same[:, 0] // 2] = True
    # first time each pair has been apart for 5 s in a row
    release = []
    for k in range(PAIRS):
        apart = ~touching[:, k]
        run, t_rel = 0, np.nan
        for f, a in enumerate(apart):
            run = run + 1 if a else 0
            if run >= 5:
                t_rel = f - 4; break
        release.append(t_rel)
    release = np.array(release, float)
    res = {"case": name, "Fx_pN": fx * 1e12, "Fy_pN": fy * 1e12, "tau_pN_nm": tau * 1e21,
           "offset_deg": float(np.degrees(np.arctan2(fy, fx))),
           "R_T_um": F * GR / (GT * abs(tau)) * 1e6, "pairs": PAIRS, "T_s": T_S,
           "stopped_first_40s": float((win[:2] < .25).mean()),
           "stopped_last_100s": float((win[-5:] < .25).mean()),
           "stopped_all": float((win < .25).mean()),
           "touching_last_100s": float(touching[-100:].mean()),
           "never_released": int(np.isnan(release).sum()),
           "median_release_s": float(np.median(np.where(np.isnan(release), T_S, release))),
           "overflow": runner.meta["neighbor_buffer_overflow"]}
    (Path(__file__).resolve().parents[1] / "results" / "validity_check" / f"pair_{name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
