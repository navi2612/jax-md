"""Start configuration with a dense slab, for squares in a periodic box.

Counterpart of ``spheropolygon.make_init`` for the hysteresis test of COLLECTIVE (b8): a run that
starts phase separated and a run that starts uniform must end in the same state if that state is
the stable one.

    init = make_slab_init(core, r)      # init(n_particles, box, seed) -> (RigidBody, key)

The slab spans the box along y and is a square lattice of faces-aligned squares at area fraction
``phi_dense``, headings drawn from the four quarter turns (so propulsion directions are random
although the bodies are aligned). Its width follows from the lever rule for ``phi_dilute``. The
remaining particles are placed at random outside it with random headings, without overlap (circum-
circles do not touch). Positions are made once with numpy; the seed sets headings and the dilute part.
"""
import numpy as np
import jax.numpy as jnp
from jax import random
from jax_md import rigid_body

import spheropolygon as S

PHI_DENSE, PHI_DILUTE = 0.88, 0.15


def make_slab_init(core, r, phi_dense=PHI_DENSE, phi_dilute=PHI_DILUTE, max_tries=200_000):
    core = np.asarray(core, float)
    if len(core) != 4:
        raise ValueError("make_slab_init is for squares")
    reach = np.linalg.norm(core, axis=1).max() + r            # centre to corner

    def init(n_particles, box, seed):
        rng = np.random.default_rng(seed)
        phi = n_particles * S.AREA / box ** 2
        if not phi_dilute < phi < phi_dense:
            raise ValueError(f"phi {phi:.3f} must lie between {phi_dilute} and {phi_dense}")
        a = np.sqrt(S.AREA / phi_dense)                        # lattice spacing
        ny = int(box // a)                                     # rows along y, exact fit in the box
        ay = box / ny
        ax = S.AREA / (phi_dense * ay)                         # keeps the area fraction
        width = box * (phi - phi_dilute) / (phi_dense - phi_dilute)
        nx = int(round(width / ax))
        n_d = nx * ny
        if n_d >= n_particles:
            raise ValueError("slab holds all particles; lower phi_dense")
        gx, gy = np.meshgrid((np.arange(nx) + 0.5) * ax, (np.arange(ny) + 0.5) * ay, indexing="ij")
        x0 = 0.5 * (box - nx * ax)                             # slab centred in the box
        dense = np.c_[gx.ravel() + x0, gy.ravel()]
        th_d = rng.integers(0, 4, n_d) * np.pi / 2

        lo, hi = x0 - reach, x0 + nx * ax + reach              # circumcircle clear of the slab
        dilute = np.zeros((n_particles - n_d, 2))
        k = tries = 0
        while k < len(dilute):
            tries += 1
            if tries > max_tries:
                raise RuntimeError(f"dilute region too full: placed {k} of {len(dilute)}")
            p = rng.uniform(0, box, 2)
            if lo < p[0] < hi:
                continue
            d = dilute[:k] - p
            d -= box * np.round(d / box)
            if k and np.hypot(*d.T).min() < 2 * reach:
                continue
            dilute[k] = p
            k += 1
        pos = np.r_[dense, dilute]
        th = np.r_[th_d, rng.uniform(-np.pi, np.pi, len(dilute))]
        return rigid_body.RigidBody(jnp.asarray(pos), jnp.asarray(th)), random.PRNGKey(seed)

    init.__name__ = "squares_slab_init"
    init.spec = {"phi_dense": phi_dense, "phi_dilute": phi_dilute, "slab": "spans y, centred in x"}
    return init


def make_continue_init(src_dir, results_dir=None):
    """Start from the last saved frame of an earlier run (b12: extend the 16x run of b11).

    The dynamics are overdamped, so positions and headings are the whole state: the run goes on exactly
    from there, except for the noise, which uses the key seed + 1 instead of seed (the earlier run used
    seed). The saved frame is the state at the end of the last sample, in float32 as simulated with
    OPTSIM_X64=0. Times in the new run start at 0; ``spec["t_offset_s"]`` is the time of the start frame."""
    from pathlib import Path
    src_dir = Path(src_dir)
    z = np.load(src_dir / "trajectory.npz")
    c, a, box_src = np.asarray(z["centers"][-1]), np.asarray(z["angles"][-1]), float(z["box"])
    t_src = float(len(z["centers"]))                             # 1 s per sample in these grids
    rel = src_dir.relative_to(results_dir) if results_dir else src_dir

    def init(n_particles, box, seed):
        if n_particles != len(c):
            raise ValueError(f"{n_particles} particles, source has {len(c)}")
        if abs(box - box_src) > 1e-6 * box:
            raise ValueError(f"box {box}, source has {box_src}")
        return rigid_body.RigidBody(jnp.asarray(c), jnp.asarray(a)), random.PRNGKey(seed + 1)

    init.__name__ = "continue_init"
    init.spec = {"continued_from": str(rel), "t_offset_s": t_src, "noise_key": "seed + 1"}
    return init
