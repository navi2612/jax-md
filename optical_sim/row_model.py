"""Force and torque of the linear-polarization designs against the number of filled rows.

d1, d2, d5 and d6 are one metasurface of 16 rows (10 dimers per row, row pitch 0.6 um) on the
10 um square, filled from one edge:

    d5  4 rows   inferred: 0.235 pN forward force per row, as the others
    d2  8 rows   preview: results/20260625-100036_desing2_res60_linear_30uW/metavehicle_design2_preview.png
    d6 12 rows   inferred: 0.238 pN per row
    d1 16 rows   preview: results/20260619-094140_desing1_res60_linear_30uW/metavehicle_design1_preview.png

No layout file of d5 and d6 was found on this PC (2026-12-08); their row counts come from the force.

Each fitted coefficient c (the [A, B, C] of A cos^2 a + B sin^2 a + C sin a cos a, a = phi_pol - theta,
for FX, FY and TZ at 30 uW) is fitted over the fill fraction f = rows / 16 as

    c(f) = a f + b f (1 - f)

The linear term is a force (or torque) per row. The quadratic term is the force of the filled part acting at
the offset (1 - f) l / 2 of its centre: the constant torque tau0 has b = -18150 pN nm, against
F_full l / 2 = 18500 pN nm. So tau0 ~ f (1 - f) and the loop radius ~ 3.7 um / (1 - f).

The coefficients of an unmeasured row count are an interpolation of the four fits, not a field simulation.
Between 12 and 16 rows they lie between two measured designs; near the locking point (about 15.5 rows) the
radius is sensitive to small errors.

    python row_model.py      # table of the fits and of the loops for 4-16 rows
"""
import json
from pathlib import Path

import numpy as np

from trajectory import DEFAULT_RESISTANCE_BODY

N_ROWS = 16
FITS = Path(__file__).resolve().parent / "results" / "publication_trajectories"
DESIGN_ROWS = {"d5": 4, "d2": 8, "d6": 12, "d1": 16}
GAMMA_T = float(DEFAULT_RESISTANCE_BODY[0, 0])
GAMMA_R = float(DEFAULT_RESISTANCE_BODY[2, 2])


def design_source(design):
    """-> the folder of the fitted linear-polarization run of a design at 30 uW."""
    n = design.lstrip("d")
    (d,) = sorted(FITS.glob(f"*_desing{n}_res60_linear_30uW"))
    return d


def fitted(design):
    """-> (FX, FY, TZ) of a design at 30 uW, in pN and pN nm (the stored 10 uW values times power)."""
    f = json.loads((design_source(design) / "metadata.json").read_text())["force"]
    c, p = f["fitted_coefficients"], float(f["power"])
    return (np.array(c["FX_pN"]) * p, np.array(c["FY_pN"]) * p, np.array(c["TZ_pN_nm"]) * p)


def fit():
    """-> (a, b), each (9,): FX A B C, FY A B C, TZ A B C."""
    f = np.array([DESIGN_ROWS[d] / N_ROWS for d in DESIGN_ROWS])
    C = np.array([np.concatenate(fitted(d)) for d in DESIGN_ROWS])
    X = np.c_[f, f * (1 - f)]
    P, *_ = np.linalg.lstsq(X, C, rcond=None)
    return P[0], P[1]


def coefficients(rows):
    """-> (FX, FY, TZ) in pN and pN nm at 30 uW for ``rows`` filled rows of 16 (interpolated)."""
    a, b = fit()
    f = rows / N_ROWS
    c = a * f + b * f * (1 - f)
    return c[0:3], c[3:6], c[6:9]


def _ang(c, a):
    return c[0] * np.cos(a) ** 2 + c[1] * np.sin(a) ** 2 + c[2] * np.sin(a) * np.cos(a)


def loop(FX, FY, TZ, n=200000):
    """Single particle without noise under static linear polarization along x.

    -> dict: tau0, tau2 [pN nm], kappa = |tau0| / tau2, and for kappa > 1 the loop: R_eff = loop length / 2 pi
    [m], period [s], mean speed (time average) [m/s], speed range, heading order S = |<e^{2 i theta}>|_t."""
    FX, FY, TZ = (np.asarray(x, float) for x in (FX, FY, TZ))
    tau0 = (TZ[0] + TZ[1]) / 2
    tau2 = np.hypot((TZ[0] - TZ[1]) / 2, TZ[2] / 2)
    out = {"tau0_pN_nm": tau0, "tau2_pN_nm": tau2, "kappa": abs(tau0) / tau2 if tau2 else np.inf}
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = -th
    tz = _ang(TZ, a) * 1e-21
    if np.any(np.sign(tz) != np.sign(tz[0])) or np.any(tz == 0):
        return {**out, "loop": False}
    dt = GAMMA_R * (2 * np.pi / n) / np.abs(tz)
    fx, fy = _ang(FX, a) * 1e-12, _ang(FY, a) * 1e-12
    sp = np.hypot(fx, fy) / GAMMA_T
    T = dt.sum()
    return {**out, "loop": True, "R_eff_m": (sp * dt).sum() / (2 * np.pi), "period_s": T,
            "v_mean_m_s": (sp * dt).sum() / T, "v_min_m_s": sp.min(), "v_max_m_s": sp.max(),
            "S_heading": abs((np.exp(2j * th) * dt).sum() / T)}


if __name__ == "__main__":
    a, b = fit()
    names = [f"{q}_{k}" for q in ("FX", "FY", "TZ") for k in "ABC"]
    print("coefficient  " + "  ".join(f"{d}({r})" for d, r in DESIGN_ROWS.items()) + "  |  model  |  a  b")
    for j, nm in enumerate(names):
        data = [np.concatenate(fitted(d))[j] for d in DESIGN_ROWS]
        mod = [a[j] * (r / N_ROWS) + b[j] * (r / N_ROWS) * (1 - r / N_ROWS) for r in DESIGN_ROWS.values()]
        print(f"{nm:10s} " + " ".join(f"{v:9.3f}" for v in data) + " | " + " ".join(f"{v:9.3f}" for v in mod)
              + f" | {a[j]:9.3f} {b[j]:10.3f}")
    print("\nrows  R_eff [um]  period [s]  mean v [um/s]  kappa  S   (fit of the design itself)")
    own = {r: d for d, r in DESIGN_ROWS.items()}
    for r in range(4, N_ROWS + 1):
        m = loop(*coefficients(r))
        line = f"{r:4d}  " + (f"{m['R_eff_m'] * 1e6:9.1f}  {m['period_s']:9.1f}  {m['v_mean_m_s'] * 1e6:12.2f}"
                              f"  {m['kappa']:5.2f}  {m['S_heading']:.2f}" if m["loop"]
                              else f"straight (kappa {m['kappa']:.2f})")
        if r in own:
            o = loop(*fitted(own[r]))
            line += f"   {own[r]}: " + (f"R_eff {o['R_eff_m'] * 1e6:.1f} um, period {o['period_s']:.1f} s"
                                       if o["loop"] else "straight")
        print(line)
