"""Trial of sigma_E, the order parameter of Bickmann et al., J. Chem. Phys. 156, 194904 (2022), on existing runs.

    python validity_checks/sigma_E.py L1 b10 b11 b13     # -> results/validity_check/sigma_E.csv and sigma_E.png
    python validity_checks/sigma_E.py --figure           # only redraw the figure from the table

Their definition: every particle gets half the potential energy of each of its contacts (the weighted degree of
the contact graph); the energies of all particles are pooled over the sampled frames; sigma_E is the standard
deviation of this distribution. Here: the contact energy of the model (``analysis.particle_energy``), frames every
25 s of the second half of the run (as ``analysis.analyze_structure``), in units of E0 = F_N^2 / (2 k).

Since 2026-12-11 ``analysis.analyze_structure`` (cache version 3) writes the same numbers as ``sigma_E``, ``F_rms``
and ``sigma_E_push``. This script stays as the record of the trial: it measures them next to the two-density dip
and draws the comparison (COLLECTIVE_FINDINGS.md, "Trial of sigma_E").

Columns:
  sigma_E     standard deviation of the energy per particle [E0]
  E_mean      its mean [E0]; must equal E_pot of structure.json (check column ``E_pot``)
  loaded      fraction of (particle, frame) entries with energy > 0
  F_rms       linear pol only: sqrt(<|F(theta)|^2>) / F_N at the headings the particles have (as L1.py);
              sigma_self = sigma_E / F_rms^2 is sigma_E in units of the mean squared push (E_self of L1)
  dip_last    two-density dip, disks of 3 sides, last sixth of the run (``dens.one``; 1 = one density)
  E_contact   energy per loaded contact [E0] and z_loaded, loaded contacts per particle, as analysis.py but
              measured here (structure.json of b10 and b11 on this PC has no energies)
  E_pot, E_contact_stored, cl1_frac   from structure.json, for comparison
"""
import json
import os
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import spheropolygon as S
from analysis import particle_energy
from runs import RESULTS_DIR, load_run

OUT = RESULTS_DIR / "validity_check" / "sigma_E.csv"
STRIDE_S = 25.0


def one(d):
    import dens
    d = Path(d)
    run = load_run(d)
    m = run["meta"]
    X, TH, box = np.asarray(run["centers"]), np.asarray(run["angles"]), float(run["box"])
    T, N = TH.shape
    core, r = S.core_of(m["kind"], m.get("heading", "tip"))
    k = float(m.get("interaction", {}).get("k_N_per_m", S.K_CONTACT))
    E0 = float(m["F_N"]) ** 2 / (2 * k)
    stride = max(1, int(round(STRIDE_S / float(m.get("T_sample_s", 1.0)))))
    fr = [particle_energy(X[f], TH[f], box, core, r, k) for f in range(0, T, stride) if f >= int(0.5 * T)]
    e = np.concatenate([a for a, _ in fr]) / E0
    n_pairs = sum(n for _, n in fr)
    f_rms = np.nan
    if "FX_pN" in m:                                   # linear pol: push at the actual headings, as L1.push
        a = m["phi_pol"] - TH[T // 2:]
        f = lambda c: c[0] * np.cos(a) ** 2 + c[1] * np.sin(a) ** 2 + c[2] * np.sin(a) * np.cos(a)
        f_rms = float(np.sqrt((f(m["FX_pN"]) ** 2 + f(m["FY_pN"]) ** 2).mean()) * 1e-12 / m["F_N"])
    s = json.loads((d / "structure.json").read_text()) if (d / "structure.json").exists() else {}
    edges = np.linspace(0, T - 1, 7).astype(int)
    rt = m.get("R_T_m")
    return dict(batch=d.parent.name, design=m.get("design"), rows=m.get("rows"), drive=m.get("drive_kind"),
                phi=m["phi"], R_T_um=None if rt is None else float(rt) * 1e6, seed=m.get("seed", 0),
                area=m.get("area_factor", 1), start=m.get("start", "random"), T_s=T * float(m.get("T_sample_s", 1.0)),
                k_rel=k / S.K_CONTACT, N=N,
                sigma_E=float(e.std()), E_mean=float(e.mean()), loaded=float((e > 0).mean()),
                F_rms=f_rms, sigma_self=float(e.std()) / f_rms ** 2 if f_rms == f_rms else np.nan,
                E_contact=float(e.sum()) / max(n_pairs, 1), z_loaded=2 * n_pairs / len(e),
                dip_last=dens.one((d, 3, edges[5], edges[6]))["dip"],
                E_pot=s.get("E_pot"), E_contact_stored=s.get("E_contact"), cl1_frac=s.get("cl1_frac"), run=d.name)


DESIGNS = {"d5": ("#257de0", "o", "d5, 4 rows"), "d2": ("#1baf7a", "s", "d2, 8 rows"),
           "d6": ("#f47230", "D", "d6, 12 rows"), "d1": ("#52514e", "^", "d1, 16 rows")}   # colours as L1.py
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
TWO = 0.5            # dip <= TWO in the last sixth = two densities (the rule of the current diagrams), filled symbols


def figure():
    """(a) L1, energy per contact (the measure that failed); (b) L1, sigma_E in units of the mean squared push;
    (c) circular pol, 4x box, random start, 3000 s: sigma_E against the two-density dip."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    t = pd.read_csv(OUT)
    L = t[t.batch == "collective_L1"]
    C = t[(t.batch != "collective_L1") & (t.start == "random") & (t.area == 4) & (t.k_rel == 1) & (t.T_s == 3000)]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.9))
    for a, y, lab, ticks, title in [
            (ax[0], "E_contact", "energy per loaded contact  [F²/2k]", [0.2, 0.5, 1, 2],
             "Linear, energy per contact:\nthe even fluid d5 lies above the separated d1"),
            (ax[1], "sigma_self", r"$\sigma_E$  [mean squared push / 2k]", [0.1, 0.3, 1, 3, 10],
             "Linear, σ_E in units of the push:\nthe runs with two densities lie on top")]:
        for dsg, (col, mk, name) in DESIGNS.items():
            g = L[L.design == dsg].sort_values("phi")
            m = g.groupby("phi")[y].mean()
            a.plot(m.index, m.values, "-", c=col, lw=2, zorder=2)
            for two, h in g.groupby(g.dip_last <= TWO):
                a.plot(h.phi, h[y], mk, ms=8, mfc=col if two else "#ffffff", mec=col, mew=1.6, ls="none", zorder=3)
        a.set_yscale("log")
        a.set_yticks(ticks)
        a.set_xlabel("area fraction φ")
        a.set_ylabel(lab)
        a.set_title(title, fontsize=10.5, loc="left", color=INK)
    ax[0].legend(handles=[Line2D([], [], c=c, marker=mk, ms=7, lw=2, label=n) for c, mk, n in DESIGNS.values()]
                 + [Line2D([], [], c=MUTED, marker="o", ms=7, ls="none", mew=1.6, label="two densities"),
                    Line2D([], [], c=MUTED, marker="o", ms=7, ls="none", mfc="#ffffff", mew=1.6, label="one density")],
                 fontsize=8.5, frameon=False, ncol=2, loc="lower right")
    a = ax[2]
    for phi, mk in [(0.4, "o"), (0.5, "s"), (0.6, "^")]:
        g = C[C.phi.round(2) == phi]
        a.plot(g.dip_last, g.sigma_E, mk, ms=9, mfc=INK, mec="#ffffff", mew=1.0, ls="none", label=f"φ = {phi}")
    a.axvline(TWO, c=MUTED, lw=1)
    a.text(TWO - 0.015, 0.03, "two densities", ha="right", va="bottom", fontsize=8.5, color=MUTED,
           transform=a.get_xaxis_transform())
    a.text(TWO + 0.015, 0.03, "one density", ha="left", va="bottom", fontsize=8.5, color=MUTED,
           transform=a.get_xaxis_transform())
    a.set_yscale("log")
    a.set_yticks([3, 5, 10, 20])
    a.set_xlim(0.1, 1.03)
    a.set_xlabel("two-density dip, last sixth of the run (1 = one density)")
    a.set_ylabel(r"$\sigma_E$  [F²/2k]")
    a.set_title(f"Circular, {len(C)} runs (4x box, random start, 3000 s):\nσ_E follows the dip, with scatter at the border",
                fontsize=10.5, loc="left", color=INK)
    a.legend(fontsize=8.5, frameon=False, loc="upper right")
    from matplotlib.ticker import FormatStrFormatter, NullFormatter
    for a in ax:
        a.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        a.yaxis.set_minor_formatter(NullFormatter())
        a.grid(True, which="major", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(colors=MUTED, labelsize=9)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".png"), dpi=130)
    plt.close(fig)
    print("->", OUT.with_suffix(".png"))


if __name__ == "__main__" and "--figure" not in sys.argv:
    batches = [a for a in sys.argv[1:] if not a.startswith("--")] or ["L1", "b10", "b11", "b13"]
    dirs = sorted(d for b in batches for d in (RESULTS_DIR / f"collective_{b}").glob("*square_phi*")
                  if (d / "trajectory.npz").exists())
    with ProcessPoolExecutor(min(16, os.cpu_count() or 1)) as ex:
        t = pd.DataFrame(list(ex.map(one, dirs)))
    if OUT.exists():                                   # keep the rows of batches not measured this time
        old = pd.read_csv(OUT)
        t = pd.concat([old[~old.run.isin(t.run)], t], ignore_index=True)
    t.to_csv(OUT, index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(t.drop(columns=["run"]).round(3).to_string(index=False))
    print("largest |E_mean - E_pot| / E_pot:", float((t.E_mean / t.E_pot - 1).abs().max()),
          " |E_contact - stored| / stored:", float((t.E_contact / t.E_contact_stored - 1).abs().max()))
    print("->", OUT)
if __name__ == "__main__":
    figure()
