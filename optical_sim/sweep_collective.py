"""Sweeps of COLLECTIVE_PLAN.md: periodic box with the area of the light field.

All grids share the physics settings below (R_EQ = 200 um, F = 1.135 pN,
dt = 0.4 ms, 1500 s). Three kinds of drive:

``circle``   circular polarization: constant body force F and torque tau, circle
             radius R_T = F gamma_r / (gamma_t tau); R_T = inf means tau = 0.
``linear``   static linear polarization along x: propulsion F (independent of
             the angle) and torque tau(a) = tau0 + tau2 sin(2a), a = phi_pol - theta,
             i.e. TZ = [tau0, tau0, 2 tau2]. With tau0 = 0 the headings lock at
             theta = 0 and pi: two counter-propagating populations along x.
             Lambda = tau2 / (F l/2) (restoring vs collision torque),
             kappa = tau0 / tau2 (> 1: the particles keep rotating).
``rotating`` the same particles under a linear polarization rotating at Omega:
             entrained particles circle in phase with radius R = v / Omega.
             The angle is updated every sample, so T_SAMPLE is 0.2 s there.
``fitted_circular`` circular polarization with the fitted force and torque of a design at
             30 uW, read from results/20260630-*_circular_30uW/metadata.json.
``fitted_linear`` static linear polarization along x with the fitted angle-dependent force and
             torque of a design at 30 uW (results/publication_trajectories/*_linear_30uW).
``rows``     the same for a metasurface with a given number of filled rows out of 16, with the
             coefficients interpolated from d5, d2, d6, d1 (4, 8, 12, 16 rows; row_model.py).

Resumable: a run whose label already has a folder with trajectory.npz in its
output folder is skipped, so a grid can be restarted after a crash.

    python sweep_collective.py                # base grid: circle swimmers (Batch 1)
    python sweep_collective.py --grid rt      # finer R_T between 5 and 20 um
    python sweep_collective.py --grid tri     # triangles on the base grid
    python sweep_collective.py --grid lin     # Batch 2a/2b: static linear pol
    python sweep_collective.py --grid rot     # Batch 2c: rotating linear pol
    python sweep_collective.py --grid design_circ  # fitted d1 and d2, circular pol
    python sweep_collective.py --grid radius_map   # squares: rest of the R_T-phi map
    python sweep_collective.py --grid phase1       # squares: extra seeds and a 4x box
    python sweep_collective.py --grid boundary     # squares: 4x and 16x boxes across the phase boundary
    python sweep_collective.py --grid b7           # squares: straight control, 16x boxes, long low-phi runs
    python sweep_collective.py --grid b8           # squares: start from a dense slab, 4x boxes
    python sweep_collective.py --grid b9           # squares: the R_T-phi map in larger boxes, plus boundary points
    python sweep_collective.py --grid b10          # squares: both starts against R_T at phi 0.5, stiffness check
    python sweep_collective.py --grid b11          # squares: phi 0.5 in 16x boxes, R_T 20-25 um, lever rule at phi 0.4/0.6
    python sweep_collective.py --grid b12          # squares: phi 0.5, R_T 40 um, 16x: b11 run continued, and a slab start
    python sweep_collective.py --grid b13          # squares: where phase separation ends in the dense region (16x slabs)
    python sweep_collective.py --grid b14          # squares, linear pol: 13 and 14 of 16 rows (interpolated), d6 control
    python sweep_collective.py --grid L1           # squares, linear pol: state diagram, stage 1 (d5, d2, d6, d1 x 6 phi x 2 seeds)
    python sweep_collective.py --grid L2           # squares, linear pol: state diagram, stage 2 (rows 6, 10, 11, 13, 14, 15, interpolated)
    python sweep_collective.py --grid L3           # squares, linear pol: the d1 column of L1 with the alignment torque at res 80
    python sweep_collective.py --grid C1           # squares, circular pol: state diagram at the L1 protocol (10 R_T x 6 phi x 2 seeds)
    python sweep_collective.py --grid a2           # squares, linear pol: fitted d1, d2, d5, d6 at 4 phi
    python sweep_collective.py --grid lin --dry   # list the runs only
    python sweep_collective.py --grid L1c          # the five drifting d1 runs of L1, continued for the same path

``--worker i/n`` runs every n-th point starting at i, so that n processes can share a grid.
Give each process its share of the GPU memory with XLA_PYTHON_CLIENT_MEM_FRACTION.
"""
import os
# GPU in float32 unless set otherwise; must come before anything imports jax
os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
os.environ.setdefault("OPTSIM_X64", "0")

import json
import sys
import traceback

import numpy as np

import spheropolygon as S
from dense_start import make_continue_init, make_slab_init
from force_provenance import describe_run
import row_model
from render_swarm import make_video
from runs import RESULTS_DIR, save_run
from swarm import (make_active_optical_drive, make_drive, make_polarized_drive,
                   make_runner)
from trajectory import DEFAULT_RESISTANCE_BODY

# --- physics ---------------------------------------------------------------
R_EQ = 200e-6                    # light-field radius [m]; box has the same area
F = 1.135e-12                    # propulsion force [N] -> v = 2.4 um/s
G = DEFAULT_RESISTANCE_BODY
GAMMA_T, GAMMA_R = float(G[0, 0]), float(G[2, 2])
V0 = F / GAMMA_T

# Base of the circular-pol scan from C1 on (Ivan, 2026-12-11): the force of a real design instead of the chosen
# F above. d1 = design 1 (16 rows) under right-circular polarization, field simulation
# meep_simulations/cluster_simulations/metavehicle_10x10_res72_design1_circular-right/summary.json, stored at 10 uW;
# the runs use 30 uW (POWER) as every fitted design. Only the torque is varied to set R_T; at the design's own R_T
# (11.58 um) the torque is the fitted one, so that column is the real particle. b1-b13 keep F along the body x axis.
POWER = 3.0
CIRC_BASES = {"d1": {"run_id": "metavehicle_10x10_res72_design1_circular-right", "timestamp": "2026-11-07T14:57:52",
                     "resolution": 72, "polarization": "circular-right", "Fx_pN": 0.8360047738487902,
                     "Fy_pN": 0.04389804439412391, "Tauz_pNnm": -1230.0097118835447}}


def circ_base(name):
    """-> (fx, fy [N], tau [N m], R_T [m]) of a base design of the circular-pol scan at 30 uW."""
    b = CIRC_BASES[name]
    fx, fy, tau = POWER * b["Fx_pN"] * 1e-12, POWER * b["Fy_pN"] * 1e-12, POWER * b["Tauz_pNnm"] * 1e-21
    return fx, fy, tau, float(np.hypot(fx, fy)) * GAMMA_R / (GAMMA_T * abs(tau))
TAU_COLL = F * S.SIDE / 2        # collision torque scale [N m], for Lambda
HEADING = "tip"                  # triangles only

# --- time ------------------------------------------------------------------
T_TOTAL = 1500.0                 # simulated time [s]
DT = 4e-4                        # time step [s]
SEED = 0

FPS = 24
TARGET_FRAMES = 300


# --- grids -------------------------------------------------------------------
def circle(kind, phi, rt_um, seed=SEED, area=1, T=T_TOTAL, start="random", stiff=1,
           dt=DT, source=None, base=None):
    """base: None = the chosen force F along the body x axis (b1-b13); a key of CIRC_BASES = the fitted
    circular-pol force of that design at 30 uW, with the torque set by rt_um (the fitted torque at its own R_T).
    area: box area in units of the light-field area (4 -> twice the side).
    T: simulated time [s]; only labelled when it differs from T_TOTAL.
    start: "random" (uniform), "slab" (dense slab, squares only; dense_start.py) or "continue"
    (last frame of an earlier run; source = (folder, prefix, label) of that run).
    stiff: contact stiffness in units of spheropolygon.K_CONTACT; dt: time step [s]."""
    rt = "inf" if np.isinf(rt_um) else f"{rt_um:g}"
    phi_s = f"{phi:.2f}" if round(phi, 2) == phi else f"{phi:.3f}"   # 0.175 stays 0.175
    label = f"{kind}_phi{phi_s}_RT{rt}" + (f"_F{base}" if base else "") + (f"_s{seed}" if seed != SEED else "") \
        + (f"_A{area:g}" if area != 1 else "") + (f"_T{T:g}" if T != T_TOTAL else "") \
        + ("_slab" if start == "slab" else "") + ("_cont" if start == "continue" else "") \
        + (f"_k{stiff:g}" if stiff != 1 else "") + (f"_dt{dt * 1e3:g}ms" if dt != DT else "")
    if (start == "continue") != (source is not None):
        raise ValueError("start='continue' needs source, and only it")
    return {"kind": kind, "phi": phi, "drive": "circle", "R_T_um": rt_um, "seed": seed,
            "area": area, "T": T, "start": start, "stiff": stiff, "dt": dt, "label": label,
            **({"source": source} if source else {}), **({"base": base} if base else {})}


def linear(phi, lam, kappa, kind="square"):
    return {"kind": kind, "phi": phi, "drive": "linear", "Lambda": lam, "kappa": kappa,
            "label": f"{kind}_phi{phi:.2f}_lin_L{lam:g}_k{kappa:g}"}


def rotating(phi, lam, r_um, kind="square"):
    return {"kind": kind, "phi": phi, "drive": "rotating", "Lambda": lam, "kappa": 0.0,
            "R_T_um": r_um, "label": f"{kind}_phi{phi:.2f}_rot_L{lam:g}_R{r_um:g}"}


def fitted_circular(phi, design, kind="square"):
    return {"kind": kind, "phi": phi, "drive": "fitted_circular", "design": design,
            "label": f"{kind}_phi{phi:.2f}_{design}_circ"}


def _tail(seed, area, T):
    return (f"_s{seed}" if seed != SEED else "") + (f"_A{area:g}" if area != 1 else "") \
        + (f"_T{T:g}" if T != T_TOTAL else "")


def fitted_linear(phi, design, kind="square", seed=SEED, area=1, T=T_TOTAL, start="random", source=None,
                  align=None):
    """Static linear polarization along x with the fitted coefficients of a design (30 uW).
    start="continue": from the last frame of an earlier run, source = (folder, prefix, label) as in ``circle``;
    T is then the added time.
    align: None = the res 60 fit as it is; a resolution (80) = the alignment coefficient TZ_C at that resolution
    (``row_model.with_alignment``), label part ``_al80``."""
    if (start == "continue") != (source is not None):
        raise ValueError("start='continue' needs source, and only it")
    return {"kind": kind, "phi": phi, "drive": "fitted_linear", "design": design, "seed": seed,
            "area": area, "T": T, "start": start, **({"source": source} if source else {}),
            **({"align": align} if align else {}),
            "label": f"{kind}_phi{phi:.2f}_{design}_lin" + (f"_al{align}" if align else "") + _tail(seed, area, T)
                     + ("_cont" if start == "continue" else "")}


def rows(phi, n_rows, kind="square", seed=SEED, area=1, T=T_TOTAL, align=None):
    """Static linear polarization along x, ``n_rows`` filled rows of 16, coefficients from row_model.
    align: as in ``fitted_linear``."""
    return {"kind": kind, "phi": phi, "drive": "rows", "rows": n_rows, "seed": seed, "area": area,
            "T": T, **({"align": align} if align else {}),
            "label": f"{kind}_phi{phi:.2f}_rows{n_rows}_lin" + (f"_al{align}" if align else "")
                     + _tail(seed, area, T)}


# fitted circular-polarization runs at 30 uW of the designs
CIRCULAR_FITS = {"d1": "20260630-112250_desing1_res60_circular_30uW",
                 "d2": "20260630-111444_desing2_res60_circular_30uW"}

PHIS = [0.1, 0.25, 0.4, 0.6]
GRIDS = {
    "base": ("collective_b1", "b1",
             [circle(k, p, rt) for k in ["square", "disk"] for p in PHIS
              for rt in [5.0, 20.0, 80.0, np.inf]]),
    # the clustering switch of squares lies between R_T = 5 and 20 um
    "rt": ("collective_b1", "b1",
           [circle(k, p, rt) for k in ["square", "disk"] for p in [0.25, 0.4]
            for rt in [7.5, 10.0, 12.5, 15.0]]),
    "tri": ("collective_b1", "b1",
            [circle("triangle", p, rt) for p in PHIS for rt in [5.0, 20.0, 80.0, np.inf]]),
    # 2a: locked counter-propagating squares; 2b: across the Adler threshold
    "lin": ("collective_b2", "b2",
            [linear(p, lam, 0.0) for lam in [0.02, 0.2, 1.0] for p in PHIS]
            + [linear(0.25, 0.2, k) for k in [0.5, 0.8, 0.95, 1.2, 1.5, 2.0]]),
    # 2c: entrained (phase-locked) circling, same R as the circular-pol squares;
    # Lambda = 1 keeps kappa_eff = gamma_r Omega / tau2 <= 0.7 even at R = 5 um
    "rot": ("collective_b2", "b2",
            [rotating(p, 1.0, r) for p in PHIS for r in [5.0, 20.0, 80.0]]),
    # stage A of COLLECTIVE_PLAN.md section 9: the fitted designs themselves
    "design_circ": ("collective_b3", "b3",
                    [fitted_circular(p, d) for d in ["d1", "d2"] for p in PHIS]),
}
# stage B of COLLECTIVE_PLAN.md section 9: the R_T-phi map of squares with the chosen force.
# Conditions that already exist in collective_b1 are not repeated.
_EXISTING = {pt["label"] for g in ("base", "rt") for pt in GRIDS[g][2]}
GRIDS["radius_map"] = ("collective_b4", "b4",
                       [pt for p in [0.1, 0.175, 0.25, 0.325, 0.4, 0.5, 0.6]
                        for rt in [5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 40.0, 80.0]
                        if (pt := circle("square", p, rt))["label"] not in _EXISTING])
# phase 1 of COLLECTIVE_PLAN.md section 10: seeds 1 and 2 for the 14 borderline points of the
# squares map (state_table.csv, 2026-11-19), and a box with 4 times the area at one clear point
# per state (uniform, arrest, clusters, giant cluster). The large boxes come first, so that
# their speed is known early.
BORDERLINE = [(0.175, 12.5), (0.25, 10.0), (0.325, 5.0), (0.325, 7.5), (0.325, 10.0),
              (0.325, 80.0), (0.4, 10.0), (0.4, 20.0), (0.4, 80.0), (0.5, 10.0), (0.5, 12.5),
              (0.5, 15.0), (0.6, 10.0), (0.6, 12.5)]
SIZE_CHECK = [(0.4, 5.0), (0.175, 7.5), (0.25, 20.0), (0.6, 20.0)]
_big = [circle("square", p, rt, area=4) for p, rt in SIZE_CHECK]
GRIDS["phase1"] = ("collective_b5", "b5",
                   _big[:3] + [circle("square", p, rt, seed=s) for s in (1, 2)
                               for p, rt in BORDERLINE] + _big[3:])
# phase boundary (2026-11-25): in the 1x box the local density distribution is clearly
# two-peaked only deep inside the phase-separated region (phi >= 0.4, R_T >= 20 um); near
# R_T = 10-15 um the measures disagree because clusters span only a few cells. Cuts across
# the boundary in a 4x box, and two points in a 16x box to check that the coexisting
# densities do not move with box size. The 16x runs come first so that each lands on its
# own worker and their speed is known early.
CUTS = [(0.4, rt) for rt in (10.0, 12.5, 15.0, 20.0, 40.0)] \
    + [(0.5, rt) for rt in (10.0, 12.5, 15.0, 20.0, 40.0)] \
    + [(0.325, 20.0), (0.325, 80.0), (0.6, 10.0), (0.6, 12.5)]
GRIDS["boundary"] = ("collective_b6", "b6",
                     [circle("square", 0.5, 40.0, area=16), circle("square", 0.4, 20.0, area=16)]
                     + [circle("square", p, rt, area=4) for p, rt in CUTS])
# b7 (2026-12-01, first batch on the remote PC with 2 GPUs): what b6 left open.
# 1. Straight squares (R_T = inf) at phi 0.4 in 4x and 16x: do they coarsen where the
#    circling squares (R_T 20 um) stop at ~480 particles? Control for "circling stops coarsening".
# 2. phi 0.4, R_T 40 um in 16x: the 4x cluster (532) is still box-limited (S(k) peak at
#    50 of 71 l), needed for the cluster size against R_T.
# 3. Finite clusters vs bulk phase separation between phi 0.4 and 0.5: phi 0.45 at
#    R_T 15-40 um in 4x, and phi 0.5, R_T 15 um (1x 340 -> 4x 1010, still growing) in 16x.
# 4. Low-phi arrest is not stationary at 1500 s: four times longer runs in the normal box.
# Order balances the load over 3 workers on one GPU: each gets one 16x box and one long run.
LONG_T = 6000.0
GRIDS["b7"] = ("collective_b7", "b7",
               [circle("square", 0.4, np.inf, area=16), circle("square", 0.4, 40.0, area=16),
                circle("square", 0.5, 15.0, area=16)]
               + [circle("square", p, rt, T=LONG_T)
                  for p, rt in [(0.10, 7.5), (0.10, 12.5), (0.175, 7.5)]]
               + [circle("square", 0.4, np.inf, area=4), circle("square", 0.45, 15.0, area=4),
                  circle("square", 0.175, 12.5, T=LONG_T)]
               + [circle("square", 0.45, rt, area=4) for rt in (20.0, 40.0)])

# b8 (2026-12-02): hysteresis test. b7 left open whether the clusters of squares are finite or a
# slowly coarsening phase separation. These runs start phase separated (dense slab, phi 0.88, in a
# gas of phi 0.15; dense_start.py) in the 4x box; the same conditions from a random start are in
# b6 and b7 (4x, 1500 s). If the slab dissolves, the clusters are finite. If it survives and
# matches the random start, phase separation is supported. 3000 s: the first 1500 s compare
# directly with the random starts, the second half shows whether the slab is still changing.
SLAB_T = 3000.0
GRIDS["b8"] = ("collective_b8", "b8",
               [circle("square", p, rt, area=4, T=SLAB_T, start="slab")
                for p, rt in [(0.5, 15.0), (0.5, 20.0), (0.5, 40.0),
                              (0.4, 20.0), (0.4, 40.0), (0.4, np.inf)]])

# b9 (2026-12-02): the squares map in larger boxes (theory track; the small box of b1/b4 has the
# area of the light field). 16x area up to phi 0.25 and 4x above: 1458-5027 particles per run.
# Reason: the states are the same in all 24 larger-box runs of b5-b7 that match a small-box
# point, but at low phi this was hardly tested, and cluster sizes do depend on the box.
# On top of the 56 grid points, 18 points next to the state lines of squares_phase_diagram.py:
#   blue line (even / clustered): R_T 8.5 and 9.25 um at phi 0.25-0.6
#   red line (head-on pairs):     its left, upper and right edge
# Conditions that already exist with the same box in b5, b6 and b7 are not repeated. Random
# start, 1500 s, seed 0. Large runs first: worker i takes every n-th one, which balances them.
MAP_PHIS = [0.1, 0.175, 0.25, 0.325, 0.4, 0.5, 0.6]
MAP_RTS = [5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 40.0, 80.0]
EDGE = [(p, rt) for p in (0.25, 0.325, 0.4, 0.5, 0.6) for rt in (8.5, 9.25)] \
    + [(0.1, 6.25), (0.175, 6.25), (0.29, 5.0), (0.29, 6.25), (0.29, 7.5), (0.29, 8.5),
       (0.175, 11.25), (0.1, 13.75)]


def _map_area(phi):
    return 16 if phi <= 0.25 else 4


_HAVE = {pt["label"] for g in ("phase1", "boundary", "b7") for pt in GRIDS[g][2]}
GRIDS["b9"] = ("collective_b9", "b9",
               sorted([pt for p, rt in [(p, rt) for p in MAP_PHIS for rt in MAP_RTS] + EDGE
                       if (pt := circle("square", p, rt, area=_map_area(p)))["label"] not in _HAVE],
                      key=lambda pt: -pt["phi"] * pt["area"]))

# b10 (2026-12-03): does circling destroy the dense phase, and from which R_T on does it survive?
# b8: at phi 0.5 the slab dissolved at R_T 15 and 20 um and stayed at 40 um; at phi 0.4 it dissolved
# at 20 and 40 um, straight was undecided. 4x box, 3000 s for both starts, so they compare over the
# whole time. Seed 1 repeats the two undecided points. The last point repeats the b8 slab at phi 0.5,
# R_T 40 um with 4 times stiffer contacts and half the time step: that run had overlaps up to 881 nm.
GRIDS["b10"] = ("collective_b10", "b10",
                [circle("square", 0.5, rt, area=4, T=SLAB_T, start=st)
                 for rt in (30.0, 80.0, np.inf) for st in ("random", "slab")]
                + [circle("square", 0.5, 40.0, area=4, T=SLAB_T)]
                + [circle("square", 0.5, 40.0, seed=1, area=4, T=SLAB_T, start=st)
                   for st in ("random", "slab")]
                + [circle("square", 0.4, np.inf, area=4, T=SLAB_T),
                   circle("square", 0.4, np.inf, seed=1, area=4, T=SLAB_T, start="slab"),
                   circle("square", 0.5, 40.0, area=4, T=SLAB_T, start="slab", stiff=4, dt=DT / 2)])

# b11 (2026-12-04): is the dense phase at phi 0.5 a phase separation? b10: from R_T 30 um on both starts reach
# two densities and one box-sized domain in the 4x box, at 15-20 um not; seed 1 and the stiff run are weaker.
# Lever rule (validity_checks/lever.py, 1500 s runs): holds at R_T 80 um, not at 40 um, phi 0.4.
# All random start, 3000 s:
#   16x box, phi 0.5, R_T 20 and 40 um: does the dense domain grow with the box?
#   stiff contacts (4x) and dt 0.2 ms, phi 0.5, R_T 40 um, 4x box: stiffness, from a random start
#   4x box, phi 0.5, R_T 20 and 25 um, seeds 0 and 1: where between 20 and 30 um the two densities appear
#   4x box, R_T 40 and 80 um, phi 0.4 and 0.6: the lever rule at the end of the run
#   4x box, phi 0.4 straight, 6000 s (optional, last)
# Order for 3 workers (worker i takes every 3rd): a 16x run costs about 4 runs of 4x, the stiff one about 2, the
# 6000 s one about 2, so each worker gets about 6 units.
GRIDS["b11"] = ("collective_b11", "b11",
                [circle("square", 0.5, 20.0, area=16, T=SLAB_T),
                 circle("square", 0.5, 40.0, area=16, T=SLAB_T),
                 circle("square", 0.5, 40.0, area=4, T=SLAB_T, stiff=4, dt=DT / 2)]
                + [circle("square", 0.5, rt, seed=s, area=4, T=SLAB_T) for rt in (20.0, 25.0) for s in (0, 1)]
                + [circle("square", p, rt, area=4, T=SLAB_T) for rt in (40.0, 80.0) for p in (0.4, 0.6)]
                + [circle("square", 0.4, np.inf, area=4, T=LONG_T)])

# b12 (2026-12-07): full or arrested phase separation at phi 0.5, R_T 40 um, in the 16x box, from both sides.
# b11: the 16x run has the same two densities as 4x (dip 0.35), but its largest cluster is still rising at 3000 s
# (0.63 of N) and the domain length grows as about t^0.38; a box-filling domain would take about 15000 s.
#   1. the b11 16x run continued from its last frame for 6000 s more (9000 s in all): does the domain keep growing
#      or level off? Needs results/collective_b11/b11_*_square_phi0.50_RT40_A16_T3000 on the machine that runs it.
#   2. the same point from a dense slab (dense_start.py), 3000 s: does one box-sized domain stay one domain?
# 2 workers on one GPU: the continuation costs about twice the slab run.
GRIDS["b12"] = ("collective_b12", "b12",
                [circle("square", 0.5, 40.0, area=16, T=6000.0, start="continue",
                        source=("collective_b11", "b11", "square_phi0.50_RT40_A16_T3000")),
                 circle("square", 0.5, 40.0, area=16, T=SLAB_T, start="slab")])

# b13 (2026-12-08): where inside the dense region does full phase separation give way to finite domains?
# b11/b12 at phi 0.5 in 16x: phase separated at R_T 40 um, finite domains at 20 um. b12: a 16x slab start of
# 3000 s reaches the same end state as the 9000 s random start, so the slab tests a point at a third of the cost.
#   1. 16x slab, 3000 s: phi 0.6 at R_T 12.5, 15, 20 um (dense, never tested); phi 0.5 at 25, 30 um (the change,
#      4x: about 25 um); phi 0.5 at 20 um (finite from the other side). Does one box-filling domain survive?
#   2. 4x random, 3000 s: phi 0.6 at R_T 12.5, 15, 20 um, the two-density test from the random side (phi 0.5 at
#      20, 25, 30 um exists in b10/b11).
#   3. 16x random, seed 1, 6000 s, phi 0.5, R_T 40 um: the second seed of b12.
# Order for 3 workers (worker i takes every 3rd), from b11/b12: 16x 3000 s about 7.5 h, 16x 6000 s about 15 h,
# 4x 3000 s about 3.5 h. Worker 0: seed 1 and the three 4x runs (about 26 h); workers 1 and 2: three slabs each
# (about 23 h). Each worker starts with a phi 0.6 run, the points never tested.
GRIDS["b13"] = ("collective_b13", "b13",
                [circle("square", 0.5, 40.0, seed=1, area=16, T=LONG_T),
                 circle("square", 0.6, 12.5, area=16, T=SLAB_T, start="slab"),
                 circle("square", 0.6, 15.0, area=16, T=SLAB_T, start="slab"),
                 circle("square", 0.6, 12.5, area=4, T=SLAB_T),
                 circle("square", 0.6, 20.0, area=16, T=SLAB_T, start="slab"),
                 circle("square", 0.5, 25.0, area=16, T=SLAB_T, start="slab"),
                 circle("square", 0.6, 15.0, area=4, T=SLAB_T),
                 circle("square", 0.5, 30.0, area=16, T=SLAB_T, start="slab"),
                 circle("square", 0.5, 20.0, area=16, T=SLAB_T, start="slab"),
                 circle("square", 0.6, 20.0, area=4, T=SLAB_T)])

# b14 (2026-12-08): can the linear-polarization metasurface reach the dense phase and phase separation?
# The designs d5, d2, d6, d1 are one 16-row metasurface with 4, 8, 12, 16 filled rows. Under linear pol the
# torque is the off-centre push, so the loop radius grows as about 3.7 um / (1 - rows/16) (row_model.py):
# 13 rows 20 um, 14 rows 30 um (d6, 12 rows: 14 um). These loops turn at a non-uniform rate (kappa 1.7-1.8)
# and share a heading axis (S about 0.3), so the circular-pol map is only a guide. 4x box, random start,
# 3000 s, as the circular-pol comparison runs (b10, b11, b13). Readings in COLLECTIVE_PLAN.md before the runs.
#   1. 14 rows (30 um) at phi 0.4, 0.5, 0.6: phase separation as at R_T 30 um under circular pol?
#   2. 13 rows (20 um) at phi 0.5, 0.6: dense phase / finite domains as at R_T 20 um?
#   3. d6 (12 rows, fitted, 14 um) at phi 0.5: control with a fitted design, below the dense region.
# Each 4x run of 3000 s takes about 3.5 h. Phi 0.5 first.
GRIDS["b14"] = ("collective_b14", "b14",
                [rows(0.5, 14, area=4, T=SLAB_T), rows(0.5, 13, area=4, T=SLAB_T),
                 rows(0.6, 14, area=4, T=SLAB_T), rows(0.6, 13, area=4, T=SLAB_T),
                 rows(0.4, 14, area=4, T=SLAB_T), fitted_linear(0.5, "d6", area=4, T=SLAB_T)])

# Linear-pol state diagram (COLLECTIVE_PLAN.md, "Linear-pol state diagram"): filled rows of the 16-row metasurface
# against phi, 4x box, random start, two seeds. Every run has the same path length as a 3000 s circular-pol run
# (3000 s x 2.415 um/s = 7245 um = 725 sides), so T = path / mean loop speed of the design, rounded to 100 s.
LIN_PHIS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
LIN_PATH_M = SLAB_T * V0


def path_T(design, align=None):
    """Run length [s] that gives the path LIN_PATH_M at the design's mean speed (locked designs: the speed along
    the locked heading, theta = 0). ``design``: a fitted design ("d5") or a number of filled rows (interpolated).
    align: as in ``fitted_linear``."""
    FX, FY, TZ = row_model.fitted(design) if isinstance(design, str) else row_model.coefficients(design)
    if align:
        TZ = row_model.with_alignment(TZ, align)
    lp = row_model.loop(FX, FY, TZ)
    v = lp["v_mean_m_s"] if lp["loop"] else float(np.hypot(FX[0], FY[0])) * 1e-12 / GAMMA_T
    return float(max(100.0, round(LIN_PATH_M / v / 100.0) * 100.0))


def lin_grid(designs, phis=LIN_PHIS, seeds=(0, 1), n_workers=6, by_seed=False, align=None):
    """Points of the linear-pol map in snake order for ``--worker i/n_workers`` striding: sorted by cost (T, then
    phi), cut into blocks of n_workers, every second block reversed. A 4x run costs about 3.7 s of wall time per
    simulated second at N = 2000-3000 (b10, b11, b14), almost independent of N, so T sets the cost; plain sorting
    gave two workers both seeds of every long run (makespan 37 h for L1 on 6 workers, snake order 28 h).
    Measured on L1 (2026-12-11): 0.2-4.0 s per simulated second, rising with phi, 2.3 on average; 19.3 h in all.

    ``designs``: fitted designs ("d5") and / or numbers of filled rows (interpolated, ``rows``).
    by_seed: all runs of the first seed before the next, so that a complete one-seed map exists after half the
    time (as ``circ_grid``); with len(phis) == n_workers every worker still gets one run of each T per seed.
    align: as in ``fitted_linear``, for every point."""
    def point(d, p, s):
        if isinstance(d, str):
            return fitted_linear(p, d, seed=s, area=4, T=path_T(d, align), align=align)
        return rows(p, d, seed=s, area=4, T=path_T(d, align), align=align)
    pts = sorted((point(d, p, s) for d in designs for p in phis for s in seeds),
                 key=lambda q: (seeds.index(q["seed"]) if by_seed else 0, -q["T"], -q["phi"]))
    return [q for k in range(0, len(pts), n_workers)
            for q in (pts[k:k + n_workers] if (k // n_workers) % 2 == 0 else pts[k:k + n_workers][::-1])]


# L1 (2026-12-10): first stage of the linear-pol state diagram (the "L" series, new numbering apart from b1-b14), the four fitted designs (d5, d2, d6, d1 = 4, 8, 12,
# 16 rows; loop radius 4.7, 7.4, 14.2 um, locked) x phi 0.1-0.6 x seeds 0, 1: 48 runs. T = 7400, 3200, 2100, 900 s.
# Rows 6, 10, 11, 13, 14, 15 follow as L2 (below). Readings in COLLECTIVE_PLAN.md before the runs.
GRIDS["L1"] = ("collective_L1", "L1", lin_grid(["d5", "d2", "d6", "d1"]))

# Alignment torque (Ivan, 2026-12-11): the fits are res 60, where the alignment torque of the dimers is a third
# below its converged value (row_model.ALIGN_RUNS). L2 and L3 use TZ_C at res 80 (label part "_al80"); forces and
# lever-arm torques stay as fitted. L1, L1c and b14 are res 60 throughout.
ALIGN = row_model.ALIGN_RES

# L2 (2026-12-11): the six missing columns of the linear-pol state diagram, rows 6, 10, 11, 13, 14, 15 (loop
# radius 5.8, 9.9, 12.0, 20.5, 32, 102 um) x phi 0.1-0.6 x seeds 0, 1 = 72 runs at the L1 protocol, T = path /
# mean speed. The coefficients are interpolated by row_model from the four field-simulated designs (res 60), with
# TZ_C at res 80; they are not field simulations: decided by Ivan on 2026-12-11 after the test in
# validity_checks/row_scaling.py (loop radius of a left-out design predicted to 1-8 %). One field simulation at
# 14 rows is the check. The grid reads row_model.DESIGN_ROWS and ALIGN_RUNS: do not change them while L2 runs or
# before it is analysed, the same labels would mean other coefficients. Readings in COLLECTIVE_PLAN.md.
L2_ROWS = [6, 10, 11, 13, 14, 15]
GRIDS["L2"] = ("collective_L2", "L2", lin_grid(L2_ROWS, by_seed=True, align=ALIGN))

# L3 (2026-12-11): the 16-row column (d1) of L1 again with its alignment torque at res 80: TZ_C = 1116 instead
# of 733 pN nm, the field result of d1 itself, so the locking torque is 558 instead of 367 pN nm. phi 0.1-0.6 x
# seeds 0, 1 = 12 runs of 900 s. Against L1's d1 column it shows whether the state of the locked design depends
# on the locking torque; it replaces that column in the figure. Readings in COLLECTIVE_PLAN.md before the runs.
GRIDS["L3"] = ("collective_L3", "L3", lin_grid(["d1"], by_seed=True, align=ALIGN))

# C1 (2026-12-11): the circular-pol map at the same protocol as L1 (the "C" series; COLLECTIVE_PLAN.md section 0):
# regular grid, 4x box, random start, the path LIN_PATH_M, seeds 0 and 1. The 1500 s map (b5-b9) was too short in
# the dense region and had one seed, mixed boxes and an irregular grid. R_T = inf is the straight column, the
# reference for the locked design d1. Base force (changed 2026-12-11, before any C1 run): design 1 under circular
# pol at 30 uW (CIRC_BASES), 2.51 pN = 5.34 um/s, so T = 1400 s for the path; the column at 11.58 um is the real
# design (fitted torque). 10 x 6 x 2 = 120 runs. Readings in COLLECTIVE_PLAN.md before the runs.
C_BASE = "d1"
C_RTS = [5.0, 7.5, 10.0, 11.58, 15.0, 20.0, 30.0, 40.0, 80.0, np.inf]


def circ_T(base):
    """Run length [s] that gives the path LIN_PATH_M at the speed of a base design, rounded to 100 s as ``path_T``."""
    fx, fy, _, _ = circ_base(base)
    return float(max(100.0, round(LIN_PATH_M / (float(np.hypot(fx, fy)) / GAMMA_T) / 100.0) * 100.0))


def circ_grid(rts=C_RTS, phis=LIN_PHIS, seeds=(0, 1), n_workers=6, base=C_BASE):
    """Points of the circular-pol map for ``--worker i/n_workers`` striding: all of the first seed, then the
    next (a complete one-seed map after half the time), each from high to low phi, in snake order as ``lin_grid``.
    Every run has the same T, so every worker gets the same number of runs of each seed."""
    pts = [circle("square", p, rt, seed=s, area=4, T=circ_T(base), base=base)
           for s in seeds for p in sorted(phis, reverse=True) for rt in rts]
    return [q for k in range(0, len(pts), n_workers)
            for q in (pts[k:k + n_workers] if (k // n_workers) % 2 == 0 else pts[k:k + n_workers][::-1])]


GRIDS["C1"] = ("collective_C1", "C1", circ_grid())

# L1c (2026-12-11): the extension rule of COLLECTIVE_PLAN.md section 0 applied to L1. The five L1 runs with the
# drift flag (dip falls by more than 0.1 from the fifth to the last sixth, or E_pot rises by more than 20 % from the
# third to the fourth quarter), all d1, are continued from their last frame for the same path again (900 s).
# Needs results/collective_L1 on the machine that runs it.
L1C_POINTS = [(0.4, 0), (0.4, 1), (0.5, 0), (0.5, 1), (0.6, 0)]          # (phi, seed)
GRIDS["L1c"] = ("collective_L1c", "L1c",
                [fitted_linear(p, "d1", seed=s, area=4, T=path_T("d1"), start="continue",
                               source=("collective_L1", "L1",
                                       f"square_phi{p:.2f}_d1_lin" + _tail(s, 4, path_T("d1"))))
                 for p, s in L1C_POINTS])

# A2 of COLLECTIVE_PLAN.md: the fitted linear-polarization designs themselves, 1x box, 1500 s.
GRIDS["a2"] = ("collective_a2", "a2",
               [fitted_linear(p, d) for d in ["d1", "d2", "d5", "d6"] for p in PHIS])


def done(out_dir, prefix, label):
    return any((d / "trajectory.npz").exists()
               for d in out_dir.glob(f"{prefix}_*_{label}"))


def drive_of(pt):
    """-> (drive_fn, light series, T_SAMPLE, metadata of the drive)."""
    if pt["drive"] == "fitted_circular":
        source = CIRCULAR_FITS[pt["design"]]
        fit = json.loads((RESULTS_DIR / source / "metadata.json").read_text())["force"]
        fx, fy, tau = float(fit["Fx"]), float(fit["Fy"]), float(fit["tau"])
        force = float(np.hypot(fx, fy))
        n = int(round(T_TOTAL / 1.0))
        return (make_drive(F_body=(fx, fy), tau=tau), np.ones(n), 1.0,
                {"design": pt["design"], "design_source": f"results/{source}/metadata.json",
                 "F_N": force, "F_body_N": [fx, fy], "tau_Nm": tau,
                 "R_T_m": force * GAMMA_R / (GAMMA_T * abs(tau))})

    if pt["drive"] in ("fitted_linear", "rows"):
        if pt["drive"] == "rows":
            FX, FY, TZ = row_model.coefficients(pt["rows"])
            src = {"rows": pt["rows"], "rows_total": row_model.N_ROWS,
                   "coefficient_source": "row_model.py: interpolated from d5, d2, d6, d1 "
                                         "(4, 8, 12, 16 rows), linear pol, 30 uW"}
        else:
            FX, FY, TZ = row_model.fitted(pt["design"])
            src = {"design": pt["design"], "rows": row_model.DESIGN_ROWS.get(pt["design"]),
                   "design_source": str(row_model.design_source(pt["design"]).relative_to(RESULTS_DIR.parent))}
        if pt.get("align"):   # alignment coefficient at a higher resolution than the fit (row_model.ALIGN_RUNS)
            res = pt["align"]
            src["alignment_correction"] = {
                "resolution": res, "factor": row_model.align_factor(res), "applied_to": "TZ_pN_nm[2] (C)",
                "TZ_pN_nm_res60": [float(x) for x in TZ],
                "basis": f"tau_z of design 1 at a polarization angle of 45 deg, linear pol, 10 uW: the field "
                         f"simulation at res {res} over the one at res 60",
                "runs": {str(r): row_model.ALIGN_RUNS[r] for r in (60, res)},
                "measured_for_this_design": pt.get("design") == "d1"}
            TZ = row_model.with_alignment(TZ, res)
        lp = row_model.loop(FX, FY, TZ)
        n = int(round(pt.get("T", T_TOTAL) / 1.0))
        meta = {**src, "FX_pN": [float(x) for x in FX], "FY_pN": [float(x) for x in FY],
                "TZ_pN_nm": [float(x) for x in TZ], "phi_pol": 0.0,
                "tau0_Nm": lp["tau0_pN_nm"] * 1e-21, "tau2_Nm": lp["tau2_pN_nm"] * 1e-21,
                "kappa": lp["kappa"], "loop": lp["loop"]}
        if lp["loop"]:   # R_T_m and F_N: the loop radius and the force of the mean speed, for the analysis
            meta.update({"R_T_m": lp["R_eff_m"], "F_N": lp["v_mean_m_s"] * GAMMA_T,
                         "loop_period_s": lp["period_s"], "S_heading_single": lp["S_heading"]})
        else:
            meta.update({"R_T_m": np.inf, "F_N": float(np.hypot(FX[0], FY[0])) * 1e-12})
        return (make_active_optical_drive(list(FX), list(FY), list(TZ), phi_pol=0.0, power=1),
                np.ones(n), 1.0, meta)

    if pt["drive"] == "circle" and pt.get("base"):
        rt = pt["R_T_um"]
        fx, fy, tau_fit, rt_fit = circ_base(pt["base"])
        force = float(np.hypot(fx, fy))
        own = abs(rt * 1e-6 - rt_fit) < 1e-8          # the design's own radius (the label rounds it to 0.01 um)
        tau = tau_fit if own else 0.0 if np.isinf(rt) else float(np.sign(tau_fit)) * force * GAMMA_R / (GAMMA_T * rt * 1e-6)
        n = int(round(pt.get("T", T_TOTAL) / 1.0))
        return (make_drive(F_body=(fx, fy), tau=tau), np.ones(n), 1.0,
                {"R_T_m": rt_fit if own else rt * 1e-6, "tau_Nm": tau, "F_N": force, "F_body_N": [fx, fy],
                 "base_design": pt["base"], "torque_fitted": bool(own),
                 "base_source": {**CIRC_BASES[pt["base"]], "power_uW": 10 * POWER,
                                 "file": f"meep_simulations/cluster_simulations/{CIRC_BASES[pt['base']]['run_id']}"
                                         "/summary.json"}})

    if pt["drive"] == "circle":
        rt = pt["R_T_um"]
        tau = 0.0 if np.isinf(rt) else F * GAMMA_R / (GAMMA_T * rt * 1e-6)
        n = int(round(pt.get("T", T_TOTAL) / 1.0))
        return (make_drive(F_body=(F, 0.0), tau=tau), np.ones(n), 1.0,
                {"R_T_m": rt * 1e-6, "tau_Nm": tau})

    tau2 = pt["Lambda"] * TAU_COLL                       # [N m]
    tau0 = pt["kappa"] * tau2
    FX = [F * 1e12, F * 1e12, 0.0]                       # pN
    FY = [0.0, 0.0, 0.0]
    TZ = [tau0 * 1e21, tau0 * 1e21, 2 * tau2 * 1e21]     # pN nm
    meta = {"tau0_Nm": tau0, "tau2_Nm": tau2, "Lambda": pt["Lambda"],
            "kappa": pt["kappa"]}
    if pt["drive"] == "linear":
        n = int(round(T_TOTAL / 1.0))
        return (make_active_optical_drive(FX, FY, TZ, phi_pol=0.0, power=1),
                np.ones(n), 1.0, meta)

    t_sample = 0.2
    omega = V0 / (pt["R_T_um"] * 1e-6)                   # [rad/s], counter-clockwise
    n = int(round(T_TOTAL / t_sample))
    t = (np.arange(n) + 0.5) * t_sample                  # angle at mid-sample
    light = np.c_[np.ones(n), omega * t]
    meta.update({"Omega_rad_s": omega, "R_T_m": pt["R_T_um"] * 1e-6,
                 "kappa_eff": GAMMA_R * omega / tau2})
    return make_polarized_drive(FX, FY, TZ, power=1), light, t_sample, meta


def run_one(pt, out_dir, prefix, grid):
    kind, phi, label = pt["kind"], pt["phi"], pt["label"]
    seed, area = pt.get("seed", SEED), pt.get("area", 1)
    r_eq = R_EQ * np.sqrt(area)                  # radius of a disk with the box area
    N = int(round(phi * np.pi * r_eq ** 2 / S.AREA))
    box = np.sqrt(np.pi) * r_eq
    core, r = S.core_of(kind, HEADING)
    shapes = S.Shapes([core], [r])
    drive_fn, light, t_sample, dmeta = drive_of(pt)

    dt, k = pt.get("dt", DT), pt.get("stiff", 1) * S.K_CONTACT

    start = pt.get("start", "random")
    if start == "continue":
        folder, src_prefix, src_label = pt["source"]
        src = sorted(d for d in (RESULTS_DIR / folder).glob(f"{src_prefix}_*_{src_label}")
                     if (d / "trajectory.npz").exists())
        if len(src) != 1:
            raise FileNotFoundError(f"need exactly one finished run {folder}/{src_prefix}_*_{src_label}, "
                                    f"found {len(src)}")
        init = make_continue_init(src[0], RESULTS_DIR)
    elif start == "slab":
        init = make_slab_init(core, r)
    else:
        init = S.make_init(core, r)
    slab = start in ("slab", "continue")             # starts that carry a start_spec
    runner = make_runner(n_particles=N, sigma=S.SIDE / 3, box=box, drive_fn=drive_fn,
                         interaction_fn=S.make_interaction(shapes, None, k=k),
                         wall_fn=None, init=init, dt=dt,
                         steps_per_sample=int(round(t_sample / dt)),
                         initial_extra_capacity=4, progress=True)
    print(f"=== {label}: N={N}, {dmeta}", flush=True)
    centers, angles, box = runner(light, seed=seed)

    arrays = {"centers": centers, "angles": angles, "light": light, "box": box,
              "sigma": S.SIDE / 3, "body_outline": S.rounded_outline(core, r)}
    run_dir = save_run(
        arrays=arrays,
        meta={**runner.meta, **dmeta, "n_samples": len(light), "seed": seed, "area_factor": area,
              "start": pt.get("start", "random"), **({"start_spec": init.spec} if slab else {}),
              "kind": kind, "heading": HEADING, "boundary": "periodic", "phi": phi,
              "R_eq_m": r_eq, "F_N": dmeta.get("F_N", F),
              "drive_kind": "circle" if pt["drive"] == "fitted_circular" else pt["drive"],
              "T_sample_s": t_sample, "batch": out_dir.name, "grid": grid,
              "x64": os.environ["OPTSIM_X64"] != "0",
              "force_provenance": describe_run({"kind": kind, "drive_kind": pt["drive"],
                                                "F_N": F, **dmeta})},
        label=label, prefix=prefix, results_dir=out_dir, source=__file__)
    try:
        make_video(run_dir, out_path=str(run_dir / "movie.mp4"),
                   color_by="orientation", target_frames=TARGET_FRAMES, fps=FPS)
    except Exception as e:                       # a failed movie must not stop the batch
        print(f"WARNING: movie failed for {label}: {e}")
    return run_dir


if __name__ == "__main__":
    grid = sys.argv[sys.argv.index("--grid") + 1] if "--grid" in sys.argv else "base"
    folder, prefix, points = GRIDS[grid]
    if "--worker" in sys.argv:                   # split the full list, so a restart keeps the shares
        worker, n_workers = map(int, sys.argv[sys.argv.index("--worker") + 1].split("/"))
        points = points[worker::n_workers]
    out_dir = RESULTS_DIR / folder
    todo = [pt for pt in points if not done(out_dir, prefix, pt["label"])]
    print(f"grid {grid}: {len(todo)} runs to do -> {out_dir}")
    for pt in todo:
        print("  ", pt["label"])
    if "--dry" in sys.argv:
        sys.exit(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pt in todo:
        try:
            run_one(pt, out_dir, prefix, grid)
        except Exception:                        # keep going with the next point
            print(f"ERROR in {pt['label']}:")
            traceback.print_exc()
