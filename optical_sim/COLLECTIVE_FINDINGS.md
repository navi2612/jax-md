# Observed collective effects

Status: 2026-11-19. Source: the 94 runs in `results/collective_b1` and `results/collective_b2`,
the 8 fitted-design runs in `results/collective_b3`, and the 36 runs in `results/collective_b4`
that complete the squares radius map (chosen force, like b1). Phase 1 (`results/collective_b5`,
32 runs: extra seeds and a 4x box) is analysed separately in its own section below.

All runs: periodic box with the area of the 200 um light field, 1500 s, one seed, one system
size, no hydrodynamics, no friction, no optical coupling between particles. **None of the 94 runs
in b1 and b2 uses the fitted force and torque of a design.** Their propulsion force is a chosen
reference value (1.135 pN). Only the 8 runs in b3 use fitted values (d1 and d2, circular
polarization, 30 uW). Each run's `metadata.json` records this under `force_provenance`, and
`results/collective_provenance.csv` lists all runs. The `design_ga` values are excluded.

State rules and thresholds are in `state_diagrams.py`.

## How defendable the states are (2026-11-19)

**Not settled.** The measured quantities are standard in active matter: largest contact cluster,
density fluctuations S(k->0), and the cell density variance. The stopped and head-on fractions are
measured directly. The thresholds that turn them into states are my choices, and most boundaries
mark a gradual change, not a sharp transition.

| State | Assessment |
|---|---|
| Head-on arrest | Real effect: up to 61 % stopped with 84 % of touching pairs facing each other, visible in the videos, and absent in every disk run with the same drive. The 25 % and 30 % thresholds that set where it starts are chosen |
| Giant cluster | The clusters are real (up to 92 % of the particles). The 50 % threshold is chosen, and it is not shown whether this is phase separation or one large fluctuating cluster. Standard test: a two-peaked local density distribution and a larger box |
| Uniform vs finite clusters | Weakest boundary. S(k->0) rises smoothly with R_T, and the split at S = 1 (randomly placed particles) is a choice: a passive fluid lies well below 1 (0.17 at phi = 0.40), so another reference moves the line. Causes most of the 14 borderline points |
| Percolated uniform fluid | **Should probably be dropped.** The definition (largest cluster >= 50 % with even density) is not the standard percolation test, which asks whether a cluster spans the box. At phi = 0.60 contacts are hard to avoid. Merge it into uniform fluid, or redefine it with a spanning test |

**To make the diagram defendable.** Show the continuous quantities as maps over R_T and phi
(largest cluster, S(k->0) compared with a passive fluid, stopped fraction), and present the states
as a summary of them. Test giant clusters with the local density distribution and the 4x box of
phase 1, and arrest with contact lifetimes, using disks as the control. Report which boundaries
depend on the thresholds. These need only analysis of existing runs.

## Phase 1: repeat runs and larger box (2026-11-19)

Source: the 32 runs in `results/collective_b5`. The 14 borderline points of the squares map each
got seeds 1 and 2 (28 runs). Four points were also run in a box with 4x the area (N = 880-3016).
Same force, torque, dt and duration as the map. The audit is clean for all 32: speed 0.997-1.004
of v0, turning rate 0.954-1.009, median overlap 23-31 nm, maximum 589 nm, no NaN, no neighbor
list overflow, and provenance `tunable_radius`. Script and table:
scratchpad `b5_audit.py`, `b5_compare.py`, `b5_table.csv`.

**The measured quantities repeat well. The state labels at these points do not.** Spread between
the three seeds (relative standard deviation, median and maximum over the 14 points): S(k->0)
2.4 % and 4.7 %; cell density variance 3.9 % and 9.1 %; largest cluster 7.7 % and 14 %; stopped
fraction 5.0 % and 14 %. Only 6 of the 14 points give the same state for all three seeds. That
is expected: these points were picked because a quantity sits within 15 % of a threshold, and the
run-to-run spread is about that size. 12 of the 32 runs also change state within their second
half.

| Point (phi, R_T um) | States, seeds 0/1/2 | What decides it |
|---|---|---|
| 0.175, 12.5 | C A C | stopped 0.26-0.28, head-on 0.27-0.30, both at the arrest threshold |
| 0.325, 5 and 7.5 | U U A, U A U | stopped 0.23-0.33 at the 0.25 threshold |
| 0.40, 10 | U C U | S(k->0) 0.98-1.02 |
| 0.40, 20 / 0.40, 80 / 0.50, 12.5 | G G C, C G G, G G C | largest cluster 43-61 % |
| 0.60, 10 | P G P | density variance 0.93-1.02 |
| 0.25, 10 / 0.325, 10 / 0.325, 80 / 0.50, 10 / 0.50, 15 / 0.60, 12.5 | same for all seeds | |

**The switch near R_T = 10 um holds.** S(k->0) at R_T = 10 um, mean of three seeds: 1.04
(phi 0.25), 1.08 (0.325), 1.00 (0.40), 0.88 (0.50), 0.70 (0.60), with standard deviations of
0.01-0.03. Between 7.5 and 12.5 um it rises by 0.29-0.70 (seed 0), at least ten times the
spread. The rise is steady over the whole radius range, not a jump, so the "switch" is where
S(k->0) passes 1. That position is reproducible; only the label exactly at 10 um depends on the
seed.

**Arrest.** The strong arrest is reproducible: phi 0.175, R_T 7.5 um gives 61 % stopped and 82 %
head-on in the 4x box (61 % and 84 % in the normal box). At its edge (phi 0.325, stopped about
25 %) the label flips between seeds, so the boundary of the arrest region is set by the threshold,
not by a jump in the data.

**4x box: same state at all four points.** S(k->0), density variance, stopped and head-on
fractions change by at most 14 % (density variance at phi 0.175); most change by less than 6 %.

| phi, R_T um | State 1x / 4x | Largest cluster 1x / 4x | S(k->0) 1x / 4x | Stopped 1x / 4x |
|---|---|---|---|---|
| 0.175, 7.5 | A / A | 1.8 / 0.7 % | 0.68 / 0.72 | 61 / 61 % |
| 0.40, 5 | U / U | 3.4 / 1.1 % | 0.34 / 0.34 | 14 / 15 % |
| 0.25, 20 | C / C | 14 / 5.9 % | 1.65 / 1.67 | 19 / 19 % |
| 0.60, 20 | G / G | 90 / 78 % | 1.09 / 1.02 | 55 / 53 % |

The largest cluster, as a fraction of N, drops in the 4x box for the finite-cluster and uniform
points, as it should when clusters have a size of their own that does not grow with the box. At
phi 0.60 it stays at 78 %, as expected for a dense phase that fills the box. This alone does not
prove phase separation: at phi 0.60 a contact network can span the box without one.
The local density distribution is still needed.

**Consequences.** (1) Present the map as continuous quantities with these error bars, and use
state names only where the data are far from a threshold. (2) The percolated state flips with the
seed at the one point tested (phi 0.60, R_T 10 um), which supports dropping it. (3) The run-to-run
spread is only known at these 14 points; elsewhere it is assumed to be similar.

## Validity check (2026-11-18)

Scope: the 24 square runs under circular polarization were rechecked against their
trajectories. For disks, triangles and alignment-torque runs, only the run counts were checked.
Scripts are in `validity_checks/`, their results in `results/validity_check/`.

**Transfer to the fitted designs (one seed each).** The state and the cluster size carried over
wherever a reference run exists. The fraction of stopped particles did not.

| Design | phi | State: fitted | State: reference | Largest cluster, fitted | Largest cluster, reference | Stopped, fitted | Stopped, reference |
|---|---:|---|---|---:|---:|---:|---:|
| d2 (R_T = 5.2 um), reference R_T = 5 um | 0.10 | Uniform | Uniform | 1.7 % | 1.7 % | 21 % | 7 % |
| | 0.25 | Arrest | Arrest | 1.4 % | 1.4 % | 47 % | 30 % |
| | 0.40 | Uniform | Uniform | 3.5 % | 3.4 % | 16 % | 14 % |
| | 0.60 | Percolated | Percolated | 72 % | 66 % | 14 % | 18 % |
| d1 (R_T = 11.4 um), reference R_T = 10 and 12.5 um | 0.10 | Arrest | Arrest, Arrest | 3.8 % | 3.2 %, 3.9 % | 45 % | 40 %, 51 % |
| | 0.25 | Clusters | Clusters (borderline), Clusters | 7.7 % | 6.1 %, 8.5 % | 17 % | 27 %, 24 % |
| | 0.40 | Clusters (borderline) | Uniform (borderline), Clusters | 23.9 % | 14.3 %, 21.6 % | 17 % | 25 %, 25 % |
| | 0.60 | Giant cluster (borderline) | Percolated (borderline), Giant cluster (borderline) | 85 % | 84 %, 86 % | 40 % | 42 %, 45 % |

All 8 fitted runs agree with the reference runs at the nearest radii. The phi = 0.10 and 0.60
reference runs for d1 come from b4. The expected d1 range at phi = 0.40 was 14-22 %, so 23.9 % lies
slightly above it. The d1 arrest at phi = 0.10 comes from the radius: the reference runs at
R_T = 10 and 12.5 um arrest as well.

**Numerics of the fitted runs.** All 8 runs match their fitted inputs and have no neighbor-list
overflow. Isolated particles move within 0.5 % of the set speed and turn within 1 % of the set
rate. Each run keeps one state across the second half. The median overlap in contacts is 30-55 nm,
and the largest is 542 nm (d1, phi = 0.60).

**Numerics.** No neighbor-list overflow in the 94 runs. Isolated particles move at the set speed
within 0.3 %. Their turning rate is within 2 % of the set rate for phi <= 0.40. At phi = 0.60 it
differs by up to 6 % (R_T = 80 um), where few isolated particles are available.

**"Uniform" does not mean hyperuniform or more ordered than a passive fluid.** S(k->0) below 1
is expected for any particles that cannot overlap. Comparison at R_T = 5 um, averaged over the
same low-k band:

| phi | This work | Passive equal-area hard disks (Monte Carlo) |
|---|---:|---:|
| 0.10 | 0.66 | 0.70 |
| 0.25 | 0.30 | 0.37 |
| 0.40 | 0.34 | 0.17 |
| 0.60 | 0.28 | 0.045 |

The baseline uses disks, so it is approximate for squares.

**State boundaries are provisional.** S(k->0) rises smoothly with R_T (phi = 0.40: 0.34, 0.69,
0.98, 1.17, 1.26, 1.58 for R_T = 5-20 um), so the change looks like a crossover. The state names
come from chosen thresholds. 22 of the 24 runs keep one state across the second half of the run;
phi = 0.40 at R_T = 10 and 80 um do not. The largest clusters at phi = 0.40, R_T = 20 and 80 um
(56 % and 47 %) should not be read as a real non-monotonic trend from one seed.

**Head-on arrest.** In a test of 36 isolated pairs started head-on (240 s, one noise seed), the
fitted sideways force did not release them: 100 % of d1 and d2 particles stayed stopped. With
the same designs and no sideways force, 100 % (d1) and 98 % (d2) stayed stopped. The reference
drive at R_T = 5 um gave 80 %, so arrest strength near this radius depends on the exact values.
This test does not predict the arrested fraction in a dense system.

**Not tested yet.** Seed-to-seed variation, system size, friction, hydrodynamics, optical
coupling between particles, particle-to-particle spread and the finite light field. The fitted
R_T values also depend on the drag coefficients assumed in the code, and should be compared with
circle radii measured in the experiment.

## 1. Realizable type of particle, reference force: squares, circular polarization, turning radius 5-80 um (56 runs)

The turning radius can be set through the metasurface, so this is the current focus. The map has
8 radii (5, 7.5, 10, 12.5, 15, 20, 40, 80 um) and 7 area fractions (0.10, 0.175, 0.25, 0.325, 0.40,
0.50, 0.60): 20 runs in b1 and 36 in b4. Figure: `results/state_diagrams/states_squares_radius.png`.

**Range of the fitted designs.** At the chosen force, R_T = 5-10 um needs a torque of 3864-1932 pN nm,
inside the range of the propelling designs (1708-4175 pN nm, R_T = 3.4-11.4 um). R_T >= 12.5 um needs
less torque than any fitted design, so those columns are an extrapolation.

| Effect | Where | Evidence | Example run |
|---|---|---|---|
| Switch from uniform to clustered near R_T = 10 um | phi = 0.10-0.50 | S(k->0) at R_T = 10 um lies between 0.88 and 1.08 for all these phi; it is 0.30-0.92 at 5-7.5 um and 1.02-1.93 at 12.5 um and above | |
| Uniform fluid | R_T = 5 um up to phi = 0.50 (except arrest at 0.25); R_T = 7.5-10 um at phi = 0.325-0.50 | Largest cluster 1-50 %, S(k->0) 0.30-0.98 | `b4_20261118-174709_square_phi0.50_RT5` |
| Head-on arrest | phi = 0.10-0.25 at R_T = 5-12.5 um (exact range depends on phi) | 30-61 % of particles stopped; strongest at phi = 0.175, R_T = 7.5 um, with 61 % stopped and 84 % of touching pairs facing each other | `b4_20261118-153744_square_phi0.175_RT7.5` |
| Finite clusters | R_T >= 12.5-15 um at phi = 0.10-0.40; R_T = 10 um at phi = 0.25-0.325 | Largest cluster 6-47 % | `b4_20261118-171537_square_phi0.325_RT15` |
| Giant cluster | phi = 0.50-0.60 at R_T >= 12.5 um; phi = 0.40 at R_T = 20 um (borderline) | Largest cluster 50-92 %, uneven density | `b4_20261118-183720_square_phi0.50_RT20` |
| Percolated uniform fluid | phi = 0.60, R_T = 5-10 um | Largest contact cluster 66-84 %, but the density stays even | `b1_20261117-150551_square_phi0.60_RT5` |

**The two fitted designs fall on opposite sides of the switch.** d2 (R_T = 5.2 um) is uniform or
arrested, while d1 (R_T = 11.4 um) forms clusters, arrests at phi = 0.10, and forms a giant cluster at 0.60.

**Numerics of the 56 map runs.** All runs match their inputs (force, torque, N, time step, provenance
class) and have no neighbor-list overflow. Isolated particles move within 0.6 % of the set speed.
Their turning rate is within 2.2 % of the set rate, except in three dense runs with the weakest
torque (phi = 0.50 at R_T = 80 um, phi = 0.60 at 40 and 80 um), where it is 5-7 % low. The median overlap in contacts is 20-37 nm, and the
largest is 571 nm. 14 of the 56 cells are borderline. All 8 runs whose state changes during the
second half are among them.

**Open points.** One seed per cell. The giant cluster at phi = 0.40, R_T = 20 um sits between two
cluster cells and is borderline, so it should not be read as a trend. The arrested fraction depends
on the exact force (see the d1 and d2 comparison above).

## 2. Limiting case: squares without torque, R_T = infinity (4 runs)

No fitted design has zero torque. Largest cluster: 13 %, 21 %, 65 % and 93 % at phi = 0.10, 0.25,
0.40 and 0.60. Example: `b1_20261117-145215_square_phi0.40_RTinf`.

## 3. Conditional: disks and triangles (40 runs)

These runs apply the square's force model to shapes that have no force fit.

| Effect | Where | Evidence | Example run |
|---|---|---|---|
| Heading-sorted disk patches | Disks, R_T = 7.5-20 um at phi = 0.40; 10-12.5 um at phi = 0.25; 5 um at phi = 0.60 | Heading correlation of touching disks grows from 0-0.1 to 0.43-0.49, without any torque between disks | `b1_20261117-211855_disk_phi0.40_RT10` |
| Shape controls clustering | All 16 matching conditions | Largest cluster: disk < square < triangle | `b1_20261118-053932_triangle_phi0.40_RT20` |

## 4. Parked: artificial alignment torque (30 runs)

**These results describe hypothetical particles.** The alignment strength was chosen for the
simulation and cannot simply be tuned in the experiment.

| Effect | Drive | Evidence | Example run |
|---|---|---|---|
| Head-on arrest, no lanes | Static linear, Lambda = 1, phi = 0.10-0.40 | 58-77 % of particles stopped | `b2_20261117-233445_square_phi0.25_lin_L1_k0` |
| Alignment suppresses clusters | Static linear, phi = 0.40 | Largest cluster 59 % at Lambda = 0.02, 14 % at Lambda = 1 | |
| Synchronized circling in two groups | Rotating, Lambda = 1, R = 20 um, phi <= 0.25 | Turning rate 100 % and 96 % of the light's rate | `b2_20261118-012405_square_phi0.10_rot_L1_R20` |
| Density-driven phase slips | Rotating, Lambda = 1, R = 20 um | Turning rate 87 % at phi = 0.40 and 61 % at phi = 0.60; slips per particle per 100 s rise from 0.013 (phi = 0.10) to 0.48 (phi = 0.40), always half a turn backward | `b2_20261118-023011_square_phi0.40_rot_L1_R20` |
| Circling with stalled pairs | Rotating, Lambda = 1, R = 5 um | 64 % stopped at phi = 0.25 and 73 % at phi = 0.40 | `b2_20261118-014446_square_phi0.25_rot_L1_R5` |

**To come back to this:** simulate rotating polarization with the fitted coefficients of d2, d5
and d6. Their predicted circle radii are about 8, 5 and 16 um, with Lambda of about 0.24, 0.44
and 0.11 when locked.
