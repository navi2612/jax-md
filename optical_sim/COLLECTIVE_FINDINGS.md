# Observed collective effects

**Status 2026-12-11, later: roadmap adopted, see `COLLECTIVE_PLAN.md` section 0.** One protocol (that of L1) and one
regular grid for both polarizations; borders from trends along cuts and a table of snapshots, as in the two papers
of the group read on that day, instead of cuts fitted to each batch. The circular map is redone as C1 (108 runs,
set up, not launched). Until C1 and L2 exist, the diagrams described below (`squares_phase_diagram*.png`: 1500 s,
one seed, E_contact rule; `lin_state_diagram.png`: four columns) are working versions, not figures of the article.
The results of b8-b14 and L1 stand. Two corrections from that reading are marked in "State criteria and their
backing in the literature". sigma_E, the order parameter of the group's circle-swimmer paper, was tried on the
existing runs the same day ("Trial of sigma_E" in that section): usable as the colour of the maps, for linear pol
only in units of the push; not better than the energies we had. Later that day: linear pol is the main panel
again, and the circular scan gets the field-simulated force of d1 as its base ("Force provenance of the circular
map"); C1 has 120 runs of 1400 s, and five drifting d1 runs of L1 are set up for continuation (L1c). Later
again: the six missing linear-pol columns (L2, 72 runs) are set up with interpolated forces, by Ivan's decision
after a test of the row scaling; one field simulation at 14 rows is prepared as the check; and the alignment
torque of the res 60 fits turned out to be a third below its converged value, which touches the d1 and 15-row
columns ("Row scaling of force and torque", "L2 set up"). Last change of the day, by Ivan's decision: L2 and a
new d1 column (L3) use the converged alignment torque; nothing of this has been run.

**Status 2026-12-11: L1 (linear pol, four fitted designs) has a section after b14; it finds that the E_contact cut of
the circular map does not carry over to linear pol. A new state rule (pairs, two densities, fluid) and the first linear-pol diagram follow in "New state rule"; the circular map needs the C series for it. Status 2026-12-10: the section "Current state (2026-12-07)" comes first and holds; b12 (full phase separation at
phi 0.5, R_T 40 um in the 16x box) and b13 (where phase separation ends inside D: R_T 20-25 um at phi 0.5, 15-20 um
at phi 0.6; finite domains below) are added to it. b14 (linear pol, metasurface with 13 and 14 of 16 rows) has a
section of its own after b13.** It replaces the state
rule of the section of 2026-12-04 (rho_disp >= 1, states even and clustered); the measurements of that
section stand. The sections after it are from 2026-11-18 and 2026-11-19. Their numbers stand, but their state
names and some of their readings are replaced (see "What changed").

## Current state (2026-12-07): dense phase and fluid instead of clustered and even

The supervisor considered the clustering rule rho_disp >= 1 not ideal. The papers he gave are in `articles/`, all
from the Wittkowski group (Münster). The closest to our system is Bickmann et al., "Analytical approach to chiral
active systems: suppressed phase separation of interacting Brownian circle swimmers" (arXiv:2010.05262,
`articles/2010.05262v1.pdf`).

### Why rho_disp >= 1 was dropped

* **1 is the reference for points, not for particles.** A passive fluid of particles with area has smaller density
  fluctuations, and how much smaller depends on phi. Low-k S of passive equal-area hard disks
  (`results/validity_check/hard_baseline.json`): 0.70, 0.37, 0.17, 0.045 at phi 0.1, 0.25, 0.4, 0.6. Our S_k0 at
  R_T 10 um, on the old even / clustered line: 0.98 at phi 0.1 (1.4x passive), 0.73 at phi 0.6 (16x passive).
* **The old line is a threshold crossing, not a feature.** rho_disp rises smoothly with R_T at every phi, and the
  line at R_T about 10 um is where it crosses 1. Neither measure below changes there.
* **One cell size, no length.** rho_disp cannot tell finite clusters from one dense domain.

### The two new measures (`analysis.analyze_structure`, cache version 2)

**1. Energy per loaded contact.** The contact energy of the model, 1/2 k max(0, 2r - d)^2 over all vertex-edge
terms, summed per touching pair:

    E_contact = (sum of the pair energies) / (number of pairs with energy > 0),   in units of E0 = F^2 / (2k)

E0 is the energy of one contact term that holds one particle's push. Free collisions give about 0.5 (0.42-0.67 at
every point with phi <= 0.25). Above 1 a contact holds more than one particle's push: pressure inside dense
domains. Bickmann et al. build a contact graph with the pair energy as edge weight and use the energy per particle
E_pot / N (correction 2026-12-11: its standard deviation over the particles, sigma_E, not the mean; see "Reading of
Bickmann et al. 2022") to mark motility-induced phase separation of circle swimmers. They argue against L_c (circle-swimmer
clusters rotate, break and re-form; L_c cannot tell dense packing from a pressed cluster) and against the largest
cluster (depends on the box). Per contact rather than per particle, because E_pot / N also rises with the number
of contacts: phi 0.6, R_T 5 um gives 0.92, close to the 1.2 of clustered runs at phi 0.5, R_T 15 um.

**2. Characteristic length** (Stenhammar et al., Soft Matter 10, 1489 (2014); used for the state diagrams of the
2D and 3D papers in `articles/`):

    L_c = 2 pi * integral S(k) dk / integral k S(k) dk,   |k| from 2 pi / box to pi / l

S(k) of the second half, averaged in shells of width 2 pi / box. pi / l is the papers' cutoff (pi / sigma, about
the first minimum of S). A flat S(k) gives about 4 l. For finite clusters L_c levels off when the box grows; for
one domain filling the box it grows in proportion to the box.

### The rule

| State | Condition |
|---|---|
| P, head-on pairs | stopped >= 0.25 **and** head_on >= 0.30 (unchanged) |
| D, dense phase | otherwise, E_contact >= 1.3 |
| F, fluid | otherwise |

* **Why 1.3.** No map point has a value between 1.20 and 1.40. The jump coincides with a jump in L_c: phi 0.5,
  9.7 to 14.6 l from R_T 15 to 20 um; phi 0.6, 9.5 to 14.4 l from 10 to 12.5 um. 1.3 is a choice inside this gap; a
  point is borderline when moving a threshold by 15 % changes its state.
* **No line between even and clustered.** How clustered the fluid is showed as the colour of the diagram (L_c),
  without a threshold. **Since 2026-12-11 the colour is E_contact itself** (log scale 0.4-6, the same scale as the
  linear-pol diagram): the D line is then the 1.3 contour of the colour, and in the fluid E_contact rises from the
  0.5 of free collisions to about 0.9 towards the line. States, lines and points are unchanged. L_c stays a measure
  (box-size scaling, the b11-b13 tests) but is no longer shown.

### The diagram (2026-12-07)

Figure: `results/state_diagrams/squares_phase_diagram.png` (copy in `figures/state_diagrams/`). Table:
`squares_large_box_table.csv` (new columns L_c, E_pot, E_contact, z_loaded, state_rho = state of the old rule).
Same 77 runs as on 2026-12-04 (16x box for phi <= 0.25, 4x above, 1500 s, seed 0).

Since 2026-12-10 the figure splits D by the 16x tests of b11-b13 (`squares_phase_diagram.TESTED_16X`, diamonds):
filled = phase separated (phi 0.5 at R_T 25, 30, 40 um; phi 0.6 at 20 um), open = finite domains (phi 0.6 at 12.5
and 15 um), half filled = depends on the start (phi 0.5 at 20 um; open from b11 until b13). A dashed line
(`PS_EDGE`) marks where phase separation ends, drawn only between phi 0.5 and 0.6; the regions are labelled
"Phase separated" and "Finite domains". The E_contact states and lines are unchanged. Not tested: the dense
points at phi 0.45 and 0.4 and at R_T 80 um. (2026-12-08 to 12-10: two diamonds only, 40 um filled, 20 um open.)

**51 fluid, 17 head-on pairs, 9 dense phase, 14 borderline.** Against the old rule: the 17 head-on points are the
same, the 21 even points are fluid, the 39 clustered points split into 30 fluid and 9 dense.

* **Dense phase:** phi 0.6 at R_T >= 12.5 um, phi 0.5 at R_T >= 20 um, phi 0.45 at 40 um. Borderline on the
  energy: phi 0.6 at 9.25 and 10 um (1.16, 1.17), phi 0.5 at 20 and 40 um (1.40, 1.47), phi 0.4 at 80 um (1.20).
* **The lower edge of the dense region rises as the circles get tighter:** phi about 0.42 at R_T 40-80 um, 0.5 at
  20 um, 0.55 at 12.5-15 um, 0.6 at 10 um. Bickmann et al. predict this trend for circle swimmers (the spinodal
  moves to higher density as the angular speed grows, the critical density stays fixed).
* **3000 s runs** (b10, b11; random start, standard contacts, values over 1500-3000 s,
  `squares_long_runs.csv`): all 12 at map points are dense. Two map points change: phi 0.4 at R_T 40 um
  (E_contact 1.07 at 1500 s, 1.43 at 3000 s) and 80 um (1.20, 1.68). The figure marks them. So the 1500 s map
  gives too small a dense region at phi 0.4. phi 0.5 at R_T 20 um seed 0 is just above the threshold (1.305).

### Dense domains of finite size, or one domain?

L_c in particle sides, random starts, against the box:

| phi, R_T | Run | 1x | 4x | 16x | Reading |
|---|---|---:|---:|---:|---|
| 0.40, 20 um | 1500 s | 8.8-11.2 (3 seeds) | 9.8 | 10.3 | Levels off: finite clusters (fluid) |
| 0.50, 15 um | 1500 s | 7.7-9.5 (3 seeds) | 9.7 | 11.2 | Levels off: finite clusters (fluid) |
| 0.50, 20 um | 3000 s | | 14.7 / 18.0 (seeds 0 / 1) | 18.5 | About levels off: dense domains of finite size |
| 0.50, 40 um | 1500 s | 12.8 | 17.2 | 21.8 | Grows by about 1.3 per doubling of the box side |
| 0.50, 40 um | 3000 s | | 34.5 / 24.2 (seeds 0 / 1) | 31.9 | 16x not above 4x; still rising in time |
| 0.40, straight | 1500 s | 11.5 | 15.7 | 21.7 | Grows by about 1.4 per doubling |

* For one domain filling the box L_c / box would stay fixed: 0.34-0.49 in the 4x box at 3000 s, but 0.23 in the 16x
  box at R_T 40 um. The 16x run is not there yet at 3000 s. The b11 two-density test below now gives the same two
  densities in 16x as in 4x at R_T 40 um, and a separated state for straight squares at 6000 s.
* **Reading: at R_T 20 um the dense phase forms domains of finite size. (Called arrested phase separation here
  before b11; the b11 density test shows no two densities at 20 um, in 4x or 16x, so it is a clustered fluid with
  finite clusters, not arrested phase separation.) At R_T 40 um the domains coarsen until one domain fills the 16x
  box (b12, 9000 s; L_c / box 0.44): full phase separation, one seed. Straight squares in 16x: not decided.** Bickmann et al. leave exactly this
  open: at which angular speed full phase separation gives way to arrested phase separation.
* **Update from b13 (2026-12-10):** a 16x slab at phi 0.5, R_T 20 um stays one domain for 3000 s, so this point
  depends on the start (finite domains from a random start, a slab survives) rather than plainly finite. Seed 1 at
  R_T 40 um separates as seed 0. The line between phase separation and finite domains lies at R_T 20-25 um at
  phi 0.5 and 15-20 um at phi 0.6; see "b13" below.

### b11: two-density test at 3000 s (2026-12-07)

12 runs, random start, 3000 s (phi 0.4 straight: 6000 s), seed 0 unless stated. Readings written in
`COLLECTIVE_PLAN.md` before this test (L_c and E_contact of the runs were already known). Script
`validity_checks/b11.py`, tables `results/validity_check/b11_time.csv` and `b11_density.csv`. The b10 runs were not
on this machine, so b10 values below are from the table above. Dip: two-peak test (1 = one peak). Window 2500-2999 s
unless stated. Cluster: largest cluster / N.

| Run | Peaks (3 l) | Dip 3 l / 5 l | Cluster, 1250 s -> 2750 s | Reading against the plan |
|---|---|---:|---|---|
| phi 0.5, R_T 40 um, **16x** | 0.14 / 0.95 | 0.35 / 0.36 | 0.37 -> 0.63, rising | Same two densities as 4x (b10: 0.00-0.14 / 0.95-0.99). Not arrested, but coarsening not finished |
| phi 0.5, R_T 20 um, **16x** | 0.32 / 0.81 | 0.93 / 1.00 | 0.28 -> 0.28, flat (4x: 0.55) | Finite clusters, as in 4x |
| phi 0.5, R_T 20 um, 4x, seeds 0 / 1 | 0.32 / 0.85-0.92 | 0.89, 0.82 / 0.98, 0.75 | 0.55, 0.54 | No two densities |
| phi 0.5, R_T 25 um, 4x, seeds 0 / 1 | 0.14 / 0.92; 0.32 / 0.88 | 0.44, 0.95 / 0.41, 0.89 | 0.75, 0.49 | Seed 0 separates, seed 1 does not: change at about 25 um, within the seed scatter |
| phi 0.5, R_T 40 um, 4x, stiff, dt 0.2 ms | 0.11 / 0.92 | 0.40 / 0.36 | 0.72 -> 0.76 | Within the b10 seed range (0.17-0.58): stiffness does not decide the dense phase |
| phi 0.4, R_T 40 um | 0.18 / 0.88 | 0.79 / 0.61 | 0.48 -> 0.54 | Two weak peaks now (one peak at 1500 s) |
| phi 0.6, R_T 40 um | 0.04 / 0.95 | 0.29 / 0.33 | 0.89 -> 0.92 | Two peaks |
| phi 0.4, R_T 80 um | 0.18 / 0.88 | 0.94 / 0.95 | 0.57 -> 0.53 | Barely two peaks, weaker than at 1500 s (0.88) |
| phi 0.6, R_T 80 um | 0.11 / 0.95 | 0.36 / 0.40 | 0.88 -> 0.90 | Two peaks |
| phi 0.4, straight, 6000 s | 0.00 / 0.99 (5500-5999 s) | 0.11 / 0.15 (2500-2999 s: 0.70 / 0.81) | 0.66 -> 0.42 -> 0.92 at 5750 s | Separates slowly: one box-sized domain (mode 0.44) after about 4000 s. rho_disp still rising (4.58) |

* **Lever rule at 3000 s.** The peaks stay at about 0.0-0.2 and 0.88-0.99 from phi 0.4 to 0.6 at R_T 40 and 80 um. Dense
  share against f = (phi - lo) / (hi - lo): 0.28 / 0.31, 0.43 / 0.44 (16x), 0.56 / 0.62 at R_T 40 um; 0.29 / 0.31,
  0.56 / 0.58 at R_T 80 um. Within 0.05 except phi 0.6 at R_T 40 um (0.055). The share alone does not discriminate:
  runs with one peak also give a share close to f (phi 0.4, R_T 40 um at 1000-1499 s: 0.29), so the fixed peaks are
  the part that counts.
* **Domains are now larger than the measuring disks:** in the 16x run at R_T 40 um the dip is the same at 3 l and 5 l
  (0.35, 0.36). At 1500 s it was 0.74 and 0.98.
* **phi 0.4 is the weak edge.** At R_T 80 um it got weaker between 1500 and 3000 s; at R_T 40 um it got stronger.
  phi 0.4 is close to the dilute side of the two-phase region at both radii.

**Conclusion: for R_T >= 30 um (from about 25 um, depending on the seed) and for straight squares, the dense phase is
a coexistence of two densities. It has the same densities in the 4x and 16x boxes, does not depend on the start or on
the contact stiffness, and keeps its densities when phi changes. At R_T 20 um the clusters stay finite in the 16x box.
What is still missing for phase separation: the 16x run at R_T 40 um is still coarsening at 3000 s (largest cluster
0.63 and rising), so the final state in the large box is not reached, and there is one seed per point in 16x.** The
reading in the plan that covers this case was written twice (">= 0.5 or rising" supports, "still rising" undecided);
both apply: arrest is ruled out up to 3000 s, the end state is not shown.

### Motility signatures and exchange (b11 runs, 2026-12-07)

`validity_checks/b12.py` (motility part on every b11 run, last 500 s; exchange on the 16x run at R_T 40 um from
1500 s on). phi_loc: local area fraction in a disk of 3 l around each particle. Tables `results/validity_check/b12_*.csv`.

* **Speed falls with local density in every run.** speed / v0 over 2 s: 1.00 at phi_loc < 0.05, about 0.5 at 0.3,
  0.11-0.24 at 0.95 (straight squares: 0.05). In the deep dense phase (phi_loc > 0.75) 0.12-0.26, in the deep gas
  (< 0.35) 0.52-0.57. Particles in the dense phase are blocked, not moving with it.
* **Particles point into the denser side.** Mean heading along the density gradient: about 0 in the dilute gas,
  0.30-0.46 at phi_loc 0.3-0.7 with circling, up to 0.61 for straight squares, and 0.15-0.23 at phi_loc 0.95 (a disk of
  3 l can still reach the edge of a domain). This is the MIPS signature: self-propulsion pushes particles into the
  dense region, without any attraction.
* **No alignment.** Polar order of the headings: 0.03-0.10 in the dense phase and 0.03-0.07 in the gas. Random
  headings give 1 / sqrt(n) = 0.01-0.07. Weakly above that in some dense phases (0.10 at phi 0.6, R_T 40 um, against
  0.02), far from flocking.
* **Not specific to the separating runs.** R_T 20 um (finite clusters, no two densities) shows the same speed drop and
  the same inward headings as R_T 40 um. So the clustering is motility-induced at every R_T tested; whether it grows
  to a macroscopic phase is the separate question of b12.
* **The coexistence is dynamic** (16x, R_T 40 um, from 1500 s): within 1250 s, 34 % of the particles deep in the dense
  phase at 1500 s have been deep in the gas at some time (7 % are there at 2750 s), and 88 % of the gas particles have
  been in the dense phase. The median dense particle moved 18.7 l. Particles keep moving between the phases while
  the dense share grows (0.71 to 0.76 of the particles with phi_loc > 0.55).

### b12: full or arrested phase separation at phi 0.5, R_T 40 um? (2026-12-08)

Two runs in the 16x box (N = 10053, side 141.8 l), seed 0: the b11 16x run continued from its last frame to 9000 s
in all, and a slab start of 3000 s. Readings written in `COLLECTIVE_PLAN.md` before the runs. Script
`validity_checks/b12.py`, tables `results/validity_check/b12_{time,density,exchange,motility,motility_runs}.csv`,
snapshots `results/validity_check/b12_frames.png`. L: domain length of `hysteresis.series` (as in `b11_time.csv`),
not L_c.

| Random start, continued | 3000 s | 6000 s | 9000 s |
|---|---:|---:|---:|
| Largest cluster / N (250 s window before) | 0.63 | 0.71 | 0.80 |
| L [l] | 24.5 | 30.3 | 35.7 |
| Peaks at 3 l | 0.14 / 0.95 | 0.11 / 0.99 | 0.07 / 0.99 |
| Dip 3 l / 5 l | 0.35 / 0.36 | 0.21 / 0.15 | 0.14 / 0.13 |
| Largest box-scale mode | 0.15 | 0.28 | 0.33 (0.39 at 8000-8500 s) |
| L_c / box (`structure.npz`, 500 s window before) | 0.26 | 0.38 | 0.44 |

| Slab start | 0 s | 1000-1499 s | 2500-2999 s |
|---|---:|---:|---:|
| Largest cluster / N | 0.45 | 0.78-0.79 | 0.78-0.80 |
| L [l] | 66 | 33 | 27-30 |
| Peaks at 3 l | | 0.11 / 0.95 | 0.11 / 0.95 |
| Dip 3 l / 5 l | | 0.18 / 0.15 | 0.25 / 0.23 |
| Box-scale modes x / y | 0.46 / 0.00 | 0.42-0.43 / 0.01-0.02 | 0.24-0.27 / 0.11-0.14 |

* **Random start: no arrest up to 9000 s.** L at 9000 s is 1.46 x 24.5 l (reading: >= 1.3 x, t^0.38 gives about
  37 l); L ~ t^0.35 from 3000 to 9000 s. The growth comes in steps: the largest cluster is flat at 0.66-0.70 from 3500
  to 5750 s, then jumps to 0.78 within 6000-6500 s, and rises slowly to 0.80-0.81.
* **The growth ends at the box, not before.** At 9000 s the largest cluster (0.80) equals the dense share (0.80 of
  the particles with phi_loc > 0.55): every dense particle is in one domain. It wraps around the periodic box
  (snapshot), one box-scale mode is >= 0.3 from 6500 s on, and L_c / box (0.44) lies in the range of the
  separated 4x runs (0.34-0.49). The plan's threshold "largest cluster >= 0.85" came from the 4x runs and is not
  reached, but the slab, which starts box-filling, settles at the same 0.78-0.80: in 16x at phi 0.5 one box-filling
  domain gives about 0.80.
* **Slab start: stays one domain and forgets the start.** Largest cluster 0.78-0.80 over the last 1000 s, dip 0.25,
  densities within 0.03 of 0.14 / 0.95. The lattice of the start is gone by 1500 s (snapshot; not measured). Of the
  particles deep in the slab at t = 0, 26 % had been deep in the gas by 1500 s and 37 % by 2750 s; of the gas
  particles, 51 % and 80 % had been deep in the slab. Median displacement of the slab particles 32 l.
* **The slab changes shape over the last 1000 s.** mode_x falls 0.43 -> 0.24, mode_y rises to 0.14, L falls 34 -> 27
  l, L_c 60 -> 50 l. The snapshots show the straight slab bending into a winding band that stays connected, not
  breaking up (largest cluster unchanged). The plan counts a turning domain as one domain, as in b10; this is the
  only measure still moving.
* **Same end state from both sides.** Densities 0.07-0.11 / 0.95-0.99, dense share 0.43 against f, largest cluster
  about 0.80, L 28-36 l. Motility signatures as in b11: speed / v0 1.00 in the gas, 0.09-0.16 at phi_loc 0.9-1;
  headings up the density gradient 0.3-0.4 at the interface; polar order 0.01-0.03 in both phases (no alignment).
* **The coexistence stays dynamic in the large domain.** Continuation, from 3000 s: 33 % of the deep-dense particles
  have been deep in the gas within 2750 s (b11 run: 34 % within 1250 s; slab: 37 % within 2750 s), 47 % within
  5750 s; 99.9 % of the gas particles have entered the dense phase. The median dense particle moved 80 l, more
  than half the box. In the second half, 7-10 % of the start-dense particles are deep in the gas at any time.

**Reading (plan, "Both together"): run 1 grows, the slab stays one domain: full phase separation at phi 0.5, R_T 40
um, from both sides, in the 16x box.** Coarsening goes on until one domain fills the box, and a box-filling domain
started by hand stays one domain while exchanging particles with the gas. Arrested phase separation (domains that
stop at a finite size below the box) is ruled out up to the 16x box at this point. Open: one seed in 16x (in 4x,
seed 1 separated more weakly than seed 0), and the slab is still reshaping at 3000 s.

* **E_pot depends on the history of the domain.** In the dense phase E_pot is 17-19 in the continuation (from
  5500 s) and 6-9 in the slab, at the same densities and the same domain size. In the continuation it jumps from 12.8
  to 17.5 before and during that jump (5000-6000 s); in the slab it falls from 9 to 6 while the slab bends. Both are far above the cut
  of the state rule, so the rule is unaffected, but E_pot / N is not a state variable of the dense phase: values
  from runs with different histories do not compare.

### b13: where does phase separation end inside D? (2026-12-10)

10 runs, seed 0 unless stated: six 16x slab starts of 3000 s (phi 0.6 at R_T 12.5, 15, 20 um; phi 0.5 at 20, 25,
30 um), three 4x random starts of 3000 s at phi 0.6 (12.5, 15, 20 um), and seed 1 at phi 0.5, R_T 40 um in 16x for
6000 s. Readings written in `COLLECTIVE_PLAN.md` before the runs. Script `validity_checks/b13.py`, tables
`results/validity_check/b13_{time,density,exchange}.csv`, snapshots `b13_frames.png` (`b13.py --frames`). cl:
largest cluster / N; fd: dense share (particles with phi_loc > 0.55); L: domain length of `hysteresis.series`, as in
b12; dip at 3 l / 5 l. Slab values over the last 1000 s (dip: 2500-2999 s).

| Point | 16x slab | Random start | Reading (plan, "Point") |
|---|---|---|---|
| phi 0.5, 30 um | cl 0.76-0.78, fd 0.77-0.78; dip 0.15 / 0.13; peaks 0.11 / 0.99; L flat 31-32 l | two densities (b10, 4x, dip 0.24) | **Phase separated** |
| phi 0.5, 25 um | cl 0.78-0.80, fd 0.77-0.78; dip 0.15 / 0.13; peaks 0.11 / 0.95; L flat 31-32 l | seed 0 two densities, seed 1 not (b11, 4x) | **Phase separated** (random side seed-dependent) |
| phi 0.5, 20 um | cl 0.73, fd 0.73-0.74; dip 0.21 / 0.16; peaks 0.18 / 0.95; L falls 30 -> 27 l | no two densities (b11, 4x and 16x, dip 0.89-0.97) | **Depends on the start** |
| phi 0.6, 20 um | cl 0.81-0.82, fd 0.83; dip 0.24 / 0.19; peaks 0.14 / 0.99; L flat 32 l | dip 0.99 -> 0.69 (3 l), 0.88 -> 0.59 (5 l), peaks 0.28 / 0.92 | **Phase separated**, weak from the random side |
| phi 0.6, 15 um | cl 0.80 -> 0.71, fd 0.76; dip 0.60 -> 0.82 (3 l); L 24 -> 18.7 l | dip 0.77 / 0.75, L 18.7 l | **Finite domains** |
| phi 0.6, 12.5 um | cl 0.79 -> 0.67, fd 0.73, still falling; low peak at 0.35-0.39; L 23 -> 20 l | one peak (0.53-0.57), L 14 l | **Finite domains** (still breaking up at 3000 s) |

* **Phase separation ends at R_T 20-25 um at phi 0.5 and 15-20 um at phi 0.6.** Above, a box-filling slab stays one
  domain (cl within 0.05 of fd, L flat at 31-32 l as the b12 slab, peaks at the reference densities) and a random
  start reaches two densities. Below, the slab breaks up.
* **Below the line the domains have a size of their own.** At phi 0.6, 15 um the slab breaks up to L 18.7 l, the
  value the 4x random start reaches; the dip rises from 0.60 to 0.82 as the slab goes. At 12.5 um the gas between
  the domains is a fluid of phi about 0.35 rather than a gas (low peak 0.35-0.39 against 0.0-0.2). So the lower
  part of D (phi 0.6 at 12.5-15 um) is dense domains of finite size, as phi 0.5 at 20 um from a random start.
* **phi 0.5, 20 um holds a slab but does not form one.** By the written criteria the slab survives (dip 0.21,
  cl = fd, exchange rising), while no random start at this point shows two densities (b11, 4x and 16x, 3000 s).
  The b8 slab at this point dissolved in the 4x box, so the box matters. Two readings: a binodal region (the
  coexistence is stable but a random start cannot nucleate it), or slow formation. The slab is still changing: L
  falls 30 -> 29 -> 27.5 -> 27 l over the last 1000 s, and the snapshot at 3000 s shows the band pinching off two
  pieces while cl stays at fd. Not decided at 3000 s.
* **Trend in phi, within the spacing of the points.** Spontaneous two densities (random start) need 25-30 um at
  phi 0.5 but appear at 20 um at phi 0.6 (weak, dip still falling), as Bickmann et al. predict (the spinodal moves
  to higher density as the circles tighten). For the slab the line is 20-25 um and 15-20 um. Both shifts are one
  grid step.
* **Seed 1 at phi 0.5, R_T 40 um (16x, 6000 s) agrees with seed 0.** Dip 0.59 / 0.40 / 0.24 at 1500 / 3000 / 6000 s
  (seed 0 in b12: 0.35 at 3000 s, 0.21 at 6000 s); peaks 0.14 / 0.99; cl 0.40 -> 0.66 -> 0.71 at 1500 / 3000 / 6000 s
  against fd 0.76, still rising; L 20 -> 23 -> 28 l. Reading (plan): **phase separation at R_T 40 um stands with two
  seeds**; seed 1 is slower, as in 4x.
* **The coexistence is dynamic in every surviving slab.** Of the particles deep in the slab at t = 0, 31-42 % have
  been deep in the gas by 3000 s and the share still rises in the second half; of the gas particles, 64-90 % have
  been deep in the dense phase. Seed 1, from 3000 s: 38 % within 3000 s, as in b12.
* Limits: one seed per slab, 3000 s; phi 0.5 at 20 um and phi 0.6 at 12.5 um still change at the end. The random
  side at phi 0.6 is from the 4x box only.

### b14: linear polarization, metasurface with 13 and 14 of 16 rows (2026-12-10)

6 runs, 4x box, random start, 3000 s, seed 0, static linear polarization along x, coefficients of `row_model.py`
(13 and 14 rows interpolated, d6 fitted). Readings written in `COLLECTIVE_PLAN.md` before the runs. Script
`validity_checks/b14.py`, tables `results/validity_check/b14_{time,density,order}.csv`, snapshots `b14_frames.png`
(`b14.py --frames`). The circular-pol references are 4x random starts, seed 0, at the same loop radius and phi
(b6, b10, b11, b13). E_contact, L_c / box and cl1 from the batches' `structure_summary.csv`.

| Run | Loop radius | E_contact lin / circ | Dip 3 l, 1000-1499 -> 2500-2999 s (circ, late) | cl1 lin / circ | Reading (plan) |
|---|---:|---:|---|---:|---|
| 14 rows, phi 0.5 | 30.4 um | 3.48 / 3.49 (30 um) | 0.22 -> 0.57 (0.24) | 0.74 / 0.79 | Between: weak, a second seed |
| 14 rows, phi 0.6 | 30.4 um | 5.14 / 4.64 (40 um) | 0.45 -> 0.57 (0.29) | 0.89 / 0.88 | Between (expected <= 0.5) |
| 14 rows, phi 0.4 | 30.4 um | 1.39 / 1.43 (40 um) | 1.00 -> 1.00 (0.79) | 0.34 / 0.53 | Expected, not decisive |
| 13 rows, phi 0.5 | 20.0 um | **1.89** / 1.30 (20 um) | 0.95 -> 0.74; 5 l: 0.91 (0.89) | 0.61 / 0.59 | Dense, finite domains: expected |
| 13 rows, phi 0.6 | 20.0 um | **4.33** / 2.62 (20 um) | 0.52 -> 0.73 (0.69) | 0.84 / 0.81 | **Dense phase reachable with 13 rows** |
| d6 (12 rows), phi 0.5 | 14.2 um | **1.32** / 0.94 (15 um) | 1.00 -> 1.00 (1.00) | 0.37 / 0.37 | On the cut 1.3 (expected below) |

* **The dense phase starts about where the loop radius says, and earlier at small radii.** At 30 um E_contact of
  linear and circular pol agree (3.48 / 3.49). At 14-20 um the linear loops give 40-65 % more (1.89 against 1.30,
  4.33 against 2.62, 1.32 against 0.94). The fitted design d6 lies on the cut of D at phi 0.5. A guess not tested:
  the turning rate changes about 3.5x around a linear-pol loop, and the slow-turning stretches act like a larger
  radius. One seed per run, and the circular references themselves scatter between seeds (25 um: 2.58 for seed 0).
* **Linear-pol domains do not keep coarsening; they break up and re-form.** 14 rows at phi 0.5 form one domain
  faster than circular 30 um (L 27.5 l at 1000-1499 s against 22.5; cl 0.85 against 0.78) and then lose it: L
  22.7, 21.3, 25.4, 22.5, 19.8, 21.1 l over 1500-3000 s, cl swinging 0.67-0.83, dip from 0.22 back to 0.57. The
  circular run grows steadily to 28 l and dip 0.24. 14 rows at phi 0.6: L 31 l at 1500-1749 s, then 21-25 l
  (circular 40 um: grows to 30 l). 13 rows at phi 0.6: 26 l, then 19-22 l. The snapshots show a compact domain that
  splits into pieces and re-forms. Not seen under circular pol at any point. One seed, 4x box.
* **No collective alignment, no lanes, no stretched domains.** Global heading order S = |<e^{2 i theta}>| is
  0.03-0.05 (circular 0.01-0.03), far below the single-particle value of 0.28-0.32 (noise-free loop, time
  average). Deep in the gas 0.09-0.13 (circular 0.04-0.06): collisions reset the loops before the bias builds up.
  Local polar order against shuffled headings, and lane order against `lane_rand`, are as in the circular runs
  (P_loc 0.29-0.36 against 0.21-0.24; lane 0.18-0.22 against 0.12-0.19). Domain anisotropy of S(k) at
  |k| < 2 pi / (6 l), sum S (ky^2 - kx^2) / sum S k^2: -0.02 to 0.03, within the frame scatter (0.03-0.06) and the
  circular runs (-0.06 to 0.03). Reading (plan): the energy rule needs no polar or nematic order parameter here.
* **Correction to the plan:** a single particle spends more time heading along y, perpendicular to the
  polarization, not along x: <cos 2 theta> = -0.29 for 13 and 14 rows (the torque magnitude is smallest at
  theta = 90 deg, 617 against 2002 pN nm at theta = 0).
* **Together (plan):** 14 rows separate only weakly and not stably, 13 rows do not separate (dense, finite).
  Neither "the circular map carries over" nor "neither separates" fits cleanly: the onset of the dense phase
  carries over by loop radius (or comes earlier), the stability of phase separation does not.
* Limits: one seed, 4x box, 3000 s; the coefficients of 13 and 14 rows are an interpolation, not a field simulation.
* **Correction (2026-12-11, after L1):** part of the "40-65 % more" comes from the unit of E_contact, not from the
  structure. See "L1" below: at phi 0.1, where there are only free collisions, d6 already gives 0.75 against 0.45 for
  circular pol at 15 um.

### L1: linear-pol state diagram, stage 1, the four fitted designs (2026-12-11)

48 runs (`GRIDS["L1"]`), all complete: d5, d2, d6, d1 (4, 8, 12, 16 rows; loop radius 4.7, 7.4, 14.2 um, locked) x
phi 0.1-0.6 x seeds 0, 1, 4x box, random start, the same path length (T 7400, 3200, 2100, 900 s). Readings written in
`COLLECTIVE_PLAN.md` before the runs. Script `validity_checks/L1.py`, table `results/validity_check/L1_table.csv`,
figures `L1_overview.png` (E_contact, largest cluster and stopped fraction against phi, with the large-box circular map at
5, 7.5 and 15 um) and `L1_frames.png` (last frame of seed 0, coloured by heading). The two seeds agree closely at
every point except d1 at phi 0.3 and 0.6.

State by the rule of the circular map (seed 0 / seed 1), with E_contact, E_self and the largest cluster (mean of seeds):

| phi | d5 (4 rows) | d2 (8 rows) | d6 (12 rows) | d1 (16 rows) |
|---|---|---|---|---|
| 0.6 | D/D 1.89, 1.36, 0.17 | D/D 1.40, 0.91, 0.70 | D/D 2.23, 1.46, 0.82 | F/D 1.40, 2.65, 0.91 |
| 0.5 | D/D 1.69, 1.25, 0.02 | F/F 1.12, 0.72, 0.11 | D/D 1.32, 0.87, 0.47 | F/F 0.99, 1.86, 0.77 |
| 0.4 | D/D 1.60, 1.20, 0.01 | F/F 0.96, 0.62, 0.03 | F/F 1.04, 0.68, 0.20 | F/F 0.88, 1.64, 0.63 |
| 0.3 | D/D 1.53, 1.19, 0.00 | P/P 0.92, 0.59, 0.01 | F/F 0.82, 0.53, 0.07 | F/F 0.50, 0.92, 0.31 |
| 0.2 | D/D 1.47, 1.17, 0.00 | P/P 0.82, 0.60, 0.01 | F/F 0.71, 0.47, 0.04 | F/F 0.28, 0.50, 0.13 |
| 0.1 | D/D 1.39, 1.10, 0.00 | P/P 0.79, 0.61, 0.01 | P/P 0.75, 0.50, 0.02 | F/F 0.20, 0.33, 0.04 |

E_self = E_contact in units of the mean squared push at the headings the particles actually have,
<|F(theta)|^2> / 2k, instead of F_N^2 / 2k. Under circular pol the two are the same.

* **The energy cut 1.3 does not carry over to linear pol: it is wrong in both directions.** d5 is a uniform fluid at
  every phi (snapshots; largest cluster <= 0.17, one density peak), yet E_contact is 1.31-1.89, so every point is
  "D". d1 separates into compact dense domains and an empty gas from phi 0.4 (snapshots; largest cluster 0.63-0.92;
  two-peak test at 3 l: peaks at 0-0.11 and 0.88-0.96, dip 0.30-0.72), yet E_contact stays at 0.74-1.11, so it is "F" (except seed 1
  at phi 0.6). 1.3 does not lie in a gap of these data. Cause: the unit E0 = F_N^2 / 2k. For the loops F_N is the
  loop-averaged force; for d1 it is A, the force along the polarization, but inside clusters d1 loses its alignment
  (S = |<e^{2 i theta}>| 0.25 at phi 0.1, 0.03 at phi 0.6) and pushes with only 0.73 A (rms). E_self fixes d1
  (1.64-2.65 at phi 0.4-0.6, 0.33-0.92 below) but not d5: d5's free-collision baseline is 1.10 already at phi 0.1,
  against 0.45-0.6 under circular pol. A guess not tested: d5 has the largest torque per force (|tau| / F up to about
  7 um against 3.4 um for circular 5 um), so its contacts are loaded by torque, not by the push.
  Following the plan ("if 1.3 is not in a gap, the D border goes where E_contact jumps against rows or phi"), the
  readings below use the trend within each design together with the largest cluster, the two-peak test and the
  snapshots.
* **Head-on pairs carry over at 7.4 um, not at 4.7 um.** d2: P at phi 0.1-0.3 with both seeds, stopped 0.51-0.65
  at phi 0.1-0.2 (circular 7.5 um: 0.45-0.63), head-on 0.76-0.81; phi 0.3 is near the thresholds (0.32-0.33 / 0.35-0.36),
  as in the circular map. d6 at phi 0.1 is P (stopped 0.30-0.33, head-on 0.41-0.43), as circular 15 um at phi 0.1
  (0.28 / 0.33). d5 is F: stopped 0.01-0.19 against 0.05-0.30 for circular 5 um, where P is only a thin strip at phi
  0.25-0.29. Plan reading: pairs do not need a constant turning rate. At the small-radius edge linear pol stops fewer
  particles.
* **The stalled pairs sit at one angle set by the design: a pair property, not a collective effect.** d2 at phi
  0.1-0.2 has global nematic order S 0.40-0.46 with the director at -54 to -60 deg from the polarization (both seeds),
  against 0.30 along y (-88.5 deg) for the free loop. Split by particle (path speed over 20 s below 0.25 v0, second
  half): the stopped particles give S 0.66-0.68 at -50 to -52 deg; the moving ones give 0.18-0.23 at -83 to -86 deg,
  i.e. about the free loop. 92-98 % of the stopped particles sit in clusters of exactly two. So each isolated pair
  stalls at about the same heading, fixed by the orientation-dependent force and torque; pairs are not in contact with
  each other, and there are no aligned domains. d6 at phi 0.1 is the same (stopped 0.63-0.64 at -32 deg, 60 % in
  pairs). The global S only counts how many particles are in pairs. Could be checked with a two-particle run; possibly
  visible in an experiment as pairs at a fixed angle to the polarization. Not a state of its own.
* **Clustering follows the loop radius.** The largest cluster of d5, d2, d6 lies on the circular large-box map at 5,
  7.5 and 15 um (`L1_overview.png`, middle panel), d6 slightly above at phi 0.4-0.5 (0.20 / 0.47 against 0.11 /
  0.37; the circular runs had half the path length). The E_contact excess of the linear loops (b14) is mostly
  the unit: d6 against circular 15 um is 1.65x at phi 0.1, 1.40x at phi 0.5, 1.25x at phi 0.6, i.e. it shrinks as the
  density rises.
* **d6 reaches the dense phase at phi 0.6** under every normalization (E_contact 2.17 / 2.29, E_self 1.46, largest
  cluster 0.82, compact domains), with both seeds. No two densities (dip 0.98-1.00 at 3 l): dense, not separated, as
  circular 15-20 um at phi 0.6 (b13: finite domains). phi 0.5 lies on the cut again (1.31 / 1.34; b14: 1.32), now
  with two seeds, but E_self is 0.87 and the largest cluster 0.47: borderline. No break-up and re-forming as in b14
  (largest cluster changes by -19 % to +7 % from the third to the fourth quarter).
* **d2 at phi 0.6**: largest cluster 0.70 (a network of contacts, not a compact domain), E_contact 1.38-1.41, E_self
  0.91. The circular 7.5 um run at phi 0.6 has the same largest cluster (0.68) and E_contact 0.91, which made it "F".
  Undecided; it hinges on the rule.
* **d1 (locked, Lambda 0.06): dense domains and an empty gas, without head-on arrest and without lanes.** From phi 0.4:
  stopped 0.61-0.87 but head-on only 0.05-0.07, so not head-on arrest. Largest cluster 0.63 / 0.64 at phi 0.4, as
  the parked b2 runs at weak locking (Lambda 0.02: 0.59). Lane order above `lane_rand` by only 0.04-0.09 (0.19-0.25
  against 0.11-0.18), so no lanes. Local polar order above the shuffled baseline by 0.10-0.17: the domains hold
  patches heading the same way. **Not converged:** E_pot rises by 35-89 % from the third to the fourth quarter at
  phi 0.4 and 21-37 % at phi 0.5 (the plan's mark is 20 %), and the seeds differ at phi 0.3 (largest cluster 0.45 /
  0.17) and phi 0.6 (E_contact 1.11 / 1.68). Equal path length gives d1 only 900 s, while the domains are still
  coarsening.
* Polar order: none anywhere (P <= 0.05). Domain anisotropy of S(k) within the frame scatter, except d5 (-0.05 to
  -0.09 against a scatter of 0.03-0.07; marginal).
* **Together:** with the loops (4-12 rows) the circular map carries over by loop radius for pairs and clusters,
  where the stalled pairs sit at a fixed angle (a pair property). The fully filled metasurface (16 rows) is the one with phase
  separation, and the plan expected lanes there. The state rule needs a decision before the figure: E_self, the
  trend within each design, or a measure that does not depend on the unit of force.
* Limits: 4x box only; d1 too short; the circular references are 1500 s runs (half the path).

### New state rule: pairs, two densities, fluid; first linear-pol diagram (2026-12-11)

Because E_contact needs a unit of force and fails on L1, the states are now defined physically, the same for every
polarization (`squares_map.classify_phase`): **P** head-on pairs (stopped >= 0.25 and head-on >= 0.3), **S** phase
separated (two peaks of the local area fraction in disks of 3 sides, dip <= 0.5 in the last sixth of the run),
**F** fluid otherwise. How clustered a fluid is (even, network, large finite domains) is shown as colour only (z,
touching neighbours per particle; no unit of force), without a line. The dense/fluid line of E_contact was a cut in
a smooth rise, i.e. a convention, not a state border.

**The dip needs long runs.** Followed over time (sixths of the run), the dip of separating runs starts at 1 and
falls for 1000-2000 s before it settles:

| circular, 4x, 3000 s | dip, last sixth |
|---|---|
| phi 0.5, R_T 30 / 40 (s0) / 40 (s1) / 80 um | 0.24 / 0.17 / 0.44 (falling) / 0.39 |
| phi 0.6, R_T 40 / 80 um | 0.29 (falling) / 0.36 |
| phi 0.5, R_T 25 um (s0 / s1) | 0.44 / 0.95 |
| phi 0.5, R_T 20 um (s0 / s1) | 0.90 / 0.82 |
| phi 0.4, R_T 40 / 80 um | 0.79 / 0.94 |

At 3000 s separated runs end at <= 0.44 and the others at >= 0.79: a real gap. On the 1500 s circular map (dip over
750-1500 s) only phi 0.6, R_T 80 um is below 0.5 (0.45); phi 0.5 at 40 and 80 um are at 0.78 and 0.65 and still
falling. **So the circular map cannot be classified by this rule; it needs the C series at the L1 protocol** (one
run length everywhere, 2 seeds, 4x box). The circular figures keep the E_contact rule until then.

**L1 by the new rule** (`lin_state_diagram.py` -> `figures/state_diagrams/lin_state_diagram.png`, table
`lin_state_table.csv`; seed 0 / seed 1):

| phi | d5, 4 rows | d2, 8 rows | d6, 12 rows | d1, 16 rows |
|---|---|---|---|---|
| 0.6 | F/F | F/F | F/F | S/S |
| 0.5 | F/F | F/F | F/F | S/S |
| 0.4 | F/F | F/F | F/F | S/F |
| 0.3 | F/F | P/P | F/F | F/F |
| 0.2 | F/F | P/P | F/F | F/F |
| 0.1 | F/F | P/P | P/P | F/F |

* The number of filled rows alone takes the system from an even fluid (4 rows: largest cluster <= 0.17) through
  head-on pairs (8 rows, phi <= 0.3) and large finite domains (12 rows: largest cluster 0.82 at phi 0.6 but one
  density, dip 0.96-1.00) to phase separation (16 rows, from phi 0.4-0.5). The largest cluster grows with the rows
  at every phi.
* d1 separates at lower phi than any circular point at 3000 s (phi 0.4, R_T 80 um: 0.94). d1 is nearly a straight
  swimmer locked to +-x, so the circular reference needs a straight column before this can be called a linear-pol
  effect.
* Still coarsening (dip falls by > 0.1 from the fifth to the last sixth): d1 phi 0.4 (both seeds; seed 1 0.81 ->
  0.60, hence S/F), phi 0.5 seed 1, phi 0.6 seed 0. The border of d1 at phi 0.4 is not settled at 900 s.
* The cut 0.5 on the dip is our choice; on L1 all non-d1 runs end at 0.95-1.00, so it decides only within d1.

### Limits of the new rule

* **E_contact grows with time and box inside dense domains:** phi 0.5, R_T 40 um: 1.41, 1.47, 1.85 in the 1x, 4x,
  16x box (1500 s); 2.55-4.95 in the 4x box at 3000 s. In the fluid it does not depend on the box (phi 0.5, R_T
  15 um: 0.90-1.03 in all boxes). The dense region of the 1500 s map is a lower bound.
* **Stiffness:** the run with 4x stiffer contacts (b11) gives E_contact 3.30, between the two seeds of the soft
  contacts (2.55, 4.95). Within the scatter, but one run.
* One seed per point; 1.3 is a choice inside the gap.
* The formulas of Bickmann et al. (D_R,eff = D_R (1 + omega*^2), the critical Pe) hold for omega* = omega / D_R up to
  about 1. Ours is 58-930 (R_T 80 to 5 um), and their critical Pe would be about 1.4e5 at R_T 80 um against our
  Pe of about 2700, i.e. no motility-induced phase separation at all. Only the trends carry over.

### Row scaling of force and torque: can the missing rows be interpolated? (2026-12-11)

Ivan's question: can the designs with other row counts be scaled from the forces and torques that exist, so that
not every one needs a field simulation? Tested with `validity_checks/row_scaling.py` on the field results on this
PC (linear pol, res 60, 30 uW). The layout names in the case files confirm the row counts: d5 top 4 rows, d2 top
half, d6 top 12 rows, d1 all 16. Three more layouts exist that no model here had used: design 7 (right 5 of 10
columns), design 8 (right 3 columns), design 9 (one quadrant).

**The physical picture.** Every dimer gives the same force and torque, and the filled part acts at its centre:
force = (share of dimers) x force of d1; torque = (share) x torque of d1 - (offset of the centre) x force. For
rows filled from the top the offset is (1 - f) x 4.8 um, which gives the f (1 - f) term of `row_model.py`.

**Test 1: the two-parameter row model, one design left out** (fitted on three, asked for the fourth):

| Left out | Loop radius, field | predicted | Mean speed, field | predicted | kappa, field | predicted |
|---|---:|---:|---:|---:|---:|---:|
| d5, 4 rows (edge of the range) | 4.71 um | 4.84 (+3 %) | 0.98 um/s | 1.13 (+15 %) | 1.62 | 1.87 |
| d2, 8 rows | 7.44 um | 7.21 (-3 %) | 2.26 | 2.19 (-3 %) | 1.82 | 1.77 |
| d6, 12 rows | 14.22 um | 15.30 (+8 %) | 3.50 | 3.36 (-4 %) | 1.92 | 1.72 |
| d1, 16 rows (edge) | locked | locked | 7.93 | 8.11 (+2 %) | 0 | 0.74 |

**Test 2: no free parameter, scaled from d1 alone:** loop radius 4.74, 7.11, 14.32 um for 4, 8, 12 rows
(+0.6 %, -4 %, +0.7 %); mean speed +20 %, +5 %, +1 %; kappa 2.0-2.1 against 1.6-1.9.

**Test 3: layouts outside the row family, force scaled by the share of dimers:** the main force coefficient (FX
at polarization angle 0) is right to -0.2 % (5 columns), -2.4 % (3 columns), -3.2 % (quadrant). The quadrant's
main torque coefficient is -2212 pN nm against -2235 scaled (1 %).

**What scales and what does not.**
* The main force coefficient and the lever-arm torque add up dimer by dimer to within 4 % in all six designs.
* The force coefficient at polarization angle 90 (FX_B, about a third of the main one) does not: scaling from d1
  overestimates it by 5 % (12 rows), 15 % (8 rows), 21-46 % (4 rows, columns, quadrant). It is weaker than
  proportional for sparse fillings. This is what puts the speed off for few rows and kappa off everywhere.
* So the loop radius, the axis of the diagram, is predicted to 1-8 %; the mean speed to 2-15 % (only the clock,
  the runs are compared at equal path); kappa, the unevenness of the turning, to about 0.2.

**For the six rows of L2** the two models agree: loop radius 5.8 / 5.7 um (6 rows), 9.8 / 9.5 (10), 11.9 / 11.4
(11), 20.0 / 19.2 (13), 30.4 / 29.4 (14), 66.9 / 67.2 (15). A 3 % error of the constant torque moves the radius by
4 % at 13 and 14 rows and by 5 % at 15 rows, less than feared for the neighbourhood of the locking point. The
columns of the diagram are a factor 1.2 to 2.2 apart, so an error of this size does not move a column into its
neighbour.

**Limits.** Four designs, so each left-out test has one degree of freedom. 13, 14 and 15 rows lie between d6
(loops of 14 um) and d1 (locked), where the radius rises from 20 to 67 um; no field result lies in that stretch.
How much the collective state depends on kappa at fixed radius is not known. All at res 60 (see the next section
for what that means for the alignment torque).

**Reading.** The scaling is sound enough to run the missing columns with interpolated forces, marked as such
(`force_provenance` class `interpolated_design`, as b14). One field simulation at 14 rows would turn the stretch
between 12 and 16 rows, where the border of phase separation lies, from an interpolation into a tested one.
**Decided by Ivan the same day:** L2 runs with the interpolated forces, and only 14 rows get a field simulation
(`COLLECTIVE_PLAN.md`, section 0, "L2").

### L2 set up; Ivan's earlier note on the per-dimer model; the alignment torque at res 60 (2026-12-11)

**An earlier and fuller test of the same scaling exists.** `meep_simulations/metaspinner/force_fit_model_findings.md`
(2026-11-10) tests a model in which every dimer has the same force and torque, calibrated on design 1, against the
field results of designs 2-9. I found it only while preparing the 14-row case, after the test above. It agrees
with that test and goes further:
* Force for the field along the dimer axis: the same per dimer from 4 to 16 rows and from 3 to 10 columns, within
  2-4 %. Torques that are lever arm times force (designs 2, 5, 6) carry over within about 5 %. (Above: 4 %.)
* Force for the field across the dimer axis (our FX_B) is lost at every edge of a patch: small patches are
  overestimated by up to 1.46 times. (Above: 5-46 %.) The note has a correction per missing neighbour that
  brings this to 0.85-1.05; it is not in `row_model.py`, whose f (1 - f) term takes up most of it for rows.
* The sideways force F_y is not predicted by the model, not even in sign at 45 deg. It is a few percent of F_x.
* Its rule: good for screening layouts of large patches; "every final candidate needs a full FDTD run".
* Design 9 is the top right quadrant of the plate (5 columns x 8 rows, centre at (2.37, 2.40) um; read from the
  layout file), as assumed in test 3 above.

**The alignment torque is not converged at res 60.** Torque of design 1 at a polarization angle of 45 deg
(10 uW): 122.2 pN nm at res 60, 187.1 at res 72, 186.0 at res 80 (run of 2026-11-11, after the note). So it is
converged from res 72 on, and the res 60 value is 34 % too low. The force changes by less than 1 % (0.842, 0.836,
0.845 pN). Every linear-pol fit of the particle simulations is res 60 (L1, b14, `row_model.py`). With TZ_C
multiplied by 1.52, which for the partly filled designs is an assumption because only design 1 has runs above
res 60 (`validity_checks/row_scaling.py`, part 6):

| Rows | Loop radius, res 60 | with the converged alignment torque | kappa |
|---|---:|---:|---|
| 4 (d5), 6, 8 (d2) | 4.7, 5.8, 7.4 um | unchanged within 0.5 % | unchanged within 0.02 |
| 10, 11, 12 (d6) | 9.8, 11.9, 14.2 um | +1 % | 1.79 -> 1.77, 1.79 -> 1.76, 1.92 -> 1.85 |
| 13 | 20.0 um | 20.5 um (+2 %) | 1.77 -> 1.68 |
| 14 | 30.4 um | 32.2 um (+6 %) | 1.71 -> 1.54 |
| 15 | 66.9 um | 101.8 um (+52 %) | 1.44 -> 1.13 |
| 16 (d1) | locked | locked; locking torque 367 -> 558 pN nm | |

Locking would start at 15.2 instead of 15.5 rows. Reading: the looping columns up to 14 rows stand. The d1
column of L1, the one with phase separation, and the 15-row column of L2 have an alignment torque that is a third
too weak. Whether the collective state of d1 depends on its locking torque in this range has not been run. Open
question in the plan, with a proposal (24 runs after L2).

**Why res 60, and what else moves with resolution (Ivan's question, 2026-12-11).** L2 interpolates from res 60
because the row designs exist at no other resolution: designs 5, 2 and 6 have their three angles at res 60 only;
design 1 has res 72 at 45 deg and circular, res 80 at 45 deg. The one other design with all three angles at two
resolutions is design 4 (diagonal): from res 60 to 72 its F_x changes by +0.7 %, -0.1 %, -3.1 % and its torque by
-4.4 %, +0.4 %, +1.1 % (0, 45, 90 deg). Its torque is mostly lever arm times force. So forces and lever-arm torques
are converged at res 60 to a few percent, and what is not converged is the alignment torque of the dimer itself
(design 1: 1.56 -> 2.37 pN nm per dimer at 10 uW). This is why a correction of TZ_C alone is a reasonable
estimate of the res 72 coefficients, and why it is still an estimate for the partly filled designs.

**The switch (decided by Ivan, 2026-12-11, before any L2 run).** From L2 on the linear-pol runs take the
alignment coefficient at its res 80 value and keep the res 60 forces and lever-arm torques.
* Code: `row_model.ALIGN_RUNS` (the three field results of design 1 at 45 deg, with run ids), `align_factor()` =
  185.949 / 122.240 = 1.5212, `with_alignment(TZ)`; `sweep_collective`: `fitted_linear(..., align=80)`,
  `rows(..., align=80)`, label part `_al80`, block `alignment_correction` in the metadata (factor, the res 60
  TZ, the two runs, `measured_for_this_design`); `force_provenance` names the alignment torque of every
  linear-pol run: "as fitted" (res 60, with the note that it is not converged), "field simulation of this
  design" (d1) or "scaled with the factor of design 1" (every other row count).
* `GRIDS["L2"]` now uses it: loop radius 5.8, 9.9, 12.0, 20.5, 32.2, 101.8 um for 6, 10, 11, 13, 14, 15 rows,
  kappa 1.78, 1.77, 1.76, 1.68, 1.54, 1.13; T 4400, 2600, 2300, 2000, 1800, 1700 s (13 rows went from 1900 to
  2000 s by the rounding), 177 600 simulated seconds.
* `GRIDS["L3"]`, new: the d1 column of L1 again, 12 runs of 900 s, TZ_C 1115.7 instead of 733.4 pN nm. This is
  2 x 3 x 185.949, the res 80 field result of d1 at 30 uW, so for this column nothing is assumed.
* Checked without running a simulation: the drive function gives 557.8 pN nm at 45 deg for L3 (field result at
  res 80: 557.8) and 366.7 for the L1 run (res 60: 366.7), with the same force; 0 at 0 and 90 deg for both.
  L2: 72 unique labels, all with `_al80`, none used by another grid; L3: 12 labels, two runs per worker. The
  labels and the order of all other grids are unchanged, L1 and b14 still list 0 runs to do.
* What it does not settle: the factor for the partly filled designs. A job for one res 72 run of 14 rows at
  45 deg is prepared (`metaspinner/jobs/metavehicle_design10_rows14_res72.sh`); `row_scaling.py` reads it and
  compares the factor (one run fixes it to about +-0.16). The comparison code was tried on made-up results in
  the scratchpad for each of its readings.
* L1's columns of d5, d2, d6 stay at res 60: loop radius 4.7, 7.4, 14.2 um against 4.7, 7.5, 14.4 um with the
  correction, kappa 1.62, 1.82, 1.92 against 1.62, 1.80, 1.85.

**Correction to "Force provenance of the circular map" below:** the res 30 result of d1 (R_T 39.6 um) was called
"not converged" there. The res 30 runs used a silicon index of 3.55, the later ones 3.8 (section 3.6 of Ivan's
note), so it is another particle, not a convergence test. The conclusion stands: no field result of the present
particle has R_T above 11.6 um.

**L2 as first set up, with the res 60 alignment torque (replaced the same day, see "The switch" above)**
(`sweep_collective.GRIDS["L2"]`; `path_T` and `lin_grid` now take row counts): 72 runs, rows 6,
10, 11, 13, 14, 15 x phi 0.1-0.6 x seeds 0, 1; T 4400, 2600, 2300, 1900, 1800, 1700 s (path 7066-7398 um). Checked
without running: 72 unique labels, none shared with another grid; the labels and the order of all 21 older grids
are unchanged; seed 0 is complete after run 36; every worker gets one run of each row count per seed (29 400
simulated seconds); provenance class `interpolated_design`, `real_design_used: false`.

**Run times measured on L1** (worker logs, 6 workers on 2 GPUs): 0.2-4.0 s of wall time per simulated second,
rising with phi (means 0.9, 1.1, 1.7, 2.4, 2.8, 2.9 at phi 0.1-0.6), 2.3 on average; 105 worker-hours, 19.3 h in
all, 4.0 GB. The 3.7 s used for the estimates until now holds only for the dense runs. So L2 is about 21 h and
C1 about 20 h, not 29 h.

**The 14-row check** is prepared as design 10 in `meep_simulations/metaspinner` (layout script, layout, case
file, job script; the layout read back: 140 dimers, 14 rows from y = -3.3 to +4.5 um, centre of the filled part
at y = +0.6 um, on the same lattice as designs 5, 6 and 1). `validity_checks/row_scaling.py`, part 5, prints the
interpolation (loop radius 30.4 um, kappa 1.71, TZ_A -2002, TZ_B -617, TZ_C 646 pN nm, FX_A 3.29, FX_B 1.13 pN at
30 uW) and, once the three results are there, the comparison with the reading fixed in the plan.

### Force provenance of the circular map (2026-12-11)

Ivan's question: is it sound that the circular map has no field simulation behind it? Checked against
`force_provenance.py`, `sweep_collective.py` and the field results in `meep_simulations/cluster_simulations`
(`summary.json`, stored at 10 uW; the runs use 30 uW, three times those values).

* **What b1-b13 used.** A force of 1.135 pN along the body axis; by `force_provenance.REFERENCE_FORCE_NOTE` the
  first coefficient of the June 2026 res 30 linear fit, not the force of a current design. The torque is chosen to
  set R_T. Class `tunable_radius`, by Ivan's rule of 2026-11-18 that the radius can be set through the metasurface.
* **Field results under circular polarization (right-handed), at 30 uW, with the drag of the code:**

  | Design | Resolution | Force [pN] | Speed [um/s] | Torque [pN nm] | R_T [um] | Push off the body axis |
  |---|---:|---:|---:|---:|---:|---:|
  | d1 | 30 | 3.23 | 6.87 | -1387 | 39.6 | 2.6 deg |
  | d1 | 60 | 2.52 | 5.37 | -3779 | 11.36 | 3.0 deg |
  | d1 | 72 | 2.51 | 5.34 | -3690 | 11.58 | 3.0 deg |
  | d2 | 60 | 1.27 | 2.71 | -4175 | 5.18 | 9.3 deg |
  | design 9 | 60 | 0.61 | 1.30 | -1741 | 5.98 | 10.0 deg |
  | d4 | 60 | 0.34 | 0.72 | 1708 | 3.38 | 12.8 deg |
  | d3 | 60 | 0 | 0 | -9739 | spinner | |

  The res 30 result of d1 is an older run with a silicon index of 3.55 instead of 3.8, so it is another particle
  and no evidence for a design with a large radius (first written here as "not converged"; corrected the same
  day, see "L2 set up" above). **No field result has R_T above 11.6 um, while the phase separation of the
  circular map lies at about 25 um and above.** There is no circular-pol result for d5 and d6.
* **Why a scan with a chosen torque is still sound.** The motion is overdamped with almost no noise, so the size
  of the force only sets the clock: the states depend on R_T / side, phi and the direction of the push in the
  body, compared at equal path. The simulation has two more numbers: the softness of the contacts F / (k side)
  and the time-step number k dt / gamma_t = 0.021, which does not depend on the force. Tested once, in b3
  ("Transfer to the fitted designs" below): states and cluster sizes carried over to the fitted d1 and d2, the
  stopped fraction did not (d2: 21 % against 7 %, 47 % against 30 %). That test was in the 1x box, 1500 s, one
  seed, and not at equal path.
* **Decisions of Ivan, 2026-12-11.** Linear pol first and as the main panel, because every column there is a
  field simulation. From C1 on the circular scan uses the res 72 force of d1 (2.51 pN, 3 deg off the axis) with
  the torque varied, and has a column at d1's own 11.58 um with the fitted torque. `COLLECTIVE_PLAN.md`, section
  0, "C1". Ivan confirmed 30 uW and the res 72 result as the base the same day. The 14 points that exist with the old force test whether the force only sets the clock.
* **Code.** `sweep_collective.CIRC_BASES`, `circle(..., base="d1")`, `GRIDS["C1"]` (120 runs of 1400 s),
  `GRIDS["L1c"]` (the five drifting d1 runs of L1 continued; `fitted_linear` can now continue a run);
  `force_provenance.describe_run` names the force as fitted and the torque as chosen, or both as fitted at
  11.58 um. Checked without running: 120 unique labels, 20 runs per worker, the drive of the 11.58 um column
  gives (2.508, 0.132) pN and -3690 pN nm; the labels of L1 and of the old circle runs are unchanged.
* **Sign of the turning-rate ratio.** d1 turns clockwise. `analysis.analyze` now gives the set rate the sense of
  the torque, so `omega_ratio` is positive for either sense. Only the 8 fitted circular runs of b3 held negative
  values (-0.12 to -0.78); they were analysed again on this PC, and no other value changed. The cache version
  was not raised, so a b3 cache on another PC keeps the negative sign until it is analysed again.

### State criteria and their backing in the literature (2026-12-11)

For the methods of the article: which of our criteria come from the papers in `articles/` (all from the Wittkowski
group), and which are our own. Paper contents are from a read of all six PDFs on 2026-12-10, page numbers of the
PDF; they were not checked page by page again here.

**How the papers decide MIPS.** None of the six has a numerical condition for phase separation. Each shows one
continuous order parameter as a colour map and places the border by comparison with an analytical spinodal, a
sharp rise of the parameter, a change of its trend, or by eye. None tests whether a clustered state is a coarsening
phase separation or finite clusters; Bickmann et al. name arrested phase separation of circle swimmers as future
work (p. 7).

| Paper | Order parameter | Border placed by | Threshold |
|---|---|---|---|
| Jeggle, Stenhammar, Wittkowski, JCP 152, 194903 (2020): 2D ABPs | L_c | comparison with an earlier boundary and a critical-point estimate (p. 4) | none |
| Bickmann, Bröker, Jeggle, Wittkowski, JCP 156, 194904 (2022): circle swimmers | sigma_E: standard deviation of the interaction energy per particle, from a contact graph (corrected 2026-12-11; "E_pot / N" before) | analytical spinodal; Liao & Klapp's boundary (largest cluster about 0.3) (p. 4-6) | none |
| Bickmann, Bröker, Wittkowski, PRE 108, 044601 (2023): ABPs in traps | E_int / N in the trap | "sudden and sharp" rise, against the spinodal (p. 5-6) | none |
| Bröker, Bickmann, te Vrugt, Cates, Wittkowski, PRL 131, 168203 (2023): orientation-dependent propulsion | standard deviation of E_int / eps (corrected 2026-12-11; "E_int / N" before) | green line as a guide to the eye, against the analytical spinodal (p. 3) | none |
| Bröker, te Vrugt, Jeggle, Stenhammar, Wittkowski, Soft Matter 20, 224 (2024): 3D ABPs | L_c | high L_c, "confirmed by visual inspection" (p. 3-4) | none |
| Bröker, te Vrugt, Wittkowski, Commun. Phys. 7, 238 (2024): ellipsoids | E_int / N, local polar and nematic order | changes of trend, minima, visual inspection (p. 4) | none |

**Corrections from the reading of 2026-12-11** (PRL and Commun. Phys. paper read in full, text and figures; the
other four PDFs were not in `articles/` on that PC):
* The PRL uses the **standard deviation** of the reduced interaction energy, sigma(E_int / eps), not the energy
  per particle, and cites Bickmann 2022 for it. Checked later that day against Bickmann 2022 itself
  (`articles/194904_1_online.pdf`): it is the standard deviation there too, see "Reading of Bickmann et al. 2022"
  below. The entries above and below are corrected.
* The Commun. Phys. paper fixes one protocol for the whole grid (random start, box of side 128 sigma_0,
  500 tau_LJ, the first 200 discarded, averages over the last 300) and shows each order parameter as its own map,
  the cuts that place the borders, and a snapshot table of the whole grid. This is the procedure adopted in
  `COLLECTIVE_PLAN.md` section 0.

**Reading of Bickmann et al. 2022 and Bickmann & Wittkowski 2020 (2026-12-11).** Both read in full
(`articles/194904_1_online.pdf`; `articles/1909.03369v1.pdf`, J. Phys.: Condens. Matter 32, 214001). Numbers of
ours from `sweep_collective.py` and kT at 300 K; the spinodal formula was evaluated with a script that reproduces
the paper's critical point (Pe_c 41.6, Phi_c 0.589 against 41.5, 0.588) and Eq. (23) at omega* 0.5 and 1.

* **Model:** spheres with a constant angular velocity omega and rotational noise D_R; no torque from contacts.
* **Theory:** density equation with a diffusion coefficient D(rho) = D_T + (repulsion term, grows with rho) +
  v(rho) (v(rho) + rho v'(rho)) / (2 D_R (1 + omega*^2)), with v(rho) = v0 - 4 A rho the speed slowed by crowding
  and omega* = omega / D_R. Spinodal: D(rho) = 0. The coefficients A are integrals over the pair-distribution
  function of the uniform state, taken from a fit to simulations of WCA disks (Jeggle 2020). So the formula is
  analytical, its numbers are for WCA disks only.
* **Circling enters only through D_R,eff = D_R (1 + omega*^2),** the rate that gives the long-time diffusion of a
  free circle swimmer. Stated validity: rotational invariance needs omega* << 1; state diagrams up to omega* = 1;
  "should be applied predominantly for low values of omega*"; not expected to hold for nonspherical particles with
  angular interactions (pages 4, 5 and 7 of this PDF, which has a cover page).
* **Protocol of their state diagrams:** five panels with the same axes (Pe 10-250, Phi 0.2-0.9) for omega* = 0,
  0.25, 0.5, 0.75, 1; periodic box of side 128 sigma, N = 4172-18 775, random start, 250 tau_LJ, the first 125
  discarded, positions every 2.5 tau_LJ. sigma_E: each particle gets half the potential energy of its contacts
  (in eps); the distribution over the particles is pooled over 50 frames and its standard deviation taken. They
  argue against visual inspection (not objective), the largest cluster (depends on the system size) and L_c
  (depends on the system size; fails for clusters that rotate, break and re-form, and at high density).
* **Our parameters in their terms:** v0 2.415 um/s, D_T 0.0088 um^2/s, D_R 5.18e-4 1/s, Pe = v0 l / D_T = 2740,
  omega* = 58 (R_T 80 um) to 933 (5 um). Eq. (23) gives Pe_c = 1.4e5 to 3.6e7, i.e. 51 to 13 000 times our Pe;
  phase separation would need omega* < 8.1, R_T > 573 um (57 sides). The runs separate down to R_T about 25 um
  (omega* 187, Pe_c / Pe = 518). **The formula cannot be applied to our runs; this confirms "Limits of the new
  rule".**
* **Why, in physical terms.** D_R,eff measures how far a free particle wanders in the long run. With almost no
  noise a circle swimmer stays on its circle, so the theory sees a particle that hardly moves (v0 / D_R,eff =
  0.34 um at R_T 40 um). In the runs the transport comes from collisions, and contacts block the turning, which
  spheres do not have: the mean turning rate (`omega_ratio`, 1x map, 1500 s) is 0.13-0.22 of the free rate at
  phi 0.5 and 0.08-0.15 at phi 0.6 for R_T 7.5-40 um. A guess not tested: the blocked turning is why squares
  separate at much smaller R_T than the disk theory allows.
* **Straight limit.** For omega = 0 and our Pe the same formula gives the lower spinodal density 0.40 (below it
  no instability at any Pe). Our straight squares separate at phi 0.4 (slowly, b11) and 0.5. A number to put next
  to the straight column of C1; it is for disks, so agreement is not a test.
* **Noise-free reference:** they cite Lei, Ciamarra, Ni, Sci. Adv. 5, eaau7423 (2019) for circle swimmers at
  vanishing temperature (simulations and a dynamic mean-field theory). Not read; it is the closer comparison
  for our regime.
* Confirmed: the question at which omega* full phase separation gives way to arrested phase separation is named
  as open (page 9 of the PDF), and an extension to other particle shapes as future work.

**Trial of sigma_E on the existing runs (2026-12-11).** `validity_checks/sigma_E.py`, 82 runs: L1 (48), b10, b11,
b13 (34). No new runs. Definition as Bickmann 2022: every particle gets half the energy of each of its contacts
(`analysis.pair_energy`), the values of all particles and of the frames every 25 s of the second half are pooled,
sigma_E is their standard deviation, in units of E0 = F^2 / 2k. Check: its mean equals the stored E_pot to 4e-16
in all 82 runs (58 at first; b10 and b11 had caches without energies on this PC until the re-analysis below). Table `results/validity_check/sigma_E.csv`, figure `sigma_E.png` next to it. "Two densities" below means
dip <= 0.5 in the last sixth, the rule of the current diagrams; it is used here only to label the runs.

* **Linear pol (L1), in E0: it does not separate the states.** 5 of the 48 runs have two densities (d1 at phi 0.6,
  0.5, and one seed at 0.4). sigma_E is 2.75-5.11 in them and 0.14-5.88 in the others; the even d6 at phi 0.6
  (5.68, 5.88; dip 0.96, 1.00) lies above every separated run. Cause as for E_contact: the designs push
  with different strength at the headings their particles take (d1 0.73-0.79 F, d6 1.23-1.24 F).
* **Linear pol, in units of the mean squared push (sigma_E / F_rms^2): it separates them.** Two densities 5.16-9.68,
  all others 0.11-3.86. Mean of the two seeds:

  | phi | d5 | d2 | d6 | d1 |
  |---|---|---|---|---|
  | 0.6 | 1.37 | 1.47 | 3.78 | 7.91 |
  | 0.5 | 1.01 | 0.96 | 1.79 | 5.30 |
  | 0.4 | 0.76 | 0.64 | 1.24 | 4.64 |
  | 0.3 | 0.53 | 0.44 | 0.76 | 2.34 |
  | 0.2 | 0.28 | 0.29 | 0.50 | 0.86 |
  | 0.1 | 0.12 | 0.25 | 0.33 | 0.33 |

  The fault of E_contact is gone: d5 is lowest or second lowest at every phi (E_contact had it highest up to phi
  0.5). The gap is narrow and held by border cells: d1 at phi 0.4 seed 1 (3.86, dip 0.60) and d6 at phi 0.6 (3.70,
  3.86, one density, largest cluster 0.82) against d1 at phi 0.5 seed 1 (5.16). The same split is given by the
  mean energy per particle in push units (two densities 3.05-6.28, others 0.01-2.42), by E_contact in push units
  (the E_self of L1: 1.78-3.18 against 0.32-1.50) and by the contacts per particle z (3.39-3.94 against 0.02-3.23).
* **Pairs do not show in it.** The 8 runs of the pair state have 0.25-0.45, as the fluid cells next to them. The
  stopped fraction stays the measure for pairs.
* **Circular pol (17 runs: 4x box, random start, 3000 s, phi 0.4-0.6), in E0: it follows the dip.** Rank correlation
  with the dip -0.89; two densities (8 runs) 6.51-16.64, others 2.88-7.37; two runs overlap (phi 0.6, R_T 20 um:
  7.37 at dip 0.69; phi 0.5, R_T 40 um, seed 1: 6.51 at dip 0.44). E_contact (-0.88, 3 runs overlap) and the mean
  energy per particle (-0.87, 3) are as good, z slightly worse (-0.85, 4), the largest cluster clearly worse
  (-0.65, 8).
* **It carries the information of E_pot.** sigma_E / E_pot is 1.42-1.83 in the circular runs and 1.12-2.09 in L1
  wherever more than half of the particles carry load; rank correlation of the two 0.98 (circular). They differ
  only in the dilute d5 runs (ratio up to 12 at phi 0.1, where 2 % of the particles carry load). So the correction
  "sigma_E, not the mean" matters for the citation, hardly for the numbers.
* **In separated runs it is not a number of the state.** phi 0.5, R_T 40 um: 16.6 and 6.5 for the two seeds in the 4x
  box, 11.5 in the 16x box, 26.9 in the 16x box after 6000 s (other seed). Straight, phi 0.4: 3.3 at 3000 s, 11.7 at
  6000 s (the dip falls from 0.78 to 0.12). Slab start at phi 0.5, R_T 20 um, 16x: 15.2 against 3.6 from the random
  start. In one-density runs it is steadier: phi 0.5, R_T 20 um gives 2.9 and 4.3 (seeds, 4x) and 3.6 (16x). Seeds
  of L1: median ratio 1.05, largest 2.5 (d1, phi 0.3, a border cell). Bickmann 2022 call sigma_E rather independent
  of the box. Here it grows with the domain and with time. An interpretation, not tested: with almost no noise the
  particles in a domain keep pushing inwards, so the load adds up along the domain; Brownian particles inside a
  domain lose their direction.
* **What a high energy means depends on the mechanism (ellipsoid paper, Commun. Phys. 7, 238, section
  "Classification of states").** For spheres in a phase-separated cluster the boundary particles press on the
  inside. For their ellipsoids the outer layer is aligned with the cluster and adds no pressure; the high energy
  comes from polar clusters that collide. Which of the two holds in the domains of the squares is not determined;
  the local polar order (planned for the linear panel) is the measure that would tell.
* **Contact stiffness:** one run with 4 k (phi 0.5, R_T 40 um, 4x): 8.0 in its own E0, inside the seed scatter of the
  standard runs (6.5, 16.6). One point; the unit E0 is meant to remove k.

**Correction of the same day: sigma_E is one of two forms the group uses.** The ellipsoid paper (Bröker et al.,
Commun. Phys. 7, 238 (2024): length-to-diameter ratio 2, Pe against packing density, box 128 sigma, random start,
500 tau_LJ of which the first 200 are discarded) uses the mean interaction energy per particle E_int / (eps N),
next to the local polarization and the nematic order, and says its borders are "not sharp" and come from the order
parameters and visual inspection. That mean is our E_pot. Given the point above (sigma_E = 1.1-2.1 E_pot), the
argument "the group's order parameter" holds for both forms, and the mean is the one from the paper with
anisotropic particles. The plan now names the interaction energy per particle as the colour candidate, the mean
first and sigma_E as the check (`COLLECTIVE_PLAN.md`, "Figures").

**What follows.** The interaction energy per particle (as sigma_E or as its mean) can be the colour of the maps,
as in the group's papers: for circular pol in E0, for
linear pol in units of the mean squared push (our addition; without it the linear panel is wrong). It is no better
than the energies we had on circular pol, and it does not make the border sharper; what it gains is that it is
the group's order parameter and that, taken per particle and in push units, it has no d5 artefact. It does not
replace the dip (two densities) or the stopped fraction (pairs), and its value inside the separated region must not
be read as a property of the state. In `analysis.analyze_structure` since 2026-12-11 (cache version 3: `sigma_E`, `F_rms`, `sigma_E_push`), decided
by Ivan; see `COLLECTIVE_PLAN.md`, "Figures".

**sigma_E in the standard analysis: check of 2026-12-11.** `analysis.py` got `particle_energy` (energy per
particle; `pair_energy` is now its sum), `push_rms` (F_rms; 1 unless the metadata holds the linear-pol
coefficients) and three columns in `structure_summary.csv`: `sigma_E`, `F_rms`, `sigma_E_push`; `structure.npz`
holds sigma_E per sampled frame. All 351 runs of b1-b14 and L1 on this PC were analysed again
(`python analysis.py --structure results/collective_<batch> 12`; 29 min in total on 12 processes, CPU only):

* No value of the old caches changed: largest relative difference 4e-16 over every number they held (b12, b13,
  b14, L1 were at version 2; b1-b11 were still at version 1 on this PC, without energies).
* sigma_E equals the trial script on its 82 runs to 4e-16, F_rms to 1.5e-7.
* F_rms is 1 and sigma_E_push equals sigma_E in all circular-pol runs. L1: F_rms 0.73-0.79 (d1), 1.12-1.18 (d5),
  1.14-1.26 (d2), 1.23-1.24 (d6).
* `squares_map.structure_of` refuses caches of another version, so the same command has to be run once per batch
  on any other PC before a figure script is used there with this code.

**Our criteria against this.**

| Our criterion | Where used | Backing |
|---|---|---|
| E_contact (energy per loaded contact) as the order parameter of the dense phase | state rule, colour of the diagrams | **Partly backed (corrected 2026-12-11):** Bickmann 2022 and the PRL (Bröker 2023) use the standard deviation sigma_E of the per-particle interaction energy, argued to cope with rotating, breaking clusters and to be rather independent of the box (Bickmann 2022, p. 4-5); the ellipsoid paper (Bröker 2024) uses the mean per particle; Bickmann 2023 not checked again. The mean per loaded contact is our variant (see "The two new measures"), so it is further from the papers than written here before |
| E_contact >= 1.3 | border of D | **Ours:** a cut inside a gap of our data (1.20-1.40). The papers use no number. To report as a choice, and to cross-check against where E_contact rises sharply |
| Head-on pairs: stopped >= 0.25 and head-on >= 0.3 | state P | **Ours:** a state specific to squares, not in the papers |
| Two densities in the local-density histogram (two-peak test, dip) | b10-b14, phase separated vs not | Standard in the wider MIPS literature, **not used in these six papers**; references still to be looked up and checked before the article. Dip <= 0.5 and > 0.8 are our cuts |
| Domain size against the box (L_c / box), largest cluster = dense share | b11-b13, one box-filling domain vs finite domains | L_c from Stenhammar et al., Soft Matter 10, 1489 (2014), used by Jeggle 2020 and Bröker 2024 (3D); the use for box scaling and the 0.05 margin are ours. Bickmann 2022 warns that L_c and the largest cluster depend on the box, which is why we use them only to compare boxes, not as the state rule |
| Slab start against random start | b8, b10, b12, b13 | **Partly backed:** Bröker 2024 (3D, p. 5, 11) states that a homogeneous start gives a spinodal-like border while a clustered start can stay clustered between binodal and spinodal; Bickmann 2022 (p. 5) notes MIPS just outside the spinodal for the same reason. Neither runs slab starts. b13 shows this effect at phi 0.5, R_T 20 um |
| Exchange between the phases | b11-b13 | **Ours:** shows that the coexistence is dynamic, not frozen |
| Several seeds per point; a larger box as a check | L and C series | **Backed:** Bröker 2024 (3D) uses 6 runs per point and checks with an 8x larger system (p. 3, 5) |

**Consequences for the article.**
* The state rule and the colour map follow the papers (energy per particle or contact as a colour map). The 1.3
  cut is presented as our choice in a gap of the data.
* The split of D into phase separated, finite domains and depends-on-the-start goes beyond these papers and answers
  a question Bickmann et al. leave open. The methods must name and motivate each test, cite the two-density and
  coarsening criteria from the wider literature (to be looked up), and call the numerical cuts ours.
* We have no analytical spinodal to compare with, which is how the papers place their borders: the mapping of
  Bickmann et al. holds for omega / D_R up to about 1, ours is 58-930 (see "Limits of the new rule"). Our borders rest
  on the data alone, so seeds and box-size checks carry the weight (L and C series).

### Scripts

* `python analysis.py --structure results/collective_b<n> 12`: adds E_pot, E_contact, z_loaded, L_c (and per-quarter
  values; time series in `structure.npz`). Recomputed for b1-b11 on 2026-12-07; the earlier values are unchanged.
* `squares_map.classify_dense`, `large_table`, `long_table`; `squares_phase_diagram.py` draws the figure.
* `validity_checks/b13.py` (slab measures, two-peak test, exchange) and `validity_checks/b14.py` (linear pol against
  circular references: two-peak test, E_contact, heading order, domain anisotropy); `--frames` writes the snapshots.
* The old rule (`squares_map.classify`) is still used by the 1x figures `squares_map.png` and `states_explained.png`.

## Current state (2026-12-04)

**Replaced on 2026-12-07:** the rule and the diagram of this section (rho_disp >= 1, states even and clustered).
The measurements and readings below stand.

### The three states

Squares under circular polarization, side l = 10 um, v0 = 2.41 um/s. All values are averages over
750-1500 s. The code is `squares_map.classify`; the measures are in `state_diagrams.measure_run` and
`analysis.py`.

**1. Stopped fraction.** Path speed of particle i in a 20 s window, from steps of 1 s:

    v_i = (1 / 20 s) * sum over the window of |r_i(t + 1 s) - r_i(t)|
    stopped = fraction of all particles and windows with v_i < 0.25 v0

The path length is used and not the net displacement, because a particle that closes its circle
returns to the start without having stopped.

**2. Head-on fraction.** For every touching pair i, j, with u the unit vector from i to j and e the
heading:

    head-on if  e_i . u > 0.8  and  e_j . u < -0.8     (each within about 37 degrees of the line)
    head_on = head-on pairs / touching pairs

**3. Unevenness of the density.** Count the particles n in square cells of about 3 l:

    rho_disp = variance(n) / mean(n)     (1 = random placement, below 1 = more even, above 1 = clustered)

**Rule, applied in this order:**

| State | Condition |
|---|---|
| P, head-on pairs | stopped >= 0.25 **and** head_on >= 0.30 |
| C, clustered | otherwise, rho_disp >= 1 |
| E, even | otherwise |

The lines in the diagram are where these thresholds are crossed, interpolated linearly in (log R_T, phi)
between the points. A point is borderline (hollow) when moving one threshold by 15 %, or another seed,
changes the state. The value 1 for rho_disp has a meaning (random placement). The values 0.25 and 0.30
are choices. "Clustered" does not say whether there are many finite clusters or one dense phase:
rho_disp also reacts to one giant cluster, but cannot tell the two cases apart.

### The current diagram (larger boxes, 2026-12-04)

Figure: `results/state_diagrams/squares_phase_diagram.png` (and `.pdf`). Table:
`results/state_diagrams/squares_large_box_table.csv`. Made by `squares_phase_diagram.py`, values from
`squares_map.large_table`. `results/` is not in git, so copies are in `figures/state_diagrams/` (see `figures/README.md`).
The figure has a panel with the three measures and the rule above. The fitted designs are no longer shown.

Box of 16x the light-field area for phi <= 0.25 (2011-5027 particles) and 4x above (1458-3016), random start,
1500 s, seed 0. Runs from b5, b6, b7 and b9. 77 points: the 56 grid points plus 21 next to the lines (18 from
b9, phi 0.45 from b7). **39 clustered, 21 even, 17 head-on pairs, 19 borderline.** Borderline here means only
the 15 % threshold rule, because there is one seed per point. The lines are interpolated linearly on a
triangulation of the points, so the points off the grid count.

| phi \ R_T [um] | 5 | 6.25 | 7.5 | 8.5 | 9.25 | 10 | 11.25 | 12.5 | 13.75 | 15 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.60 | E | | E | E | E* | E* | | C | | C | C | C | C |
| 0.50 | E | | E | E* | E* | C* | | C | | C | C | C | C |
| 0.45 | | | | | | | | | | C | C | C | |
| 0.40 | E | | E | E* | E* | C* | | C | | C | C | C | C |
| 0.325 | E* | | E* | E | E* | C* | | C | | C | C | C | C |
| 0.29 | P | P | P | E* | | | | | | | | | |
| 0.25 | P* | | P | P | P* | E* | | C | | C | C | C | C |
| 0.175 | E | P | P | | | P | P* | C* | | C | C | C | C |
| 0.10 | E | P | P | | | P | | P | P | P* | C | C | C |

\* borderline

* **Even to clustered.** rho_disp = 1 at R_T 9.4-10.1 um for phi 0.25-0.60 (1x box: 9.3-10.4 um), about one
  particle side. rho_disp rises steadily through it (phi 0.40: 0.73, 0.87, 0.98, 1.06 at R_T 7.5, 8.5, 9.25,
  10 um): a gradual change, not a sharp transition.
* **Head-on pairs.** From R_T about 6 to 15 um at phi 0.10, narrowing with phi. The upper edge lies between
  phi 0.29 and 0.325, the left edge between R_T 5 and 6.25 um at phi <= 0.175. Strongest at the new point
  phi 0.29, R_T 6.25 um: 68 % stopped, 75 % head-on.
* **Against the 1x diagram:** two points change state, both at a threshold: phi 0.10, R_T 15 um goes from C to P
  (stopped 0.28, head-on 0.32), and phi 0.25, R_T 10 um from C to E (rho_disp 0.98 against 1.01). The 1x version is
  kept as `squares_phase_diagram_1x.png`: 56 points, 38 C, 11 E, 7 P, 8 borderline.

### Box size

27 runs in larger boxes (b5-b7, 1500 s). 24 of them have a point with the same phi and R_T in the 1x box:
**the state is the same in all 24.** Ratio of the larger box to the 1x box:

| Quantity | Median | Range |
|---|---:|---|
| rho_disp | 0.98 | 0.86-1.14 |
| head_on | 0.98 | 0.88-1.10 |
| stopped | 1.02 | 0.91-1.65 |
| largest cluster / N | 0.45 | 0.12-0.93 |

The largest stopped ratio (1.65) is straight squares at phi 0.40 in the 16x box. Only 2 of the 24 runs lie
at phi <= 0.25, so low phi was hardly tested. b9 covers this. Cluster sizes as a fraction of N from the
1x box must not be used as bulk values.

### b6 and b7: does the clustering stop?

b6: 16 runs in 4x and 16x boxes (2026-11-25). b7: 11 runs (2026-12-01), 7 in larger boxes and 4 of 6000 s in the
1x box. One seed each. b7 audit: speed of free particles 0.999-1.003 of v0, turning rate 0.991-1.005 of the
set rate, median overlap 23-29 nm, maximum 648 nm, no NaN, no neighbor list overflow.
b6 audit (same script): 0.997-1.003, 0.992-1.017, 24-30 nm, 756 nm, no NaN, no neighbor list overflow.

Largest cluster in particles, average over 750-1500 s:

| phi, R_T | 4x | 16x | In the 16x box over time |
|---|---:|---:|---|
| 0.40, 20 um | 343 | 481 | No longer growing over the last 750 s |
| 0.40, 40 um | 532 | 1328 | Still growing; the typical spacing of the clusters is not. Undecided |
| 0.40, straight | 835 | 1309 | Still growing; spacing grows with an exponent of about 0.25 |
| 0.50, 15 um | 941 | 1895 | Still growing, but its share of N falls from 37 to 19 % |
| 0.50, 40 um | 1718 | 4283 | Still growing |

So circling with R_T = 20 um stops the growth at phi = 0.40 within 1500 s, while straight squares go on
coarsening. This is one seed per box.

### Phase separation is not established

Test: the local area fraction in disks of radius 3 l at random positions, over the last third of each
run. Phase separation should give two peaks, a dilute and a dense one.

* **Two peaks** (dip between them 0.63-0.81 of the lower peak): phi 0.40 straight (16x, not 4x), phi 0.45 at
  R_T 40 um (4x), phi 0.50 at R_T 40 um (1x, 4x, 16x). In the 1x box also phi 0.50 at 80 um, and phi 0.60 at
  40 um and straight.
* **Weak or none:** phi 0.40 at R_T 20 and 40 um (4x and 16x), phi 0.50 at 15 um (4x and 16x), phi 0.50 at 20 um
  (4x, dip 0.92), phi 0.60 at 20 um (4x, dip 0.99).
* The dip gets shallower in larger disks (phi 0.50, R_T 40 um, 16x: 0.74 at 3 l, 0.98 at 5 l). The dense
  regions are therefore not clearly larger than the disks used to measure them.

Phase separation needs three things together: the largest cluster grows with the box, the two density
peaks persist, and the result does not depend on the start. b8 and b10 test the last one (sections below).

### b8: slab start against random start

6 runs, 4x box, 3000 s, seed 0, started as a dense slab (2026-12-02; analysed 2026-12-03). Random starts: b6 and
b7, 1500 s. Readings are the table written in `COLLECTIVE_PLAN.md` before the data. Audit: speed of free particles
1.001-1.003, turning rate 0.987-1.013, median overlap 27-38 nm, no NaN, no neighbor list overflow. Maximum overlap
881 nm (phi 0.50, R_T 40 um), above the 756 nm of b6: 0.4 % of the contacts in that run exceed 300 nm, against
0.02 % from the random start.

rho_disp and largest cluster / N over 250 s windows (random: 1250-1499 s; slab: the same window and 2750-2999 s).
Dip: two-peak test at 3 l (1 = one peak), random 1000-1499 s, slab 2500-2999 s.

| phi, R_T | rho random | rho slab, 1250 s | rho slab, 2750 s | cl/N random | cl/N slab, 2750 s | dip random | dip slab | Reading |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0.50, 15 um | 1.45 | 1.65 | 1.52 | 0.39 | 0.28 | 1.00 | 1.00 | Slab dissolves, same state: finite clusters |
| 0.50, 20 um | 1.85 | 1.90 | 1.98 | 0.56 | 0.64 | 0.92 | 0.84 | Slab dissolves, close to the random start: finite clusters, weaker case |
| 0.50, 40 um | 2.04 | 2.65 | 3.11 | 0.64 | 0.86 | 0.81 | 0.18 | Dense phase stays and sharpens: undecided |
| 0.40, 20 um | 1.80 | 1.89 | 1.89 | 0.15 | 0.29 | 1.00 | 1.00 | Slab dissolves, same state: finite clusters |
| 0.40, 40 um | 2.05 | 2.30 | 2.36 | 0.23 | 0.43 | 1.00 | 1.00 | Slab dissolves by about 1750 s, close to the random start: finite clusters |
| 0.40, straight | 2.34 | 3.24 | 2.79 | 0.42 | 0.58 | 1.00 | 0.66 | Still changing at 3000 s: undecided |

* **0.50, 40 um.** The slab becomes compact dense domains (peaks at 0.04 and 0.95). rho_disp rises from 2.4 to 3.2
  and is level over the last 750 s. The random start has two weaker peaks (0.28 and 0.85), not the same two
  densities, so the row "supports phase separation" is not met. Best candidate for phase separation.
* **0.40, straight.** rho_disp rises to 3.65 at about 1900 s and then falls to 2.8, towards the random start.
* **0.50, 20 um.** The largest cluster holds about 60 % of N from both starts, so it is limited by the 4x box. The
  slab start only shows that the slab itself is not stable. There is no 16x run at this point.
* Where the slab dissolves, this takes about 750 to 1750 s, so 1500 s is short for such tests.
* Limits: one seed, one box size, and only the first 1500 s compare directly.

**Conclusion: at 4 of the 6 points the final state does not depend on the start within the scatter of one seed,
and the dense slab is not stable. At phi 0.50, R_T 40 um and phi 0.40 straight it is undecided. No point meets
the row "supports phase separation".**

### b9: the map in larger boxes (2026-12-04)

58 runs, 16x box for phi <= 0.25 and 4x above, 1500 s, seed 0, random start. Audit (`audit7.py 9`): speed of free
particles 0.998-1.002 of v0, turning rate 0.988-1.005 of the set rate, median overlap 20-37 nm, maximum 752 nm,
no NaN, no neighbor list overflow.

Readings written in `COLLECTIVE_PLAN.md` before the data:

| Reading | Outcome |
|---|---|
| Same states as in the 1x box | **Yes.** 38 of 40 b9 points have the state of the 1x box, 62 of 64 with b5-b7. The two changes are at a threshold (see the diagram above) |
| Other states at low phi | **No.** 22 of 24 points at phi <= 0.25 match. Ratio 16x / 1x: rho_disp 0.99 (0.87-1.12), stopped 1.01 (0.70-1.13), head-on 0.98 (0.76-1.17) |
| Lines move by less than the spacing of the points | **Yes.** The even / clustered line moves by at most 0.4 um, the spacing is 2.5 um |

* **Head-on pairs are still increasing at 1500 s** inside the region (stopped fraction per 250 s: phi 0.10, R_T 7.5 um
  0.26 to 0.46; phi 0.29, R_T 6.25 um 0.34 to 0.68), as in the 6000 s runs of b7. At R_T 5 um and phi 0.10-0.175 it
  falls instead (0.12 to 0.04, 0.21 to 0.16): the pairs come apart. Outside the region it is flat. The sign of this
  trend marks the left edge of the region more clearly than the thresholds. Within the region the stopped fraction
  is largest at R_T 6.25-7.5 um (0.6-0.75 l) for every phi.
* **Clusters at low phi are finite.** The largest cluster holds at most 6 % of N in the 16x box (13-28 particles at
  phi 0.10, up to 286 at phi 0.25, R_T 80 um). From 1x to 16x (16 times more particles) it grows by a factor of
  1.5-4. Weakest cases: phi 0.25 at R_T 40 and 80 um (still growing over time in the 16x box) and phi 0.325 at R_T
  40 um (4x, 28 % of N, still growing).
* At large R_T and high phi the stopped fraction grows with the box (phi 0.60, R_T 80 um: 0.44 to 0.79), in line
  with a dense phase (b10).
* Scripts: `validity_checks/boxes.py 5 6 7 9` (states against the 1x box), `validity_checks/b9.py` (over time).

### b10: does circling destroy the dense phase? (2026-12-04)

12 runs, 4x box, 3000 s for both starts. Audit (`audit7.py 10`): speed of free particles 0.999-1.003, turning rate
0.956-1.019 (0.956 at R_T 80 um), median overlap 27-40 nm, maximum 1095 nm (soft contacts) and 175 nm (stiff run),
no NaN, no neighbor list overflow. Script: `validity_checks/b10.py`.

phi 0.50, values over 2500-2999 s; R_T 15 and 20 um are the b8 slabs. Dip: two-peak test at 3 l (1 = one peak).

| R_T [um] | Start | rho_disp | Peaks | Dip | Largest cluster / N |
|---|---|---:|---|---:|---:|
| 15 | slab (b8) | 1.52 | one | 1.00 | 0.28 |
| 20 | slab (b8) | 1.98 | | 0.84 | 0.64 |
| 30 | random / slab | 3.07 / 2.62 | 0.11-0.99 / 0.18-0.95 | 0.24 / 0.41 | 0.83 / 0.77 |
| 40, seed 0 | random / slab (b8) | 3.24 / 3.11 | 0.00-0.99 / 0.04-0.95 | 0.17 / 0.18 | 0.89 / 0.86 |
| 40, seed 1 | random / slab | 2.68 / 2.32 | 0.14-0.99 / 0.18-0.88 | 0.45 / 0.58 | 0.69 / 0.71 |
| 40, stiff, dt 0.2 ms | slab | 2.21 | 0.21-0.88 | 0.59 | 0.66 |
| 80 | random / slab | 2.68 / 2.47 | 0.14-0.92 / 0.11-0.92 | 0.39 / 0.42 | 0.80 / 0.76 |
| straight | random / slab | 3.22 / 3.58 | 0.04-0.95 / 0.00-0.99 | 0.18 / 0.15 | 0.87 / 0.90 |

* **All 11 runs at R_T >= 30 um end with two densities** (about 0-0.2 and 0.88-0.99). The runs at R_T <= 20 um do not.
* **The start is forgotten.** In the slab runs the box-scale density mode along the slab normal falls from 0.46 to
  0.1-0.2, and one of similar size grows in the other direction. The random starts build the same mode from 0.01 to
  0.2-0.4. Both end with one dense domain of the size of the box. A largest cluster of 0.66-0.90 of N is about what
  the lever rule gives for one domain that holds the dense phase.
* **1500 s random starts were too short.** The b6 run at phi 0.50, R_T 40 um starts from the same positions as b10
  seed 0 but differs after 100 s (other code version), so it is a third realization. At 1500 s it was less separated
  (rho_disp 2.04 against 2.61, dip 0.81 against 0.46).
* Only R_T 80 um has levelled off: both starts peak near 1750 s and then agree. At R_T 30 um and straight, rho_disp is
  still rising at 3000 s.
* **phi 0.40, straight: still undecided.** Slab seed 1 keeps its slab and sharpens (rho_disp 3.73, dip 0.26), slab seed
  0 dissolves (2.79, falling), the random start forms two peaks only in its last 250 s (dip 0.99 to 0.78).

Readings written in `COLLECTIVE_PLAN.md` before the data:

| Reading | Outcome |
|---|---|
| From some R_T on, both starts reach the same two densities, and the stiff run keeps the dense phase | **Closest match at phi 0.50**, with the change between R_T 20 and 30 um (2-3 particle sides). Not clean, see the next rows |
| The slab dissolves at large R_T too, or seeds disagree | The slab does not dissolve. The seeds agree in kind but not in strength: at R_T 40 um seed 0 separates strongly from both starts (dip 0.17-0.18), seed 1 weakly (0.45-0.58) |
| The starts still differ at 3000 s | At R_T 30 um and straight both are still changing. phi 0.40 straight: yes |
| The stiff run loses the dense phase | **Not met**, but stiffness is not ruled out: the stiff run keeps two peaks and lies at the weak end, next to seed 1. It is one run with another time step, so stiffness and seed cannot be separated |

**Conclusion: at phi 0.50 the clustered state splits into finite clusters for R_T <= 20 um and two coexisting
densities with one box-sized domain for R_T >= 30 um, from both starts. This is the best candidate for phase
separation so far, but it is not established: one box size (the dense domain fills it), the seed scatter at R_T
40 um, and an open question on the contact stiffness. R_T 20 um has no random start of 3000 s.**

### Lever rule across phi (2026-12-04, no new runs)

For phase separation the dilute and dense densities stay fixed when the mean phi changes, and only the share of the
dense phase grows: f = (phi - lo) / (hi - lo). For finite clusters the peaks move with phi, or there is one peak.
Random starts, seed 0, 4x box (16x where it exists), 1000-1499 s, because most runs away from phi 0.5 have 1500 s
only. lo / hi: peaks of the local area fraction in disks of 3 l. Dense share: fraction of the area with local phi > 0.55.
Script: `validity_checks/lever.py`, table `results/validity_check/lever.csv`.

| R_T | phi 0.325 | phi 0.40 | phi 0.45 | phi 0.50 | phi 0.60 | Reading |
|---|---|---|---|---|---|---|
| 20 um | one peak, 0.21 | one peak, 0.28 | one peak, 0.35 | weak (dip 0.92) | weak (0.99) | Fails: the single peak moves with phi. Finite clusters |
| 40 um | one peak | one peak (also 16x) | 0.18 / 0.92 | 0.18-0.28 / 0.85-0.92 | 0.25 / 0.88 | Holds for phi 0.45-0.60 (share 0.35, 0.44, 0.59; lever 0.37, 0.41, 0.55). phi 0.40 does not fit |
| 80 um | one peak, 0.18 | 0.18 / 0.81, weak | | 0.11-0.18 / 0.88-0.95 | 0.07 / 0.95 | Holds for phi 0.40-0.60 (share 0.30, 0.44, 0.57; lever 0.35, 0.47, 0.59) |
| straight | | 0.11-0.14 / 0.85-0.88 (3000 s, and 16x) | | 0.00-0.04 / 0.88-0.95 | 1x only | Peaks about fixed, share somewhat low (0.30, 0.44; lever 0.37, 0.51) |

* **R_T 80 um is the cleanest case:** fixed peaks and a dense share within 0.04 of the lever rule from phi 0.40 to 0.60.
* **R_T 40 um, phi 0.40 contradicts it.** With a gas at about 0.2 (phi 0.45-0.60), phi 0.40 should separate with about
  30 % dense phase. It has one peak in the 4x and the 16x box, and the b8 slab there dissolved. Either the gas density at
  1500 s is not final (at phi 0.50 it falls from about 0.2 to 0.0-0.09 by 3000 s), or this is not simple coexistence.
* phi 0.325 has one peak at every R_T, also where the lever rule expects about 20 % dense phase: the dilute edge of a
  two-phase region above 0.325, or no nucleation within 1500 s. Not decidable from these runs.
* Limits: 1500 s away from phi 0.50 (b10 shows the separation still sharpening then), one seed, 4x box.

### Head-on pairs last long but are not permanent

6000 s runs in the 1x box (b7), N = 126 and 220:

| phi, R_T | Pairs | Stopped fraction |
|---|---|---|
| 0.10, 7.5 um | About 70 % of the pairs touching at 750 s never separate by 6000 s | 49 % at about 1300 s, 56-62 % from about 2500 s on |
| 0.175, 7.5 um | About 70 %, as above | 61 % at about 1300 s, 75 % at the end, levels off after about 4000 s |
| 0.10, 12.5 um | All pairs are replaced | 29-46 % after 1000 s, no clear trend |
| 0.175, 12.5 um | All pairs are replaced | 21-35 % after 1000 s, no clear trend |

At R_T = 7.5 um the 1500 s map runs therefore give too low a stopped fraction. With almost no noise, the
result at low phi may also depend on the initial placement.

### What changed against the older sections below

| Older statement | Now |
|---|---|
| States uniform, arrest, finite clusters, giant cluster, percolated | Three states: even, head-on pairs, clustered |
| S(k->0) >= 1 separates uniform from clustered | Dropped. rho_disp alone gives the same states |
| Giant cluster at phi 0.40, R_T 20 um | Effect of the small box: 51 % of N in the 1x box, 6 % in the 16x box |
| Giant cluster at phi 0.50-0.60, R_T >= 12.5 um | Large clusters are real. At phi 0.50, two coexisting densities from both starts for R_T >= 30 um (b10, 4x box), finite clusters at 15-20 um. Phase separation not yet established |
| Head-on arrest | Long-lived pairs. Not permanent, and not a steady value at 1500 s |

### Known limits

* Diagram: 1500 s and one seed per point in the larger boxes (the seed test exists only in the 1x box). The head-on
  stopped fraction is not a final value at 1500 s.
* Phase separation (b10): one box size (4x), two seeds at one point, one stiff-contact run.
* The effect of the cell size on rho_disp and of other values for 0.25 and 0.30 (beyond 15 %) was not tested.
* Almost no noise, no hydrodynamics, no friction, no optical coupling. The force is a chosen value, not a
  fitted one, except in b3.
* The design torques cover R_T up to about 10 um at this force. Larger R_T is an extrapolation.
* Other studies use more: Ma & Ni have 42 points, but N = 40,000 and density steps of 0.01 at the boundary;
  Lei et al. use N = 10,000 or more. I found no study of circling squares, but searched only summaries.

### Scripts behind these numbers

In `validity_checks/`, moved there on 2026-12-02 and checked to give the same results as before:

| Script | What it gives |
|---|---|
| `dens.py` | Two-peak density test. For b8: `python validity_checks/dens.py 8` |
| `hysteresis.py` | b8 slab starts against the random starts of b6 and b7, over time. Writes `results/validity_check/hysteresis_b8*.csv` |
| `boxes.py` | Larger boxes against the 1x box. With b9: `python validity_checks/boxes.py 5 6 7 9`. Reads `results/state_diagrams/squares_map_table.csv` (run `squares_map.py` to make it) |
| `b9.py` | Stopped fraction and largest cluster over time for every b9 run. Writes `results/validity_check/b9_time.csv` |
| `b10.py` | b10 slab against random starts (both 3000 s) over time, and the two-peak test. Writes `results/validity_check/hysteresis_b10*.csv` |
| `lever.py` | Lever rule: peak densities and dense share against phi at fixed R_T. Writes `results/validity_check/lever.csv` |
| `b11.py` | b11 runs over time and the two-peak test. Writes `results/validity_check/b11_time.csv`, `b11_density.csv` |
| `b12.py` | b12: the b11 16x run and its continuation as one series, the slab start, exchange between the phases, and the motility signatures of every b11 and b12 run. Writes `results/validity_check/b12_*.csv` |
| `dimer.py` | Lifetimes of touching pairs in the 6000 s runs. Uses `b7.py` |
| `b7.py` | Cluster growth and stopped fraction over time for b7 |
| `audit7.py` | Numerics check of a batch, and the growth exponents of the 16x runs. For b8: `python validity_checks/audit7.py 8` |

## Older sections (2026-11-18 and 2026-11-19)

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

The state rules and thresholds of these older sections are in `state_diagrams.py`.

## How defendable the states are (2026-11-19)

> **Outdated (2026-12-02):** this assesses the old five states. See "Current state".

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
