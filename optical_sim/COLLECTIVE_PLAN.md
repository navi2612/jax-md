# Collective effects of metasurface particles: plan

**Status 2026-12-11: section 0 is the current plan (roadmap adopted by Ivan on 2026-12-11).** Section 0b is the plan
of 2026-12-02 to 2026-12-11 with the set-ups and readings of b8-b14 and L1; it is kept as the record of those
batches. Sections 1-10 are history and background. Where they differ from section 0, section 0 holds. Results are
in `COLLECTIVE_FINDINGS.md`.

## 0. Current plan (2026-12-11): one grid, one protocol, the method of the group's papers

Goal: a published article with one clean state diagram of squares, circular and linear polarization side by side.

**Why a new section.** After b1-b14 and L1 there are many tests but no dataset from which a diagram can be drawn:
the circular map is 77 points at 1500 s with one seed, mixed boxes and an irregular grid (too short in the dense
region: two points change state between 1500 and 3000 s, and the two-density dip has not settled); the state rule
changed four times, each time fitted to the newest batch; the circular and the linear-pol diagram use different
rules and colours. The physics results of b8-b14 stand (section 0b, `COLLECTIVE_FINDINGS.md`). What was missing is
the procedure. It is now taken from the two papers Ivan put into `articles/` on 2026-12-11.

### The method of the papers

Read in full on 2026-12-11 (text and figures): Bröker, te Vrugt, Wittkowski, Commun. Phys. 7, 238 (2024), active
ellipsoids (`s42005-024-01674-x-1.pdf`; `2307.15535v1.pdf` is its preprint), and Bröker, Bickmann, te Vrugt, Cates,
Wittkowski, PRL 131, 168203 (2023), orientation-dependent propulsion (`PhysRevLett.131.168203.pdf`). The PRL
supplement (simulation details) is not in the folder.

| Step | Papers | Ours until now |
|---|---|---|
| Control parameters | Two dimensionless ones (Pe, Phi_0); a third one as separate diagrams side by side (PRL: three modulation amplitudes, same axes) | R_T against phi; rows against phi with another rule and colour |
| Grid | Regular; Commun. Phys. about 25 x 16 points (Pe 2-50 in steps of 2, Phi_0 0.1-0.85 in steps of 0.05, read off the cuts of its Fig. 2) | Irregular, points added next to the lines one at a time |
| Protocol | The same at every point: random start, one periodic box (side 128 sigma_0), 500 tau_LJ, the first 200 discarded, order parameters every tau_LJ over the last 300 and averaged | Boxes 1x / 4x / 16x, 1500-9000 s, random and slab starts |
| Order parameters | Continuous, each as its own colour map: E_int / (eps N), local polarization, nematic order (Commun. Phys.); the standard deviation of E_int / eps (PRL) | One colour (L_c, then E_contact, then z) |
| Borders | Where an order parameter changes its trend along a cut (start of a rise, a minimum, a sharp rise), together with a table of snapshots of the whole grid; called "not sharp" (Commun. Phys.) and "guide to the eye" (PRL). No numerical threshold | Cuts 1.3, 0.25, 0.3, 0.5 |
| Shown | Snapshot table of the grid with the border; maps with the border; one snapshot per state; the cuts that place the border | One diagram with symbols and snapshots |
| Not done there | Slab starts, box scaling, two-density test, coarsening | b8-b13: goes beyond the papers |

Two numbers for scale. Their particles travel about 12 500 sigma_0 per run (speed about 25 sigma_0 / tau_LJ), ours
7245 um = 725 sides. Their box (128 sigma_0, N about 1650-13 000) is the size of our 16x box (142 sides); our 4x
box has 71 sides. So the L1 protocol is at the short and small end and must not be cut further. The PRL's drive
with n = 2 (period pi in the orientation) is the analogue of our linear polarization; there only the speed depends
on the orientation and the rotation is diffusive, here the torque depends on it too and there is no noise, so its
results (earlier onset, elongated domains, currents through the interface) are things to test, not to assume.

### What changes against section 0b (said openly, 2026-12-11)

* **Order.** The C series (circular map at the L1 protocol) was already named as needed on 2026-12-11. It is now
  the next step and comes before the follow-ups of b13 and b14 that 0b lists as "Next".
* **Borders instead of cuts.** The states keep their names (P head-on pairs, S phase separated, F fluid). A border
  is drawn where the measure of that state changes sharply along a cut of the uniform data, checked against the
  snapshot table. The numbers 0.25 / 0.3 (pairs) and 0.5 (dip) are quoted only if the data jump there; where a
  measure rises smoothly the border is called a crossover. No new cut is introduced.
* **One figure, two panels.** Circular and linear polarization with the same axes, protocol, measures and colour
  (as the PRL's Fig. 2 a-c), instead of linear pol as the main figure with the circular map as a reference
  (decision of 2026-12-10).
* **The 1500 s map** (77 points, `squares_phase_diagram*.png`) becomes a consistency check, not a figure of the
  article. b10-b13 become the second results part (what the dense state is).

### The frozen protocol

| | |
|---|---|
| Box | Periodic, 4x the light-field area (side 709 um = 71 sides; N = 503-3016 at phi 0.1-0.6) |
| Start | Random positions and headings |
| Length | The same path for every run: 7245 um = 725 sides (3000 s at the circular speed 2.415 um/s; T = path / mean speed for a design, rounded to 100 s) |
| Seeds | 0 and 1 at every point |
| Grid | phi 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 against the radius columns of each panel |
| Contacts, time step | Standard stiffness, dt 0.4 ms |
| Averages | Second half of the run; the dip over the last sixth |
| Drift flag | Dip falls by more than 0.1 from the fifth to the last sixth, or E_pot rises by more than 20 % from the third to the fourth quarter |

This is the L1 protocol; nothing in it is new. **Until C1 and L2 exist: no further single batches, no new
measures, no new cuts.**

### Order of the work

1. **Freeze** (this section). Done 2026-12-11.
2. **C1: the circular map on the regular grid.** Set up 2026-12-11 as `GRIDS["C1"]`, see "C1" below. Ivan
   launches it on the remote PC.
3. **L2: the linear-pol columns that are missing** (rows 6, 10, 11, 13, 14, 15; 72 runs, stage 1 of the L series in
   0b). Needs the MEEP fits of these rows (stage 0 in 0b, by Ivan). Status of the fits: open question.
4. **One extension rule.** A run with the drift flag gets one continuation to twice the path (`start="continue"`).
   The state is read from the continuation; the cell stays marked if it still drifts. No other extra runs.
5. **Figures in the format of the papers**, from measures that exist (`validity_checks/L1.py`,
   `lin_state_diagram.py`): see "Figures" below. The script can be written and tested on the b11 runs while C1
   runs.
6. **What the dense state is** (second results part): b10-b13 as they are. Further runs only where a border of
   the new maps depends on them: phi 0.5 at 20 um (16x slab continued to 6000 s and a 16x random start of 6000 s),
   phi 0.6 at 12.5 um (slab continued), a 16x slab and a 16x random start at the phase-separated linear-pol points,
   and one 16x random start per state as the size check. Decided after step 5, not before.
7. **Afterwards, unchanged:** experiment track (light spot, wall; d1 and d2). Disks and triangles stay on hold.

### C1: the circular map at the frozen protocol (set up 2026-12-11 in `GRIDS["C1"]`, not launched)

108 runs: R_T 5, 7.5, 10, 15, 20, 30, 40, 80 um and straight (R_T / side 0.5, 0.75, 1, 1.5, 2, 3, 4, 8, infinite)
x phi 0.1-0.6 x seeds 0 and 1, 4x box, random start, 3000 s. The columns at 5, 7.5, 15, 20, 30 um and straight sit
next to the linear-pol columns of 4, 8, 12, 13, 14 and 16 rows (4.7, 7.4, 14.2, 20, 30 um, locked). The straight
column is the reference d1 needs (L1: d1 separates at lower phi than any circular point; without a straight
column this cannot be called an effect of linear pol).

Order (`circ_grid`): all of seed 0 first, then seed 1, each from high to low phi, in snake order for 6 workers.
Every worker gets 9 runs of each seed and 3 of each phi.

Cost, estimated from the rate of b10, b11, b14 (about 3.7 s of wall time per simulated second and worker, 3
workers per GPU; not measured below N = 2011): about 3.1 h per run, 333 worker-hours, **about 55 h on both GPUs**.
The seed 0 map is complete after about 28 h. Disk: about 12 GB of trajectories, scaled from the 270 MB of a
7400 s L1 run.

Launch on the remote PC, after the commit that holds `GRIDS["C1"]` is there (note the commit here afterwards):

    setsid nohup ./run_queue.sh C1 3 0,1 > /dev/null 2>&1 &

14 of the 108 runs repeat points that exist as 4x random starts of 3000 s (b10, b11, b13: phi 0.5 at 20, 30, 40,
80 um and straight; phi 0.4 at 40, 80 um and straight; phi 0.6 at 15, 20, 40, 80 um; seed 1 at phi 0.5, 20 and
40 um). They are run again so that the whole map comes from one commit; the old runs are the check in the table.

Readings, written before the runs. Values known so far are from the 3000 s runs in `COLLECTIVE_FINDINGS.md`
("New state rule", b13).

| Measure | Result | Reading |
|---|---|---|
| Dip in the last sixth, all runs | Two groups with an empty band between them (so far: <= 0.44 and >= 0.79; phi 0.6 at 20 um was 0.69 and falling). Runs inside 0.45-0.75 all carry the drift flag | The border of S is a jump. It is drawn along the cell edges; 0.5 only names the gap |
| | Runs without the drift flag lie inside 0.45-0.75 | No jump at this path length: the border of S is a crossover and is drawn and named as one |
| Stopped fraction against R_T at phi 0.1-0.3 | Changes by 0.2 or more between neighbouring columns, both seeds (so far: 0.05 at 5 um, 0.49 at 7.5 um, phi 0.1) | The border of P sits at that cell edge |
| | Changes by less between all neighbouring columns | Crossover on that side of P: drawn as one, with the old numbers 0.25 / 0.3 only as a label |
| Interaction energy per particle along the same cuts | Rises sharply at the cell edge where the dip falls | The energy map and the two densities give one border, as in the papers |
| | Rises well before the dip falls (expected at phi 0.6, R_T 10-20 um, from b13) | The cells between are dense without two densities: labelled finite domains, no line by a cut |
| The 14 repeated points | 12 or more on the same side of the dip band as the old run | The new map and the b10-b13 tests fit together |
| | Fewer | The scatter between runs is larger than the gap at those cells: third seed there before any border is drawn |
| Seeds 0 and 1 at one cell | Different states | Border cell: both symbols are shown. A third seed only if the border cannot be placed otherwise |
| Any run | Drift flag | Continuation to twice the path (step 4). Expected: phi 0.4 at 40, 80 um and straight (b11: straight separates after about 4000 s), phi 0.6 at 20 um |
| Straight column against 80 um | Two densities from a lower phi | Circling still suppresses phase separation at R_T 80 um |
| Straight column against d1 (L1: S at phi 0.5-0.6, S / F at 0.4) | Same phi | The early separation of d1 is that of a straight swimmer, not an effect of linear pol |
| | d1 at lower phi | An effect of the locked, orientation-dependent drive: compare with the PRL (earlier onset for n = 2) |
| Columns 5, 7.5, 15 um against d5, d2, d6 (L1), now at the same path | Largest cluster and stopped fraction within the seed scatter | "The loops follow the circular map by loop radius" stands at equal path (L1 compared with runs of half the path) |
| | Outside the scatter | That difference is the effect of the orientation-dependent turning; report where |

Expected from the existing runs: S at phi 0.5-0.6 for R_T >= 30 um; P at 7.5 um for phi 0.1-0.3 and at 10-15 um
for phi 0.1; fluid elsewhere, with dense finite domains at phi 0.6, R_T 10-20 um.

Limits: 4x box only (size check in step 6); two seeds; 6 x 9 cells, so a border is located to one cell; the path
is about a tenth of the papers' in particle sizes, so every border holds for this path length and is reported so.

### Figures

1. **State diagram, two panels with the same axes:** (a) circular pol, R_T / side on a log axis with the straight
   column last; (b) linear pol, loop radius / side with the rows on the top axis and the locked column last.
   y: phi. One tile per cell coloured by one order parameter, one symbol per cell and seed for the state, borders
   along the cell edges, one snapshot per state coloured by heading. Look of `lin_state_diagram.py`.
2. **Order-parameter maps and cuts** (as Fig. 2 of the Commun. Phys. paper): per panel the maps of the
   interaction energy per particle, the dip, the stopped fraction, and for linear pol the local polar order; below
   them the cuts that place each border, with the border marked.
3. **Snapshot table of the whole grid** with the borders (as Fig. 1 of the Commun. Phys. paper), supplement.
4. **The dense state:** phase separated, finite domains, depends on the start (b10-b13).

Colour of figure 1: decided once, after C1 and L2, between the interaction energy per particle (the papers'
order parameter; for linear pol in units of the design's own mean squared push, the E_self of L1) and z (touching
neighbours, no unit of force). Criterion: the map that shows the borders found from the cuts in both panels. Not
changed afterwards.

### Open questions (asked 2026-12-11)

* Status of the MEEP fits of rows 6, 10, 11, 13, 14, 15. Without them the linear panel has four columns.
* Does the supervisor accept borders by trend and visual inspection, as in these papers, or does he want a
  numerical criterion?
* Is a comparison with an analytical spinodal expected? By the notes in `COLLECTIVE_FINDINGS.md` ("Limits of the
  new rule") the theory of Bickmann et al. does not cover our regime (omega / D_R 58-930).

## 0b. Plan of 2026-12-02 to 2026-12-11: record of b8-b14 and L1

**Replaced by section 0 on 2026-12-11.** Still valid: the two tracks, the box sizes, the set-ups, readings and
results of every batch, the stages of the L series. Replaced where they differ: the list "Next, open from b13 and
b14", the decision of 2026-12-10 on the main figure, and "Rules for the diagram".

Goal: a published article. Its main figure is the state diagram of squares under circular
polarization, turning radius R_T against area fraction phi.

### Two tracks

| Track | System | Purpose |
|---|---|---|
| Theory | Periodic box, larger than so far, chosen force 1.135 pN, torque set by R_T | Bulk states, box size, finite clusters or phase separation |
| Experiment | Small system with a real edge: light spot of radius 200 um as it is now, wall if one is built. Fitted force and torque of d1 (R_T = 11.4 um) and d2 (5.2 um) | What an experiment would show |

Box sizes: 1x is the light-field area (side 354 um, N = 126-754 at phi 0.10-0.60), 4x has side
709 um (N = 503-3016), 16x has side 1418 um (N = 2011-12064). The 1x box was a compromise: the area
matches the experiment, but the cluster sizes in it depend on the box.

### Order of the work

1. **b8, b9 and b10: done** (analysed 2026-12-03 and 2026-12-04, results in `COLLECTIVE_FINDINGS.md`).
2. **Diagram from the larger boxes: done 2026-12-04** (`squares_phase_diagram.py`, `squares_map.large_table`;
   77 points, 1x version kept as `squares_phase_diagram_1x.png`).
3. **b11: done 2026-12-07** (split the clustered state at phi 0.5; two densities in 16x at R_T 40 um, still coarsening).
   **b12: done 2026-12-08:** full phase separation at phi 0.5, R_T 40 um in 16x, from both sides (one seed), see
   "b12" below. Still open there: a second seed in 16x.
   **b13: done 2026-12-10:** phase separation ends at R_T 20-25 um at phi 0.5 and 15-20 um at phi 0.6; below, finite
   domains (phi 0.6 at 12.5 and 15 um). phi 0.5 at 20 um depends on the start (a slab survives, a random start never
   separates). Seed 1 at R_T 40 um confirms b12. The diagram splits D accordingly (diamonds and a dashed line).
   **b14: done 2026-12-10:** 13 rows reach the dense phase (E_contact above circular pol at the same loop radius);
   14 rows separate only weakly, and the domains break up and re-form instead of coarsening; d6 lies on the cut of
   D at phi 0.5; no collective alignment. Results of both in `COLLECTIVE_FINDINGS.md`.
   **Next, open from b13 and b14** (not set up yet):
   * phi 0.5, R_T 20 um: continue the 16x slab to 6000 s (stays, or breaks up to the random start?), and a 16x
     random start of 6000 s (does it nucleate?). This decides binodal region against finite domains.
   * phi 0.6, R_T 12.5 um: continue the slab (still breaking up at 3000 s).
   * 14 rows, phi 0.5: a second seed in 4x and a 16x run, and a circular-pol run at R_T 30 um with the same seed:
     is the break-up and re-forming of linear-pol domains real and box-independent? If yes, it is a collective
     effect of its own (non-uniform turning) and needs a measure (L(t) fluctuations, cl swings).
   * A MEEP run of 13 and 14 rows before any of their results is used for an article or for fabrication.
   **Linear-pol state diagram: the main figure from 2026-12-10.** Rows of the 16-row metasurface against phi, with
   the circular-pol map as the theory reference. Stage 1 (L1, the four fitted designs, 48 runs) is set up; the
   other six row counts follow after their MEEP fits. Protocol and readings in "Linear-pol state diagram" below.
4. **More seeds** for the borderline points of the large-box diagram (one seed per point so far), before the
   figure goes into the article.
5. **Experiment track:** d1 and d2 in the light spot and in a wall. The light spot needs a drive
   that depends on position, and the analysis has to handle runs without periodic boundaries.
6. **Disks and triangles are on hold** until the diagram of squares is settled.

### b8: phase separation or finite clusters?

6 runs (`sweep_collective.py`, `GRIDS["b8"]`), 4x box, 3000 s, one seed: phi 0.5 at R_T 15, 20 and 40 um,
phi 0.4 at R_T 20, 40 um and straight. They start phase separated: a dense slab (phi 0.88) next to a
dilute rest (phi 0.15), see `dense_start.py`. The same six conditions from a random start are in b6 and b7
(4x, 1500 s). A state that is stable must be reached from both starts.

How each result will be read, written down before the data were seen:

| Result | Reading |
|---|---|
| The slab dissolves, and cluster sizes and densities match the random start | Finite clusters, no phase separation at this point |
| The slab stays, and the random start shows the same two densities | Supports phase separation. Still needs the largest cluster to grow with the box |
| The slab stays, the random start stays without two densities | Depends on the start: undecided. Needs longer runs or larger boxes |
| The slab is still changing at 3000 s | Undecided |

Limit: the random starts ran for 1500 s and the slabs run for 3000 s. Only the first 1500 s compare
directly.

**Result (2026-12-03, details in `COLLECTIVE_FINDINGS.md`):** finite clusters at phi 0.5, R_T 15 and 20 um, and at
phi 0.4, R_T 20 and 40 um. Undecided at phi 0.5, R_T 40 um (dense phase stays, random start has other densities) and at
phi 0.4 straight (still changing). To decide these two: random starts of 3000 s or longer in the 4x box, and more seeds.

### b10: does circling destroy the dense phase? (set up 2026-12-03, done 2026-12-04)

12 runs (`GRIDS["b10"]`), 4x box, 3000 s, from both starts, so they compare over the whole time:

* phi 0.5 at R_T 30, 80 um and straight, random and slab start, seed 0 (6 runs)
* phi 0.5, R_T 40 um: random seed 0, random and slab seed 1 (3 runs; slab seed 0 is in b8)
* phi 0.4 straight: random seed 0, slab seed 1 (2 runs; slab seed 0 is in b8)
* phi 0.5, R_T 40 um, slab, seed 0 with 4 times stiffer contacts and dt 0.2 ms (1 run), because the b8 run had
  overlaps up to 881 nm. Short test (60 s, 2026-12-03): median overlap 30 -> 10 nm, maximum 310 -> 87 nm; dt 0.4, 0.2
  and 0.1 ms give the same median (10 nm) and similar maxima (86-95 nm).

How each result will be read, written down before the data are seen:

| Result | Reading |
|---|---|
| From some R_T on, both starts reach the same two densities, and the stiff run keeps the dense phase | Supports a transition with R_T. Next: 16x boxes on both sides, to see if the largest cluster grows with the box |
| The slab dissolves at large R_T too, or seeds disagree | No clean transition at these sizes |
| The starts still differ at 3000 s | Undecided: depends on the start |
| The stiff run loses the dense phase | The result depends on the contact stiffness. Settle this before any further map |

Limits: one box size; seed 1 only at the two points b8 left undecided.

**Result (2026-12-04, details in `COLLECTIVE_FINDINGS.md`):** closest to the first row at phi 0.5: from R_T 30 um on,
both starts end with two densities (about 0.1 and 0.95) and one box-sized dense domain, at R_T 15-20 um not. Not
clean: at R_T 40 um seed 1 separates much more weakly than seed 0, and the stiff run keeps two peaks but lies at the
weak end, so stiffness is not ruled out. R_T 30 um and straight are still changing at 3000 s. phi 0.4 straight is
still undecided.

### b9: the map in larger boxes

58 runs (`GRIDS["b9"]`), 1500 s, seed 0, random start: 16x box for phi <= 0.25, 4x box above. 40 of them are
points of the 56-point grid; the other 16 grid points exist already in b5-b7 with the same box. 18 are new
points next to the lines (R_T 8.5 and 9.25 um at phi 0.25-0.60, and the left, upper and right edge of the
head-on region). b9 adds points and larger boxes to the diagram. It does not test phase separation.

| Result | Reading |
|---|---|
| Same states as in the 1x box | The 1x diagram stands, with better lines |
| Other states at low phi | The 1x box was too small there. The larger box counts |
| The lines move by less than the spacing of the points | Report the lines as guides, not as sharp transitions |

Limits: one seed. The head-on pairs at low phi and R_T = 7.5 um were still increasing at 1500 s in b7, so
the stopped fraction there is not a final value.

**Result (2026-12-04):** same states as in the 1x box at 38 of 40 points (62 of 64 with b5-b7), the two changes
at a threshold; the lines move by at most 0.4 um. The 1x diagram stands, with better lines, and is now drawn from
the larger boxes. Clusters at low phi are finite. The head-on stopped fraction is still rising at 1500 s.

### b11: is the dense phase at phi 0.5 a phase separation? (set up 2026-12-04 in `GRIDS["b11"]`, runs complete)

Proposed runs, in this order:

1. 16x box, phi 0.5, R_T 20 and 40 um, 3000 s or longer, random start. Does the largest cluster grow with the box,
   with the same two densities as in the 4x box?
2. 4x box, phi 0.5, R_T 20 and 25 um, 3000 s, random start, seeds 0 and 1: where between 20 and 30 um the two
   densities appear.
3. phi 0.5, R_T 40 um, stiff contacts (4x) and dt 0.2 ms, random start: settles the stiffness question.
4. 4x box, R_T 40 and 80 um, phi 0.4 and 0.6, 3000 s, random start (4 runs): the lever rule at the end of the run.
   The check with 1500 s runs (`COLLECTIVE_FINDINGS.md`, "Lever rule") holds at R_T 80 um but not at R_T 40 um, phi 0.4.
5. Optional: phi 0.4 straight, 6000 s.

12 runs, all random start, seed 0 unless stated; item 3 is in the 4x box, item 5 is included as the last run.
Order for 3 workers: each gets one long run (16x, stiff or 6000 s) and three 4x runs, about 6-7 times a 4x run of
3000 s, so roughly a day in all.

The readings have to be written here before the runs start. A 16x run of 3000 s takes roughly half a day or more
(estimate from b10, about 3.5 h per 4x run of 3000 s).

**Status 2026-12-07:** all 12 runs complete (3000 s, 6000 s for straight). The readings below were written after the
runs but before the density test (`validity_checks/b11.py`) was run. Already seen before writing them: L_c and E_contact
of these runs (`COLLECTIVE_FINDINGS.md`, "Dense domains of finite size, or one domain?"), not the density peaks, the
dense share or the largest cluster over time.

Terms: dip = two-peak test at 3 l (1 = one peak); reference densities from b10 at phi 0.5, 2500-2999 s: about
0.0-0.2 (dilute) and 0.88-0.99 (dense). Lever share f = (phi - lo) / (hi - lo).

| Item | Result | Reading |
|---|---|---|
| 1. 16x, R_T 40 um | Two peaks at the b10 densities (within 0.1), dip <= 0.5 at 3 l and still < 0.9 at 5 l, dense share within 0.05 of f, largest cluster / N >= 0.5 or rising | Supports phase separation: same coexistence in 4x and 16x |
| | Two peaks, but largest cluster / N well below 4x and flat over the last 1000 s | Arrested: dense domains of finite size |
| | Two peaks and largest cluster / N still rising | Coarsening not finished: undecided, needs longer 16x runs (b12) |
| | One peak or dip > 0.8 | No coexistence in 16x: the 4x result was a box effect |
| 1. 16x, R_T 20 um | One peak or weak dip (> 0.8), largest cluster / N small and flat | Finite clusters, as in 4x (expected from L_c) |
| | Two clear peaks (dip <= 0.5) | Phase separation also at 20 um: the 4x box was too small to show it |
| 2. R_T 20 and 25 um, seeds 0 and 1 | Two peaks (dip <= 0.6) at 25 um for both seeds, not at 20 um | Change between 20 and 25 um |
| | Only one seed at 25 um | Change at about 25 um, within the seed scatter |
| | Neither seed at 25 um | Change between 25 and 30 um |
| 3. Stiff contacts, random start | Two peaks, dip within the b10 seed range (0.17-0.58) | Stiffness does not decide the dense phase |
| | One peak or dip > 0.8 | The dense phase depends on soft contacts: must be resolved before any claim |
| 4. Lever rule, phi 0.4 and 0.6 at R_T 40 and 80 um | Peaks within 0.1 of the phi 0.5 densities and dense share within 0.05 of f | Lever rule holds at 3000 s |
| | R_T 40 um, phi 0.4 still one peak | Not simple coexistence at 40 um, or phi 0.4 lies outside the two-phase region |
| | Peaks move with phi | Finite clusters, not coexistence |
| 5. phi 0.4 straight, 6000 s | Two peaks in 5500-5999 s with a dip at or below 2500-2999 s | Separation forms slowly for straight squares |
| | Dip back to about 1 | Undecided or finite, as the slab runs suggested |

**Result (2026-12-07, details in `COLLECTIVE_FINDINGS.md`, "b11"):** item 1: R_T 40 um shows the same two densities in
16x as in 4x (dip 0.35), largest cluster still rising (0.63), so coarsening is not finished; R_T 20 um stays finite.
Item 2: change at about 25 um, within the seed scatter. Item 3: stiffness does not decide. Item 4: peaks fixed from
phi 0.4 to 0.6; phi 0.4 is the weak edge. Item 5: straight squares separate after about 4000 s. Open for phase
separation: the end state of the 16x box and more seeds in 16x.

### b12: full or arrested phase separation at phi 0.5, R_T 40 um? (set up 2026-12-07 in `GRIDS["b12"]`, done 2026-12-08)

Two runs in the 16x box, from both sides of the end state:

1. **Continuation:** the b11 16x run (`b11_20261204-202036_square_phi0.50_RT40_A16_T3000`) goes on from its last
   frame for 6000 s more, to 9000 s in all (`dense_start.make_continue_init`; the motion has no inertia, so
   positions and headings are the whole state; only the noise stream changes). Times in the new run start at 0 and
   are 3000 s later in the combined series.
2. **Slab start**, 3000 s, the same start as b8 and b10 (dense slab 0.88 in a gas of 0.15, 48 % of the box).

Launched by Ivan on the remote PC: `setsid nohup ./run_queue.sh b12 2 0 > /dev/null 2>&1 &` (worker 0 the
continuation, worker 1 the slab). Needs the b11 run folder there and this code. Estimate from b11: about 17 h for
the continuation, 9 h for the slab.

Measures as in b11 (`validity_checks/b11.py`): largest cluster / N, domain length L (column L of `b11_time.csv`),
two-peak dip at 3 and 5 l, box-scale density modes. Values at 3000 s of the b11 run: largest cluster 0.63, L 24.5 l,
dip 0.35. A box-filling domain: largest cluster >= 0.85 and one box-scale mode >= 0.3, as in the separated 4x runs.

Readings, written before the runs:

| Run | Result | Reading |
|---|---|---|
| 1. Continuation | L at 9000 s >= 1.3 x 24.5 l (t^0.38 gives about 37 l) and the largest cluster still rising, two densities kept | No arrest up to 9000 s; the domain keeps coarsening |
| | L and largest cluster flat (within 10 %) over the last 3000 s, below box filling, two densities kept | Arrested phase separation: domains stop at a finite size |
| | Dip > 0.8 | The coexistence at 3000 s was a transient |
| 2. Slab | Largest cluster / N >= 0.75 over the last 1000 s, dip <= 0.5, densities within 0.1 of 0.14 / 0.95, and the start forgotten (lattice order gone, particles move between slab and gas during the second half) | One box-sized domain is stable. It may turn to the other direction, as in b10; that still counts as one domain |
| | Largest cluster / N < 0.5 and L falling towards the value of run 1 | The single domain breaks up: arrested |
| | Still changing over the last 1000 s, or no exchange with the gas | Undecided (slow, or stuck) |

| Both together | Reading |
|---|---|
| Run 1 grows, the slab stays one domain | Full phase separation at R_T 40 um, from both sides |
| Run 1 levels off, the slab breaks up towards the same size | Arrested phase separation; the common size is the domain size |
| Run 1 levels off below the slab | The end state depends on the start: undecided |
| Run 1 grows, the slab breaks up | Contradiction: look at the end states before reading anything |

Analysis: `python validity_checks/b12.py` (written 2026-12-07 while the runs go, tested on b11). It joins the
continuation to its b11 source, runs the two-peak test in 2500-2999, 5500-5999 and 8500-8999 s (slab: 1000-1499 and
2500-2999 s), the exchange between the phases against the start of each b12 run, and the motility signatures. The
exchange criterion "particles move between slab and gas" is read from `ever_gas` and `ever_dense` rising in the
second half of the run. For comparison, the b11 16x run gives `ever_gas` 0.34 and `ever_dense` 0.88 within 1250 s.

**Result (2026-12-08, details in `COLLECTIVE_FINDINGS.md`, "b12"):** both runs complete. Run 1 grows: L 24.5 -> 35.7 l
(1.46 x), largest cluster 0.63 -> 0.80, dip 0.35 -> 0.14, two densities kept (0.07 / 0.99). It stops only when one
domain fills the box: the largest cluster equals the dense share, one box-scale mode >= 0.3, L_c / box 0.44 as in the
separated 4x runs. The threshold 0.85 is not reached, but the slab shows that a box-filling domain in 16x gives about
0.80, so the threshold was set too high. Slab: largest cluster 0.78-0.80, dip 0.25, densities 0.11 / 0.95, lattice
gone, exchange in the second half (`ever_gas` 0.26 -> 0.37, `ever_dense` 0.51 -> 0.80); it bends into a winding band
over the last 1000 s but stays one domain. **Both together: full phase separation at phi 0.5, R_T 40 um, from both
sides.** Open: one seed in 16x; the slab is still reshaping at 3000 s.

### b13: where does phase separation end inside the dense region? (set up 2026-12-08 in `GRIDS["b13"]`, done 2026-12-10)

The diagram's dense phase (D) mixes two things: at phi 0.5 it is phase separated at R_T 40 um (b12) and finite
domains at 20 um (b11). b13 looks for the line between them. b12 showed that a 16x slab start of 3000 s reaches the
same end state as the random start after 9000 s, so a slab tests one point at a third of the cost. A slab can
also survive where a random start never forms one domain (between binodal and spinodal), so every slab is read
together with a two-density test from a random start.

10 runs, seed 0 unless stated:

1. **16x slab, 3000 s** (6 runs): phi 0.6 at R_T 12.5, 15, 20 um (D in the map, never tested); phi 0.5 at 25 and
   30 um (the change lies near 25 um in 4x); phi 0.5 at 20 um (finite from the other side).
2. **4x random, 3000 s** (3 runs): phi 0.6 at R_T 12.5, 15, 20 um. For phi 0.5 these exist: 20 um (b11, seeds
   0/1: no two densities), 25 um (b11: seed 0 two densities, seed 1 not), 30 um (b10: two densities, still changing).
3. **16x random, seed 1, 6000 s**, phi 0.5, R_T 40 um: the second seed of b12 (in 4x, seed 1 separated more weakly).

Launch on the remote PC: `setsid nohup ./run_queue.sh b13 3 0 > /dev/null 2>&1 &`. Estimate from b11/b12: about
26 h (worker 0: seed 1 and the three 4x runs; workers 1 and 2: three slabs each). The first three runs are all
16x (10053-12064 particles) at once, one more than in b12: watch the GPU memory at the start.

Terms as in b11/b12. Over the last 1000 s of a slab: largest cluster / N (cl), dense share (particles with
phi_loc > 0.55), dip at 3 and 5 l, box-scale modes, and exchange (`ever_gas`, `ever_dense` from the start).
One domain: cl within 0.05 of the dense share (b12: 0.80 / 0.80). Reference densities about 0.0-0.2 / 0.88-0.99.
Shape changes (bending, turning) count as one domain while cl stays at the dense share (b12).

Readings, written before the runs:

| Run | Result | Reading |
|---|---|---|
| 16x slab | cl within 0.05 of the dense share over the last 1000 s, dip <= 0.5, densities within 0.1 of the reference, exchange rising in the second half | One box-filling domain survives |
| | cl below half the dense share at the end and falling, or dip > 0.8 | The domain breaks up: finite domains |
| | Between these, or still falling over the last 1000 s | Undecided at 3000 s |
| 4x random, phi 0.6 | Two peaks, dip <= 0.5, at the reference densities | Two densities from the random side |
| | Dip > 0.8 | No two densities |
| | Between | Weak; read with the seed scatter of b11 (25 um) |
| 16x random, seed 1 | Dip <= 0.5 in 5500-5999 s, cl rising or within 0.05 of the dense share | Seed 1 agrees with seed 0: phase separation at R_T 40 um stands |
| | Two peaks, cl flat over the last 2000 s well below the dense share | Seed 1 arrests: undecided, more seeds |
| | Dip > 0.8 | Seed 0 was not typical: the b12 result does not stand |

| Point (slab + random) | Reading |
|---|---|
| Slab survives, random two densities | **Phase separated** |
| Slab breaks up, random no two densities | **Finite domains** |
| Slab breaks up, random two densities | **Arrested phase separation:** two densities, but no box-filling domain |
| Slab survives, random no two densities | Depends on the start (binodal region, or slow formation): undecided |

What we expect, also written before: at phi 0.5 the line between 20 and 30 um (finite at 20, two densities at 30
in 4x). At phi 0.6 no prior: the lower edge of D is at 10-12.5 um, and Bickmann et al. predict that circling moves
the spinodal to higher density, so phase separation could reach smaller R_T at phi 0.6 than at 0.5.

Analysis: a script along the lines of `validity_checks/b12.py` (slab measures, two-peak test, exchange), written
while the runs go and tested on b12.

### b14: can a real metasurface reach the dense phase? Linear pol, 13 and 14 of 16 rows (set up 2026-12-08 in `GRIDS["b14"]`, done 2026-12-10)

Why: under circular polarization the fitted designs reach only R_T 3.4-11.4 um (d1, the full metasurface, gives the
largest radius), below the dense phase (from 12.5 um at phi 0.6, 20 um at phi 0.5) and phase separation (25-30 um).
Under linear polarization d5, d2, d6 and d1 are one metasurface of 16 rows with 4, 8, 12 and 16 filled rows (d1, d2
from the layout previews; d5, d6 from the force per row, 0.235-0.243 pN for all four). The torque is the push of the
filled part acting off-centre (tau0 ~ f (1 - f), fitted prefactor 18150 pN nm against 18500 from F l / 2), so the loop
radius grows as about 3.7 um / (1 - rows/16). `row_model.py` interpolates every coefficient as a f + b f (1 - f):

| Rows of 16 | Loop radius | Period | Mean speed | kappa | Heading order S (single particle) |
|---|---:|---:|---:|---:|---:|
| 12 (d6, own fit) | 14.2 um | 25.5 s | 3.4 um/s | 1.92 | 0.31 |
| 13 (interpolated) | 20.0 um | 33.7 s | 3.7 um/s | 1.77 | 0.31 |
| 14 (interpolated) | 30.4 um | 47.3 s | 4.0 um/s | 1.71 | 0.32 |
| 15 (interpolated) | 67 um | 97 s | 4.4 um/s | 1.44 | 0.40 |
| 16 (d1) | straight, locked | | | | |

Checked in the simulator (4 isolated particles each): loop radius and period within 4 % of these values. The
coefficients of 13 and 14 rows are an interpolation between two measured designs, not a field simulation; a MEEP run
(three polarization angles, 0, 45 and 90 degrees, are enough for the A, B, C of each component) is needed before a
result is used for an article or for fabrication. Provenance class `interpolated_design`.

Differences from the circular-pol map at the same radius: the turning rate changes about 3.5x around a loop
(kappa 1.7-1.8), and the headings prefer one axis already for one particle (S about 0.31; it is y, perpendicular to the polarization, not x as first written: b14 in `COLLECTIVE_FINDINGS.md`). Both can
change where the dense phase starts.

6 runs, 4x box, random start, 3000 s, seed 0, as the circular-pol comparison runs:

1. 14 rows (30 um) at phi 0.4, 0.5, 0.6.
2. 13 rows (20 um) at phi 0.5, 0.6.
3. d6 (12 rows, fitted, 14 um) at phi 0.5: a fitted design as control.

Launch on the remote PC, on the GPU that b13 does not use: `setsid nohup ./run_queue.sh b14 3 1 > /dev/null 2>&1 &`
(about 3.5 h per run, 7 h with 3 workers).

Circular-pol references (4x, random, 3000 s): phi 0.5 at R_T 20 um no two densities (b11, dip 0.89 / 0.82, both
seeds), 25 um seed-dependent, 30 um two densities (b10); phi 0.4 at 40 um two weak peaks (dip 0.79); phi 0.6 at 40 um
two peaks (dip 0.29), at 20 um in b13. Measures as in b11: E_contact, L_c, two-peak test (dip at 3 l, peaks), largest
cluster. In addition for linear pol: global heading order S against the single-particle 0.31-0.32, local polar order
against shuffled headings, lane order, and S(k) along x against along y (domains stretched along the polarization).

Readings, written before the runs:

| Run | Result | Reading |
|---|---|---|
| 14 rows, phi 0.5 | Two peaks at the reference densities, dip <= 0.5 | 14 rows reach phase separation as R_T 30 um under circular pol: the map carries over by loop radius |
| | Dip > 0.8, E_contact < 1.3 | The non-uniform turning or the heading bias suppresses it at this radius: the map overestimates the dense region for linear pol |
| | Between | Weak, as circular 25 um (seed scatter); a second seed |
| 14 rows, phi 0.6 | Two peaks, dip <= 0.5 | As circular 40 um at phi 0.6: expected |
| 14 rows, phi 0.4 | Dip > 0.8 | Expected (circular 40 um is already weak at phi 0.4); not decisive |
| 13 rows, phi 0.5 | E_contact >= 1.3, dip > 0.8 | Dense domains of finite size, as circular 20 um: expected |
| 13 rows, phi 0.6 | E_contact >= 1.3 | Dense phase reachable with 13 rows |
| d6, phi 0.5 | E_contact < 1.3 | Fluid, as circular 15 um at phi 0.5: expected |
| any | Global S well above the single-particle value (> 0.45), or local polar order well above shuffled | Collective alignment, not in the circular map: the energy rule needs a polar / nematic order parameter here (as Bröker et al. 2024 for ellipsoids) |
| any | Lane order well above `lane_rand` | Lanes along x: a state of its own |

| Together | Reading |
|---|---|
| 14 rows separate at phi 0.5, 13 rows do not | The circular map carries over by loop radius; next a MEEP run of 14 rows, then seeds and 16x |
| Neither separates | The non-uniform loops shift the dense region: run 15 rows (67 um) and a circular-pol run at the same loop radius side by side |

### Linear-pol state diagram: the main figure from 2026-12-10 (the "L" series; stage 1 set up as `GRIDS["L1"]`)

**Naming:** the runs of this diagram are the **L series** (L1, L2, ...; folders `results/collective_L<n>`, run labels
`L<n>_...`), numbered apart from the circular-pol batches b1-b14, which stay as they are.

**Decision (2026-12-10):** the article's main state diagram is linear polarization, with the number of filled rows of
the 16-row metasurface as the control parameter. Every point is a particle with a design. The circular-pol map stays
as the theory reference (any R_T, constant turning rate) and is compared with it.

**Why this is a clean comparison.** From 4 to 13 rows kappa stays at 1.77-1.79 (row_model; fitted designs 1.62-1.92),
while the loop radius runs from 4.8 to 20 um (30 and 67 um at 14 and 15 rows, straight and locked at 16). So rows
sweep the same loop radius as the circular x-axis, and the one difference is that the turning rate depends on the
orientation (by about 3.5x around a loop). The speed also changes with the rows (1.0-4.4 um/s, 7.9 um/s locked).
Since the force only sets the time scale, every run has the same **path length** instead of the same time.

**What is carried over from the circular map, and what is left out.**
* Kept: 4x box (the states did not change from the 1x box to the 4x and 16x boxes, b9), random start, energy rule (P: stopped >= 0.25 and
  head-on >= 0.3; D: E_contact >= 1.3), 16x slab against random start inside D (b13).
* Left out: the 1x box, 1500 s runs (too short for the dense phase: E_contact still rose, b10/b11), points added
  near the lines one at a time, rho_disp, one seed per point, L_c as the colour.
* From the papers in `articles/` (all from the Wittkowski group): a regular grid; one continuous order parameter as a
  colour map, with the borders where it changes its trend; per-particle interaction energy for circle swimmers and
  orientation-dependent propulsion (Bickmann et al. 2022, Bröker et al. 2023), because it copes with clusters that
  rotate, break and re-form and does not depend on the box; several seeds per point; a random start gives a
  spinodal-like border, a cluster start can stay clustered inside the binodal (Bröker et al. 2024, 3D); a size
  check with a larger box; local rather than global polar order for anisotropic particles (Bröker et al. 2024,
  ellipsoids); and record the cluster shape, since a pi-periodic dependence on orientation gave elongated clusters and
  circulating currents (Bröker et al. 2023).

**Stages.**

0. **MEEP fits of rows 6, 10, 11, 13, 14, 15** (by the user), at 30 uW, three polarization angles (0, 45, 90 deg)
   give the A, B, C of FX, FY and TZ; stored as the existing fits (`results/publication_trajectories/*_linear_30uW`,
   `force.fitted_coefficients`). Then `row_model` gets these as measured designs, and a table per row count: loop
   radius, period, mean speed, kappa, single-particle heading order. 13-15 rows matter most: near the locking point
   (about 15.5 rows) the radius is sensitive to small errors. Stage 1 does not wait for this.
1. **Main grid**, 4x box, random start, seeds 0 and 1:
   * rows 4, 6, 8, 10, 11, 12, 13, 14, 15, 16 (loop radius 4.8, 5.8, 7.3, 9.8, 11.9, 14.9, 20, 30, 67 um, locked),
     about even in loop radius up to 30 um;
   * phi 0.1, 0.2, 0.3, 0.4, 0.5, 0.6;
   * 60 points, 120 runs. Path length 7245 um (725 sides; the "2173 sides" written here until 2026-12-11 were in
     units of side / 3) = a 3000 s circular run at 2.415 um/s;
     T = path / mean speed, rounded to 100 s.
   * **L1 = the four fitted designs now** (48 runs, below); **L2 = the six MEEP rows** (72 runs) when stage 0 is done.
     Stages 4-6 get the next L numbers.
2. **Measures**, per run over the second half: stopped, head-on, E_contact, E_pot, L_c, largest cluster, two-peak
   test (3 and 5 l); for linear pol: global and local polar order against shuffled headings, nematic order, lane order
   against `lane_rand`, domain anisotropy of S(k) (as `validity_checks/b14.py`); and the change between the third and
   fourth quarter (break-up and re-forming as in b14 shows as large swings of the largest cluster and L over time).
3. **Classification and figure.** The energy rule as for the circular map, so the two compare directly. Colour =
   E_contact (log), not L_c. Check that 1.3 still lies in a gap of the data; if not, the D border goes where E_contact
   jumps against rows or phi. A new state gets its own measure only if the data shows one (lanes at 16 rows, a
   fluctuating dense state). A point is decided when both seeds agree; otherwise a third seed. x-axis: rows, top axis:
   loop radius.
4. **Inside D:** a 16x slab start and a 16x random start at each dense point with phi 0.5-0.6 (b13 protocol, path
   length as above): phase separated, finite domains, or depends on the start. Expected 4-6 points.
5. **Size check:** one 16x random start per state (2-3 runs).
6. Optional, **mechanism:** kappa sweep at fixed loop radius with the generic constant-speed `linear` drive (kappa
   infinite = circular, 3, 1.8, 1.3) at phi 0.5-0.6 and 20 um, where b14 differed most from circular pol.

**L1 (set up 2026-12-10, `GRIDS["L1"]`): the four fitted designs.** 48 runs = d5, d2, d6, d1 x phi 0.1-0.6 x
seeds 0, 1, 4x box, random start, each design's own fitted coefficients (`fitted_linear`):

| Design | Rows | Loop radius | kappa | Mean speed | T (same path) | Locking strength Lambda = tau2 / (F l/2) |
|---|---:|---:|---:|---:|---:|---:|
| d5 | 4 | 4.7 um | 1.62 | 0.98 um/s | 7400 s | (loops) |
| d2 | 8 | 7.4 um | 1.82 | 2.26 um/s | 3200 s | (loops) |
| d6 | 12 | 14.2 um | 1.92 | 3.50 um/s | 2100 s | (loops) |
| d1 | 16 | locked along +-x | 0 | 7.93 um/s | 900 s | 0.06 |

Cost: a 4x run takes about 3.7 s of wall time per simulated second with 3 workers on a GPU (b10, b11, b14:
3.4-4.0 at N = 2011-3016), almost independent of N, so T sets the cost: about 170 worker-hours, **about 28 h on
both GPUs** with 3 workers each (25 h if the low-phi runs are cheaper; not measured below N = 2011). Longest run:
d5 at T 7400 s, about 7.6 h. `lin_grid` puts the points in snake order, so the 6 workers get equal shares (plain
sorting gave 37 h). **Launched 2026-12-10 from commit 26910ed, i.e. still in the plain sorted order:** two
workers hold both seeds of every 7400 s run, so expect the last runs after about 37 h (26 h if the low-phi runs are
cheaper); the other four workers finish after 21-26 h. The results do not depend on the order. Do not pull the
snake order onto the remote PC while L1 runs: a restarted worker would get different shares than the running ones.
Launch on the remote PC (both GPUs):
`setsid nohup ./run_queue.sh L1 3 0,1 > /dev/null 2>&1 &`. Trajectories of the T 7400 s runs are about 270 MB each.

Readings, written before the runs (circular-pol reference: the large-box map at the same loop radius):

| Points | Result | Reading |
|---|---|---|
| d5, d2 at phi 0.1-0.3 (4.7, 7.4 um: head-on pairs in the circular map) | P (stopped >= 0.25, head-on >= 0.3) for both seeds | Head-on pairs carry over to linear pol |
| | F, stopped well below the circular value at the same R | The turning that changes around the loop unlocks the pairs: pairs need a constant turning rate |
| d6 at phi 0.5 | E_contact about 1.3 (b14: 1.32) | Borderline as in b14; read with both seeds |
| d6 at phi 0.6 | D (circular 12.5-15 um at phi 0.6: D, finite domains in b13) | Dense phase reached by a fitted design |
| d5, d2, d6 at phi <= 0.4 | F | Expected (circular: F at these radii) |
| d1 (locked, Lambda 0.06) | lane order well above `lane_rand` | Lanes: a state of the locked end, not in the circular map |
| | stopped >= 0.25 and head-on >= 0.3 | Head-on arrest as the parked b2 runs at Lambda = 1 (not expected at Lambda 0.06) |
| | E_contact >= 1.3, largest cluster growing | Clusters as b2 at weak locking (Lambda 0.02: largest cluster 59 % at phi 0.4) |
| any | E_contact rises by more than 20 % from the third to the fourth quarter | Still changing at this path length: mark it, longer run before the figure |
| any | Seeds disagree on the state | Borderline: third seed |

Analysis: `validity_checks/L1.py` along the lines of `b14.py` (structure summary, two-peak test, polar / nematic /
lane order, anisotropy, quarter drift), with the large-box circular map at the same loop radius as reference.

**Result (2026-12-11, details in `COLLECTIVE_FINDINGS.md`, "L1"):** all 48 runs complete, and the seeds agree except
d1 at phi 0.3 and 0.6. The E_contact cut 1.3 does not carry over: d5 (uniform) is "D" at every phi, d1 (dense domains
and an empty gas from phi 0.4) is "F". Head-on pairs carry over at 7.4 um (d2, phi 0.1-0.3) but not at 4.7 um (d5), and
the stalled pairs sit at one angle set by the design (a property of each isolated pair, not collective order). The largest cluster follows the circular map
by loop radius. d6 is dense at phi 0.6, with phi 0.5 on the cut. d1 has no lanes and no head-on arrest, and is
still coarsening at 900 s. Open before the figure: the state rule for linear pol, longer d1 runs at phi 0.3-0.6, and
a third d1 seed at phi 0.3 and 0.6.

### Rules for the diagram

* Style: one diagram with one symbol per simulated point, shaded regions, lines and snapshots
  (`squares_phase_diagram.py`). Since 2026-12-11 two versions: `squares_phase_diagram_clean` for the article
  (state symbols, dense squares by kind from the 16x tests, colour, lines, region labels, four snapshots; the
  definitions go into the caption) and `squares_phase_diagram` as the working version (also borderline rings,
  3000 s markers, 16x diamonds and the definitions panel). In the clean version, dense points at phi 0.5-0.6 not
  tested in 16x take the side of the dashed line; dense points below phi 0.5 are shown as not split. `squares_map.py` is the supporting figure and
  `states_explained.py` shows how the states are measured.
* **Since 2026-12-11 the states are P head-on pairs, S phase separated (two densities, dip <= 0.5 in the last sixth
  of the run) and F fluid (`squares_map.classify_phase`), with clustering as colour only (z). This needs runs of one
  length long enough for the dip to settle (>= 3000 s at circular speed): the circular map is to be redone as the
  C series at the L1 protocol; the linear-pol diagram is `lin_state_diagram.py`.** Before:
* Three states only (since 2026-12-07: head-on pairs, dense phase, fluid; before: head-on pairs, clustered,
  even). The definitions are in `COLLECTIVE_FINDINGS.md`. S(k->0) and rho_disp >= 1 are not used any more.
  The colour of the diagram is E_contact on a log scale of 0.4-6 (`squares_phase_diagram.E_NORM`), shared by the
  circular and the linear-pol diagram, so the D line is the 1.3 contour of the colour (L_c until 2026-12-11).
  How clustered the fluid is has no line.
* The `design_ga` values are excluded. The turning radius may be varied, the alignment strength is not a
  real knob. The origin of every force is recorded in `metadata.json`.
* `results/` is not in git. Copy the figures and tables to `figures/state_diagrams/` after each new version
  of the diagram. The run data need their own backup.

## History: status of 2026-11-17

Status 2026-11-17: Batch 1 (base grid) running. Queued after it, in this order and detached
(`results/collective_b1/queue.log`): `--grid rt` (finer R_T), `--grid lin` (Batch 2a/2b),
`--grid rot` (Batch 2c), `--grid tri` (triangles), then `analysis.py` on both folders.
Answers from the experiment side are in section 7, first results in section 8.

## 1. What our particles look like as active matter

Numbers from the code defaults (`trajectory.DEFAULT_RESISTANCE_BODY`, kT at 300 K)
and the fitted designs in `results/*/metadata.json` (power = 3, i.e. 30 uW):

| Quantity | Value | Consequence |
|---|---|---|
| Rotational diffusion D_r = kT/gamma_r | 5e-4 1/s, tau_r ~ 1900 s | Thermal noise barely turns the particles |
| Persistence length v/D_r | 2-15 mm | Far larger than the 200 um light field and the sim box |
| Translational diffusion D_t | 0.009 um^2/s | Negligible next to v ~ 1-8 um/s |
| Collision torque ~ F * l/2 | ~6e-18 N m | Much larger than the linear-pol restoring torque of design 1 (~4e-19 N m) |

So the system is **effectively noise-free (Pe -> infinity)**. Collisions are the only
thing that randomizes orientations. That matters a lot: the relevant literature is the
zero-noise / athermal regime, where absorbing states and hyperuniformity appear.

### The torque under linear polarization fixes the motion type

Every fitted torque `A cos^2 a + B sin^2 a + C sin a cos a` (a = phi_pol - theta) can be
written as

    tau(a) = tau0 + tau2 * cos(2a - delta),   tau0 = (A+B)/2,   tau2 = sqrt(((A-B)/2)^2 + (C/2)^2)

The single number **kappa = |tau0| / tau2** decides the motion type (an Adler / phase-locking transition):

* kappa < 1: the orientation locks. The particle drives straight (design 1).
* kappa > 1: the particle keeps rotating at a non-uniform rate, giving circles or ellipses under linear pol (panels a, d).
* tau2 = 0: uniform rotation, the same as circular polarization.

> **Excluded (2026-11-18):** the d4_ga values are not real or tested and must not be used. They stay listed here only as a record.

| Design (30 uW) | tau0 [pN nm] | tau2 [pN nm] | kappa | Type under linear pol |
|---|---:|---:|---:|---|
| d1_res60 | 0 | 367 | 0.00 | locked, straight |
| d4_ga_res72 | -1507 | 1879 | 0.80 | locked, close to threshold |
| d2_res60 | -2905 | 1597 | 1.82 | rotating, non-uniform |
| d4_res60 | 2620 | 1364 | 1.92 | rotating, non-uniform |
| d3_res60 | -7966 | 0 | inf | pure spinner (no force) |

**Key point for linear pol:** the drive repeats every pi in the angle, because linear
polarization is unchanged by a 180 degree rotation. Every locked design therefore has
**two stable headings, 180 degrees apart**, and a random start splits the particles into
two counter-propagating populations. That is the textbook setup for **lane formation
and jamming** (oppositely driven mixtures). Euglena in linearly polarized light show the
same nematic, zero-mean-velocity state (Yang et al., PRL 126, 058001, 2021).

A second dimensionless number for locked designs is the alignment strength
**Lambda = tau2 / (F l/2)**, the restoring torque relative to the collision torque.
Design 1 gives about 0.02 (collisions win easily), d2 about 0.16 and d4_ga about 0.7.

## 2. Which collective effects to expect (literature)

| Drive class | Expected effects | References |
|---|---|---|
| Circle swimmers (circular pol, or kappa > 1) | Zero noise: absorbing-active transition. At low phi / small R_T every particle finds its own collision-free circle (absorbing state); above it, a strongly hyperuniform active fluid. Chirality suppresses MIPS or breaks it into dynamic clusters. With alignment: rotating, phase-synchronized micro-flocks of size ~ R_T. | Lei, Ciamarra, Ni, Sci. Adv. 2019; Ma & Ni, JCP 2022; Bickmann et al., JCP 2022; Liebchen & Levis, PRL 2017; Levis & Liebchen, JPCM 2018 |
| Straight movers, field-locked (kappa < 1) | Two counter-streaming populations: lanes, jammed head-on clusters, oscillating or turbulence-like states | Ikeda, Wada, Hayakawa (arXiv 1206.4473); Yu & Jack (arXiv 2305.05990); Reichhardt, Soft Matter 2018 |
| Unaligned straight movers (reference) | MIPS. Squares and apex-first triangles cluster more than disks; squares show cluster break-up and re-forming oscillations. | Prymidis et al., Soft Matter 2016; Ilse, Holm, de Graaf, JCP 2016; Moran et al., Soft Matter 2022 |
| Spinners (d3) | Rotating crystals; cw/ccw mixtures demix | Nguyen, Klotsa, Engel, Glotzer, PRL 2014 |
| Any chiral class in a wall | Edge currents along the boundary, wall accumulation | arXiv 2603.18159 and refs therein |

I found **no published study of collective behaviour of metasurface metavehicles**
(Andren et al., Nat. Nanotech. 2021 covers single particles only), so this would be new.

Possible selling points:
1. **Shape as the alignment interaction.** Our contacts are frictionless, so disks never
   exchange torque. Any orientational coupling therefore comes from shape alone. If squares
   or triangles form rotating micro-flocks, that is the Liebchen-Levis phenomenology
   without an explicit alignment rule.
2. **One knob, kappa, set by metasurface design, switches** between the lane/jam physics
   (kappa < 1) and the chiral absorbing/hyperuniform physics (kappa > 1).

## 3. Particles to simulate

* **Shape:** squares as the main case, because the experimental particles are squares.
  Disks are the control: no torque transfer, and they let us check the code against the
  chiral-ABP literature. Triangles (tip first) come second.
* **Drives:** use clean synthetic drives in the dimensionless parameters, then plot the
  real designs as markers on the resulting diagrams:
  * Circle swimmer: `make_drive(F_body=(F, 0), tau)` with radius R_T = F gamma_r / (gamma_t tau).
    The images show R_T of about 5-20 um, so scan R_T/l = 0.5 ... 8 plus infinity.
  * Locked straight mover: `make_active_optical_drive(FX=[F,F,0], FY=0, TZ=[tau0+tau2, tau0-tau2, 0])`,
    which gives a constant propulsion and a pure (tau0, tau2) torque.
  * Spinners: later. Real spinner experiments are dominated by hydrodynamics, which the
    simulation does not include.
* **Speed:** F = 1.135 pN (v = 2.4 um/s, the `run.py` default) and dt = 0.4 ms. Because
  Pe is effectively infinite, v only sets the time unit; the dimensionless parameters
  carry the physics.

## 4. Boundaries: periodic -> wall -> light field

1. **Periodic first.** A phase diagram describes bulk states, and with mm-scale
   persistence a wall dominates everything: straight movers just pile up against it.
   Periodic boundaries give the clean (phi, R_T) and (phi, kappa, Lambda) diagrams.
2. **Hard circular wall second** (`make_circular_wall`, already in place). Run the
   interesting states at the experimental size R = 200 um, with the same N as the periodic runs. This shows
   which states survive confinement and which new ones appear (edge currents, wall
   crescents). A wall is also something the experiment could build (microwell, SU-8).
3. **Light field last**, as an "experiment twin" for 2-3 selected states. This needs a
   small code change: multiply the drive in `drive_fn(body, light)` by a profile
   I(|r - c|) (top hat or Gaussian, ~200 um). Particles that leave the beam stop for good
   (D_t is tiny). Straight movers will therefore drain to the beam edge in about 80 s,
   while circle swimmers with 2 R_T << 200 um stay inside. **For the experiment as it
   stands, the chiral designs are the realistic route to collective effects;** straight
   movers need a wall.

## 5. Observables (new `analysis.py`)

* Polar order P = |<e^{i theta}>| and nematic order S = |<e^{2i theta}>|; local polar order in a radius of ~R_T (micro-flocks)
* Contact-cluster size distribution and largest-cluster fraction (MIPS / jamming)
* Fraction of particles in contact ("active" fraction): the order parameter of the absorbing transition
* Structure factor S(k -> 0) and number variance vs window size (hyperuniformity)
* Lane order parameter (fraction of particles whose neighbours in a strip along the drive move the same way) and mean speed / v0 (jamming)
* With a wall: radial density profile and azimuthal velocity v_phi(r) (edge current)
* Every phase point gets a non-interacting control run (`make_interaction(..., interacting=False)`), which separates collective effects from single-particle ones

## 5b. Rotating linear polarization: a knob the experiment already has

> **Excluded (2026-11-18):** ignore every d4_ga entry in this section. The rotating-polarization runs use a chosen alignment torque (Lambda = 1), not a fitted design. See `force_provenance` in each run's metadata.json.

Rotating the linear polarization at rate Omega changes the orientation dynamics to

    d(alpha)/dt = Omega - tau(alpha)/gamma_r,     alpha = phi_pol(t) - theta

so the effective Adler ratio becomes **kappa_eff = |tau0 - gamma_r Omega| / tau2**. Any design with
tau2 != 0 is **entrained** (it rotates with the polarization) when

    (tau0 - tau2)/gamma_r  <  Omega  <  (tau0 + tau2)/gamma_r

An entrained particle drives a circle of radius ~ v/|Omega|, and **all particles turn in phase**
(two populations, pi apart). Circular pol gives circles with *random* phases instead. Comparing
the two (same R_T, phase-locked vs phase-random) is a clean experiment, and it scans kappa
continuously without fabricating new designs.

| Design | Entrainment window Omega [rad/s] | Circle radius range [um] |
|---|---|---|
| d1_res60 | -0.046 ... 0.046 | >= 173 (about the field size) |
| d4_ga_res72 | -0.42 ... 0.046 | 2.8 ... 25 (and larger towards Omega = 0) |
| d2_res60 | -0.56 ... -0.16 | 7 ... 25 |
| d4_res60 | 0.16 ... 0.50 | 2 ... 7 |

(speeds are rough: the locked heading alpha* sets the actual force.) Design 1 is too weakly
locked to make circles that fit in the field. **d4_ga is the most flexible design**: it goes
from straight lines to entrained circles of any radius, all with the same particle.

Simulation needs one small addition: the polarization angle as a time series. Plan: the
`light` input carries rows (intensity, phi_pol), updated every sample (1 s). The phase step
per sample, Omega * 1 s <= 0.5 rad at the fastest, is small next to the locking time. The
rate should be kept below ~0.2 rad/s, or the sample interval shortened.

## 6. First runs

Geometry: **R_eq = 200 um** (the light-field radius). The periodic box has the same area
(L = 354 um), so a given phi has the same N in all three geometries:
phi 0.1 / 0.25 / 0.4 / 0.6 -> N = 126 / 314 / 503 / 754.
T = 1500 s, sample every 1 s, dt = 0.4 ms, one seed, float32 on the GPU.

**Batch 1: chirality x density (circular pol), the main diagram -- launched**
* shape: square, disk
* phi: 0.1, 0.25, 0.4, 0.6
* R_T: 5, 20, 80 um, infinity
* 32 runs; results in `results/collective_b1/`

**Batch 2: linear pol, squares**
* 2a, static polarization, locked: kappa = 0, Lambda in {0.02, 0.2, 1}, phi in {0.1, 0.25, 0.4, 0.6}: 12 runs
* 2b, crossing the Adler threshold: phi = 0.25, Lambda = 0.2, kappa in {0.5, 0.8, 0.95, 1.2, 1.5, 2}: 6 runs
* 2c, rotating polarization with d4_ga: Omega inside the entrainment window (R ~ 5, 20, 80 um) at phi 0.25 / 0.4,
  directly compared with Batch 1 squares at the same R_T (phase-locked vs phase-random)

**Then:** refine the grid near the boundaries we find; add 3 seeds there; add triangles;
move 3-4 representative states to the wall (Batch 3) and the light field (Batch 4).

## 7. Answers from the experiment side (2026-11-17)

1. The light field has a radius of about 200 um. That is the geometry used above, giving about 500 particles at phi = 0.4. The beam profile (top hat or Gaussian) is still open; it only matters for Batch 4.
2. As many particles as fit, so high phi (0.6 and above) is reachable.
3. Rotational noise and particle-to-particle spread are unknown for now. Later: one robustness
   batch with extra rotational noise and a ~10% spread in F and tau (needs per-particle drive arrays).
4. A wall is possible in principle but has not been built. **Polarization can be rotated easily**, see 5b.
5. The force fits are for squares only. Disks and triangles therefore get the square's drive,
   which is a model assumption.
6. No hydrodynamics, friction or optical cross-talk: accepted for this model.

## 9. Next: turning-radius state diagram of squares (proposed 2026-11-18)

> **Outdated (2026-12-02):** kept as history. Stage B is done (b4), stage C is partly done (b5), and
> stage D is done in b5-b7 and continued in b9. Section 0 is the current plan.

Goal: a state diagram of area fraction against turning radius for squares under circular
polarization, because the turning radius can be set through the metasurface. Alignment-torque
results are parked in `COLLECTIVE_FINDINGS.md`.

Status 2026-11-18: stage A is finished (`results/collective_b3`). Stage B (chosen force of
1.135 pN) finished the same day: 36 runs in `results/collective_b4` (`sweep_collective.py --grid
radius_map`, 3 workers, 5.1 h). Stages A2, C and D have not been launched. Section 10 replaces
the order of the remaining stages.

Stage B covers radii beyond the fitted designs. The propelling designs have R_T = 3.4-11.4 um and
|tau| = 1708-4175 pN nm. In stage B, R_T = 5-10 um needs tau = 1932-3864 pN nm, inside that range.
R_T = 12.5-80 um needs 1546-241 pN nm, so those columns are an extrapolation.

| Stage | Runs | Purpose | Estimated GPU time |
|---|---:|---|---:|
| A. Fitted designs | 8 | d1 and d2 with their own circular-polarization force and torque at phi = 0.10, 0.25, 0.40, 0.60. Compare with the reference-force runs at a similar radius | 1.5 h |
| A2. Fitted designs, linear polarization | 16 | d1, d2, d5 and d6 with their fitted angle-dependent force and torque at phi = 0.10, 0.25, 0.40, 0.60. No chosen torque is involved | 3 h |
| B. Complete the grid | 36 | R_T = 5, 7.5, 10, 12.5, 15, 20, 40, 80 um and phi = 0.10, 0.175, 0.25, 0.325, 0.40, 0.50, 0.60 (56 conditions, 20 exist) | 6.6 h |
| C. Repeat seeds | about 40 | Two more seeds for about 20 conditions near state boundaries | 7 h |
| D. System size | about 4 | Box with 4 times the area at representative conditions | to be measured |

Stage A decides whether stage B may use the reference force. Fitted inputs at 30 uW, from
`results/20260630-*_circular_30uW/metadata.json`:

| Design | Fx [pN] | Fy [pN] | tau [pN nm] | R_T [um] |
|---|---:|---:|---:|---:|
| d1 | 2.518 | 0.132 | -3779 | 11.4 |
| d2 | 1.255 | 0.206 | -4175 | 5.2 |

Motion of the fitted designs under static linear polarization at 30 uW, from the fitted
coefficients and confirmed with `results/publication_trajectories` (rotation period within 6 %):

| Design | Motion | Rotation period [s] | Effective radius [um] | Speed range [um/s] | Heading order S |
|---|---|---:|---:|---|---:|
| d1 | straight line | none | none | 7.9 | locked |
| d2 | closed loop | 20.7 | 7.4 | 1.2-4.1 | 0.30 |
| d5 | closed loop | 30.1 | 4.7 | 0.5-2.0 | 0.34 |
| d6 | closed loop | 25.3 | 14.1 | 2.0-6.1 | 0.28 |

Effective radius = loop length / 2 pi. These particles turn at a non-uniform rate and share a
preferred heading (S > 0), so they need their own runs and cannot be read off the
circular-polarization diagram.

## 10. Plan for a theory paper (proposed 2026-11-19)

> **Outdated (2026-12-02):** the order of work is now in section 0. Phase 1 was run as b5. Phase 2 (walls)
> belongs to the experiment track. Phase 3 (shapes) is on hold. The state names used here (arrest,
> giant cluster) are the old ones.

Working title: *Shape and turning radius set the collective states of light-driven metasurface
particles.* Each claim below needs its own evidence. GPU times assume 3 workers and about 8.5 min
per run at the current box size (stage B average). Larger systems are slower by an amount not
measured yet.

| Claim | Status |
|---|---|
| C1. The turning radius, set by the metasurface, switches squares between an even fluid, head-on arrest and clusters. The switch lies near R_T = 10 um, about one particle size. d1 and d2 sit on opposite sides | One seed per point (56 runs + 8 fitted) |
| C2. The particle shape decides which states exist: arrest needs flat faces (no disk run arrests), disks form heading-sorted patches, triangles cluster most | 40 runs, sparse grid, square force assumed |
| C3. Confinement: how large a wall must be before the bulk states appear, and how R_T controls piling up at the wall | Not simulated |
| C4 (optional). Polarization control with the fitted designs: linear polarization (d1 straight, d2, d5, d6 looping) and rotating polarization | Only with a chosen alignment torque so far (parked) |

**Phase 1: make C1 solid (needed for any paper).**
* Two more seeds for the 14 borderline points of the squares map: 28 runs, about 4 h.
* System size: 4 times the area at one point per state (uniform, arrest, clusters, giant
  cluster): 4 runs, time to be measured.
* Analysis without new runs: largest cluster and stopped fraction against R_T at fixed phi;
  the switch radius compared with the ratio of turning torque to contact torque; arrest from the
  head-on pair statistics.
* Decision point: the switch near 10 um and the arrest region must survive the extra seeds and
  the larger box.

**Phase 2: walls (C3), squares only.**
* Circular hard wall of radius R_w = 50, 100, 200 and 400 um. R_w = 200 um has the same particle
  number as the periodic map, so the two compare directly.
* R_T = 5, 10, 20 um and no torque (straight motion), phi = 0.25 and 0.40: 32 runs. The 400 um
  runs have 4 times the particles, so this phase may take 6-10 h (not measured).
* Measure the fraction of particles at the wall, the state away from the wall compared with the
  periodic map, and the R_w / R_T at which they agree.
* Needs: a wall option in `sweep_collective.py` (the wall exists in `spheropolygon` and
  `run.py`).
* Experimentally the field is a light spot without a wall: particles that leave it stop. The
  drive cannot vary in space yet (`swarm.py`), so a light-spot boundary needs new code.

**Phase 3: shapes (C2).**
* Fill disks and triangles to the same grid as the squares map at phi = 0.10, 0.25, 0.40,
  0.60 and R_T = 5-80 um: 12 disk runs and 20 triangle runs, about 4.5 h.
* Without fitted forces for these shapes, the runs keep the square's force and torque. This
  isolates the effect of the contact geometry, and must be stated as such.
* Seeds for borderline points afterwards.

**Phase 4 (optional, or a second paper): polarization with fitted designs (C4).**
* Linear polarization: d1, d2, d5, d6 at 4 phi (16 runs). Rotating polarization at the
  locking rate: d2, d5, d6 at 4 phi (12 runs). About 4 h.
* Their fitted alignment strengths (Lambda about 0.1-0.4) are weaker than the Lambda = 1 of
  the parked runs, so the synchronized circling may or may not survive.

**Order and reasons.** Phase 1 first, because every other claim builds on the squares map.
Phase 2 next: it uses only the fitted square forces and answers what an experiment in a finite
field would show. Phase 3 needs a decision on the forces of other shapes. Phase 4 adds a second
control parameter, so it is kept separate.

**Known limits to state in the paper.** Dry model (no hydrodynamics, no surface friction, no
optical coupling between particles), one force value for the radius map, and drag coefficients
taken from the code.

## Sources

* Lei, Ciamarra, Ni, Sci. Adv. 5, eaau7423 (2019): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6357732/
* Ma & Ni, JCP 156, 021102 (2022): https://arxiv.org/pdf/2104.11657
* Bickmann et al., JCP 156, 194904 (2022): https://arxiv.org/abs/2010.05262v1
* Liebchen & Levis, PRL 119, 058002 (2017): https://arxiv.org/pdf/1701.00091
* Levis & Liebchen, JPCM (2018): https://arxiv.org/pdf/1710.05824
* Ikeda, Wada, Hayakawa: https://arxiv.org/pdf/1206.4473
* Yu & Jack: https://arxiv.org/abs/2305.05990v2
* Reichhardt, Soft Matter 14, 490 (2018): https://cnls.lanl.gov/~olson/Papers/granularlaning.html
* Ilse, Holm, de Graaf (triangles): https://arxiv.org/pdf/1606.00223
* Prymidis et al. (squares), Soft Matter 2016: https://pubs.rsc.org/en/content/articlehtml/2016/sm/c6sm00347h
* Moran et al. (polygons), Soft Matter 2022: https://pubs.rsc.org/en/content/getauthorversionpdf/D0SM00913J
* Nguyen, Klotsa, Engel, Glotzer, PRL 2014: https://www.arxiv.org/abs/1308.2219
* Edge currents in chiral active liquids: https://arxiv.org/html/2603.18159v1
* Andren et al., Nat. Nanotech. 2021: https://research.chalmers.se/en/publication/525221
* Euglena in polarized light, PRL 126, 058001 (2021): https://ar5iv.labs.arxiv.org/html/2102.03543

## 8. First results: squares, circular pol (Batch 1, 2026-11-17)

Second-half averages, periodic, R_eq = 200 um, one seed.

* **The circle radius switches squares between two states.** At R_T = 5 um the density is
  more uniform than random (S(k->0) ~ 0.3, variance/mean ~ 0.35-0.4 for phi >= 0.25), with no
  large clusters below phi = 0.6. At R_T >= 20 um the squares cluster strongly at every phi,
  even 0.1. The largest cluster swings back and forth (break-up and re-forming, as reported for
  active squares) and the speed drops to 0.3-0.5 v0. R_T = 20 um, 80 um and straight look
  almost the same, so the switch lies between 5 and 20 um. That is the range of the measured
  circular-pol circles.
* **Contacts block rotation.** Isolated squares turn at exactly the set rate; squares in
  contact turn ~3.5x slower (R_T = 20 um, phi = 0.1: omega 0.034 vs 0.121 rad/s). Flat faces
  pressed together resist rotation, so a stuck square cannot turn its way out of a cluster.
  Likely mechanism of the switch: the chiral torque tau = F gamma_r/(gamma_t R_T) has to compete
  with the contact torque ~ F l/2. Their ratio, 2 gamma_r/(gamma_t R_T l) ~ 3.4 um / R_T, is
  0.68 at R_T = 5 um and 0.17 at 20 um. The `rt` grid tests this.
* **Shape-induced alignment.** Touching squares lock face to face (<cos 4 dtheta> ~ 0.75), and for
  R_T >= 20 um 22-31% of touching pairs head the same way within 15 deg (8% random). Global
  polar order stays < 0.1. Disks keep their initial polar order exactly (0.123), as expected
  for frictionless disks.
* **Open:** whether aligned patches move or rotate together (micro-flocks); anti-aligned
  touching pairs at R_T = 5 um, phi = 0.25 (<cos dtheta> = -0.66), to be checked in the movie.
* **Assessment:** this is a genuine collective-state diagram but is close to known results
  (chirality suppresses MIPS). The stronger story is polarization as the switch: lanes
  (linear), uniform or clustering (circular), synchronized circling (rotating). Hence the
  lin/rot grids are queued before the triangles.
