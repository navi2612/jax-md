# Copies of the state diagram that are kept in git

`results/` is not in git. This folder holds copies of the current figures and tables from
`results/state_diagrams/`. Copy again after each new version of the diagram.

**Main figure since 2026-12-04: larger boxes.** `squares_phase_diagram.png` is drawn from the runs in 16x the
light-field area for phi <= 0.25 and 4x above (b5, b6, b7 and b9; random start, 1500 s, seed 0): 77 points, the 56
grid points plus 21 next to the lines. The earlier 1x version (b1, b4, b5 seeds) is kept as
`squares_phase_diagram_1x.png`. b8 and b10 (slab starts, 3000 s) are not in the diagram.

| File | Made by | Date |
|---|---|---|
| `squares_phase_diagram.png`, `.pdf` (main figure, larger boxes) | `squares_phase_diagram.py` | 2026-12-04 |
| `squares_phase_diagram_1x.png`, `.pdf` (same, 1x box) | `squares_phase_diagram.py` | 2026-12-04 |
| `squares_large_box_table.csv` (values, state and borderline of the 77 points) | `squares_phase_diagram.py` | 2026-12-04 |
| `large_box_measures.csv` (stopped and head-on fraction of every larger-box run) | `squares_map.large_table` | 2026-12-04 |
| `squares_map.png`, `.pdf`, `squares_map_table.csv` (supporting figure, 1x box, values of the 56 points) | `squares_map.py` | 2026-12-02 |
| `states_explained.png` | `states_explained.py` | 2026-12-02 |
| `state_table.csv` (seed 0 and the d1/d2 runs, 1x box) | `state_diagrams.py` | 2026-11-19 |
| `phase1_seeds.csv` (seeds 1 and 2, 4x box) | `continuous_map_draft.py --measure` | 2026-11-19 |

The 1x figure differs slightly from the version of 2026-12-02 in its lines: the interpolation between points is
now linear on a triangulation (needed for points off the grid) instead of bilinear on the grid. Points and states
are the same.

To redraw without these tables in `results/state_diagrams/`, copy `state_table.csv`, `phase1_seeds.csv` and
`large_box_measures.csv` back there (without the last one, `squares_map.large_table` measures every run again,
which takes several minutes). The snapshots need the runs of b1 and b4 (1x) and of b5, b6 and b9 (main figure);
the values also need `summary.csv` of b5, b6, b7 and b9.
