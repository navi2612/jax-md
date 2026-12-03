# Copies of the state diagram that are kept in git

`results/` is not in git. This folder holds copies of the current figures and tables from
`results/state_diagrams/`. Copied on 2026-12-03, made on 2026-12-02 (`state_table.csv` and
`phase1_seeds.csv` on 2026-11-19). 1x box, runs b1-b5 and the larger boxes of b6 and b7 in `squares_map`.
**b8 and b9 are not included.** Copy again after each new version of the diagram.

| File | Made by |
|---|---|
| `squares_phase_diagram.png`, `.pdf` (main figure) | `squares_phase_diagram.py` |
| `squares_map.png`, `.pdf`, `squares_map_table.csv` (supporting figure, values of the 56 points) | `squares_map.py` |
| `states_explained.png` | `states_explained.py` |
| `state_table.csv` (seed 0 and the d1/d2 runs) | `state_diagrams.py` |
| `phase1_seeds.csv` (seeds 1 and 2, 4x box) | `continuous_map_draft.py --measure` |

To redraw without these tables in `results/state_diagrams/`, copy `state_table.csv` and
`phase1_seeds.csv` back there. The snapshots also need the runs of b1 and b4.
