"""Overview of all collective runs, rebuilt from each run's metadata.json.

Writes results/collective_index.csv (one row per run: batch, parameters, force origin,
which analyses are cached, and their key numbers) and prints

1. one line per batch: number of runs, what it was for, and its role now
2. the coverage of the squares map (circular polarization, chosen force): which box
   sizes and seeds exist at each (phi, R_T)

    python runs_index.py            # both, and the csv
    python runs_index.py --grid     # only the coverage grid

Add a line to BATCHES when a new batch starts.
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from runs import RESULTS_DIR

BATCHES = {  # folder: (what it was for, role now)
    "collective_b1": ("first grid: squares, disks, triangles; phi 0.1-0.6, R_T 5 um to inf",
                      "squares: part of the map; disks/triangles: shape comparison, conditional "
                      "(square force)"),
    "collective_b2": ("artificial alignment torque: static and rotating linear polarization",
                      "parked: hypothetical particles"),
    "collective_b3": ("fitted designs d1 and d2, circular polarization",
                      "check that the map transfers to real designs"),
    "collective_b4": ("rest of the squares phi x R_T map", "core of the map"),
    "collective_b5": ("seeds 1, 2 at 14 borderline points; 4 points in a 4x box",
                      "error bars, first box-size check"),
    "collective_b6": ("4x and 16x boxes across the phase boundary",
                      "box-size test: finite clusters vs phase separation"),
    "collective_b7": ("straight control and 16x boxes at phi 0.4-0.5; phi 0.45 in 4x; "
                      "6000 s runs at low phi (remote PC)",
                      "finite clusters vs phase separation; is low-phi arrest stationary"),
}
RT_COLUMNS = [5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 40.0, 80.0, np.inf]


def _rt_um(meta):
    rt = meta.get("R_T_m")
    if rt is None or not np.isfinite(rt):
        return np.inf if meta.get("drive_kind") in (None, "circle") else np.nan
    return round(float(rt) * 1e6, 2)


def _json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def build_index():
    rows = []
    for meta_file in sorted(RESULTS_DIR.glob("collective_b*/*/metadata.json")):
        d = meta_file.parent
        m = json.loads(meta_file.read_text())
        prov = m.get("force_provenance", {})
        a, s = _json(d / "analysis.json"), _json(d / "structure.json")
        rows.append({
            "batch": d.parent.name, "run": d.name, "kind": m["kind"],
            "drive": m.get("drive_kind") or "circle", "design": m.get("design"),
            "phi": m.get("phi"), "R_T_um": _rt_um(m), "Lambda": m.get("Lambda"),
            "kappa": m.get("kappa"), "seed": m.get("seed", 0),
            "area_factor": m.get("area_factor", 1), "N": m.get("n_particles"),
            "T_s": m.get("n_samples", 0) * m.get("T_sample_s", 1.0),
            "real_design": prov.get("real_design_used"),
            "analysed": bool(a), "structure": bool(s),
            "cl_max": a.get("cl_max"), "S_k0": a.get("S_k0"), "omega_ratio": a.get("omega_ratio"),
            "cl1": s.get("cl1"), "cl1_cl2": s.get("cl1_cl2"), "n_big": s.get("n_big"),
            "ell_peak": s.get("ell_peak"), "path": str(d.relative_to(RESULTS_DIR.parent)),
        })
    return pd.DataFrame(rows)


def print_batches(t):
    print(f"{len(t)} collective runs\n")
    for batch, g in t.groupby("batch"):
        what, role = BATCHES.get(batch, ("?", "add this batch to BATCHES in runs_index.py"))
        kinds = ", ".join(f"{n} {k}" for (k, n) in Counter(zip(g["kind"], g["drive"])).items()
                          for k in [f"{k[0]}/{k[1]}"])
        print(f"{batch}  {len(g):3d} runs  ({kinds})")
        print(f"    for:  {what}")
        print(f"    now:  {role}")
        print(f"    analysed {g['analysed'].sum()}/{len(g)}, structure {g['structure'].sum()}/{len(g)}")
    print()


def print_grid(t):
    sq = t[(t["kind"] == "square") & (t["drive"] == "circle") & t["design"].isna()]
    cells = defaultdict(list)
    for _, r in sq.iterrows():
        tag = ("" if r["area_factor"] == 1 else f"A{r['area_factor']:g}") \
            + ("" if r["seed"] == 0 else f"s{r['seed']}")
        cells[(r["phi"], r["R_T_um"])].append(tag or "1")
    print(f"Squares, circular polarization, chosen force: {len(sq)} runs")
    print("1 = normal box, seed 0;  s1, s2 = extra seeds;  A4, A16 = box with 4x / 16x the area\n")
    w = 15
    print("phi \\ R_T".ljust(10) + "".join((f"{x:g}" if np.isfinite(x) else "inf").rjust(w)
                                        for x in RT_COLUMNS))
    for phi in sorted(sq["phi"].unique()):
        line = f"{phi:<10g}"
        for rt in RT_COLUMNS:
            tags = sorted(cells.get((phi, rt), []), key=lambda s: (len(s), s))
            line += (",".join(tags) or "-").rjust(w)
        print(line)
    other = sq[~sq["R_T_um"].isin(RT_COLUMNS)]
    if len(other):
        print("\nnot in the grid columns:", ", ".join(other["run"]))


if __name__ == "__main__":
    table = build_index()
    if "--grid" not in sys.argv:
        table.to_csv(RESULTS_DIR / "collective_index.csv", index=False)
        print_batches(table)
    print_grid(table)
    if "--grid" not in sys.argv:
        print(f"\nwrote {RESULTS_DIR / 'collective_index.csv'}")
