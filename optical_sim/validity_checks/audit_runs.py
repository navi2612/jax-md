"""Read-only audit of the square / circular-polarization runs in collective_b1."""
import os, sys, json
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import analysis as A, spheropolygon as S
from state_diagrams import classify
from runs import load_run

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES / "validity_check"


def window_state(X, TH, box, core, r, v0, base, f0, f1, ts, tsel):
    d = np.diff(X[f0:f1], axis=0); d -= box * np.round(d / box)
    sp = np.linalg.norm(d, axis=-1) / v0
    n = len(sp) // 20
    stopped = float((sp[:n * 20].reshape(n, 20, -1).mean(1) < 0.25).mean())
    face, tot = 0, 0
    for f in range(f0, f1, 10):
        p = A.contacts(X[f], TH[f], box, core, r, 0.02e-6)
        if len(p) == 0: continue
        i, j = p.T
        u = X[f][j] - X[f][i]; u -= box * np.round(u / box); u /= np.linalg.norm(u, axis=1, keepdims=True)
        ei = np.c_[np.cos(TH[f][i]), np.sin(TH[f][i])]; ej = np.c_[np.cos(TH[f][j]), np.sin(TH[f][j])]
        face += int((((ei * u).sum(1) > .8) & ((ej * u).sum(1) < -.8)).sum()); tot += len(p)
    rec = dict(base, stopped=stopped, head_on=face / max(tot, 1))
    for k in ["cl_max", "rho_disp", "S_k0", "P_loc", "P_loc_rand"]:
        rec[k] = float(ts[k][tsel].mean())
    return rec


def audit(row):
    d = RES / row["batch"] / row["run"]
    run = load_run(d); m = run["meta"]
    X, TH, box = np.asarray(run["centers"]), np.asarray(run["angles"]), float(run["box"])
    ts = np.load(d / "analysis_timeseries.npz")
    core, r = S.core_of("square"); v0 = float(m["F_N"]) / float(m["resistance_body"][0][0])
    T = len(X); t = ts["t"]
    base = {"drive_kind": "circle"}
    out = {"phi": row["phi"], "R_T": row["R_T_um"], "state": row["state"], "borderline": row["borderline"],
           "overflow": m.get("neighbor_buffer_overflow"), "extra_cap": m.get("neighbor_extra_capacity"),
           "theta_max": float(np.abs(TH).max())}
    # state in independent time windows
    edges = [int(T * q) for q in (0.5, 0.625, 0.75, 0.875, 1.0)]
    states = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (t >= a) & (t < b)
        states.append(classify(window_state(X, TH, box, core, r, v0, base, a, b, ts, sel)))
    out["window_states"] = "".join(states)
    # block means of the second half (5 blocks): spread between blocks
    late = t >= 0.5 * T
    for k in ["cl_max", "S_k0", "rho_disp"]:
        bl = [b.mean() for b in np.array_split(ts[k][late], 5)]
        out[k] = float(np.mean(bl)); out[k + "_sem"] = float(np.std(bl, ddof=1) / np.sqrt(5))
    out["S_k0_frame0"] = A.structure_factor_low_k(X[0], box, 2 * np.pi / (4 * S.SIDE))
    # turning rate and speed of untouched particles, early vs late
    if np.isfinite(row["R_T_um"]):
        wset = v0 / (row["R_T_um"] * 1e-6)
        for name, (a, b) in {"early": (20, 220), "late": (T - 201, T - 1)}.items():
            dth, sp = [], []
            for f in range(a, b):
                p0 = A.contacts(X[f], TH[f], box, core, r, 0.5e-6)
                p1 = A.contacts(X[f + 1], TH[f + 1], box, core, r, 0.5e-6)
                free = np.ones(X.shape[1], bool)
                for p in (p0, p1):
                    if len(p): free[p.ravel()] = False
                w = (TH[f + 1] - TH[f] + np.pi) % (2 * np.pi) - np.pi
                dd = X[f + 1] - X[f]; dd -= box * np.round(dd / box)
                dth.append(w[free]); sp.append(np.linalg.norm(dd[free], axis=1))
            dth = np.concatenate(dth); sp = np.concatenate(sp)
            out[f"free_omega_{name}"] = float(dth.mean() / wset) if len(dth) else np.nan
            out[f"free_n_{name}"] = int(len(dth))
            arc = 2 * np.sin(wset / 2) / wset          # chord of a 1 s arc
            out[f"free_speed_{name}"] = float(sp.mean() / (v0 * arc)) if len(sp) else np.nan
    return out


if __name__ == "__main__":
    t = pd.read_csv(RES / "state_diagrams/state_table.csv")
    t = t[(t.drive_kind == "circle") & (t.kind == "square")].copy()
    t["R_T_um"] = t["R_T_um"].astype(float).round(3)
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(audit, t.to_dict("records")))
    r = pd.DataFrame(rows).sort_values(["phi", "R_T"])
    r.to_csv(OUT / "audit_runs.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 50, "display.max_rows", 100)
    print(r.round(3).to_string(index=False))
    # all collective runs: buffer overflow flags
    bad = []
    for b in ["collective_b1", "collective_b2"]:
        for p in (RES / b).glob("*/metadata.json"):
            if json.loads(p.read_text()).get("neighbor_buffer_overflow"):
                bad.append(p.parent.name)
    print("runs with neighbor overflow:", bad)
