"""Does the force and torque of the linear-pol designs scale with the filled part of the metasurface?

    python validity_checks/row_scaling.py

Three tests on field results that exist (2026-12-11), all at 30 uW:
  1. the two-parameter row model (``row_model.py``) fitted on three of d5, d2, d6, d1 and asked for the fourth;
  2. no free parameter: every dimer of d1 gives the same force and torque, and the filled part acts at its centre
     (rows from the top, row pitch 0.6 um), against the field results of d5, d2, d6;
  3. the same scaling of the force for three layouts outside the row family, which no model here has seen:
     design 7 (right 5 of 10 columns), design 8 (right 3 columns), design 9 (one quadrant).
Then both models side by side for the rows of L2, and how the loop radius reacts to a 3 % error of the torque.
  5. the check design: 14 rows (design 10 of the field simulations, ``metavehicle_design10_top14rows.gds``).
     Prints the prediction; once ``metavehicle_10x10_res60_design10_deg{0,45,90}`` are in the folder of the
     field results, also the field result and the reading that COLLECTIVE_PLAN.md fixed before the run. With
     ``metavehicle_10x10_res72_design10_deg45`` as well: the alignment coefficient of 14 rows at res 72 against
     the factor 1.52 that L2 takes over from design 1.
  6. resolution: the alignment torque (TZ_C, from the 45 deg run) of design 1 at res 60, 72 and 80, and what its
     converged value does to the loop of every row count.

Reads the stored fits (``results/publication_trajectories``) and the field results in
``~/meep_simulations/cluster_simulations/*/summary.json`` (10 uW; A = deg 0, B = deg 90, C = 2 deg 45 - A - B).
Result in COLLECTIVE_FINDINGS.md, "Row scaling of force and torque".
"""
import json, os, sys
import numpy as np
os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["OPTSIM_X64"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import row_model as R
B = os.path.join(os.environ.get("MEEP_RESULTS") or os.path.expanduser("~/meep_simulations/cluster_simulations"), "")
P = 3.0                                       # 30 uW
names = [f"{q}_{k}" for q in ("FX", "FY", "TZ") for k in "ABC"]

def meep(prefix):
    """A, B, C of FX, FY, TZ at 30 uW from the deg0 / deg45 / deg90 field results (C needs deg45)."""
    s = {a: json.load(open(f"{B}{prefix}_deg{a}/summary.json")) for a in (0, 45, 90) if os.path.exists(f"{B}{prefix}_deg{a}/summary.json")}
    out = []
    for k in ("Fx_pN", "Fy_pN", "Tauz_pNnm"):
        A, Bc = s[0][k], s[90][k]
        C = 2 * s[45][k] - A - Bc if 45 in s else np.nan
        out += [A, Bc, C]
    return np.array(out) * P

fit = {d: np.concatenate(R.fitted(d)) for d in R.DESIGN_ROWS}
# check of the convention: the stored fit of d5 against its three field results
print("d5 stored fit - from field results (must be ~0):", np.round(fit["d5"] - meep("metavehicle_10x10_res60_design5"), 4))

d1 = fit["d1"]
PITCH = 0.6e-6                                 # row pitch [m] (row_model docstring)
def superpose(frac, yc=0.0, xc=0.0):
    """Independent dimers: force = frac x d1; torque = frac x d1 + centroid of the filled part x force."""
    F = frac * d1
    tz = F[6:9] + (xc * F[3:6] - yc * F[0:3]) * 1e9      # pN m -> pN nm
    return np.r_[F[0:6], tz]

def derived(c):
    m = R.loop(c[0:3], c[3:6], c[6:9])
    if not m["loop"]:
        return dict(kappa=m["kappa"], R=np.inf, T=np.inf, v=float(np.hypot(c[0], c[3])) * 1e-12 / R.GAMMA_T * 1e6)
    return dict(kappa=m["kappa"], R=m["R_eff_m"] * 1e6, T=m["period_s"], v=m["v_mean_m_s"] * 1e6)

def line(tag, c):
    d = derived(c)
    return f"{tag:34s} FX_A {c[0]:6.3f} FX_B {c[1]:6.3f} TZ_A {c[6]:8.0f} TZ_B {c[7]:8.0f} TZ_C {c[8]:6.0f} | kappa {d['kappa']:5.2f} R {d['R']:6.2f} um period {d['T']:6.1f} s v {d['v']:5.2f} um/s"

print("\n== 1. Leave one design out of the two-parameter row model (fit on three, predict the fourth)")
for out in ("d5", "d2", "d6", "d1"):
    keep = [d for d in R.DESIGN_ROWS if d != out]
    f = np.array([R.DESIGN_ROWS[d] / 16 for d in keep]); C = np.array([fit[d] for d in keep])
    Pm, *_ = np.linalg.lstsq(np.c_[f, f * (1 - f)], C, rcond=None)
    fo = R.DESIGN_ROWS[out] / 16; pred = Pm[0] * fo + Pm[1] * fo * (1 - fo)
    print(line(f"{out} ({R.DESIGN_ROWS[out]} rows) field result", fit[out])); print(line("   predicted from the other three", pred))

print("\n== 2. No free parameter: independent dimers scaled from d1 alone (rows from the top, row pitch 0.6 um)")
for d, n in R.DESIGN_ROWS.items():
    if d == "d1": continue
    print(line(f"{d} ({n} rows) field result", fit[d])); print(line("   scaled from d1", superpose(n / 16, yc=(16 - n) / 2 * PITCH)))

print("\n== 3. Layouts outside the row family (never used by the row model), force scaled from d1 by the share of dimers")
for tag, prefix, frac in (("design7 right 5 of 10 columns", "metavehicle_10x10_res60_design7", 0.5), ("design8 right 3 of 10 columns", "metavehicle_10x10_res60_design8", 0.3), ("design9 quadrant", "metavehicle_10x10_res60_design9", 0.25)):
    m = meep(prefix); s = superpose(frac)
    print(f"{tag:30s} FX_A field {m[0]:6.3f} scaled {s[0]:6.3f} ({100 * (s[0] / m[0] - 1):+5.1f} %)   FX_B field {m[1]:6.3f} scaled {s[1]:6.3f} ({100 * (s[1] / m[1] - 1):+5.1f} %)   TZ_A field {m[6]:8.0f}  TZ_B field {m[7]:8.0f}  (FY_A {m[3]:6.3f} FY_B {m[4]:6.3f})")
# the quadrant: top 8 rows and right 5 columns -> yc as for 8 rows
m9 = meep("metavehicle_10x10_res60_design9"); s9 = superpose(0.25, yc=4 * PITCH)
print(f"design9 quadrant torque, taking it as top 8 rows x right 5 columns: TZ_A field {m9[6]:.0f}, scaled {s9[6]:.0f} (without the unknown column offset times FY)")

print("\n== 4. The rows asked for in L2: both models side by side")
a, b = R.fit()
for n in (6, 10, 11, 13, 14, 15):
    f = n / 16; two = a * f + b * f * (1 - f); one = superpose(f, yc=(16 - n) / 2 * PITCH)
    d2_, d1_ = derived(two), derived(one)
    print(f"{n:2d} rows: two-parameter model R {d2_['R']:6.1f} um, v {d2_['v']:4.2f}, kappa {d2_['kappa']:4.2f} | scaled from d1 alone R {d1_['R']:6.1f} um, v {d1_['v']:4.2f}, kappa {d1_['kappa']:4.2f}")
# sensitivity near locking: R against a 3 % change of the torque offset tau0 at 13-15 rows
for n in (13, 14, 15):
    f = n / 16; c = a * f + b * f * (1 - f)
    Rs = []
    for e in (-0.03, 0.03):
        cc = c.copy(); t0 = (cc[6] + cc[7]) / 2; cc[6] += e * t0; cc[7] += e * t0
        Rs.append(derived(cc)["R"])
    print(f"{n} rows: loop radius {derived(c)['R']:.1f} um; with the constant torque changed by -3 % / +3 %: {Rs[0]:.1f} / {Rs[1]:.1f} um")

print("\n== 5. The check design: 14 of 16 rows (design 10), field simulation against the interpolation")
CHECK_ROWS, CHECK = 14, "metavehicle_10x10_res60_design10"
f = CHECK_ROWS / 16; pred = a * f + b * f * (1 - f); dp = derived(pred)
print(line(f"{CHECK_ROWS} rows, interpolated, res 60", pred))
print(line(f"   as run in L2 (TZ_C x {R.align_factor():.2f})", np.r_[pred[:8], pred[8] * R.align_factor()]))
if all(os.path.exists(f"{B}{CHECK}_deg{ang}/summary.json") for ang in (0, 45, 90)):
    field = meep(CHECK); df = derived(field)
    print(line(f"{CHECK_ROWS} rows, field result", field))
    for j, nm in enumerate(names):
        print(f"   {nm}: field {field[j]:10.3f}  interpolated {pred[j]:10.3f}")
    if not np.isfinite(df["R"]):
        print("READING: the field result is locked, the interpolation loops: the interpolation fails between 12 and 16 rows.")
    else:
        r = df["R"] / dp["R"] - 1                                 # field result against the interpolation
        lo, hi = np.sqrt(20.0 * 30.4), np.sqrt(30.4 * 66.9)      # halfway (log) to the columns of 13 and 15 rows
        print(f"loop radius: field {df['R']:.1f} um, interpolated {dp['R']:.1f} um (field {100 * r:+.0f} % off); kappa {df['kappa']:.2f} / {dp['kappa']:.2f}")
        if abs(r) <= 0.10:
            print("READING: within 10 %: the interpolated columns of L2 stand.")
        elif lo < df["R"] < hi:
            print(f"READING: off by more than 10 % but nearer to its own column than to a neighbour ({lo:.1f}-{hi:.1f} um): "
                  "rerun the 14-row column with the field result, refit the row model with five designs, and "
                  "rerun 13 and 15 rows if their loop radius moves by more than 10 %.")
        else:
            print("READING: as far off as the next column: the interpolation is not usable between 12 and 16 rows; "
                  "13 and 15 rows need field simulations before they enter the diagram.")
    hi_res = f"{B}metavehicle_10x10_res72_design10_deg45/summary.json"
    if os.path.exists(hi_res):
        # C at res 72 from the one run at 45 deg, with A and B (lever arm x force) taken from res 60
        c72 = 2 * P * json.load(open(hi_res))["Tauz_pNnm"] - field[6] - field[7]
        k14, k1 = c72 / field[8], R.align_factor()
        slack = 0.04 * (abs(field[6]) + abs(field[7])) / abs(field[8])    # if A and B move by 4 % with resolution (design 4)
        print(f"alignment coefficient TZ_C of 14 rows: res 60 {field[8]:.0f}, res 72 {c72:.0f} pN nm: factor {k14:.2f} "
              f"(used in L2: {k1:.2f}, from design 1); uncertain by about +-{slack:.2f} because A and B are res 60")
        if abs(k14 - k1) <= max(slack, 0.1):
            print("READING: the factor of design 1 holds for a partly filled design, within what one run can show.")
        elif abs(k14 - 1) < abs(k14 - k1):
            print("READING: nearer to no correction than to the factor of design 1: the alignment torque of the "
                  "partly filled designs does not follow design 1. Rerun 14 and 15 rows of L2 with this factor.")
        else:
            print("READING: corrected, but by another factor than design 1: rerun 15 rows of L2 with this factor "
                  "(and 14 rows if its loop radius moves by more than 10 %).")
    else:
        print("   no res 72 run of design 10 at 45 deg (optional; job: metaspinner/jobs/metavehicle_design10_rows14_res72.sh)")
else:
    print(f"   no field result yet ({CHECK}_deg0/45/90 not in {B}); job: metaspinner/jobs/metavehicle_design10_rows14.sh")

print("\n== 6. Resolution: the alignment torque of design 1 (tau_z at 45 deg, linear pol, 10 uW)")
tz45 = {}
for res, run in ((60, "metavehicle_design1_res60_deg45"), (72, "metavehicle_10x10_res72_design1_deg45"), (80, "metavehicle_10x10_res80_design1_deg45")):
    if os.path.exists(f"{B}{run}/summary.json"):
        q = json.load(open(f"{B}{run}/summary.json")); tz45[res] = q["Tauz_pNnm"]
        print(f"   res {res}: tau_z {q['Tauz_pNnm']:7.2f} pN nm   F_x {q['Fx_pN']:.4f} pN   F_y {q['Fy_pN']:.4f} pN")
if 60 in tz45 and len(tz45) > 1:
    k = tz45[max(tz45)] / tz45[60]
    print(f"   every fit used by the particle simulations is res 60; TZ_C of design 1 is {k:.2f} x larger at res {max(tz45)}.")
    print(f"   Loops with TZ_C x {k:.2f} (an assumption for the partly filled designs: only design 1 has runs above res 60):")
    cases = [(f"{d} ({n} rows, fitted)", fit[d]) for d, n in R.DESIGN_ROWS.items()] \
        + [(f"{n} rows (interpolated)", a * (n / 16) + b * (n / 16) * (1 - n / 16)) for n in (6, 10, 11, 13, 14, 15)]
    for tag, c in sorted(cases, key=lambda q: int(q[0].split("(")[1].split()[0]) if "fitted" in q[0] else int(q[0].split()[0])):
        c2 = c.copy(); c2[8] *= k
        d0, d1_ = derived(c), derived(c2)
        if np.isfinite(d0["R"]):
            print(f"   {tag:24s} loop radius {d0['R']:6.1f} -> {d1_['R']:6.1f} um ({100 * (d1_['R'] / d0['R'] - 1):+3.0f} %)   kappa {d0['kappa']:.2f} -> {d1_['kappa']:.2f}")
        else:
            t2 = np.hypot((c[6] - c[7]) / 2, c[8] / 2)
            print(f"   {tag:24s} locked; locking torque {t2:.0f} -> {np.hypot((c2[6] - c2[7]) / 2, c2[8] / 2):.0f} pN nm ({100 * (k - 1):+.0f} %)")

