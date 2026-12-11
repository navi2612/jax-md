"""Where the forces and torques of a multi-particle run come from.

Every collective run stores a ``force_provenance`` block in its metadata.json. It says
whether the force and torque are a fitted design or chosen for the simulation, and
whether each varied parameter can be realized in the experiment.

Classes (``class`` in the block):

``fitted_design``        force and torque are the fitted coefficients of a design
``tunable_radius``       square, circular polarization, finite turning radius. The values
                         are chosen, but the radius can be set through the metasurface
``limit_case``           square, circular polarization, no torque (R_T = infinity)
``shape_assumption``     disk or triangle driven with the force model of a square
``custom_alignment``     linear or rotating polarization with a chosen alignment torque:
                         no fitted design provides this torque
``interpolated_design``  linear polarization, a number of filled rows of the 16-row metasurface
                         that was not simulated: coefficients interpolated by row_model.py

The d4_ga designs are excluded: their values are not real or tested.

    python force_provenance.py      # write the block into all existing collective runs
"""
import csv
import json
import math
import os
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
BATCHES = ["collective_b1", "collective_b2", "collective_b3", "collective_b4", "collective_b5"]
EXCLUDED_DESIGNS = ["d4_ga", "d4_ga_m02"]
DECIDED = "2026-11-18"

# Fitted designs at 30 uW. Circular: results/2026063*_circular_30uW. Linear:
# results/publication_trajectories/*_linear_30uW, coefficients x 3 (10 -> 30 uW).
# Lambda = tau2 / (F l/2), l = 10 um; F = force at the locked heading (d1), otherwise the
# rms force over the angle.
DESIGNS = {
    "d1": {"folder": "desing1_res60", "F_circ_pN": 2.522, "tau_circ_pN_nm": -3779, "R_T_um": 11.4,
           "Lambda": 0.020, "kappa": 0.00},
    "d2": {"folder": "desing2_res60", "F_circ_pN": 1.271, "tau_circ_pN_nm": -4175, "R_T_um": 5.2,
           "Lambda": 0.236, "kappa": 1.82},
    "d4": {"folder": "desing4_res60", "F_circ_pN": 0.339, "tau_circ_pN_nm": 1708, "R_T_um": 3.4,
           "Lambda": 0.767, "kappa": 1.92},
    "d5": {"folder": "desing5_res60", "Lambda": 0.410, "kappa": 1.62},
    "d6": {"folder": "desing6_res60", "Lambda": 0.119, "kappa": 1.92},
}

REFERENCE_FORCE_NOTE = (
    "Chosen reference value, not the force of a current design at 30 uW. It is the run.py "
    "default and equals the first force coefficient of the June 2026 res30 linear fit. "
    "Fitted circular-polarization forces at 30 uW: d1 2.52 pN, d2 1.27 pN, d4 0.34 pN.")
RADIUS_OK = f"Yes: the turning radius can be adjusted through the metasurface design (stated {DECIDED})."
ALIGN_NO = ("Not available for real: the alignment strength cannot simply be tuned, so results "
            "that depend on this value describe a hypothetical particle.")


def _nearest_radius(rt_um):
    name = min((n for n, d in DESIGNS.items() if "R_T_um" in d),
               key=lambda n: abs(math.log(DESIGNS[n]["R_T_um"] / rt_um)))
    diff = 100 * (rt_um - DESIGNS[name]["R_T_um"]) / DESIGNS[name]["R_T_um"]
    if abs(diff) > 10:
        return None
    return {"design": name, "design_R_T_um": DESIGNS[name]["R_T_um"],
            "difference_percent": round(diff, 1),
            "note": "Similar turning radius only: the run does not use this design's force or torque."}


def _nearest_alignment(lam, kappa):
    for name, d in DESIGNS.items():
        if abs(math.log(lam / d["Lambda"])) < 0.25 and abs(kappa - d["kappa"]) < 0.25:
            return {"design": name, "design_Lambda": d["Lambda"], "design_kappa": d["kappa"],
                    "note": "Similar Lambda and kappa only: the run uses a constant force, while "
                            "the fitted force of this design changes with the angle."}
    return None


def describe_run(meta):
    """-> the ``force_provenance`` block of a run from its metadata."""
    kind = meta["kind"]
    drive = meta.get("drive_kind", "circle")
    force_pN = float(meta.get("F_N", 1.135e-12)) * 1e12
    design = meta.get("design")
    if design in EXCLUDED_DESIGNS or (design and "ga" in design):
        raise ValueError(f"{design} is excluded: its values are not real or tested")

    block = {"schema": 1, "written": DECIDED, "real_design_used": bool(design),
             "excluded_designs": EXCLUDED_DESIGNS}
    block["shape"] = {"kind": kind, "force_fit_exists_for_this_shape": kind == "square",
                      "note": "The force fits exist for squares." if kind == "square" else
                      "No force fit exists for this shape: the square's force model is applied."}
    if drive in ("fitted_linear", "rows"):
        coeffs = {"FX_pN": meta["FX_pN"], "FY_pN": meta["FY_pN"], "TZ_pN_nm": meta["TZ_pN_nm"],
                  "formula": "A cos^2 a + B sin^2 a + C sin a cos a, a = phi_pol - theta, 30 uW",
                  "tau0_pN_nm": round(float(meta["tau0_Nm"]) * 1e21, 1),
                  "tau2_pN_nm": round(float(meta["tau2_Nm"]) * 1e21, 1), "kappa": round(float(meta["kappa"]), 3)}
        rows = {"value": meta.get("rows"), "of": 16,
                "realizable": "Yes: the same unit cell with another number of filled rows (stated 2026-12-08)."}
        ac = meta.get("alignment_correction")
        if ac:      # TZ_C at a higher resolution than the res 60 fit (row_model.with_alignment)
            own = bool(ac["measured_for_this_design"])
            align = {"origin": "field_simulation_of_this_design" if own else "scaled_with_the_factor_of_design_1",
                     "resolution": ac["resolution"], "factor_on_TZ_C": round(float(ac["factor"]), 4),
                     "TZ_pN_nm_res60": ac["TZ_pN_nm_res60"], "runs": ac["runs"],
                     "tested_for_this_design": own}
            align_note = (f" The alignment coefficient TZ_C is the res {ac['resolution']} value "
                          + ("of this design" if own else
                             f"estimated with the factor {float(ac['factor']):.2f} measured on design 1, which no "
                             "field simulation has tested for this design")
                          + "; forces and lever-arm torques are res 60.")
        else:
            align = {"origin": "as_fitted", "resolution": 60,
                     "note": "Not converged at res 60: design 1 has 1.52 times this value at res 72 and 80."}
            align_note = ""
        if drive == "fitted_linear":
            block.update({"class": "fitted_design", "validity": "fitted_design",
                          "depends_on_custom_alignment_torque": False,
                          "force": {"origin": "fitted_design", "design": design, "source": meta["design_source"],
                                    **coeffs},
                          "torque": {"origin": "fitted_design", "design": design, "alignment": align},
                          "parameters": {"rows": rows}, "nearest_design": None,
                          "summary": f"Force and torque are the fitted linear-polarization values of design "
                                     f"{design} at 30 uW." + align_note})
            return block
        block.update({"class": "interpolated_design", "validity": "interpolated",
                      "real_design_used": False, "depends_on_custom_alignment_torque": False,
                      "force": {"origin": "interpolated_from_fitted_designs", "source": meta["coefficient_source"],
                                **coeffs},
                      "torque": {"origin": "interpolated_from_fitted_designs", "alignment": align},
                      "parameters": {"rows": rows}, "nearest_design": None,
                      "summary": f"{meta['rows']} of 16 filled rows: force and torque interpolated from the fitted "
                                 f"designs with 4, 8, 12 and 16 rows (row_model.py), not a field simulation."
                                 + align_note})
        return block

    if design:
        block.update({"class": "fitted_design", "validity": "fitted_design",
                      "depends_on_custom_alignment_torque": False,
                      "force": {"origin": "fitted_design", "design": design,
                                "F_body_pN": [round(float(f) * 1e12, 4) for f in meta["F_body_N"]],
                                "source": meta["design_source"]},
                      "torque": {"origin": "fitted_design", "design": design,
                                 "value_pN_nm": round(float(meta["tau_Nm"]) * 1e21, 1),
                                 "source": meta["design_source"]},
                      "parameters": {}, "nearest_design": None,
                      "summary": f"Force and torque are the fitted circular-polarization values "
                                 f"of design {design} at 30 uW."})
        return block

    base = meta.get("base_design")                # circular-pol scan on the fitted force of a design (from C1 on)
    if base:
        block["force"] = {"origin": "fitted_design", "design": base, "polarization": "circular",
                          "value_pN": round(force_pN, 4), "depends_on_angle": False,
                          "F_body_pN": [round(float(f) * 1e12, 4) for f in meta["F_body_N"]],
                          "source": meta["base_source"]}
    else:
        block["force"] = {"origin": "chosen_reference_value", "value_pN": round(force_pN, 4),
                          "depends_on_angle": False, "note": REFERENCE_FORCE_NOTE}

    if drive == "circle":
        rt = float(meta["R_T_m"]) * 1e6
        finite = math.isfinite(rt)
        rt_um = round(rt, 3) if finite else None
        block["torque"] = {"origin": "chosen_to_set_turning_radius" if finite else "none",
                           "value_pN_nm": round(float(meta.get("tau_Nm", 0.0)) * 1e21, 1),
                           "formula": "tau = F gamma_r / (gamma_t R_T)"}
        block["parameters"] = {"R_T_um": {"value": rt_um if finite else "infinity",
                                          "realizable": RADIUS_OK if finite else
                                          "Limit of the radius scan: no fitted design has zero torque."}}
        block["nearest_design"] = _nearest_radius(rt) if finite else None
        block["depends_on_custom_alignment_torque"] = False
        if base and meta.get("torque_fitted"):
            block["torque"] = {"origin": "fitted_design", "design": base,
                               "value_pN_nm": round(float(meta["tau_Nm"]) * 1e21, 1),
                               "source": meta["base_source"]}
            block.update({"real_design_used": True})
        if base and kind == "square":
            what = f"Force of design {base} under circular polarization at 30 uW (field simulation)"
            if meta.get("torque_fitted"):
                block.update({"class": "fitted_design", "validity": "fitted_design",
                              "summary": f"Force and torque are the circular-polarization values of design {base} "
                                         f"at 30 uW (field simulation)."})
            elif finite:
                block.update({"class": "tunable_radius", "validity": "realizable",
                              "summary": what + "; the torque is chosen to set the turning radius, "
                                                "not that of a fitted design."})
            else:
                block.update({"class": "limit_case", "validity": "limit_case",
                              "summary": what + "; no torque: limiting case, no fitted design provides it."})
            return block
        if kind != "square":
            block.update({"class": "shape_assumption", "validity": "conditional",
                          "summary": "Conditional: assumes this shape has the same force and torque "
                                     "as a square at the same turning radius."})
        elif finite:
            block.update({"class": "tunable_radius", "validity": "realizable",
                          "summary": "Realizable type of particle: the turning radius can be set "
                                     "through the metasurface. Force and torque are chosen values, "
                                     "not a fitted design."})
        else:
            block.update({"class": "limit_case", "validity": "limit_case",
                          "summary": "Limiting case without torque: no fitted design provides it."})
        return block

    lam, kappa = float(meta["Lambda"]), float(meta["kappa"])
    block["torque"] = {"origin": "custom_alignment_torque",
                       "tau0_pN_nm": round(float(meta["tau0_Nm"]) * 1e21, 1),
                       "tau2_pN_nm": round(float(meta["tau2_Nm"]) * 1e21, 1),
                       "formula": "tau = tau0 + tau2 sin(2 (phi_pol - theta))",
                       "note": "Chosen for the simulation, not taken from a fitted design."}
    block["parameters"] = {"Lambda": {"value": lam, "realizable": ALIGN_NO},
                           "kappa": {"value": kappa, "realizable": ALIGN_NO}}
    if drive == "rotating":
        block["parameters"]["Omega_rad_s"] = {
            "value": float(meta["Omega_rad_s"]),
            "realizable": "Yes: the polarization can be rotated in the experiment."}
    block["nearest_design"] = _nearest_alignment(lam, kappa)
    block.update({"class": "custom_alignment", "validity": "custom_not_real",
                  "depends_on_custom_alignment_torque": True,
                  "summary": "Hypothetical particle: the result depends on a chosen alignment torque "
                             "that no fitted design provides."})
    return block


def backfill():
    """Add the block to the metadata of all collective runs; other keys stay unchanged."""
    states = {}
    table = RESULTS / "state_diagrams" / "state_table.csv"
    if table.exists():
        with open(table, newline="") as f:
            states = {r["run"]: r for r in csv.DictReader(f)}
    rows = []
    for batch in BATCHES:
        for path in sorted((RESULTS / batch).glob("*/metadata.json")):
            meta = json.loads(path.read_text())
            before = {k: v for k, v in meta.items() if k != "force_provenance"}
            block = describe_run(meta)
            meta["force_provenance"] = block
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, indent=2))
            check = json.loads(tmp.read_text())
            check.pop("force_provenance")
            if json.dumps(check, sort_keys=True) != json.dumps(before, sort_keys=True):
                raise RuntimeError(f"metadata changed unexpectedly: {path}")
            os.replace(tmp, path)
            near = block.get("nearest_design") or {}
            state = states.get(path.parent.name, {})
            rows.append({"run": path.parent.name, "batch": batch, "kind": meta["kind"],
                         "drive": meta.get("drive_kind", "circle"), "phi": meta["phi"],
                         "R_T_um": (block.get("parameters", {}).get("R_T_um") or {}).get("value",
                                    round(float(meta["R_T_m"]) * 1e6, 3) if meta.get("R_T_m") else ""),
                         "Lambda": meta.get("Lambda", ""), "kappa": meta.get("kappa", ""),
                         "class": block["class"], "validity": block["validity"],
                         "real_design_used": block["real_design_used"],
                         "custom_alignment_torque": block["depends_on_custom_alignment_torque"],
                         "similar_design": near.get("design", ""),
                         "state": state.get("state_name", ""), "summary": block["summary"]})
    with open(RESULTS / "collective_provenance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = backfill()
    counts = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    print(len(rows), "runs:", counts)
