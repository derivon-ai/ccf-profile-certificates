# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Test a fixed rational metric on the whole line and transfer its index to the CCF1 contour."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ccf_contour_flux import nearby_exact_bounds
from ccf_displacement_jet_gram import verify as verify_energy
from ccf_outer_gram import exact_errors, prepare, profile_jets
from ccf_outer_metric import check as verify_inertia
from ccf_phase_energy import exact_rows
from ccf_proof_bounds import DEGREE
from ccf_proof_bounds import certify as residual_bounds
from ccf_schur_profile import FIXTURE
from flint import arb, ctx


def read_proposal(path):
    obj = json.loads(path.read_text())
    if obj["weight_parameters"] != [150, 3, 5, 150, 2]:
        raise ValueError("the analytic weight must match both coefficient verifiers")
    fit = {
        k: np.asarray(obj[k], dtype=float)
        for k in ("co", "X", "scales", "dyadic", "P", "Q", "phase")
    }
    fit["poles"] = [complex(a, b) if b else a for a, b in obj["poles"]]
    n, m = fit["co"].shape
    h = n + 3
    if not (
        fit["scales"].shape == (3,)
        and fit["dyadic"].shape == (n,)
        and fit["phase"].shape == (h,)
        and fit["X"].shape == (n, n)
        and fit["P"].shape == fit["Q"].shape == (h, h)
        and m == sum(1 + int(complex(a).imag != 0) for a in fit["poles"])
        and np.array_equal(fit["X"], fit["X"].T)
        and np.all(fit["scales"] > 0)
        and np.all(fit["dyadic"] > 0)
        and all(np.all(np.isfinite(v)) for v in fit.values())
    ):
        raise ValueError("inconsistent metric or energy proposal")
    return fit


def discarded_inverse(data, errors, published):
    """Replay the eliminated-block inverse of this specific flux matching determinant."""
    mode = FIXTURE.with_name("ccf_mode_cpu.json").read_bytes()
    if hashlib.sha256(mode).hexdigest() != published["mode_fixture_sha256"]:
        raise ValueError("the local disk and the supplied mode fixture differ")
    radius = published["global_half_disk"]["radius"]
    if radius != 64:
        raise ValueError("the retained flux contour has radius 64")
    old = ctx.cap
    try:
        ctx.cap = max(old, DEGREE + 2)
        drift = residual_bounds(data, json.loads(mode))["drift_lower"]
    finally:
        ctx.cap = old
    result = nearby_exact_bounds(data, drift, errors["density"], errors["rate"], growth_cap=radius)
    bound = result["inverse_norm_upper"]
    if not (bound.is_finite() and bound >= 1):
        raise ArithmeticError("unresolved discarded block on the matching half-disk")
    return float(np.nextafter(float(bound.upper()), np.inf))


def verify_count(proposal_path, cells_per_unit):
    data = json.loads(FIXTURE.read_text())
    pub = json.loads(FIXTURE.with_name("ccf_whole_line_cpu.json").read_text())
    local = pub["physical_complex_disk"]
    if not (
        pub["physical_real_endpoints"]["symmetry_rates_removed"] == [0, 1]
        and pub["physical_real_endpoints"]["weight_sigma"] == "11/20"
        and local["algebraic_count"] == 1
        and arb(local["boundary_homotopy_upper"]) < 1
        and 0 < arb(local["center"]) - arb(local["radius"])
        and arb(local["center"]) + arb(local["radius"]) < pub["global_half_disk"]["radius"]
    ):
        raise ValueError("incompatible local contour certificate")
    fit = read_proposal(proposal_path)
    errors = exact_errors(data)
    inverse = discarded_inverse(data, errors, pub)
    table = prepare(data, errors, cells_per_unit, left=-26, right=62)
    with ctx.workprec(256):
        inertia = verify_inertia(
            table.blocks, errors["density"], fit["poles"], fit["co"], fit["X"], 0.125
        )
    jets = profile_jets(table, errors=errors)
    log_radius = arb(pub["profile"]["newton_ball_radius_between"][1]).upper()
    D, rows = exact_rows(fit, table, grouped=True, profile_jets=jets, log_radius=log_radius)
    dissip = verify_energy(table, rows, D)
    ok = dissip["true_energy_strictly_negative"] and inertia["negative_index"] == 1
    return {
        "profile_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        "proposal_sha256": hashlib.sha256(proposal_path.read_bytes()).hexdigest(),
        "cells_per_core_log_unit": cells_per_unit,
        "finite_cells": len(table.x.lo),
        "discarded_flux_inverse_upper": inverse,
        "metric": inertia,
        "energy": dissip,
        "local_contour_algebraic_count": local["algebraic_count"],
        "global_unstable_algebraic_count": 1 if ok else None,
        "retained_determinant_winding": 1 if ok else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--proposal", type=Path, default=FIXTURE.with_name("ccf_displacement_metric.json")
    )
    ap.add_argument("--cells-per-unit", type=int, default=512)
    args = ap.parse_args()
    ctx.prec = 160
    result = verify_count(args.proposal, args.cells_per_unit)
    print(json.dumps(result, indent=2))
    if result["retained_determinant_winding"] is None:
        raise SystemExit("the proposed metric did not certify the contour")


if __name__ == "__main__":
    main()
