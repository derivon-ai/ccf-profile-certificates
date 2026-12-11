#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Replay the CCF1 proof from published interval bounds or regenerate its integrals."""

import argparse
import hashlib
import json
import os
import re
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks"
CODE = ROOT / "benchmarks"
CORE = ROOT / "packages/omnibias-core/src"
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
sys.path[:0] = [str(CORE), str(CODE)]


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def read(name):
    return json.loads((DATA / name).read_text())


def digest(name):
    return hashlib.sha256((DATA / name).read_bytes()).hexdigest()


def ball(text):
    """Enclose an exported decimal Arb ball without binary64 parsing."""
    if text.startswith("["):
        m, r = text.strip("[]").split(" +/- ")
        return F(m) - F(r), F(m) + F(r)
    return F(text), F(text)


def transcript(lines, key):
    return ball(re.search(rf"^{key} = (.+)$", lines, re.MULTILINE).group(1))


def archived():
    for line in (ROOT / "scripts/ccf1-inputs.sha256").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        require(
            hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected,
            relative,
        )
    doc = read("ccf_whole_line_cpu.json")
    proof = read("ccf_global_replay.json")
    profile, disk = doc["profile"], doc["physical_complex_disk"]
    global_domain = doc["global_half_disk"]
    metric = doc["global_displacement_metric"]
    exterior = global_domain["exterior_energy"]
    log = (DATA / doc["replay_transcript"]).read_text()
    for name, expected in {
        "ccf_recovered_cpu.json": doc["profile_fixture_sha256"],
        "ccf_mode_cpu.json": doc["mode_fixture_sha256"],
        metric["proposal"]: metric["proposal_sha256"],
        "ccf_far_proposal.json": exterior["proposal_sha256"],
    }.items():
        require(digest(name) == expected, name)
    require(
        proof["profile_sha256"] == doc["profile_fixture_sha256"]
        and proof["proposal_sha256"] == metric["proposal_sha256"],
        "global provenance",
    )
    require(
        profile["dyadic_inverse_sha256"] in log
        and disk["midpoint_coefficients_sha256"] in log
        and all(v in log for v in disk["laurent_proposal_sha256"].values()),
        "matrix correspondence",
    )
    lo, hi = map(F, profile["newton_ball_radius_between"])
    Y, Z, b, H = [
        transcript(log, k)[1]
        for k in (
            "preconditioned_residual_upper",
            "linear_defect_upper",
            "preconditioner_norm_upper",
            "second_derivative_norm_upper",
        )
    ]
    require(0 < lo <= hi < F("1e-5") and min(Y, Z, b, H) >= 0, "Newton bound inputs")
    require(
        Y + Z * hi + b * H * hi**2 / 2 < lo and Z + b * H * hi < 1,
        "Newton inclusion and contraction",
    )
    la, lb = map(F, profile["lambda_open_interval"])
    for printed, key in (
        ("map_image_radius_upper", "newton_image_radius_upper"),
        ("lipschitz_upper", "lipschitz_upper"),
        ("density_error_upper", "density_weighted_error_upper"),
        ("drift_error_upper", "drift_error_upper"),
        ("rate_error_upper", "rate_error_upper"),
    ):
        require(transcript(log, printed)[1] <= F(profile[key]), printed)
    require(
        lo < transcript(log, "root_radius")[0] <= transcript(log, "root_radius")[1] < hi
        and la
        < transcript(log, "lambda_lower")[0]
        < transcript(log, "lambda_upper")[1]
        < lb,
        "Newton radius and rate endpoints",
    )
    z, e, n, n0 = map(
        F,
        (
            disk["retained_defect_upper"],
            disk["discarded_norm_upper"],
            disk["signed_numerator_upper"],
            disk["unrestricted_signed_numerator_upper"],
        ),
    )
    require(
        0 <= z < 1
        and min(e, n, n0) >= 0
        and 0 < F(disk["rouche_remainder_upper"]) < F(disk["rouche_linear_lower"]),
        "retained disk",
    )
    h = e + n / (1 - z)
    inv = (1 + n0 / (1 - z)) / (1 - h)
    require(
        h < F(disk["boundary_homotopy_upper"]) < 1
        and inv < F(disk["continuum_velocity_inverse_upper"]),
        "continuum homotopy and inverse",
    )
    center, radius = F(disk["center"]), F(disk["radius"])
    growth = F.from_float(disk["explicit_mode_growth_binary64"])
    forcing = F(disk["integrated_residual_velocity_upper"])
    projected = F(
        disk["explicit_mode_velocity_norm_lower"]
    ) - radius * inv * forcing / (radius - abs(growth - center))
    require(
        projected > F(disk["projected_mode_velocity_norm_lower"]) > 0,
        "nonzero observed Riesz projection",
    )
    mu_a, mu_b = map(F, disk["mu_open_interval"])
    rho = radius * inv * forcing / projected
    require(
        mu_a < growth - rho < growth + rho < mu_b
        and center - radius < mu_a < mu_b < center + radius,
        "physical eigenvalue interval",
    )
    require(
        disk["algebraic_count"] == 1
        and disk["eigenvalue_is_real"]
        and "'midpoint_winding': 1" in log
        and "'continuum_disk_count': 1" in log
        and doc["physical_real_endpoints"]["symmetry_rates_removed"] == [0, 1],
        "physical slice",
    )
    inertia, energy = proof["metric"], proof["energy"]
    require(
        inertia["negative_index"] == 1
        and inertia["positive_gap_lower"] > 0
        and ball(inertia["positive_congruence_margin"])[0] > 0
        and ball(inertia["negative_quadratic_upper"])[1] < 0
        and energy["true_energy_strictly_negative"]
        and energy["dominance_lower"] > 0
        and proof["retained_determinant_winding"]
        == proof["local_contour_algebraic_count"]
        == proof["global_unstable_algebraic_count"]
        == doc["global_right_half_plane_count"]
        == 1,
        "whole-line inertia, strict dissipation and matching count",
    )
    require(
        proof["discarded_flux_inverse_upper"]
        <= float(global_domain["discarded_block_inverse_upper"])
        and proof["finite_cells"] == metric["finite_cells"]
        and global_domain["imaginary_axis_in_resolvent"],
        "physical Fredholm realization",
    )
    cutoff = F(exterior["adjoint_norm_upper"]) / (1 - F(exterior["error_norm_upper"]))
    require(
        0 < cutoff < 64
        and exterior["exterior_excluded"]
        and F(exterior["error_norm_upper"]) + F(exterior["adjoint_norm_upper"]) / 64
        < 1,
        "exterior exclusion",
    )
    return doc


def stationary(doc):
    from flint import arb
    from ccf_full_contraction import whole_line_test

    p = doc["profile"]
    result = whole_line_test(
        read("ccf_recovered_cpu.json"), p["arb_bits"], p["source_refinement"]
    )
    require(result["profile_rate_enclosed"], "rebuilt stationary inclusion")
    for raw, lim in (
        ("density_error_upper", "density_weighted_error_upper"),
        ("drift_error_upper", "drift_error_upper"),
        ("rate_error_upper", "rate_error_upper"),
        ("map_image_radius_upper", "newton_image_radius_upper"),
        ("lipschitz_upper", "lipschitz_upper"),
    ):
        require(result[raw] < arb(p[lim]), "profile-to-spectrum transfer " + raw)
    require(
        result["root_radius"] <= arb(p["newton_ball_radius_between"][1])
        and result["lambda_lower"] > arb(p["lambda_open_interval"][0])
        and result["lambda_upper"] < arb(p["lambda_open_interval"][1]),
        "rebuilt profile bounds",
    )
    print(
        "Recomputed whole-line stationary inclusion and all profile transfer bounds.",
        flush=True,
    )
    return result


def local(doc, result):
    from flint import arb, ctx
    from ccf_contour_flux import nearby_exact_bounds
    from ccf_proof_bounds import DEGREE, certify
    from ccf_velocity_homotopy import disk_test

    p = doc["profile"]
    if result is None:
        density, rate, drift, log_radius = [
            arb(v).upper()
            for v in (
                p["density_weighted_error_upper"],
                p["rate_error_upper"],
                p["drift_error_upper"],
                p["newton_ball_radius_between"][1],
            )
        ]
    else:
        density, rate, drift, log_radius = [
            result[k]
            for k in (
                "density_error_upper",
                "rate_error_upper",
                "drift_error_upper",
                "root_radius",
            )
        ]
    data, mode = read("ccf_recovered_cpu.json"), read("ccf_mode_cpu.json")
    cap = ctx.cap
    try:
        ctx.cap = DEGREE + 2
        floor = certify(data, mode)["drift_lower"]
    finally:
        ctx.cap = cap
    half = nearby_exact_bounds(data, floor, density, rate, growth_cap=64)
    require(
        half["inverse_norm_upper"]
        < arb(doc["global_half_disk"]["discarded_block_inverse_upper"]),
        "rebuilt discarded inverse",
    )
    r = disk_test(
        data,
        density,
        rate,
        drift,
        half["normalized_rate"],
        half["global_drift_lower"],
        32,
        mode=mode,
        log_radius=log_radius,
    )
    bounds = doc["physical_complex_disk"]["mu_open_interval"]
    require(
        r["continuum_disk_count"] == 1
        and r["continuum_boundary_homotopy_upper"] < 1
        and r["mu_lower"] > arb(bounds[0])
        and r["mu_upper"] < arb(bounds[1]),
        "rebuilt physical disk",
    )
    print(
        "Recomputed one simple physical disk root and its Riesz rate enclosure.",
        flush=True,
    )


def global_metric():
    from ccf_global_count import verify_count

    r = verify_count(DATA / "ccf_displacement_metric.json", 512)
    require(
        r["global_unstable_algebraic_count"] == r["retained_determinant_winding"] == 1,
        "rebuilt global index",
    )
    print(
        "Recomputed the index-one metric and strict full-space dissipation.", flush=True
    )


def exterior():
    from ccf_exterior_displacement import check
    from ccf_outer_gram import exact_errors, prepare

    data = read("ccf_recovered_cpu.json")
    errors = exact_errors(data)
    table = prepare(data, errors, 512, left=-26, right=62)
    r = check(data, read("ccf_far_proposal.json"), table, errors["density"])
    require(
        r["exterior_excluded"] and r["gain_upper"] < 1, "rebuilt exterior exclusion"
    )
    print("Recomputed the physical exterior exclusion at radius 64.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="records",
        choices=("records", "stationary", "disk", "metric", "exterior", "full"),
    )
    args = parser.parse_args()
    doc = archived()
    print(
        "Archived CCF1 input hashes and final scalar inequalities passed.", flush=True
    )
    if args.stage != "records":
        from flint import ctx
        from omnibias.core.verified import interval_array

        require(
            Path(interval_array.__file__).resolve().is_relative_to(CORE),
            "vendored interval helper",
        )
        ctx.prec = 160
        out = stationary(doc) if args.stage in ("stationary", "full") else None
        if args.stage in ("disk", "full"):
            local(doc, out)
        if args.stage in ("metric", "full"):
            global_metric()
        if args.stage in ("exterior", "full"):
            exterior()
    print(
        "CCF1 physical unstable algebraic count 1, "
        "0.60573337334936 < lambda < 0.60573402916168, "
        "0.36464227 < mu < 0.36585768."
    )
    if args.stage == "records":
        print("The record replay uses archived spatial integrals and matrix bounds.")
    elif args.stage != "full":
        print(
            f"The {args.stage} stage recomputed its bounds. Complementary enclosures come from the records."
        )


if __name__ == "__main__":
    main()
