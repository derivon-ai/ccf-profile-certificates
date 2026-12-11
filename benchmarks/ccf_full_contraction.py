# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Run a continuum Newton radii test on the exactly normalized CCF trial.

All constants are recomputed from the shipped coefficients. A failure leaves
the profile rate unenclosed. See docs/ccf-flux-matching.md.
"""

import argparse
import json

import numpy as np
from ccf_hat_quadrature import certify as hat_error
from ccf_hat_quadrature import prepare
from ccf_log_curvature import curvature
from ccf_normalized_defect import DEGREE, ROOT, certify
from ccf_output_inverse import SUBDIVISIONS, inspect
from ccf_output_roundoff import certify as finite_roundoff
from ccf_picard_inverse import exterior_report
from ccf_streamed_projection import certify as reference_projection
from flint import arb, ctx


def radii(rate, moment_bound, hessian, ball, y_bound, z_bound, operator_norm):
    """Apply the Newton self-map and contraction inequalities with directed bounds."""
    slope = operator_norm * hessian
    gap = 1 - z_bound
    disc = gap**2 - 2 * slope * y_bound
    report = {
        "preconditioned_residual_upper": y_bound.upper(),
        "linear_defect_upper": z_bound.upper(),
        "preconditioner_norm_upper": operator_norm.upper(),
    }
    if not (gap > 0 and disc > 0 and slope > 0):
        return {**report, "profile_rate_enclosed": False, "discriminant_lower": disc.lower()}
    lower_root = 2 * y_bound / (gap + disc.sqrt())
    radius = min(
        ball.lower(), ((lower_root + gap / slope) / 2).upper(), (arb("1.1") * lower_root).upper()
    )
    image = y_bound + z_bound * radius + slope * radius**2 / 2
    contraction = z_bound + slope * radius
    if not (image < radius and contraction < 1):
        return {**report, "profile_rate_enclosed": False, "tested_radius": radius}
    rate_error = 2 * moment_bound * radius
    return {
        **report,
        "profile_rate_enclosed": True,
        "root_radius": radius,
        "map_image_radius_upper": image.upper(),
        "lipschitz_upper": contraction.upper(),
        "lambda_lower": (rate - rate_error).lower(),
        "lambda_upper": (rate + rate_error).upper(),
    }


def combine(normalized, second, eta, proposal, rounding, z, tail_error):
    projection = 1 + arb(2) ** -80
    y = normalized["weighted_log_defect_Y_upper"]
    stats = proposal["binary64_matrix_certificate"]
    numerator = proposal["truncated_continuum_numerator"]
    cnorm = arb(stats["dyadic_proposal_norm_upper"])
    remainder = cnorm * (
        arb(rounding["ideal_H_minus_stored_H_inf_upper"])
        * (1 + arb(numerator["source_mean_relative_error_maximum"]))
        + tail_error
    )
    diagnostic = {
        "retained_inverse_defect_upper": z.upper(),
        "discarded_output_norm_upper": eta,
        "quadrature_numerator_upper": arb(numerator["upper_before_finite_rounding_transfer"]),
        "preconditioned_quadrature_error_upper": proposal["preconditioned_quadrature_error_upper"],
        "discarded_source_numerator_upper": numerator["discarded_source_numerator"],
        "residual_source_numerator_upper": numerator["residual_source_numerator"],
        "first_moment_bound": second["first_moment_bound"],
        "second_derivative_norm_upper": second["second_derivative_norm_upper"],
        "dyadic_proposal_sha256": stats["dyadic_proposal_sha256"],
    }
    if not z < 1:
        return {**diagnostic, "profile_rate_enclosed": False, "failed_test": "retained inverse"}
    factor = projection / (1 - z)
    norm = 1 + factor * (diagnostic["quadrature_numerator_upper"] + remainder)
    yb = y + factor * (arb(numerator["residual_source_numerator"]) + y * remainder)
    zb = eta + factor * (arb(numerator["discarded_source_numerator"]) + eta * remainder)
    completed = {
        **diagnostic,
        **radii(
            normalized["normalized_lambda"],
            second["first_moment_bound"],
            second["second_derivative_norm_upper"],
            second["radius"],
            yb,
            zb,
            norm,
        ),
    }
    if completed["profile_rate_enclosed"]:
        completed["density_error_upper"] = (
            second["density_sensitivity_upper"] * completed["root_radius"]
        ).upper()
        completed["rate_error_upper"] = (
            2 * second["first_moment_bound"] * completed["root_radius"]
        ).upper()
        completed["drift_error_upper"] = (
            second["drift_first_variation_bound"] * completed["root_radius"]
        ).upper()
    return completed


def whole_line_test(data, bits, reference=8):
    with ctx.workprec(bits):
        cells = []
        old = ctx.cap
        try:
            ctx.cap = DEGREE + 2
            normalized = certify(data, curvature_cells=cells, weighted_log=True)
            second = curvature(data, normalized, cells, arb("1e-5"))
        finally:
            ctx.cap = old
        verification = exterior_report(data, [32], adaptive_span=32)
        projection = verification["adaptive_output_projection"]
        if tuple(projection["subdivisions_per_unit_slab"]) != SUBDIVISIONS:
            raise ArithmeticError("the continuum and finite interpolation meshes differ")
        exterior = verification["output_tail_extension_error_upper"]["32"]
        eta = arb(projection["whole_line_interpolation_norm_upper"])
        by_slab = (
            [exterior["negative"]] * 16
            + projection["interpolation_error_per_slab_upper"]
            + [exterior["positive"]] * 32
        )
        ns = np.array([4] * 16 + list(SUBDIVISIONS) + [4] * 32) * 2
        local_y = normalized["weighted_log_defect_per_source_slab_upper"]
        envelopes = {
            "discarded_source_numerator": (np.repeat(by_slab, ns), eta),
            "residual_source_numerator": (
                np.repeat(local_y, ns),
                normalized["weighted_log_defect_Y_upper"],
            ),
        }
        quad = hat_error(prepare(data, divisions=min(8, 2 * reference)), reference, row_bounds=True)
        table = inspect(
            data, 2, [], certify_numerator=True, envelopes=envelopes, retained_error=quad
        )
        rounding = finite_roundoff(data, 2)
        stats = table["binary64_matrix_certificate"]
        if reference == 2:
            finite_z = arb(stats["finite_matrix_defect_upper"]) + arb(
                stats["dyadic_proposal_norm_upper"]
            ) * arb(rounding["ideal_I_minus_HP_minus_stored_A_inf_upper"])
        elif reference < 32:
            cross = reference_projection(data, reference)
            if cross["dyadic_proposal_sha256"] != stats["dyadic_proposal_sha256"]:
                raise ArithmeticError("retained checks use different dyadic inverse matrices")
            finite_z = arb(cross["I_minus_C2_ideal_Ar_inf_upper"])
        else:
            from ccf_projected_rules import verified_reference

            cross = verified_reference(data, reference)
            if cross["dyadic_proposal_sha256"] != stats["dyadic_proposal_sha256"]:
                raise ArithmeticError("compressed checks use different dyadic inverse matrices")
            finite_z = arb(cross["dyadic_preconditioned_ideal_reference_defect_upper"])
        z = finite_z + arb(table["preconditioned_quadrature_error_upper"])
        return combine(
            normalized, second, eta, table, rounding, z, arb(quad["omitted_source_tails_upper"])
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=160)
    parser.add_argument("--reference", type=int, default=8)
    parser.add_argument(
        "--real-refinement", type=int, help="run the continuum real-degree test at 0.315 and 0.415"
    )
    parser.add_argument(
        "--spectral",
        action="store_true",
        help="transfer a successful profile enclosure into both complex spectral correction estimates",
    )
    parser.add_argument(
        "--contour-refinement",
        type=int,
        help="test all spatial couplings on the complex counting circle",
    )
    args = parser.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    result = whole_line_test(data, args.bits, args.reference)
    for k, v in result.items():
        print(f"{k} = {v}")
    if not result["profile_rate_enclosed"]:
        raise SystemExit("the full continuum Newton inequalities did not close")
    if args.spectral or args.real_refinement or args.contour_refinement:
        from ccf_contour_flux import nearby_exact_bounds
        from ccf_proof_bounds import DEGREE as residual_degree
        from ccf_proof_bounds import certify as residual_bounds
        from ccf_spectral_matching import certify as velocity_matching
        from ccf_spectral_transfer import certify as coefficient_transfer
        from ccf_spectral_transfer import real_endpoint_test, stationary_transfer

        with ctx.workprec(args.bits):
            mode = json.loads((ROOT / "docs/benchmarks/ccf_mode_cpu.json").read_text())
            old = ctx.cap
            try:
                ctx.cap = residual_degree + 2
                floor = residual_bounds(data, mode)["drift_lower"]
            finally:
                ctx.cap = old
            density, rate = result["density_error_upper"], result["rate_error_upper"]
            half_disk = nearby_exact_bounds(data, floor, density, rate)
            disk = velocity_matching(data, profile_error=density, rate_error=rate)
            print(f"half_disk_64_discarded_inverse_upper = {half_disk['inverse_norm_upper']}")
            for mesh in disk["trace_meshes"].values():
                print(
                    f"velocity_nodes = {mesh['velocity_nodes']}, "
                    f"disk_discarded_norm_upper = {mesh['whole_line_discarded_operator_upper']}"
                )
            for key, val in coefficient_transfer(
                data,
                density,
                rate,
                log_radius=result["root_radius"],
                drift_error=result["drift_error_upper"],
            ).items():
                print(f"{key} = {val}")
            for key, val in stationary_transfer(
                half_disk["normalized_rate"],
                density,
                rate,
                result["drift_error_upper"],
                half_disk["global_drift_lower"],
            ).items():
                print(f"{key} = {val}")
            if args.contour_refinement:
                from ccf_velocity_homotopy import disk_test

                contour = disk_test(
                    data,
                    density,
                    rate,
                    result["drift_error_upper"],
                    half_disk["normalized_rate"],
                    half_disk["global_drift_lower"],
                    args.contour_refinement,
                    mode=mode,
                    log_radius=result["root_radius"],
                )
                print(contour)
                if contour["continuum_disk_count"] is None:
                    raise SystemExit("the continuum complex contour transfer did not close")
            if args.real_refinement:
                real = real_endpoint_test(
                    data,
                    density,
                    rate,
                    result["drift_error_upper"],
                    half_disk["normalized_rate"],
                    half_disk["global_drift_lower"],
                    args.real_refinement,
                )
                print(real)
                if real["physical_real_eigenvalue_in_interval"] is not True:
                    raise SystemExit("the continuum real-degree change was not certified")


if __name__ == "__main__":
    main()
