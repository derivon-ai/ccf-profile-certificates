# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line norm and center displacement of cell-average lifts of the CCF2 inverse.

All coordinates represent v/W. S interpolates the coarse nodes. L averages over
their log-coordinate Voronoi cells. The clipped lift integrates up to log(2^17)
using the same cell lengths, so its finite correction annihilates q_outer.
"""

import hashlib
import json

from ccf2_interval_proof import FIXTURE
from flint import arb, ctx


def bound_lift(profile, signed, center, outer, continuum, projection):
    if any(
        record["fixture_sha256"] != profile
        for record in (signed, center, outer, continuum, projection)
    ):
        raise ValueError("incompatible CCF2 profile receipts")
    if not (
        signed["source_basis"] == "piecewise linear"
        and signed["schur_power"] == 12
        and outer["source_anchor"] == "2^17"
        and center["pieces"][1]["right"] == str(2**17)
    ):
        raise ValueError("incompatible quadrature chart or outer anchor")
    grid = signed["checks"][0]
    certificate = grid["signed_original_coordinates"]
    if not (
        grid["aligned_refinement"] == 1
        and grid["cells"] == 1934
        and grid["input_coordinates"] == 1935
        and signed["proposal_sha256"] == certificate["candidate_sha256"]
    ):
        raise ValueError("incompatible signed preconditioner")
    variation = continuum["whole_line_curvature_and_velocity_projection"]
    if variation["fixture_sha256"] != profile:
        raise ValueError("incompatible variation bounds")

    def upper(x):
        value = arb(x)
        if not (value.is_finite() and value >= 0):
            raise ValueError("expected a nonnegative, finite upper bound")
        return value.upper()

    norm = (1 + upper(certificate["preconditioner_minus_identity_norm_upper"])).min(
        2 + upper(certificate["signed_preconditioner_norm_upper"])
    )
    if not (
        certificate["previous_to_threshold_nodes"] >= 2
        and arb(certificate["first_tail_log_node"]) < 17 * arb(2).log()
    ):
        raise ValueError(
            "tail-column restriction must include every averaging cell meeting the ray"
        )
    tail_gain = upper(certificate["tail_columns_preconditioner_minus_identity_norm_upper"])
    outer_norm = upper(outer["source_norm_upper"])
    core_norm = upper(center["core_constant_extension_norm_upper"])
    residual = norm * core_norm + outer_norm
    uncut_residual = norm * core_norm + (1 + tail_gain) * outer_norm
    hessian = upper(variation["second_derivative_norm_upper"])
    chart = projection["profiles"][0]
    if chart["source_cuts_in_log2"] != [-48, 68] or chart["rank_upper"] != grid["rank"]:
        raise ValueError("source cuts or chart differ from those used by the lift")
    exterior_derivative = upper(chart["omitted_remainder_upper"]) + upper(
        chart["reconstruction_norm_upper"]
    ) * upper(chart["omitted_extraction_upper"])
    result = dict(
        fixture_sha256=profile,
        schur_candidate_sha256=certificate["candidate_sha256"],
        weighted_coordinates=grid["input_coordinates"],
        actual_clipped_lift_norm_upper=norm.upper(),
        actual_clipped_center_norm_upper=residual.upper(),
        actual_unclipped_lift_norm_upper=norm.upper(),
        actual_unclipped_center_norm_upper=uncut_residual.upper(),
        native_finite_grid_defect_upper=upper(grid["original_state_finite_defect_upper"]),
        exterior_source_derivative_upper=exterior_derivative.upper(),
        exterior_source_preconditioned_defect_upper=(norm * exterior_derivative).upper(),
        continuum_inverse_defect_verified=False,
        admissible_defects={},
    )
    # Y+z*r+M*H*r^2/2 < r and z+M*H*r < 1.
    for label, r in (("spectral_tube", "2.23e-12"), ("profile_only", "9.9e-12")):
        radius = arb(r)
        if not radius < arb(variation["radius"]):
            raise ValueError("variation bound does not cover the requested tube")
        z_limit = (1 - residual / radius - norm * hessian * radius / 2).min(
            1 - norm * hessian * radius
        )
        if not z_limit > 0:
            raise ArithmeticError("no positive defect margin")
        uncut_limit = (1 - uncut_residual / radius - norm * hessian * radius / 2).min(
            1 - norm * hessian * radius
        )
        result["admissible_defects"][label] = dict(
            radius=r,
            sufficient_strict_limit=z_limit.lower(),
            unclipped_sufficient_strict_limit=uncut_limit.lower(),
        )
    return result


if __name__ == "__main__":

    def read(name):
        return json.loads(FIXTURE.with_name(name).read_bytes())

    with ctx.workprec(256):
        result = bound_lift(
            hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
            read("ccf2_inverse_schur_signed.json"),
            read("ccf2_center_whole_line.json"),
            read("ccf2_center_outer_response_17.json"),
            read("ccf2_continuum_bounds.json"),
            read("ccf2_inverse_projection.json"),
        )
        print(json.dumps(result, indent=2, default=lambda x: x.str(21)))
