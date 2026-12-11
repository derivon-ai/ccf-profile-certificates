# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Combine the signed stationary adjoint, spatial tails, and nonlinear radii test."""

import argparse
import hashlib
import json
from pathlib import Path

from ccf2_branch_implication import verify as spectral_proof
from ccf2_branch_inclusion import row_batches
from ccf2_flux_rate import FLUX_POINTS, rates
from ccf2_interval_proof import FIXTURE, rational
from flint import arb, ctx


def upper(x):
    b = arb(x)
    if not (b.is_finite() and b >= 0):
        raise ArithmeticError("an error bound must be finite and nonnegative")
    return b.upper()


def complete_rows(records, interpolation, lift, additional=()):
    if lift["normalized_hats"] != interpolation["coarse_log_nodes"]:
        raise ValueError("incompatible coarse mesh and stationary preconditioner")
    # The first replay covers both limiting functionals and every finite
    # node. Subsequent batches can sharpen an indexed subset of these bounds.
    bounds = row_batches(records, interpolation, lift, full=True)
    for table in additional:
        for i, cost in row_batches(table, interpolation, lift, full=False).items():
            bounds[i] = min(bounds[i], cost)
    return max(bounds.values())


def combine(records, interpolation, lift, additional=()):
    with ctx.workprec(256):
        row = complete_rows(records, interpolation, lift, additional)
        provenance = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
        v = json.loads(FIXTURE.with_name("ccf2_continuum_bounds.json").read_bytes())[
            "whole_line_curvature_and_velocity_projection"
        ]
        if not provenance == v["fixture_sha256"] == lift["fixture_sha256"]:
            raise ValueError("incompatible stationary center and curvature")
        norm = upper(lift["norm_upper"])
        transfer = max(
            upper(interpolation[k + "_interpolation_upper"])
            for k in ("finite", "origin", "infinity")
        )
        tails = norm * upper(interpolation["derivative_input_and_anchor_truncation_upper"])
        z = row + transfer + tails
        radius = arb("2.23e-12")
        if not (arb(lift["log_density_radius"]).contains(radius) and radius < arb(v["radius"])):
            raise ValueError("Newton radius differs from the verified neighborhood")
        curvature = norm * upper(v["second_derivative_norm_upper"])
        image = upper(lift["center_image_upper"]) + z * radius + curvature * radius**2 / 2
        contraction = z + curvature * radius
        if not (image < radius and contraction < 1):
            raise ArithmeticError(
                f"whole-line radii test unresolved: image={image}, bound={contraction}"
            )
        # This calculation supplies its own stationary inclusion from the rows above.
        spectral = spectral_proof(include_stationary=False)
        tube = arb(spectral["assumes_smooth_stationary_profile_in_density_tube"])
        # At a fixed point r <= Y + Z*r + C*r²/2. The ball radius has
        # already been validated, so r² <= R*r gives an a posteriori bound.
        solution_norm = upper(lift["center_image_upper"]) / (1 - z - curvature * radius / 2)
        density = solution_norm * upper(v["density_first_variation_upper"])
        if not (density < tube and spectral["fixture_sha256"] == provenance):
            raise ArithmeticError("the stationary proof misses the physical spectral tube")
        d_rate = solution_norm * upper(v["rate_first_variation_upper"])
        rate = arb(v["exact_center_rate"]) + arb(0, d_rate.upper())
        left, right = map(arb, spectral["conditional_similarity_rate_interval"])
        if not left < rate < right:
            raise ArithmeticError("independent flux and stationary rate enclosures disagree")
        # Re-evaluate the observable with the actually obtained density error.
        # These six flux quotients contain neither a fitted growth rate nor
        # the origin moment equation used in the nonlinear contraction.
        with ctx.workprec(384):
            _, flux = rates(
                json.loads(FIXTURE.read_bytes())["profile"],
                density.upper(),
                [rational(x) for x in FLUX_POINTS],
            )
            if not flux.overlaps(rate):
                raise ArithmeticError("the recovered flux rate misses the nonlinear enclosure")
        return dict(
            fixture_sha256=provenance,
            correction_sha256=lift["correction_sha256"],
            metric_sha256=spectral["metric_sha256"],
            trial_sha256=spectral["trials_sha256"],
            finite_source_row_upper=row,
            unresolved_output_transfer_upper=transfer,
            truncated_source_transfer_upper=tails.upper(),
            whole_line_inverse_defect_upper=z.upper(),
            stationary_existence_verified=True,
            log_density_radius=radius,
            stationary_solution_norm_upper=solution_norm.upper(),
            newton_image_upper=image.upper(),
            contraction_constant_upper=contraction.upper(),
            density_error_upper=density.upper(),
            similarity_rate_interval=[rate.lower(), rate.upper()],
            independent_flux_rate_interval=[flux.lower(), flux.upper()],
            real_simple_growth_intervals=spectral["conditional_real_simple_growth_intervals"],
            weighted_odd_unstable_algebraic_count=spectral[
                "conditional_physical_unstable_algebraic_count"
            ],
            counterclockwise_retained_winding_radius_64=spectral[
                "conditional_counterclockwise_retained_winding_radius_64"
            ],
        )


def replay(rows, interpolation, lift, additional):
    inputs = [p.read_bytes() for p in [rows, *additional]]
    spatial, hat = interpolation.read_bytes(), lift.read_bytes()
    tables = [[json.loads(line) for line in data.splitlines()] for data in inputs]
    result = combine(tables[0], json.loads(spatial), json.loads(hat), tables[1:])
    result["signed_row_replay_sha256"] = [hashlib.sha256(d).hexdigest() for d in inputs]
    result["interpolation_record_sha256"] = hashlib.sha256(spatial).hexdigest()
    result["lift_record_sha256"] = hashlib.sha256(hat).hexdigest()
    return result


def archived_replay():
    import numpy as np
    from ccf2_stationary_hat import check

    lift_path = FIXTURE.with_name("ccf2_stationary_hat.json")
    saved = json.loads(lift_path.read_bytes())
    with (
        ctx.workprec(192),
        np.load(FIXTURE.with_name("ccf2_stationary_hat_dyadics.npz"), allow_pickle=False) as data,
    ):
        actual = check(data["x"], data["H"])
        if any(
            actual[k] != saved[k]
            for k in ("fixture_sha256", "coarse_nodes_sha256", "correction_sha256")
        ):
            raise ValueError("the stored preconditioner differs from the signed-row preconditioner")
        if any(not arb(saved[k]).contains(actual[k]) for k in ("norm_upper", "center_image_upper")):
            raise ArithmeticError("the finite-rank lift bounds failed dyadic replay")
    return replay(
        FIXTURE.with_name("ccf2_stationary_rows_coarse.jsonl"),
        FIXTURE.with_name("ccf2_stationary_interpolation.json"),
        lift_path,
        [FIXTURE.with_name("ccf2_stationary_rows_refined.jsonl")],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rows", type=Path, nargs="?", help="complete signed-row JSON Lines replay")
    cli.add_argument("interpolation", type=Path, nargs="?")
    cli.add_argument("lift", type=Path, nargs="?")
    cli.add_argument("--additional-rows", type=Path, nargs="+", default=[])
    args = cli.parse_args()
    if args.rows is None and not args.additional_rows:
        result = archived_replay()
    elif args.rows and args.interpolation and args.lift:
        result = replay(args.rows, args.interpolation, args.lift, args.additional_rows)
    else:
        cli.error("supply the row, spatial and lift records together")
    with ctx.workprec(192):
        print(json.dumps(result, indent=2, default=lambda x: x.str(22)))
