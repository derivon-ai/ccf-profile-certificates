# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Combine frozen-profile signed integral receipts in sup |v|/(1+max(log y,0)).

Local primitives use their own left endpoints. Propagate the signed interval
at each joining point before taking the supremum over the next piece.
"""

import hashlib
import json
from fractions import Fraction

from ccf2_interval_proof import FIXTURE
from flint import arb, ctx, fmpq


def scalar(value):
    result = arb(value)
    if not result.is_finite():
        raise ValueError("nonfinite receipt enclosure")
    return result


def upper(value):
    bound = scalar(value)
    if not bound >= 0:
        raise ValueError("expected a nonnegative upper bound")
    return bound.upper()


def weight(y):
    return 1 + arb(y).max(1).log()


def combine(continuum, core, early, outer, digest, signed_origin=None, outer_response=None):
    origin_record = continuum["whole_line_curvature_and_velocity_projection"]
    far = continuum["far_defect"]
    if any(
        r["fixture_sha256"] != digest for r in (continuum, origin_record, far, core, early, outer)
    ):
        raise ValueError("input data refer to different frozen profiles")
    origin = origin_record["origin_defect"]
    a = fmpq(origin["cut"])
    if not (
        a == fmpq(1, 8) == fmpq(core["left"])
        and fmpq(core["right"]) == 2**17
        and early["start"] == 17
        and early["end"] == outer["start"] == 18
        and outer["end"] == far["cutoff_power_of_two"] == 68
    ):
        raise ValueError("residual receipts have gaps or incompatible anchors")
    with ctx.workprec(256):
        cap = upper(origin["log_flux_defect_L1_upper"])
        value = arb(0, cap)
        if signed_origin is not None:
            if signed_origin["fixture_sha256"] != digest or fmpq(signed_origin["cut"]) != a:
                raise ValueError("incompatible signed origin")
            left = scalar(signed_origin["signed_endpoint_lower"])
            right = scalar(signed_origin["signed_endpoint_upper"])
            if left > right:
                raise ValueError("reversed origin endpoints")
            value = value.intersection(left.union(right))
            cap = cap.min(upper(signed_origin["weighted_primitive_upper"]))
        worst = cap
        lower = abs(value).lower().max(0)
        pieces = [dict(left="0", right=str(a), sup_upper=cap, endpoint=value)]
        chunks = [
            (
                a,
                fmpq(core["right"]),
                core["anchored_weighted_displacement_upper"],
                core["endpoint_displacement"],
            )
        ]
        for row in (early, outer):
            chunks.append(
                (
                    fmpq(2 ** row["start"]),
                    fmpq(2 ** row["end"]),
                    row["signed_weighted_primitive_upper"],
                    row["signed_primitive_at_end"],
                )
            )
        for left, right, anchored, endpoint in chunks:
            inc = scalar(endpoint)
            cap = upper(anchored) + abs(value).upper() / weight(left)
            worst = worst.max(cap)
            # For any possible previous value, the difference of two true
            # endpoint values lower-bounds the global norm by triangle inequality.
            lower = lower.max(abs(inc).lower() / (weight(left) + weight(right)))
            value += inc
            if not value.is_finite():
                raise ArithmeticError("nonfinite accumulated endpoint")
            lower = lower.max(abs(value).lower() / weight(right))
            pieces.append(
                dict(left=str(left), right=str(right), sup_upper=cap.upper(), endpoint=value)
            )
        cap = upper(far["weighted_log_flux_primitive_upper"]) + abs(value).upper() / weight(
            chunks[-1][1]
        )
        worst = worst.max(cap)
        pieces.append(dict(left=str(chunks[-1][1]), right="infinity", sup_upper=cap.upper()))
        if not lower <= worst:
            raise ArithmeticError("incompatible upper and lower bounds")
        result = dict(
            fixture_sha256=digest,
            whole_line_unpreconditioned_norm_lower=lower.lower(),
            whole_line_unpreconditioned_norm_upper=worst.upper(),
            pieces=pieces,
        )
        if outer_response is not None:
            if (
                outer_response["fixture_sha256"] != digest
                or outer_response["source_anchor"] != "2^17"
                or outer_response["assumed_inverse_norm"] != 300
                or Fraction(str(outer_response["assumed_defect"])) != Fraction(2, 5)
            ):
                raise ValueError("incompatible preconditioned outer source")
            # q_core agrees with the full primitive up to 2^17; after 2^17 it
            # equals its constant endpoint. The norm weight is increasing there.
            core_norm = pieces[0]["sup_upper"].max(pieces[1]["sup_upper"])
            response = upper(outer_response["conditional_preconditioned_source_upper"])
            combined = 300 * core_norm + response
            result.update(
                core_constant_extension_norm_upper=core_norm.upper(),
                conditional_full_center_norm_upper=combined.upper(),
                conditional_center_budget_met=bool(combined < arb("1.33e-12")),
                assumed_preconditioner_norm=300,
                assumed_inverse_defect="0.4",
            )
            if result["conditional_center_budget_met"]:
                hessian = upper(origin_record["second_derivative_norm_upper"])
                second = 300 * hessian
                s = upper(outer_response["source_norm_upper"])
                propagated = upper(outer_response["jacobian_source_norm_upper"])
                limits = {}
                for name, target in (
                    ("spectral_tube", "2.23e-12"),
                    ("profile_existence", "9.9e-12"),
                ):
                    target_radius = arb(target)
                    if not target_radius < scalar(origin_record["radius"]):
                        raise ArithmeticError("target radius exceeds the curvature neighborhood")
                    per_norm = core_norm + propagated + hessian * target_radius**2 / 2
                    p_limit = ((arb("0.6") * target_radius - arb("1.4") * s) / per_norm).min(
                        arb("0.6") / (hessian * target_radius)
                    )
                    exact_inverse_limit = ((target_radius - s) / per_norm).min(
                        1 / (hessian * target_radius)
                    )
                    z_limit = ((target_radius - s - 300 * per_norm) / (target_radius + s)).min(
                        1 - second * target_radius
                    )
                    limits[name] = dict(
                        radius=target,
                        preconditioner_norm_limit_lower_at_zero_defect=exact_inverse_limit.lower(),
                        preconditioner_norm_limit_lower_at_defect_point4=p_limit.lower(),
                        inverse_defect_limit_lower_at_norm_300=z_limit.lower(),
                    )
                result["sufficient_inverse_bounds"] = limits
                # A positive margin over the linear radius Y/(1-Z0).
                radius = (combined * arb("1.01") / arb("0.6")).upper().min(arb("2.23e-12"))
                lipschitz = arb("0.4") + second * radius
                image = combined + (arb("0.4") + second * radius / 2) * radius
                if not (
                    radius < scalar(origin_record["radius"]) and lipschitz < 1 and image < radius
                ):
                    raise ArithmeticError("conditional radius fails nonlinear inclusion")
                result.update(
                    conditional_profile_requires_injective_preconditioner=True,
                    conditional_profile_radius_upper=radius.upper(),
                    conditional_newton_lipschitz_upper=lipschitz.upper(),
                    conditional_profile_rate_error_upper=(
                        radius * upper(origin_record["rate_first_variation_upper"])
                    ).upper(),
                )
        return result


def main():
    def read(name):
        return json.loads(FIXTURE.with_name(name).read_bytes())

    result = combine(
        read("ccf2_continuum_bounds.json"),
        read("ccf2_patch_flux.json"),
        read("ccf2_center_outer_17.json"),
        read("ccf2_center_outer.json"),
        hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        signed_origin=read("ccf2_center_origin_signed.json"),
        outer_response=read("ccf2_center_outer_response_17.json"),
    )
    print(json.dumps(result, indent=2, default=lambda a: a.str(21)))


if __name__ == "__main__":
    main()
