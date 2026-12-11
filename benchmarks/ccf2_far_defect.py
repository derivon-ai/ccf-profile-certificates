# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Analytic enclosure of the normalized CCF2 log-flux defect on the outer ray."""

import argparse
import hashlib
import json

from ccf2_interval_proof import (
    FIXTURE,
    analytic_blocks,
    blended_panels,
    certify_density,
    frozen_fields,
    rational,
)
from ccf_proof_bounds import polynomial_majorants
from flint import acb, acb_poly, arb, ctx


def far_defect(model, exponent, bits):
    with ctx.workprec(bits):
        panels, blocks = blended_panels(model), analytic_blocks(model)
        start = arb(2) ** exponent
        if start < 2 * arb(panels[-1][0] + panels[-1][1]):
            raise ValueError("the ray must lie at least twice beyond the compact patches")
        rate = arb(rational(model["rate"]))
        dilation = 1 + rate
        alpha = 1 / dilation
        scale = (1 + rate / 2) / frozen_fields(panels, blocks, arb(0), 0)[2]
        sign = certify_density(panels, blocks)
        if exponent < 18:
            raise ValueError("ray begins before density sign coverage")
        rho_lower = -sign["scaled_tail_range"].upper()
        weight = 1 + start.log()
        linear = value = velocity = slope = arb(0)
        for index, (size, center, power, coefficients) in enumerate(blocks):
            decay = 1 - power
            delta = decay - alpha if index else arb(0)
            if index and not delta > 0:
                raise ArithmeticError("an exterior exponent failed to exceed the leading one")
            poly = acb_poly(coefficients)
            a = power * poly - acb_poly([1, 1]) * poly.derivative()
            # In s=1/y, the factors after removing y^(-decay) are analytic on
            # this disk, with t'=1+(i*size-center)*s. Expand around s=0.
            disk = 1 / (64 * (size + abs(center)))
            if not 1 / start < disk / 2:
                raise ValueError("the exterior cutoff lies too close to an analytic pole")
            low, high = arb(63) / 64, arb(65) / 64
            bound_w = 1 + 2 * size * disk / low
            pa = polynomial_majorants(a.coeffs(), bound_w)[0]
            pp = polynomial_majorants(poly.coeffs(), bound_w)[0]
            unit = size**decay
            a_disk = unit * low ** (-decay) * pa
            p_disk = unit * (low**power).max(high**power) * pp
            a_derivative = 2 * a_disk / disk
            phase = acb(0, arb.pi() * decay / 2).exp()
            a_at_zero = (phase * a(-1)).abs_upper() * unit
            p_at_zero = (phase * poly(-1)).abs_upper() * unit
            bound_a = a_at_zero + a_derivative / start
            bound_p = p_at_zero + 2 * p_disk / (disk * start)
            shift = start ** (-delta)
            # When the power nearly equals alpha, retain the small mismatch
            # in the W-weighted integral instead of dividing it away.
            mismatch = delta.min(1 / weight) if index else arb(0)
            linear += (
                dilation
                * shift
                * (mismatch * bound_a + a_derivative / ((1 + delta) * start * weight))
            )
            value += shift * bound_a
            velocity += shift * bound_p
            slope += shift * (decay * bound_a + a_derivative / start)
        compact = arb(0)
        for mid, half, poly in panels:
            extent = arb(mid + half)
            compact += 2 * arb(half) * extent * sum(abs(c) for c in poly.coeffs())
        compact *= 8 / (3 * arb.pi())
        drift = dilation - scale * (velocity / start**alpha + compact / start**2)
        if not (drift > 0 and rho_lower > 0):
            raise ArithmeticError("exterior normalization denominator was unresolved")
        # |HΩ| and |U/y| receive the same compact odd moment bound.
        nonlinear = (
            scale
            * (
                (value**2 + velocity * slope) / (alpha * start**alpha)
                + compact * (value + slope) / (2 * start**2)
            )
            / weight
        )
        return dict(
            cutoff_power_of_two=exponent,
            drift_lower=drift.lower(),
            scaled_density_lower=(scale * rho_lower).lower(),
            weighted_log_flux_primitive_upper=((linear + nonlinear) / (rho_lower * drift)).upper(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exponent", type=int, default=68)
    parser.add_argument("--bits", type=int, default=1280)
    args = parser.parse_args()
    raw = FIXTURE.read_bytes()
    report = far_defect(json.loads(raw)["profile"], args.exponent, args.bits)
    report["fixture_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, indent=2, default=lambda value: value.str(22)))


if __name__ == "__main__":
    main()
