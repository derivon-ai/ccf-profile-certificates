# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose model and quadrature-weight roundoff in the compressed CCF product rules."""

import argparse
import json

from ccf_output_inverse import weight
from ccf_picard_inverse import normalized_inverse_center
from ccf_projected_rules import basis
from ccf_schur_profile import FIXTURE
from flint import acb, arb, ctx, fmpq


def velocity(blocks, y):
    """Arb primitive alone; the derivative at this target is unnecessary."""
    result = arb(0)
    for scale, power, coeff in blocks:
        t = acb(1, -y / scale)
        w = 2 / t - 1
        p = acb(0)
        for c in reversed(coeff):
            p = p * w + c
        result -= (scale * t**power * p).imag
    return result


def density(blocks, y):
    """Arb positive-half-line Ω without constructing second derivatives."""
    result = arb(0)
    for scale, power, coeff in blocks:
        t = acb(1, -y / scale)
        w = 2 / t - 1
        p, dp = acb(0), acb(0)
        for c in reversed(coeff):
            dp, p = dp * w + p, p * w + c
        result -= (t ** (power - 1) * (power * p - 2 * dp / t)).imag
    return result


def audit(data, r, grid, src, vals, charges, m, targets, drift, mi, rate):
    if r <= 0 or r & (r - 1):
        raise ValueError("the proof needs a power-of-two refinement")
    blocks, _, moment = normalized_inverse_center(data)
    exact_rate = 2 * moment - 2
    b = 1 + exact_rate
    charge_sum = arb(0)
    density_error, source_max, moment_error = (arb(0) for _ in range(3))
    wl = 1 + ((arb(-32).exp() / 2) ** 2).log1p() / 2
    wr = 1 + ((arb(32).exp() / 2) ** 2).log1p() / 2
    for i, (lft, rgt) in enumerate(zip(src[:-1], src[1:], strict=True)):
        dx = arb(float(rgt - lft)) / r
        m_true = [arb(0), arb(0)]
        for k in range(r):
            frac = arb(fmpq(2 * k + 1, 2 * r))
            q = arb(float(lft)) + (k + arb(1) / 2) * dx
            y = q.exp() / 2
            o = density(blocks, y)
            if rgt <= -32:
                tv = (o * wl, arb(0))
            elif lft >= 32:
                tv = (o * wr, o * (q - 32))
            else:
                f = o * (1 + (y**2).log1p() / 2)
                tv = (f * (1 - frac), f * frac)
            source_max = max(source_max, (abs(tv[0]) + abs(tv[1])).upper())
            failed = arb(0)
            for j in (0, 1):
                failed += abs(tv[j] - arb(float(vals[i, k, j])))
                m_true[j] += tv[j]
            density_error = max(density_error, failed.upper())
        for j in (0, 1):
            moment_error += abs(arb(float(m[i, j])) + 2 * dx * m_true[j] / arb.pi())
        # Relative rounding of a non-exact elementary difference is at
        # most 2^-52 times its stored magnitude plus the subnormal bound.
        for x in charges[i].ravel():
            charge_sum += abs(arb(float(x)))
    charge_formation = (charge_sum * arb(2) ** -52 + charges.size * arb(2) ** -1022).upper()
    # For f supported on [-48,64], |r|≤(2/π)(||f||1+||f||∞).
    # The primitive of k has |P|<64 on these source/target intervals.
    rmax = 2 * 113 * source_max / arb.pi()
    mmax = 2 * 112 * source_max / arb.pi()
    # Remote negative panels use their stored affine moments directly.
    rerr = 2 * 113 * density_error / arb.pi() + 64 * charge_formation + moment_error
    amax, da, werr, sum_r, sum_m, error_r, error_m = (arb(0) for _ in range(7))
    for i, (lft, rgt) in enumerate(zip(grid[:-1], grid[1:], strict=True)):
        dx = arb(float(rgt - lft))
        m_true = arb(0)
        for k in range(2 * r + 1):
            q = arb(float(lft)) + k * dx / (2 * r)
            y = q.exp() / 2
            d = b - velocity(blocks, y) / y
            if not d > 0:
                raise ArithmeticError("sampled drift contains zero")
            simpson = 1 if k in (0, 2 * r) else (4 if k % 2 else 2)
            factor = simpson * dx / (6 * r)
            gr = factor * exact_rate / d**2
            gm = -2 * factor * (moment - 1 - d) / d**2
            m_true += gm
            error_r += abs(arb(float(targets[i, k, 2])) - gr)
            sum_r += abs(arb(float(targets[i, k, 2])))
            if k in (0, 2 * r):
                raw = 1 / arb(float(drift[i, k]))
                amax = max(amax, abs(raw).upper())
                da = max(da, abs(raw - 1 / d).upper())
                w_true = 1 / (1 + (y * y).log1p() / 2)
                w_float = 1 / arb(float(weight(lft if not k else rgt)))
                werr = max(werr, abs(w_true - w_float).upper())
        error_m += abs(arb(float(mi[i])) - m_true)
        sum_m += abs(arb(float(mi[i])))
    true_raw = 2 * (amax + da) * (rmax + mmax) + (sum_r + error_r) * rmax + (sum_m + error_m) * mmax
    # Bound every raw, normalized output and the independent slope once
    # the stored basis arrays are used in exact arithmetic. Charge formation
    # affects r alone. Each target path is contained in the full panel sum.
    err = 2 * (da * (rmax + mmax) + amax * (rerr + moment_error))
    err += error_r * rmax + sum_r * rerr + error_m * mmax + sum_m * moment_error
    err = err * (1 + abs(werr)) + werr * true_raw
    b_float = arb(float(1 + rate))
    slope = 2 * moment_error / b_float**2 + 2 * mmax * abs(1 / b_float**2 - 1 / b**2)
    if not (b_float > 0 and err.is_finite()):
        raise ArithmeticError("nonfinite model sensitivity")
    report = {
        "refinement": r,
        "input_density_max": source_max,
        "input_density_error": density_error,
        "signed_moment_error": moment_error,
        "source_charge_total_variation": charge_sum,
        "charge_formation_error": charge_formation,
        "endpoint_reciprocal_drift_max": amax,
        "outer_source_coefficient_mass": sum_r,
        "outer_moment_coefficient_mass": sum_m,
        "endpoint_weight_reciprocal_error": werr,
        "matrix_model_and_weight_error_upper": max(err.upper(), slope.upper()),
    }
    return {key: (item.upper() if isinstance(item, arb) else item) for key, item in report.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=int, default=64)
    args = parser.parse_args()
    data = json.loads(FIXTURE.read_text())
    with ctx.workprec(128):

        def print_fields(*inputs):
            for key, value in audit(*inputs).items():
                print(f"{key} = {value}", flush=True)

        basis(data, args.refinement, field_audit=print_fields)


if __name__ == "__main__":
    main()
