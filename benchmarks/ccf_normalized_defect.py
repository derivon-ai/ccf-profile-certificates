# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Rigorous whole-line CCF defect for the origin- and gauge-normalized log map.

For g=log(-Ω/y), d=1+λ-U/y, the normalized map fixes g(a)=log(1/(20a))
and has derivative -d'/d+(λ/d-2)/y. Thus (g-Tg)'=R/(Ω y d).
We enclose the integral of its absolute value on the positive half-line.
Both profiles are even in this variable. An exact spatial dilation that
enforces the gauge preserves the integral by change of variables.
The optional weighted certificate integrates the signed defect from the
exact gauge and encloses its supremum after division by 1+log(1+y²)/2.

Requires python-flint. All saved coefficients are interpreted as binary64.
"""

import argparse
import json
from typing import NamedTuple

from ccf_proof_bounds import ROOT, disk_fields, polynomial_majorants, potential_fields, terms
from flint import acb, arb, arb_series, ctx, fmpq

DEGREE = 24
ORIGIN_EXPONENT = -6
TAIL_EXPONENT = 60
MATCHING_START = -12
MATCHING_END = 24


def normalized_state(data):
    """Enforce λ=2HΩ(0)-2 algebraically inside the frozen coefficient family."""
    orders = data["tail_orders"]
    if any(type(k) is not int or k < 2 for k in orders):
        raise ValueError("every tail exponent must have order at least two")
    coefficients = [arb(v) for v in data["coefficients"]]
    tail, core = coefficients[: len(orders)], coefficients[len(orders) :]
    # HΩ(0)=C-B/(1+λ), directly from t=1 and w=1 at the origin.
    c = sum((1 - 2 * j) * value for j, value in enumerate(core)) + sum(tail)
    b = sum(core) + sum(k * value for k, value in zip(orders, tail, strict=True))
    linear = 3 - 2 * c
    constant = 2 - 2 * c + 2 * b
    if not constant < 0:
        raise ValueError("the normalization quadratic needs a unique positive root")
    rate = (-linear + (linear**2 - 4 * constant).sqrt()) / 2
    alpha = 1 / (1 + rate)
    if not 0 < alpha < 1:
        raise ValueError("normalized tail exponent must be strictly between zero and one")
    return rate, alpha, terms(data, [1 - alpha, *(1 - j * alpha for j in orders)])


def gauge_bracket(blocks):
    """Existence of an s in the reported interval with Ω(s/2)=-1/20."""
    delta = arb(2) ** -36
    target = -arb(fmpq(1, 20))
    left, right = 1 - delta, 1 + delta
    left_value = potential_fields(blocks, left / 2, arb(1), 1)[0][0]
    right_value = potential_fields(blocks, right / 2, arb(1), 1)[0][0]
    if not left_value > target > right_value:
        raise ValueError("the exact spatial gauge could not be bracketed")
    return left, right


def _disk_bounds(blocks, dilation, center, radius):
    u_max, o_max, b_max = disk_fields(blocks, center, radius)
    r_max = (1 + o_max) * o_max + (dilation * (center + radius) + u_max) * b_max
    return o_max, b_max, o_max, u_max, r_max


def cell_fields(blocks, dilation, center, half):
    omega, slope, h, u = potential_fields(blocks, center, half, DEGREE)
    y = arb_series([center, half], prec=DEGREE)
    residual = (1 - h) * omega + (dilation * y - u) * slope
    return (omega, slope, h, u, residual), _disk_bounds(blocks, dilation, center, 4 * half)


def series_majorant(jet, disk_bound, first):
    """Bound the jet after exact removal of terms of degree less than first.

    For |z|≤1, division by z**first preserves the same Cauchy remainder
    bound since the enclosing analytic disk has radius four in z.
    """
    return sum((jet[k].abs_upper() for k in range(first, DEGREE)), arb(0)) + disk_bound / (
        3 * 4 ** (DEGREE - 1)
    )


def series_range(jet, disk_bound):
    return jet[0] + arb(0, series_majorant(jet, disk_bound, 1).upper())


def origin_bounds(blocks, dilation, end):
    """Check the exact origin identity when the parameters are supplied independently.

    Algebraically dependent interval inputs require the normalized construction
    in certify(). Interval overlap alone does not establish an exact identity.
    """
    h0 = sum(
        power * sum(coeffs) - 2 * sum(k * v for k, v in enumerate(coeffs))
        for _, power, coeffs in blocks
    )
    if not (1 + dilation - 2 * h0).is_zero():
        raise ValueError("origin coefficients lack an exact normalization identity")
    return _normalized_origin_bounds(blocks, dilation, end)


def _normalized_origin_bounds(blocks, dilation, end):
    """Requires the identity 1+dilation=2HΩ(0) for the exact input."""
    jets, bounds = cell_fields(blocks, dilation, arb(0), end)
    _, slope, h, _, residual = jets
    slope_range = series_range(slope, bounds[1])
    omega_floor = -slope_range.upper()
    drift_floor = (dilation - series_range(h, bounds[2])).lower()
    if not min(omega_floor, drift_floor) > 0:
        raise ValueError("positive origin denominator was not verified")
    # R is odd. Its linear coefficient is Ω'(0)(2+λ-2HΩ(0)), exactly zero.
    # |R|≤C(y/end)^3, -Ω≥omega_floor*y, D≥drift_floor*y.
    for k in range(3):
        if not residual[k].contains(0):
            raise ValueError("normalized origin coefficients contradict exact cancellation")
    integral = series_majorant(residual, bounds[4], 3) / (2 * end * omega_floor * drift_floor)
    return integral, drift_floor, -slope_range.lower()


class SignedCell(NamedTuple):
    left: arb
    right: arb
    increment: arb
    from_left: arb
    from_right: arb
    slope_bound: arb


def _polynomial(coefficients, z):
    result = arb(0)
    for coefficient in reversed(coefficients):
        result = result * z + coefficient
    return result


def signed_cell(jets, bounds, dilation, center, half, denominator_floor, *, origin=False):
    """Enclose all signed primitives on one cell, including both directions.

    With x=center+half*z, b=Ω*((1+λ)x-U), and Q the Taylor polynomial
    of half*R/b, the analytic function half*R-b*Q vanishes through the
    degree of Q. Its |z|=8 disk bound and a real-axis lower bound on |b| give
    a uniform integrand error. This needs no complex zero-free disk for b.
    At the origin the caller must establish the exact identities R=O(z³)
    and b=O(z²), and supply a lower bound on |b/z²| on [0,1].
    """
    if not denominator_floor > 0:
        raise ValueError("signed integration requires a positive denominator floor")
    omega, _, _, velocity, residual = jets
    x = arb_series([center, half], prec=DEGREE)
    num = half * residual
    den = omega * (dilation * x - velocity)
    num_bound = half * bounds[4]
    den_bound = bounds[0] * (dilation * (center + 8 * half) + bounds[3])
    first = 0
    if origin:
        # Both Ω and D vanish at zero. The normalized R is O(z³).
        # Remove their common z². On |z|=8 this divides the majorants by 64.
        first = 2
        num_bound /= 64
        den_bound /= 64
    order = DEGREE - first
    numerator = arb_series([num[k] for k in range(first, DEGREE)], prec=order)
    denominator = arb_series([den[k] for k in range(first, DEGREE)], prec=order)
    quotient = numerator / denominator
    coefficients = [quotient[k] for k in range(order)]
    if origin:
        # The two exact algebraic zeros of the denominator and three of the
        # numerator are proved by the normalized-state construction.
        if not all(num[k].contains(0) for k in range(3)) or not all(
            den[k].contains(0) for k in range(2)
        ):
            raise ValueError("signed origin quotient contradicts exact normalization")
        coefficients[0] = arb(0)
    disk_q = sum((c.abs_upper() * 8**k for k, c in enumerate(coefficients)), arb(0))
    error = (num_bound + den_bound * disk_q) / (7 * 8 ** (order - 1) * denominator_floor)
    start, end = arb(0 if origin else -1), arb(1)
    primitive = [arb(0), *(c / (j + 1) for j, c in enumerate(coefficients))]
    v0, v1 = _polynomial(primitive, start), _polynomial(primitive, end)
    value_range = v0
    for k in range(8):
        a = start + (end - start) * k / 8
        b = start + (end - start) * (k + 1) / 8
        interval = a.union(b)
        # On [0,1] Q=z*(Q/z) in the normalized origin cell. A constant
        # sign gives the exact extremal locations of the polynomial primitive.
        derivative_sign = _polynomial(coefficients[1:] if origin else coefficients, interval)
        if derivative_sign.contains(0):
            value_range = value_range.union(_polynomial(primitive, interval))
        else:
            value_range = value_range.union(_polynomial(primitive, a))
            value_range = value_range.union(_polynomial(primitive, b))
    uncertainty = arb(0, ((end - start) * error).upper())
    derivative = sum((c.abs_upper() for c in coefficients), arb(0)) + error
    return SignedCell(
        center + half * start,
        center + half * end,
        v1 - v0 + uncertainty,
        value_range - v0 + uncertainty,
        value_range - v1 + uncertainty,
        (derivative / half).upper(),
    )


def cell_bounds(blocks, dilation, left, half, *, signed_cells=None):
    center = left + half
    right = center + half
    jets, bounds = cell_fields(blocks, dilation, center, half)
    omega_range = series_range(jets[0], bounds[0])
    omega_floor = -omega_range.upper()
    drift_floor = (dilation - series_range(jets[3], bounds[3]) / left.union(right)).lower()
    if not min(omega_floor, drift_floor) > 0:
        raise ValueError(f"positive denominator was not verified on [{left}, {right}]")
    integral = (
        series_majorant(jets[4], bounds[4], 0) * (right / left).log() / (omega_floor * drift_floor)
    )
    if signed_cells is not None:
        wider_bounds = _disk_bounds(blocks, dilation, center, 8 * half)
        signed_cells.append(
            signed_cell(
                jets, wider_bounds, dilation, center, half, omega_floor * drift_floor * left
            )
        )
    return integral, drift_floor, -omega_range.lower()


def tail_constants(blocks, start, dilation, alpha):
    """Check exact exponent alignment for independently supplied input parameters."""
    if not (
        blocks
        and 0 < alpha < 1
        and (dilation * alpha - 1).is_zero()
        and (1 - blocks[0][1] - alpha).is_zero()
        and all(1 - power >= 2 * alpha for _, power, _ in blocks[1:])
    ):
        raise ValueError("tail exponents lack exact dilation cancellation or sufficient decay")
    return _aligned_tail_constants(blocks, start, dilation, alpha)


def _aligned_tail_constants(blocks, start, dilation, alpha):
    """Scaled constants for η=start/y on the exterior half-line.

    q=1-p has q=α on the core and q≥2α on other blocks. With X=s/start,
    |1/t|≤Xη and |t|^(-q)≤X^q η^q. For real y, |w|=1.
    The returned bounds are -Ω≥floor*η^α, d≥drift, and |R|≤bound*η^(2α).
    """
    negative_omega = arb(0)
    velocity, value, derivative, linear = (arb(0) for _ in range(4))
    unit = arb(0).union(1)
    for index, (scale, power, coefficients) in enumerate(blocks):
        q = 1 - power
        x = arb(scale) / start
        weight = x**q
        p0, p1, p2 = polynomial_majorants(coefficients, arb(1))
        velocity += (1 + x**2).sqrt() * weight * p0
        value += weight * (abs(power) * p0 + 2 * x * p1)
        derivative += weight * (abs(power * q) * p0 + 4 * q * x * p1 + 4 * x**2 * p2)
        # The core's 1-dilation*q vanishes identically. Each remaining
        # term there gains an extra η, giving α+1≥2α. Tail blocks have q≥2α.
        mismatch = arb(0) if index == 0 else abs(1 - dilation * q)
        linear += weight * (
            abs(power) * (mismatch + dilation * q * x) * p0
            + (2 + 4 * dilation * q) * x * p1
            + 4 * dilation * x**2 * p2
        )

        # Retain the phase, including the leading amplitude, in -Ω/η^α.
        # t=(y/s)(v-i), v=s/y. Principal powers obey this factorization.
        v = arb(0).union(x)
        phase = acb(v, -1)
        inv_t = v / phase
        w = 2 * inv_t - 1
        poly, deriv = acb(0), acb(0)
        for coeff in reversed(coefficients):
            deriv, poly = deriv * w + poly, poly * w + coeff
        component = weight * (phase ** (-q) * (power * poly - 2 * inv_t * deriv)).imag
        negative_omega += component if index == 0 else unit * component

    floor = negative_omega.lower()
    drift = (dilation - velocity).lower()
    if not min(floor, drift) > 0:
        raise ValueError("positive tail denominator was not verified")
    return floor, drift, linear + velocity * derivative + value**2


def record_octave(octaves, exponent, drift, density):
    if MATCHING_START <= exponent < MATCHING_END:
        if exponent in octaves:
            old_drift, old_density = octaves[exponent]
            drift = min(old_drift, drift)
            density = max(old_density, density)
        octaves[exponent] = (drift, density)


def _log_weight(y):
    return 1 + (1 + y * y).log() / 2


def weighted_defect(cells, anchor, lo, hi, exterior):
    """Enclose |g-Tg|/w(y) on all y, with certificate cells in x=s*y."""
    # The exact anchor in x is s/2. Enclose the short integral from s/2 to 1/2.
    previous, following = cells[anchor - 1 : anchor + 1]
    if not (previous.left <= lo / 2 and following.right >= hi / 2):
        raise ValueError("gauge interval exceeds the two central cells")
    displacement = max(1 - lo, hi - 1) / 2
    gauge_error = displacement * max(previous.slope_bound, following.slope_bound)
    gauge_value = arb(0, gauge_error.upper())
    lower, upper = arb(0), arb(0)
    # Physical y edges correspond to integer q=log(2y) in the source tables.
    edges = [arb(j).exp() / 2 for j in range(-48, 65)]
    local = [arb(0) for _ in edges[:-1]]
    for forward in (False, True):
        value = gauge_value
        indices = range(anchor, len(cells)) if forward else reversed(range(anchor))
        for i in indices:
            cell = cells[i]
            primitive = value + (cell.from_left if forward else cell.from_right)
            pointwise = (primitive.abs_upper() / _log_weight(cell.left / hi)).upper()
            upper = max(upper, pointwise)
            for j, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
                if not (cell.right < start * lo or cell.left > end * hi):
                    local[j] = max(local[j], pointwise)
            value += cell.increment if forward else -cell.increment
            endpoint = cell.right if forward else cell.left
            lower = max(lower, (value.abs_lower() / _log_weight(endpoint / lo)).lower())
        if forward:
            tail = (value.abs_upper() + exterior) / _log_weight(cells[-1].right / hi)
            upper = max(upper, tail.upper())
            for j, end in enumerate(edges[1:]):
                if not end * hi < cells[-1].right:
                    local[j] = max(local[j], tail.upper())
    return {
        "weighted_log_defect_Y_lower": lower,
        "weighted_log_defect_Y_upper": upper,
        "weighted_log_defect_per_source_slab_upper": local,
        "weighted_log_gauge_integral_error_upper": gauge_error.upper(),
    }


def certify(
    data, subdivisions=48, *, matching_octaves=None, weighted_log=False, curvature_cells=None
):
    """Optionally enclose (inf d, sup |Ω|/min(y,y^-1/2)) for each matching octave.

    The octaves cover all spatial dilations in the gauge bracket, including 1.
    """
    if subdivisions <= 0:
        raise ValueError("positive subdivision count required")
    rate, alpha, blocks = normalized_state(data)
    dilation = 1 + rate
    lo, hi = gauge_bracket(blocks)
    # normalized_state derives the two exact cancellations algebraically;
    # representing the algebraic root by a ball loses those dependencies.
    origin, origin_drift, origin_density = _normalized_origin_bounds(
        blocks, dilation, arb(2) ** ORIGIN_EXPONENT
    )
    if matching_octaves is not None:
        # For t=s*y, w(t)/w(y)≤max(s,s^-1/2). Scaling can also move a
        # cell across either adjacent octave boundary.
        scale_factor = max(hi, 1 / lo.sqrt()).upper()
        if not lo > 1 / (1 + arb(1) / (2 * subdivisions)) or not hi < 1 + arb(1) / subdivisions:
            raise ValueError("gauge dilation spans more than one neighboring cell")
        for exponent in range(MATCHING_START, ORIGIN_EXPONENT + 1):
            record_octave(matching_octaves, exponent, origin_drift, (origin_density * hi).upper())
    signed_cells = None
    if weighted_log:
        end = arb(2) ** ORIGIN_EXPONENT
        jets, bounds = cell_fields(blocks, dilation, arb(0), end)
        slope_floor = -series_range(jets[1], bounds[1]).upper()
        wider_bounds = _disk_bounds(blocks, dilation, arb(0), 8 * end)
        signed_cells = [
            signed_cell(
                jets,
                wider_bounds,
                dilation,
                arb(0),
                end,
                end**2 * slope_floor * origin_drift,
                origin=True,
            )
        ]
    interior = arb(0)
    for exponent in range(ORIGIN_EXPONENT, TAIL_EXPONENT):
        start = arb(2) ** exponent
        half = start / (2 * subdivisions)
        for k in range(subdivisions):
            left = start + 2 * k * half
            integral, drift, omega = cell_bounds(
                blocks, dilation, left, half, signed_cells=signed_cells
            )
            interior += integral
            if curvature_cells is not None and exponent < 24:
                curvature_cells.append((left, left + 2 * half, drift, omega))
            if matching_octaves is not None and exponent <= MATCHING_END:
                right = left + 2 * half
                density = omega / left if exponent < 0 else omega * right.sqrt()
                density = (density * scale_factor).upper()
                record_octave(matching_octaves, exponent, drift, density)
                if k == 0:
                    record_octave(matching_octaves, exponent - 1, drift, density)
                if k == subdivisions - 1:
                    record_octave(matching_octaves, exponent + 1, drift, density)
    tail_floor, tail_drift, tail_bound = _aligned_tail_constants(
        blocks, arb(2) ** TAIL_EXPONENT, dilation, alpha
    )
    # Integral of η^α dy/y on [start, infinity) is 1/α.
    exterior = tail_bound / (alpha * tail_floor * tail_drift)
    report = {
        "precision_bits": ctx.prec,
        "normalized_lambda": rate,
        "gauge_scale_lower": lo,
        "gauge_scale_upper": hi,
        "covered_finite_cells": (TAIL_EXPONENT - ORIGIN_EXPONENT) * subdivisions,
        "tail_start": 2**TAIL_EXPONENT,
        "origin_integral_upper": origin.upper(),
        "origin_drift_lower": origin_drift,
        "origin_density_slope_upper": origin_density,
        "interior_integral_upper": interior.upper(),
        "exterior_integral_upper": exterior.upper(),
        "normalized_log_defect_Y_upper": (origin + interior + exterior).upper(),
    }
    if signed_cells is not None:
        anchor = 1 + (-1 - ORIGIN_EXPONENT) * subdivisions
        report.update(weighted_defect(signed_cells, anchor, lo, hi, exterior))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=160)
    parser.add_argument("--subdivisions", type=int, default=48)
    parser.add_argument("--weighted-log", action="store_true", help="bound the weighted sup norm")
    args = parser.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    with ctx.workprec(args.bits):
        old_cap = ctx.cap
        try:
            ctx.cap = DEGREE + 2
            report = certify(data, args.subdivisions, weighted_log=args.weighted_log)
        finally:
            ctx.cap = old_cap
        for key, value in report.items():
            print(f"{key} = {value}")
        defect = report["normalized_log_defect_Y_upper"]
        if not defect.is_finite() or not defect < arb("1.03e-7"):
            raise SystemExit("the requested whole-line normalized defect bound did not close")


if __name__ == "__main__":
    main()
