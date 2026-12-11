# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Bound the second derivative of the full log-density map on the normalized CCF ball."""

import argparse
import json
from math import factorial

from ccf_flux_matching import kernel_constants, profile_data_bounds
from ccf_normalized_defect import DEGREE, ROOT, certify, normalized_state
from ccf_proof_bounds import polynomial_majorants
from flint import arb, ctx


def log_weight(y):
    return 1 + (1 + y**2).log() / 2


def tail_integral(start, shift, decay, degree):
    """Integral of (x+shift)^degree exp(-decay*x) on [start, ∞)."""
    return (-decay * start).exp() * sum(
        factorial(degree)
        * (start + shift) ** (degree - k)
        / (factorial(degree - k) * decay ** (k + 1))
        for k in range(degree + 1)
    )


def curvature(data, normalized, cells, radius):
    if not radius > 0:
        raise ValueError("the log-density radius must be positive")
    rate, alpha, blocks = normalized_state(data)
    scale_lo, scale_hi = normalized["gauge_scale_lower"], normalized["gauge_scale_upper"]
    envelope = profile_data_bounds(data, rate)[0] * max(scale_hi, 1 / scale_lo.sqrt()).upper()
    c_alpha = arb(0)
    for scale, power, coeffs in blocks:
        p0, p1, _ = polynomial_majorants(coeffs, arb(1))
        c_alpha += (arb(scale) / scale_lo) ** alpha * (abs(power) * p0 + 2 * p1)
    small, large = cells[0][0] / scale_lo, cells[-1][1] / scale_hi
    shift, log_large, decay = log_weight(arb(1)), large.log(), alpha - radius
    if not decay > 2 / (log_large + shift):
        raise ValueError("the exterior second-variation majorant must decrease at the cutoff")
    moments, amplitudes, slopes, prefixes = [], [], [], []
    origin_slope = normalized["origin_density_slope_upper"] * scale_hi
    density_sensitivity = arb(0)
    for j in range(3):
        weight = log_weight(small)
        slope = origin_slope * weight**j * (radius * weight).exp()
        if j == 1:
            density_sensitivity = slope.upper()
        mass = slope * small
        sup = mass.upper()
        cumulative = []
        for left, right, _, density in cells:
            weight = log_weight(right / scale_lo)
            cap = density * weight**j * (radius * weight).exp()
            if j == 1:
                inverse_spatial_weight = max(
                    (scale_hi / left).upper(), (right / scale_lo).sqrt().upper()
                )
                density_sensitivity = max(
                    density_sensitivity, (cap * inverse_spatial_weight).upper()
                )
            mass += cap * (right / left).log()
            cumulative.append((2 * mass / arb.pi()).upper())
            sup = max(sup, cap.upper())
            slope = max(slope.upper(), (cap * scale_hi / left).upper())
        prefixes.append(cumulative)
        factor = c_alpha * (radius * shift).exp()
        mass += factor * tail_integral(log_large, shift, decay, j)
        cap = factor * (shift + log_large) ** j * large ** (-decay)
        if j == 1:
            if not (small < 1 < large and decay - arb(1) / 2 > 1 / (shift + log_large)):
                raise ArithmeticError(
                    "the exterior density sensitivity must decrease at the cutoff"
                )
            density_sensitivity = max(density_sensitivity, (cap * large.sqrt()).upper())
        moments.append((2 * mass / arb.pi()).upper())
        amplitudes.append(max(sup, cap.upper()))
        slopes.append(max(slope.upper(), (cap / large).upper()))
    # k=2*1_{v>0}+k0, k0>=0 and integral k0 = 2 in log coordinates.
    # d=2M-1-m. The step in m cancels one copy of M on the outer source.
    # |4-k| = 4-k + 2(k-4)_+. The spike is confined to |v|<1/16.
    h = arb(1) / 16
    coth = (h.exp() + 1) / (h.exp() - 1)
    if not h.exp() * coth.log() < 4 or not h.exp() * (3 / h).log() > 4:
        raise ArithmeticError("the signed kernel spike cutoff was not verified")
    spike = 2 * h * (h.exp() * (1 + (3 / h).log()) - 4)
    dd_initial = [m + 2 * spike * s / arb.pi() for m, s in zip(moments, amplitudes, strict=True)]
    dd_global = [c + m for c, m in zip(dd_initial, moments, strict=True)]
    near, far = kernel_constants()
    xi_slope = [near * s for s in slopes]
    xi_sup = [m + 2 * s / arb.pi() for m, s in zip(moments, amplitudes, strict=True)]
    max_a = rate / 2 + radius * moments[1]

    def terms(drift, dd):
        low = drift - radius * dd[1]
        if not low > 0:
            raise ArithmeticError("the perturbed global drift is unresolved")
        boundary = dd[2] / low + (dd[1] / low) ** 2

        def integrand(xi):
            return 2 * (
                xi[2] / low
                + (2 * xi[1] * dd[1] + xi[0] * dd[2]) / low**2
                + 2 * xi[0] * dd[1] ** 2 / low**3
            )

        ordinary = integrand((max_a, moments[1], moments[2]))
        return boundary, ordinary, integrand

    bounds = []
    gauge_low, gauge_high = scale_lo / 2, scale_hi / 2
    anchor = arb(0)
    for i, (left, right, drift, _) in enumerate(cells):
        dd = [dd_initial[j] + prefixes[j][i] for j in range(3)]
        boundary, ordinary, cancelled = terms(drift, dd)
        xi = [
            min(s.upper(), (b * right / scale_lo).upper())
            for s, b in zip(xi_sup, xi_slope, strict=True)
        ]
        inc = (right / left).log() * min(ordinary.upper(), cancelled(xi).upper())
        bounds.append((left, right, boundary, inc))
        if left <= gauge_high and right >= gauge_low:
            anchor = max(anchor, boundary.upper())
    if not anchor > 0:
        raise ArithmeticError("the integration mesh must cover the anchor")
    overall = arb(0)
    for negative in (True, False):
        accumulated = arb(0)
        for left, right, boundary, inc in reversed(bounds) if negative else bounds:
            if (negative and left > gauge_high) or (not negative and right < gauge_low):
                continue
            accumulated += inc
            overall = max(
                overall, ((anchor + boundary + accumulated) / log_weight(left / scale_hi)).upper()
            )
        if negative:
            boundary, _, cancelled = terms(normalized["origin_drift_lower"], dd_global)
            overall = max(
                overall, (anchor + boundary + accumulated + small * cancelled(xi_slope)).upper()
            )
        else:
            drift = 1 + rate - far * envelope / large.sqrt()
            boundary, ordinary, _ = terms(drift, dd_global)
            overall = max(
                overall, ((anchor + boundary + accumulated) / log_weight(large) + ordinary).upper()
            )
    return {
        "radius": radius,
        "first_moment_bound": moments[1],
        "density_sensitivity_upper": density_sensitivity,
        "drift_first_variation_bound": dd_global[1],
        "second_derivative_norm_upper": overall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=160)
    parser.add_argument("--radius", default="0.00001")
    args = parser.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    old = ctx.cap
    try:
        ctx.cap = DEGREE + 2
        with ctx.workprec(args.bits):
            cells = []
            normalized = certify(data, curvature_cells=cells)
            for key, value in curvature(data, normalized, cells, arb(args.radius)).items():
                print(f"{key} = {value}")
    finally:
        ctx.cap = old


if __name__ == "__main__":
    main()
