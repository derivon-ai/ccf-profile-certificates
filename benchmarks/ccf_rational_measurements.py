# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Interval evaluation of signed sums of rational measurements on the half-line."""

from math import comb

import numpy as np
from ccf_outer_gram import interval
from flint import acb, arb
from omnibias.core.verified.interval_array import IntervalArray as IA


def product(z, w):
    return z[0] * w[0] - z[1] * w[1], z[0] * w[1] + z[1] * w[0]


def reciprocal(x, a):
    real = x + float(a.real)
    imag = IA.point(float(a.imag))
    den = real**2 + imag**2
    return real / den, -imag / den


def real_product(coeff, z):
    return interval(coeff.real) * z[0] - interval(coeff.imag) * z[1]


def rational_sum(x, terms):
    """Enclose Re(sum c/(s+a)^k) cellwise with a centered cubic and fourth-order remainder.

    All coefficients are exact dyadics or complex Arb intervals. Summing the
    signed midpoint slopes preserves cancellation between different poles.
    """
    degree = 3
    zero = IA.point(np.zeros(x.shape))
    sums = [zero] * (degree + 1)
    remainder = zero
    center = IA.point(x.mid)
    if np.any(center.lo <= 0):
        raise ValueError("positive cell midpoints are required")
    delta = x - center
    rel = delta / center
    for a, c, k in terms:
        if k < 1:
            raise ValueError("rational powers must be positive")
        if c.is_zero():
            continue
        pole = reciprocal(center, a)
        ratio = (-center * pole[0], -center * pole[1])
        power = pole
        for _ in range(1, k):
            power = product(power, pole)
        for order in range(degree + 1):
            sums[order] += comb(k + order - 1, order) * real_product(c, power)
            power = product(power, ratio)
        den = ((x + float(a.real)) ** 2 + IA.point(float(a.imag)) ** 2).sqrt()
        remainder += (
            interval(abs(c) * comb(k + degree, degree + 1)) / den**k * (delta / den) ** (degree + 1)
        )
    value = sums[-1]
    for coeff in reversed(sums[:-1]):
        value = value * rel + coeff
    return value + IA(-remainder.mag, remainder.mag)


def complex_coefficients(real_coeffs, order, count):
    """Re(c l) gives one real coefficient times Re(l) or Im(l)."""
    values = [acb(0) for _ in range(count)]
    for coeff, (j, kind) in zip(real_coeffs, order, strict=True):
        if kind not in ("real", "imag"):
            raise ValueError("unknown rational observation component")
        v = arb(float(coeff))
        values[j] += acb(v, 0) if kind == "real" else acb(0, -v)
    return values


def finite_combinations(table, poles, coeffs, moments, xfields, e_origin, b_origin):
    """Return both residuals, sharing the exact profile factors across all poles."""
    cn = 4 / (arb.pi() * table.h0)
    c_row = interval(cn) * table.dq / table.x
    phase = table.r * table.Wfactor
    z = complex(-3, -5)
    functions = [(a, c, 1) for a, c in zip(poles, coeffs, strict=True)]
    plain = rational_sum(table.x, functions)
    e_terms = [
        (z, acb(xfields[2], -xfields[3]), 1),
        (z, acb(xfields[4], -xfields[5]), 2),
        (0j, acb(-e_origin), 1),
        *((a, -c, k) for a, c, k in functions),
    ]
    error = (
        interval(xfields[0]) * c_row + interval(xfields[1]) * phase + rational_sum(table.x, e_terms)
    )
    moment_terms = [(a, c * h, 1) for (a, c, _), (h, _) in zip(functions, moments, strict=True)]
    drift_terms = [(a, c * acb(a), 2) for a, c, _ in functions]
    phase_moment = sum((c * w).real for c, (_, w) in zip(coeffs, moments, strict=True))
    adjoint = (
        (2 * table.dq - 1) * plain
        + 2 * table.d * rational_sum(table.x, drift_terms)
        + rational_sum(table.x, [*moment_terms, (0j, acb(-b_origin), 1)])
        - interval(phase_moment) * c_row
    )
    return error, adjoint
