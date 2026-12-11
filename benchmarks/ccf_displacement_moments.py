# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line profile and phase moments for the rational displacement tests."""

from ccf_picard_check import potential_values
from flint import acb, arb


def moment_boxes(blocks, a, epsilon):
    """Enclose h_a=(2/π)∫yρ/(y²+a) and w_a=∫(2∫₀ʸρ−yρ)/(y²+a).

    The reference uses its Hardy potential. The only perturbation is a
    density error bounded by epsilon*min(y,y**(-1/2)) on the half-line.
    """
    a = acb(a)
    if not (epsilon >= 0 and abs(a) > 0):
        raise ValueError("require nonnegative density error and a nonzero pole parameter")
    root = a.sqrt()
    if not root.real > 0:
        raise ValueError("the pole must avoid the physical half-line")
    h, potential = potential_values(blocks, acb(0, 1) * root)
    origin = potential_values(blocks, arb(0))[1]
    w = arb.pi() * ((potential - origin) / root - h / 2)
    # |s+a| >= (s+|a|) cos(arg(a)/2), s>=0. The power majorant
    # integrates to π/(sqrt(2)*|a|^(1/4)); ∫min(y,y^(-1/2))/y=3.
    loss = abs(root) / root.real
    power_mass = arb.pi() / (arb(2).sqrt() * abs(root).sqrt())
    error_h = 2 * epsilon * loss * min(arb(3), power_mass.upper()) / arb.pi()
    error_w = 5 * epsilon * loss * power_mass

    def inflate(value, radius):
        pad = arb(0, radius.upper())
        return value + acb(pad, pad if not a.imag.is_zero() else arb(0))

    return inflate(h, error_h), inflate(w, error_w)
