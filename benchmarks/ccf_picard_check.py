# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
r"""Test a necessary contraction inequality for the whole-line CCF Picard map.

Let M=HΩ(0), b=2M-1, a=1/2. For the log-gauge map in
docs/ccf-proof-obligations.md, the coefficient of log(y) in the output is
-(1+1/b). Indeed the integrand tends to -(1+1/b)/y with an integrable
remainder for smooth odd algebraically decaying Hardy profiles. This also
holds after a rational bounded perturbation with smooth real boundary values.

For Ω_ε=Ω(1+εv), with v(a)=0 and 0≤v≤1, the input log-increment
log(1+εv) has norm at most log(1+ε) in

    ||g|| = sup_{y>0} |g(y)| / (1+log(1+y²)/2).

The output norm is at least the absolute change in its log(y) coefficient.
Here M_ε=M+εδM exactly. Taking ε↓0 proves the lower bound
2|δM|/b² for any local Lipschitz constant in this metric. This directional
bound applies already on smooth gauge-preserving inputs on which the map
is defined. A map with an independently preconditioned tail exponent
requires its own estimate.

The frozen potential is multiplied by a positive constant to enforce the
exact rational gauge. Arb interprets the stored binary64 inputs as dyadics.
"""

import argparse
import json
from pathlib import Path

from ccf_proof_bounds import disk_fields, terms
from flint import acb, arb, ctx, fmpq

ROOT = Path(__file__).resolve().parents[1]


def potential_values(blocks, z):
    """Return iG'(z) and G(z), enclosing both for interval arguments."""
    first, potential = acb(0), acb(0)
    for scale, power, coefficients in blocks:
        t = 1 - acb(0, 1) * z / scale
        w = 2 / t - 1
        polynomial, derivative = acb(0), acb(0)
        for coefficient in reversed(coefficients):
            derivative = derivative * w + polynomial
            polynomial = polynomial * w + coefficient
        factor = t ** (power - 1)
        first += factor * (power * polynomial - 2 * derivative / t)
        potential += scale * t * factor * polynomial
    return first, potential


def cauchy_value(blocks, z):
    """Return iG'(z); its real part on the real axis is HΩ."""
    return potential_values(blocks, z)[0]


def notch_moment(blocks, gauge_y, width):
    r"""Compute H(Ωv)(0) for v=(y²-a²)²/[(y²-a²)²+d²].

    With u=y², z=a²+i d, A=a⁴/(a⁴+d²), B=i d/(2z), partial fractions
    give v=A+B u/(u-z)+conj(B)u/(u-conj(z)). For Im ζ>0,
    -(2/π)∫₀^∞ tΩ(t)/(t²-ζ²)dt = iG'(ζ) by oddness and the Cauchy
    formula for the decaying analytic derivative. At ζ=0 this is M.
    """
    if not (gauge_y > 0 and width > 0):
        raise ValueError("positive gauge coordinate and notch width required")
    z = acb(gauge_y**2, width)
    a0 = gauge_y**4 / (gauge_y**4 + width**2)
    residue = acb(0, width) / (2 * z)
    return a0 * cauchy_value(blocks, 0).real + 2 * (residue * cauchy_value(blocks, z.sqrt())).real


def shape_gain(blocks, gauge_y, correction, moment, dilation, cells_per_unit):
    r"""Directional derivative with both the gauge and the Hilbert moment fixed.

    Set v_s=(y²-a²)/(y²+s²) and choose v=v_3-k v_4 so H(Ωv)(0)=0.
    With h_s=Re(iG'(is)), the Cauchy formula gives
    H(Ωv_s)=v_s h+(s²+a²)h_s/(y²+s²). Indeed division of the analytic
    signal by z²+s² introduces one upper-half-plane pole; subtract i h_s
    from its numerator to cancel that pole without changing its real
    boundary value. This identity also holds for the gauge-corrected fields.

    Write δV'=H(Ωv), δV(0)=0 and D=by-U. At fixed M the Picard integrand
    has variation δV'/D + (h-1)δV/D². Since D'=b-h, integration gives
    [δV/D] from a to y plus (b-1) ∫ δV/D². We enclose it at y=7/2.
    """
    if cells_per_unit < 2 or cells_per_unit % 2:
        raise ValueError("cells per unit must be a positive even integer")
    dy = arb(fmpq(1, cells_per_unit))
    a2 = gauge_y**2
    h3 = correction * cauchy_value(blocks, acb(0, 3)).real
    h4 = correction * cauchy_value(blocks, acb(0, 4)).real

    def variant_moment(s, hs):
        return ((s**2 + a2) * hs - a2 * moment) / s**2

    ratio = variant_moment(3, h3) / variant_moment(4, h4)
    if not ratio.is_finite():
        raise ArithmeticError("the moment ratio was not enclosed")

    def direction(y2):
        # Combine before evaluation to control loss from near-cancellation.
        return (y2 - a2) * ((1 - ratio) * y2 + 16 - 9 * ratio) / ((y2 + 9) * (y2 + 16))

    def weight(y2):
        return 1 + (1 + y2).log() / 2

    # Bound |v|/weight on [0,16], then use t=1/y² on the entire tail.
    norm, uniform_norm = arb(0), arb(0)
    for j in range(16 * 64):
        y = arb(fmpq(j, 64)).union(arb(fmpq(j + 1, 64)))
        magnitude = abs(direction(y**2)).upper()
        uniform_norm = max(uniform_norm, magnitude)
        norm = max(norm, (magnitude / weight(y**2)).upper())
    t = arb(0).union(arb(fmpq(1, 256)))
    tail = (1 - a2 * t) * ((1 - ratio) + (16 - 9 * ratio) * t) / ((1 + 9 * t) * (1 + 16 * t))
    uniform_norm = max(uniform_norm, abs(tail).upper())
    norm = max(norm, (abs(tail) / weight(arb(256))).upper())

    # On the real line |w_s|=1 and |t_s|≥1. All powers in the first
    # and second derivative majorants are negative, so their origin bounds
    # apply everywhere. Use these scalar Lipschitz bounds around point
    # evaluations to avoid interval dependency in complex Horner iteration.
    _, max_first, max_second = disk_fields(blocks, arb(0), arb(0))
    half = dy / 2
    delta_velocity = arb(0)
    integral = arb(0)
    start = cells_per_unit // 2
    stop = 7 * cells_per_unit // 2
    for j in range(stop):
        y = (j * dy).union((j + 1) * dy)
        y2 = y**2
        signal, potential = potential_values(blocks, (2 * j + 1) * half)
        h = correction * (signal.real + arb(0, (max_second * half).upper()))
        drift = dilation * y + correction * (potential.imag + arb(0, (max_first * half).upper()))
        dh = direction(y2) * h + (9 + a2) * h3 / (y2 + 9) - ratio * (16 + a2) * h4 / (y2 + 16)
        if j == start:
            delta_at_gauge = delta_velocity
        if j >= start:
            if not drift > 0:
                raise ArithmeticError("local interval drift contains zero; refine the cells")
            within = delta_velocity + arb(0).union(dy) * dh
            integral += dy * within / drift**2
        delta_velocity += dy * dh

    def drift_at(y):
        return dilation * y + correction * potential_values(blocks, y)[1].imag

    end = arb(fmpq(7, 2))
    output = delta_velocity / drift_at(end) - delta_at_gauge / drift_at(gauge_y)
    output += (dilation - 1) * integral
    return {
        "shape_moment_ratio": ratio,
        "shape_input_norm_upper": norm,
        "shape_output_at_7_over_2": output,
        "shape_direction_gain_lower": (abs(output) / weight(end**2) / norm).lower(),
        "shape_uniform_gain_lower": (abs(output) / uniform_norm).lower(),
        "shape_identity_minus_picard_at_7_over_2": direction(end**2) - output,
    }


def contraction_obstruction(data, cells_per_unit=256):
    """Enclose the directional gain after normalizing to Ω(1/2)=-1/20."""
    origin = arb(0)
    gauge_y = arb(fmpq(1, 2))
    target = arb(fmpq(-1, 20))
    alpha = 1 / (1 + arb(data["lambda"]))
    blocks = terms(data, [1 - alpha, *(1 - k * alpha for k in data["tail_orders"])])
    # Ω=-Re G'=-Im(iG'), HΩ=-Im G'=Re(iG').
    correction = target / -cauchy_value(blocks, gauge_y).imag
    moment = correction * cauchy_value(blocks, origin).real
    dilation = 2 * moment - 1
    if not (correction > 0 and dilation > 0):
        raise ValueError("the supplied profile requires a positive gauge correction and dilation")

    def gain(width):
        variation = correction * notch_moment(blocks, gauge_y, width)
        return 2 * abs(variation) / dilation**2

    shape = shape_gain(blocks, gauge_y, correction, moment, dilation, cells_per_unit)
    narrow_gain = gain(arb(fmpq(1, 256)))
    # E takes the output log-tail coefficient and the value at 7/2.
    # With L=I-DPicard, columns the notch and the zero-moment shape,
    # E L is triangular: the shape response in the log tail is exactly zero.
    # The moment variation of this notch is positive (the sign matters for
    # the determinant); the singular value or inverse norm needs more data.
    notch_variation = correction * notch_moment(blocks, gauge_y, arb(fmpq(1, 256)))
    diagonal_tail = -2 * notch_variation / dilation**2
    determinant = diagonal_tail * shape["shape_identity_minus_picard_at_7_over_2"]
    # For bounded notches narrowing to the gauge point, δM tends to M by
    # dominated convergence whenever Ω(y)/y is integrable.
    return {
        "gauge_correction": correction,
        "normalized_moment": moment,
        "moment_variation": notch_variation,
        "gain_at_width_1_over_8": gain(arb(fmpq(1, 8))),
        "gain_at_width_1_over_256": narrow_gain,
        "limiting_tail_gain": 2 * abs(moment) / dilation**2,
        **shape,
        "two_direction_coarse_determinant": determinant,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=128)
    parser.add_argument("--cells-per-unit", type=int, default=256)
    args = parser.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    with ctx.workprec(args.bits):
        report = contraction_obstruction(data, args.cells_per_unit)
        for key, value in report.items():
            print(f"{key} = {value}")
        if not (
            report["gain_at_width_1_over_256"] > arb("1.01000")
            and report["shape_direction_gain_lower"] > arb("1.79")
            and report["shape_uniform_gain_lower"] > 1
            and report["two_direction_coarse_determinant"] > 0
        ):
            raise SystemExit(
                "the requested directional expansion and coarse determinant did not close"
            )


if __name__ == "__main__":
    main()
