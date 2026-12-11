# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Outward-rounded whole-line defect bounds for the frozen CCF witnesses.

Requires python-flint. See docs/ccf-proof-obligations.md for the Taylor
remainder, algebraic tail, and the mathematical scope of these bounds.
"""

import argparse
import json
from pathlib import Path

from flint import acb, acb_series, arb, arb_series, ctx, fmpq

ROOT = Path(__file__).resolve().parents[1]
DEGREE = 20
SUBDIVISIONS = 64
TAIL_EXPONENT = 32
TAIL_START = 2**TAIL_EXPONENT


def terms(data, powers):
    count = len(powers)
    coefficients = [arb(c) for c in data["coefficients"]]
    return [
        (data["core_scale"], powers[0], coefficients[count - 1 :]),
        *(
            (data["tail_scale"], power, [coefficient])
            for power, coefficient in zip(powers[1:], coefficients[: count - 1], strict=True)
        ),
    ]


def potential_fields(blocks, center, half_width, length):
    """Jets in the real variable z=(y-center)/half_width."""
    if ctx.cap < length + 2:
        raise ValueError("Arb series context must retain both spatial differentiation orders")
    g = acb_series([], prec=length + 2)
    for scale, power, coefficients in blocks:
        t = acb_series([acb(1, -center / scale), acb(0, -half_width / scale)], prec=length + 2)
        w = 2 / t - 1
        polynomial = acb_series([], prec=length + 2)
        for coefficient in reversed(coefficients):
            polynomial = polynomial * w + coefficient
        g += scale * (t**power) * polynomial

    first = g.derivative() / half_width
    second = first.derivative() / half_width
    return (
        arb_series([-first[k].real for k in range(length)], prec=length),
        arb_series([-second[k].real for k in range(length)], prec=length),
        arb_series([-first[k].imag for k in range(length)], prec=length),
        arb_series([-g[k].imag for k in range(length)], prec=length),
    )


def polynomial_majorants(coefficients, radius):
    """Bounds on |P|, |P'|, |P''| on a complex disk."""
    sums = [arb(0), arb(0), arb(0)]
    for k, coefficient in enumerate(coefficients):
        magnitude = coefficient.abs_upper()
        sums[0] += magnitude * radius**k
        if k >= 1:
            sums[1] += k * magnitude * radius ** (k - 1)
        if k >= 2:
            sums[2] += k * (k - 1) * magnitude * radius ** (k - 2)
    return sums


def disk_fields(blocks, center, radius):
    g, first, second = arb(0), arb(0), arb(0)
    for scale, power, coefficients in blocks:
        t = (1 + (center / scale) ** 2).sqrt()
        low, high = t - radius / scale, t + radius / scale
        assert low > 0
        # The disk in t avoids the negative real cut. Either its real
        # part is positive throughout, or its imaginary part has fixed sign.
        assert radius < scale or center > radius
        w = 1 + 2 * radius / (scale * t * low)
        p0, p1, p2 = polynomial_majorants(coefficients, w)
        amplitude, amp_first, amp_second = (
            (low**exponent).union(high**exponent).abs_upper()
            for exponent in (power, power - 1, power - 2)
        )
        g += scale * amplitude * p0
        first += amp_first * (abs(power) * p0 + 2 * p1 / low)
        second += (
            amp_second
            / scale
            * (abs(power * (power - 1)) * p0 + 4 * abs(power - 1) * p1 / low + 4 * p2 / low**2)
        )
    return g, first, second


def tail_fields(blocks, start, dilation, mass):
    """Uniform bounds on |U/y|, |Ω| and |HΩ|, |yΩ'|, and |mass Ω+dilation yΩ'|."""
    velocity, value, derivative, linear = (arb(0) for _ in range(4))
    for scale, power, coefficients in blocks:
        t = (1 + (start / scale) ** 2).sqrt()
        decay = 1 - power
        assert decay > 0
        p0, p1, p2 = polynomial_majorants(coefficients, arb(1))
        inv = 1 / t
        weight = t ** (-decay)
        velocity += scale * t**power / start * p0
        value += weight * (abs(power) * p0 + 2 * inv * p1)
        derivative += weight * (
            abs(power * (power - 1)) * p0 + 4 * abs(power - 1) * inv * p1 + 4 * inv**2 * p2
        )
        # Subtract before taking the magnitude. On a matched leading
        # block this leaves at most the rounding width of the identity.
        mismatch = abs(mass - dilation * decay)
        linear += weight * (
            abs(power) * (mismatch + dilation * decay * inv) * p0
            + (2 * mass + 4 * dilation * decay) * inv * p1
            + 4 * dilation * inv**2 * p2
        )
    return velocity, value, derivative, linear


def jet_bound(jet, magnitude):
    remainder = magnitude / (3 * 4 ** (DEGREE - 1))
    return sum((jet[k].abs_upper() for k in range(DEGREE)), arb(0)) + remainder


def jet_range(jet, magnitude):
    radius = jet_bound(jet - jet[0], magnitude)
    return jet[0] + arb(0, radius.upper())


def certify(data, mode):
    rate, growth = arb(data["lambda"]), arb(mode["growth"])
    dilation = 1 + rate
    alpha = 1 / dilation
    state = terms(data, [1 - alpha, *(1 - k * alpha for k in data["tail_orders"])])
    beta = (1 + growth) * alpha
    perturbation = terms(
        mode,
        [
            1 - beta,
            *(1 - beta - k * alpha for k in range(1, 5)),
            *(-k * alpha for k in range(1, 5)),
        ],
    )
    profile_defect = arb(0)
    mode_defect = arb(0)
    drift_floor = dilation.lower()
    h_origin_upper = arb(0)
    cells = 0
    for start, end in [(0, 4), *((2**k, 2 ** (k + 1)) for k in range(2, TAIL_EXPONENT))]:
        half = arb(fmpq(end - start, 2 * SUBDIVISIONS))
        for k in range(SUBDIVISIONS):
            left = arb(start) + 2 * k * half
            center = left + half
            right = center + half
            y = arb_series([center, half], prec=DEGREE)
            omega, slope, h, u = potential_fields(state, center, half, DEGREE)
            f, f_y, hf, vf = potential_fields(perturbation, center, half, DEGREE)
            defect = (1 - h) * omega + (dilation * y - u) * slope
            eig_defect = (h - 1 - growth) * f - (dilation * y - u) * f_y + omega * hf + slope * vf
            u_max, o_max, b_max = disk_fields(state, center, 4 * half)
            vf_max, f_max, b_f_max = disk_fields(perturbation, center, 4 * half)
            drift_max = dilation * (center + 4 * half) + u_max
            r_max = (1 + o_max) * o_max + drift_max * b_max
            e_max = (1 + growth + 2 * o_max) * f_max + drift_max * b_f_max + b_max * vf_max
            profile_defect = max(profile_defect, jet_bound(defect, r_max).upper())
            mode_defect = max(mode_defect, jet_bound(eig_defect, e_max).upper())
            if right <= 2:
                h_origin_upper = max(h_origin_upper, jet_range(h, o_max).upper())
                drift = dilation - h_origin_upper
            else:
                hull = left.union(right)
                drift = dilation - jet_range(u, u_max) / hull
            drift_floor = min(drift_floor, drift.lower())
            cells += 1

    u, o, slope, tail_linear = tail_fields(state, arb(TAIL_START), dilation, arb(1))
    vf, f, f_y, eig_tail_linear = tail_fields(perturbation, arb(TAIL_START), dilation, 1 + growth)
    tail_residual = tail_linear + u * slope + o**2
    tail_eig_residual = eig_tail_linear + u * f_y + 2 * o * f + slope * vf
    f_at_four = potential_fields(perturbation, arb(4), arb(1), 1)[0][0]
    _, slope0, hilbert0, _ = potential_fields(state, arb(0), arb(1), 1)
    return {
        "precision_bits": ctx.prec,
        "covered_cells": cells,
        "tail_start": TAIL_START,
        "profile_core_upper": profile_defect,
        "profile_tail_upper": tail_residual.upper(),
        "mode_core_upper": mode_defect,
        "mode_tail_upper": tail_eig_residual.upper(),
        "drift_lower": min(drift_floor, (dilation - u).lower()),
        "origin_slope": slope0[0],
        "origin_rate_of_frozen_profile": 2 * hilbert0[0] - 2,
        "mode_at_4": f_at_four,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=128)
    args = parser.parse_args()
    ctx.cap = DEGREE + 2
    with ctx.workprec(args.bits):
        data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
        mode = json.loads((ROOT / "docs/benchmarks/ccf_mode_cpu.json").read_text())
        report = certify(data, mode)
        for key, value in report.items():
            print(f"{key} = {value}")
        if not (
            max(report["profile_core_upper"], report["profile_tail_upper"]) < arb("1e-9")
            and max(report["mode_core_upper"], report["mode_tail_upper"]) < arb("1.3e-8")
            and report["drift_lower"] > arb("0.1275")
            and arb("0.6057337012555163")
            < report["origin_rate_of_frozen_profile"]
            < arb("0.6057337012555164")
            and arb("0.99999999999999") < report["mode_at_4"] < arb("1.00000000000001")
        ):
            raise SystemExit("the requested frozen-witness defect and drift bounds did not close")


if __name__ == "__main__":
    main()
