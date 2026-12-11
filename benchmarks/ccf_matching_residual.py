# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Validate flux matching around the normalized CCF trial, including the boundary mismatch."""

import argparse
import json

from ccf_flux_matching import end_bounds, kernel_constants, kernel_modulus, profile_data_bounds
from ccf_normalized_defect import DEGREE, ROOT, certify
from flint import arb, ctx


def panel_bounds(drift, density, step, ball, parameter_width, log_defect, rate):
    modulus = kernel_modulus(step)
    low = drift - ball * modulus - parameter_width
    if not low > 0:
        raise ValueError("the centered panel drift may vanish")
    gain = modulus * (1 / low + step * rate / low**2)
    # Nodal density is prescribed in log coordinates, drift and rate additively.
    parameter_cost = parameter_width * (1 + (2 + step) / low + step * rate / low**2)
    base_error = density * (log_defect + parameter_cost).expm1()
    size = density * (log_defect + parameter_cost + ball * gain).exp()
    return (size * gain).upper(), base_error.upper()


def endpoint_parameter_cost(moment, exponent, drift, rate, image_size, outer):
    disturbance = 24 * moment
    low = drift - disturbance
    if not low > 0:
        raise ValueError("endpoint drift may vanish")
    # |dB/dλ|≤1 at both ends. The derivative of the convergent integral's
    # integrand has envelope |m-m_endpoint| times the following factors.
    log_gain = 1 + disturbance / (drift * low) * (1 + (1 + rate * (1 / drift + 1 / low)) / exponent)
    if outer:
        # y^(1/2-α) log(y) ≤ 1/[e(α-1/2)] for y≥1.
        log_gain += 1 / (drift**2 * arb(1).exp() * (1 / (1 + rate) - arb(1) / 2))
    return image_size * log_gain


def matching_bounds(data, normalized, octaves):
    rate = normalized["normalized_lambda"]
    defect = normalized["normalized_log_defect_Y_upper"]
    envelope, a0, ainf = profile_data_bounds(data, rate)
    scale_min = normalized["gauge_scale_lower"]
    scale_max = normalized["gauge_scale_upper"]
    envelope *= max(scale_max, 1 / scale_min.sqrt()).upper()
    a0 *= scale_max
    ainf *= scale_min ** (-1 / (1 + rate))
    ball, width = arb("0.01"), arb("0.00005")
    rate_floor, rate_cap = arb("0.60"), arb("0.61")
    if not (
        rate_floor < rate - width
        and rate + width < rate_cap
        and envelope + ball < 24
        and 0 < a0
        and a0 * width.exp() < arb("0.11")
        and 0 < ainf
        and ainf * width.exp() < arb("1.5")
    ):
        raise ArithmeticError("the normalized family exceeds the endpoint bounds")
    near, far = kernel_constants()
    total_gain = arb(0)
    max_baseline_error = envelope * defect.expm1()
    max_input_error = max_baseline_error
    for moment, exponent, amplitude, drift, outer in (
        (near * arb(2) ** -12, arb(1), arb("0.11"), rate_floor / 2, False),
        (far * arb(2) ** -12, arb(1) / 2, arb("1.5"), 1 + rate_floor, True),
    ):
        size, gain = end_bounds(moment, exponent, amplitude, drift, rate_cap, 24)
        cost = endpoint_parameter_cost(moment, exponent, drift, rate_cap, size, outer)
        total_gain = max(total_gain, gain.upper())
        max_input_error = max(max_input_error, (max_baseline_error + width * cost).upper())
    panels = {}
    for octave in range(-12, 24):
        drift, density = octaves[octave]
        count = 2
        while True:
            step = arb(2).log() / count
            gain, error = panel_bounds(drift, density, step, ball, width, defect, rate_cap)
            if gain < arb(1) / 2:
                break
            count *= 2
            if count > 2**20:
                raise ArithmeticError("the octave could not be resolved")
        panels[octave] = count
        total_gain = max(total_gain, gain)
        max_input_error = max(max_input_error, error)
    if not max_input_error + total_gain * ball < ball:
        raise ArithmeticError("the centered flux map failed to preserve the ball")
    # For exactly the normalized trial's anchors the parameter perturbation vanishes.
    error = max_baseline_error / (1 - total_gain)
    velocity_norm = (3 * arb(3).log() + 8) / arb.pi()
    return {
        "panels": sum(panels.values()),
        "panels_by_octave": list(panels.values()),
        "free_scalar_matching_equations": 2 * sum(panels.values()) + 3,
        "input_parameter_width": width,
        "centered_ball_radius": ball,
        "image_radius_upper": (max_input_error + total_gain * ball).upper(),
        "lipschitz_upper": total_gain.upper(),
        "fixed_anchor_density_error_upper": error.upper(),
        "fixed_anchor_rate_equation_residual_upper": (12 * error / arb.pi()).upper(),
        "fixed_anchor_drift_equation_residual_upper": (velocity_norm * error).upper(),
        "fixed_anchor_density_jump_weighted_upper": (2 * error).upper(),
        # y=1/2 is a left node. Its density is precisely the prescribed
        # anchor. A root still has to match the trace from the preceding cell.
        "fixed_anchor_gauge_error": arb(0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=160)
    args = parser.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    old = ctx.cap
    try:
        ctx.cap = DEGREE + 2
        with ctx.workprec(args.bits):
            octaves = {}
            normalized = certify(data, matching_octaves=octaves)
            report = matching_bounds(data, normalized, octaves)
            for key, value in report.items():
                print(f"{key} = {value}")
            print("The rate-equation residual bounds the mismatch at fixed trial anchors.")
    finally:
        ctx.cap = old


if __name__ == "__main__":
    main()
