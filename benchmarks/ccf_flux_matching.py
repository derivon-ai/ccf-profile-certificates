# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Validate the whole-line flux contraction at fixed matching data.

The free rate, nodal densities and drifts, and two end amplitudes still
have to solve the matching equations. See docs/ccf-flux-matching.md.
"""

import argparse
import json

from ccf_proof_bounds import ROOT, polynomial_majorants, potential_fields, terms
from flint import arb, ctx, fmpq


def profile_data_bounds(data, rate=None):
    alpha = 1 / (1 + (arb(data["lambda"]) if rate is None else rate))
    powers = [1 - alpha, *(1 - k * alpha for k in data["tail_orders"])]
    blocks = terms(data, powers)
    slope = arb(0)
    decay = arb(0)
    for scale, power, coefficients in blocks:
        p0, p1, p2 = polynomial_majorants(coefficients, arb(1))
        if not 1 - power > arb(1) / 2:
            raise ValueError("all density blocks must decay faster than inverse square root")
        slope += (abs(power * (power - 1)) * p0 + 4 * abs(power - 1) * p1 + 4 * p2) / scale
        decay += arb(scale).sqrt() * (abs(power) * p0 + 2 * p1)
    scale, core_power, coefficients = blocks[0]
    if not all(power < core_power for power in powers[1:]):
        raise ValueError("only the core block may contribute to the leading amplitude")
    leading = sum(((-1) ** k * c for k, c in enumerate(coefficients)), arb(0))
    far_amplitude = arb(scale) ** alpha * core_power * leading * (arb.pi() * alpha / 2).sin()
    origin_amplitude = -potential_fields(blocks, arb(0), arb(1), 1)[1][0]
    return max(slope.upper(), decay.upper()), origin_amplitude, far_amplitude


def kernel_constants():
    # For u>=2 use the odd log-kernel series, and for u<=1/2 its reflection.
    log_integral = 3 * arb(3).log()
    near = (2 * log_integral + 4 + arb(4) / 9) / arb.pi()
    two = arb(2)
    far = (
        (arb(8) / 3) * (arb(2) / 3) * two ** (-arb(3) / 2)
        + two.sqrt() * log_integral
        + (arb(16) / 3) / two.sqrt()
    ) / arb.pi()
    return near, far


def kernel_modulus(step):
    if not 0 < step <= arb(1) / 2:
        raise ValueError("log mesh width must lie in (0, 1/2]")
    return 2 * step * (1 + step.exp() * (1 + (6 / step).log())) / arb.pi()


def end_bounds(moment, power, amplitude, drift, rate_upper, radius):
    # |m-m_endpoint| <= moment * ||density|| at the cutoff, with decay
    # exponent power into the end. Integration in log y costs 1/power.
    low = drift - radius * moment
    if not low > 0:
        raise ValueError("end drift may vanish")
    size = (
        amplitude
        * (1 + radius * moment / low)
        * (rate_upper * radius * moment / (power * drift * low)).exp()
    )
    lipschitz = size * moment * (1 / low + rate_upper / (power * low**2))
    return size, lipschitz


def validate(panels_per_octave=4096):
    if panels_per_octave <= 0:
        raise ValueError("the matching mesh must have a positive panel count")
    rate_min, rate_max = arb(fmpq(3, 5)), arb(fmpq(61, 100))
    radius, node_size, node_drift = arb(24), arb(12), arb(1) / 8
    inner_octave, outer_octave = -12, 24
    step = arb(2).log() / panels_per_octave
    modulus = kernel_modulus(step)
    low = node_drift - radius * modulus
    if not low > 0:
        raise ValueError("interior drift may vanish")
    # w(left)/w(y) <= exp(step/2). In the flux equation the density
    # contains exp(integral (rate/d - 1)); dropping -1 gives an upper bound.
    interior_size = (
        node_size * (1 + radius * modulus / low) * (step * (arb(1) / 2 + rate_max / low)).exp()
    )
    interior_lip = interior_size * modulus * (1 / low + step * rate_max / low**2)
    near, far = kernel_constants()
    origin_size, origin_lip = end_bounds(
        near * arb(2) ** inner_octave, 1, arb(fmpq(11, 100)), rate_min / 2, rate_max, radius
    )
    far_size, far_lip = end_bounds(
        far * arb(2) ** (-outer_octave // 2),
        arb(1) / 2,
        arb(3) / 2,
        1 + rate_min,
        rate_max,
        radius,
    )
    if not max(origin_size.upper(), interior_size.upper(), far_size.upper()) < radius:
        raise ValueError("flux map does not certify a self-map of the density ball")
    if not max(origin_lip.upper(), interior_lip.upper(), far_lip.upper()) < 1:
        raise ValueError("conditional flux contraction did not close")
    return {
        "finite_panels": (outer_octave - inner_octave) * panels_per_octave,
        "density_ball_radius": radius,
        "interior_drift_lower": low.lower(),
        "origin_image_upper": origin_size.upper(),
        "interior_image_upper": interior_size.upper(),
        "far_image_upper": far_size.upper(),
        "origin_lipschitz_upper": origin_lip.upper(),
        "interior_lipschitz_upper": interior_lip.upper(),
        "far_lipschitz_upper": far_lip.upper(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=128)
    parser.add_argument("--panels-per-octave", type=int, default=4096)
    args = parser.parse_args()
    with ctx.workprec(args.bits):
        data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
        envelope, origin, far = profile_data_bounds(data)
        if not (envelope < 12 and 0 < origin < arb("0.11") and 0 < far < arb("1.5")):
            raise ValueError("recovered profile exceeds the conditional parameter bounds")
        print(f"frozen_density_norm_upper = {envelope}")
        print(f"frozen_origin_amplitude = {origin}")
        print(f"frozen_far_amplitude = {far}")
        for name, value in validate(args.panels_per_octave).items():
            print(f"{name} = {value}")
        print("Certified for prescribed matching data. The matching equations are unsolved.")


if __name__ == "__main__":
    main()
