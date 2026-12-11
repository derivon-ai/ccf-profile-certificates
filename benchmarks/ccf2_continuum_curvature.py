# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Directed whole-line bounds for the nonlinear CCF2 log-flux map."""

import argparse
import hashlib
import json
from functools import cache

from ccf2_interval_proof import (
    FIXTURE,
    analytic_blocks,
    blended_panels,
    certify_density,
    certify_drift,
    frozen_fields,
    rational,
)
from ccf2_origin_jet import origin_model
from ccf_flux_matching import kernel_constants
from ccf_log_curvature import tail_integral
from ccf_picard_inverse import interpolation_kernel_error
from flint import arb, ctx, fmpq


def density_bounds(regions, tail_size, tail_power, scale, radius, order):
    """Enclose the moment, value, origin-weight and density-weight operator norms."""
    factor = scale * radius.exp()
    decay = tail_power - radius
    mass = value = slope = weighted = arb(0)
    for left, right, bound in sorted(regions, key=lambda row: row[0]):
        if right is None:
            start = arb(left).log()
            if not decay - arb(1) / 2 > order / (1 + start):
                raise ArithmeticError("density envelope must decrease on the outer ray")
            gain = tail_size * factor
            mass += gain * tail_integral(start, arb(1), decay, order)
            at_end = gain * (1 + start) ** order * (-decay * start).exp()
            value = value.max(at_end)
            slope = slope.max(at_end / arb(left))
            weighted = weighted.max(at_end * arb(left).sqrt())
            continue
        if left < 1:
            cap = bound * factor
            end = arb(min(right, fmpq(1)))
            mass += cap * (end - arb(left))
            value, slope = value.max(cap * end), slope.max(cap)
            weighted = weighted.max(cap)
        if right > 1:
            a, b = arb(max(left, fmpq(1))).log(), arb(right).log()
            gain = bound * factor * (radius * b).exp() * (1 + b) ** order
            mass += 2 * gain * ((-a / 2).exp() - (-b / 2).exp())
            absolute = gain * (-a / 2).exp()
            value, slope = value.max(absolute), slope.max(absolute * (-a).exp())
            weighted = weighted.max(gain)
    return [(2 * mass / arb.pi()).upper(), value.upper(), slope.upper(), weighted.upper()]


def velocity_reconstruction(slabs, density, drift, rate, scale, p, tail_size, refinements):
    """Bound the continuum derivative change when interpolating its velocity output."""
    _, peak, slope, weighted = density_bounds(density, tail_size, p, scale, arb(0), 1)
    near, far = kernel_constants()
    step_tail = 2 / arb.pi() * ((arb(1) / 2).atanh() / 2 + arb(1) / 3)
    unscaled_mass, unscaled_peak, *_ = density_bounds(density, tail_size, p, arb(1), arb(0), 0)
    amplitude_error = abs(scale - 1) * (unscaled_mass + 2 * unscaled_peak / arb.pi())
    start, end = arb(fmpq(slabs[0][0])), arb(fmpq(slabs[-1][1]))
    # Use the variation envelope also for the frozen density (W>=1).
    d0 = rate / 2 - near * slope * start
    d_inf = 1 + rate - far * weighted / end.sqrt()
    if not (d0 > 0 and d_inf > 0):
        raise ArithmeticError("velocity reconstruction has unresolved exterior drifts")
    left_size = 2 * near * slope * start
    right_size = 2 * far * weighted / end.sqrt()
    left_int = rate * left_size / d0**2
    right_int = 2 * rate * right_size / d_inf**2

    @cache
    def step_error(a, b, panels):
        step = arb(b / a).log() / panels
        return step, interpolation_kernel_error(step).upper()

    values = []
    for refinement in refinements:
        carried = left_int
        worst = (left_size / d0 + carried).upper()
        for a, b, nodes in slabs:
            a, b = fmpq(a), fmpq(b)
            y0, y1 = arb(a), arb(b)
            low = min(d for left, right, d in drift if left < b and (right is None or a < right))
            low = (low - amplitude_error).max(rate / 2 - near * slope * y1)
            low = low.max(1 + rate - far * weighted / y0.sqrt())
            if not low > 0:
                raise ArithmeticError("velocity reconstruction has an unresolved interior drift")
            weight = 1 + y0.max(1).log()
            s, kernel = step_error(a, b, nodes * refinement)
            radial = 2 * min((near * slope * y1).upper(), (far * weighted / y0.sqrt()).upper())
            w_near = min(arb(1), 2 * y1, (2 / y0).sqrt())
            error = min(
                radial.upper(),
                (peak * kernel).upper(),
                (weighted * (w_near * kernel + s**2 * step_tail / 4)).upper(),
            )
            carried += rate * error * (y1 / y0).log() / low**2
            worst = max(worst, ((error / low + carried) / weight).upper())
        worst = max(worst, ((right_size / d_inf + carried + right_int) / (1 + end.log())).upper())
        values.append(dict(refinement=refinement, error_upper=worst))
    return values


def certify(model, radius, bits, mesh=None, refinements=()):
    """Bound D²T in sup |log-density variation|/(1+max(log y,0))."""
    with ctx.workprec(bits):
        radius = arb(rational(radius))
        if not radius > 0:
            raise ValueError("the log-density ball needs a positive radius")
        panels, blocks = blended_panels(model), analytic_blocks(model)
        origin = frozen_fields(panels, blocks, arb(0), 0)
        rate = arb(rational(model["rate"]))
        scale = (1 + rate / 2) / origin[2]
        density, drift = [], []
        tail = certify_density(panels, blocks, regions=density)
        certify_drift(panels, blocks, origin[2], rate, regions=drift)
        p = 1 / (1 + rate)
        tail_size = abs(tail["scaled_tail_range"]).upper()
        bounds = [density_bounds(density, tail_size, p, scale, radius, j) for j in range(3)]
        moments, peaks, slopes, weighted = zip(*bounds, strict=True)
        # In log coordinates k=2/pi*1_{v>0}+k0, k0>=0 and integral k0=2/pi.
        # Hence 2M-m has absolute integral at most 2M_|f|+(2/pi)||f||∞.
        t = [2 * m + 2 * v / arb.pi() for m, v in zip(moments, peaks, strict=True)]
        near, _ = kernel_constants()
        q = [near * v for v in slopes]
        l1, l2 = 2 * moments[1], 2 * moments[2]
        lmin, lmax = rate - radius * l1, rate + radius * l1
        if not lmin > 0:
            raise ArithmeticError("the rate interval crosses zero")
        origin_log = l2 / lmin + (l1 / lmin) ** 2

        def local(low):
            return origin_log + t[2] / low + (t[1] / low) ** 2

        def interior(low):
            return l2 / low + (2 * l1 * t[1] + lmax * t[2]) / low**2 + 2 * lmax * t[1] ** 2 / low**3

        def near_integrand(low):
            # For y<=1, λ/d-2 = 2(m-M)/d. Every differentiated numerator
            # vanishes proportionally to y even for arbitrary log perturbations.
            return 2 * (
                q[2] / low
                + (2 * q[1] * t[1] + q[0] * t[2]) / low**2
                + 2 * q[0] * t[1] ** 2 / low**3
            )

        current = carried = arb(0)
        variation = abs(1 - 1 / scale) * (moments[0] + 2 * peaks[0] / arb.pi()) + radius * t[1]
        global_floor = arb(1) / 64 - variation
        if not global_floor > 0:
            raise ArithmeticError("the whole-line drift could cross zero")
        for left, right, floor in sorted(drift, key=lambda row: row[0]):
            low = (floor - variation).max(global_floor)
            a = arb(left)
            w = 1 + a.max(1).log()
            if right is None:
                current = current.max((local(low) + carried) / w + interior(low))
                continue
            b = arb(right)
            if a < 1:
                edge = b.min(arb(1))
                cancelled = near_integrand(low) * (edge - a)
                if a > 0:
                    cancelled = cancelled.min(interior(low) * (edge / a).log())
                carried += cancelled
            if b > 1:
                carried += interior(low) * (b / a.max(1)).log()
            current = current.max((local(low) + carried) / w)
        result = dict(
            radius=radius,
            exact_center_rate=rate,
            rate_first_variation_upper=l1.upper(),
            drift_lower=global_floor.lower(),
            density_first_variation_upper=weighted[1],
            second_derivative_norm_upper=current.upper(),
        )
        if refinements:
            result["velocity_output_projection"] = velocity_reconstruction(
                mesh, density, drift, rate, scale, p, tail_size, refinements
            )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", default="1e-11")
    parser.add_argument("--bits", type=int, default=1280)
    parser.add_argument("--refinements", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    args = parser.parse_args()
    raw = FIXTURE.read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    grid = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_bytes())
    if grid["fixture_sha256"] != fingerprint or min(args.refinements) < 1:
        raise ValueError("expected positive refinements and the mesh for this profile")
    model = json.loads(raw)["profile"]
    result = certify(
        model,
        args.radius,
        args.bits,
        grid["log_uniform_slabs"],
        args.refinements,
    )
    result["origin_defect"] = origin_model(
        model, degree=112, radius=fmpq(13, 64), cut=fmpq(1, 8), cells=128
    )[-1]
    result["fixture_sha256"] = fingerprint
    print(json.dumps(result, indent=2, default=lambda value: value.str(21)))


if __name__ == "__main__":
    main()
