# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line approximation of the CCF2 stationary derivative by output functionals.

In the CCF2 log-flux norm, interpolate the velocity and additionally retain
the primitive of its interpolation defect at slab endpoints. Between two
primitive knots the residual of a primitive is bounded by h/2 times the
supremum of its derivative. All input directions, including arbitrarily
oscillatory variations inside panels, are included.

E retains the exact moment, velocities and primitive corrections. J returns
the differentiated log flux using these data, the fixed exact drift, and a
piecewise linear interpolation of the primitive correction. R=DT(0)-JE.
An error e<1 certifies the whole-line inverse of I-R by a Neumann series.
The finite Schur matrix I-E(I-R)^(-1)J is needed for the full inverse.
"""

import argparse
import hashlib
import json
from functools import cache

from ccf2_continuum_curvature import density_bounds
from ccf2_interval_proof import (
    FIXTURE,
    analytic_blocks,
    blended_panels,
    certify_density,
    certify_drift,
    frozen_fields,
    rational,
)
from ccf_flux_matching import kernel_constants
from ccf_picard_inverse import interpolation_kernel_error
from flint import arb, ctx, fmpq


def primitive_interpolation_bound(width, derivative):
    # For source derivative bounded by U, x at fraction t has error at most
    # 2 h t(1-t) U from the integrals on the two sides of x.
    return width * derivative / 2


def prepare(model):
    panels, blocks = blended_panels(model), analytic_blocks(model)
    moment = frozen_fields(panels, blocks, arb(0), 0)[2]
    rate = arb(rational(model["rate"]))
    scale = (1 + rate / 2) / moment
    if not scale > 0:
        raise ArithmeticError("unresolved normalization")
    density, drift = [], []
    tail = certify_density(panels, blocks, regions=density)
    certify_drift(panels, blocks, moment, rate, regions=drift)
    size = abs(tail["scaled_tail_range"]).upper()
    power = 1 / (1 + rate)
    mass, peak, slope, weighted = density_bounds(density, size, power, scale, arb(0), 1)
    raw_m, raw_peak, *_ = density_bounds(density, size, power, arb(1), arb(0), 0)
    amplitude_error = abs(scale - 1) * (raw_m + 2 * raw_peak / arb.pi())
    return rate, scale, mass, peak, slope, weighted, amplitude_error, density, drift, scale * size


def local_peak(density, scale, a, b):
    bounds = []
    for left, right, bound in density:
        lower, upper = max(left, a), min(right, b) if right is not None else b
        if lower >= upper:
            continue
        low, high = arb(lower), arb(upper)
        window = min(arb(1), high, 1 / low.sqrt())
        bounds.append((scale * bound * window * (1 + high.max(1).log())).upper())
    if not bounds:
        raise ArithmeticError("empty density envelope")
    return max(bounds)


def estimate(setup, slabs, targets, correction_cells):
    if min(targets) <= 0 or correction_cells < 1:
        raise ValueError("positive targets and correction cell budget required")
    rate, scale, mass, peak, slope, weighted, amplitude_error, density, drift, tail_cap = setup
    near, far = kernel_constants()
    start, end = arb(fmpq(slabs[0][0])), arb(fmpq(slabs[-1][1]))
    d0 = rate / 2 - near * slope * start
    dinf = 1 + rate - far * weighted / end.sqrt()
    if not (d0 > 0 and dinf > 0):
        raise ArithmeticError("unresolved exterior drift")
    left_size, right_size = 2 * near * slope * start, 2 * far * weighted / end.sqrt()
    # m-tilde_m = O(y) on the left and O(y^-1/2) on the right. The
    # primitive correction is linear in y on the left, constant on the right.
    left_error = left_size / d0 + 2 * rate * left_size / d0**2
    right_error = (right_size / dinf + 2 * rate * right_size / dinf**2) / (1 + end.log())
    exterior = max(left_error.upper(), right_error.upper())
    params = []
    # Integral of |k''| outside ±log(2) from the two boundary derivatives.
    # The half-axis series gives a constant sign for k'' on both tails.
    curvature_mass = (arb(10) / 3 - arb(3).log() * 3 / 2) / arb.pi()
    for a, b, _ in slabs:
        a, b = fmpq(a), fmpq(b)
        y0, y1 = arb(a), arb(b)
        gap = min(d for left, right, d in drift if left < b and (right is None or a < right))
        low = max(
            (gap - amplitude_error).lower(),
            (rate / 2 - near * slope * y1).lower(),
            (1 + rate - far * weighted / y0.sqrt()).lower(),
        )
        if not low > 0:
            raise ArithmeticError("unresolved drift at " + str(a))
        w = 1 + y0.max(1).log()
        logwidth = (y1 / y0).log()
        peak_here = local_peak(density, scale, a / 2, 2 * b)
        radial = 2 * min((near * slope * y1).upper(), (far * weighted / y0.sqrt()).upper())
        params.append((logwidth, b / a, w, low, peak_here, radial))

    @cache
    def kernel(ratio, count):
        width = arb(ratio).log() / count
        return interpolation_kernel_error(width).upper()

    def velocity_error(params, count):
        logwidth, ratio, weight, low, peak_here, radial = params
        width = logwidth / count
        norm = kernel(ratio, count)
        # Outside the near source window all translated kernels stay
        # in |s|>=log 2. The interpolation Green function integrates
        # to <=h^2/8. Inside, use the full L1 interpolation estimate.
        return min(
            radial,
            (peak * norm).upper(),
            (peak_here * norm + peak * width**2 * curvature_mass / 8).upper(),
        )

    def bound(params, count, n_corr):
        logwidth, _, weight, low, _, _ = params
        vel = velocity_error(params, count)
        return (
            (vel / low + primitive_interpolation_bound(logwidth / n_corr, rate * vel / low**2))
            / weight
        ).upper()

    # J receives (p, samples of m-p, primitive samples). Each has unit
    # norm in this estimate. On the left |m_tilde-p| <= y/L. The drift
    # perturbation from lambda/2 is bounded by near*slope*y.
    carry = (2 * near * slope * start + rate) / d0**2
    lift_bound = ((2 * near * slope * start / rate + 1) / d0 + carry + 1).upper()
    for logwidth, _, weight, low, _, _ in params:
        carry += logwidth * (2 / low + 2 * rate / low**2)
        lift_bound = max(lift_bound, ((2 / rate + 2 / low + carry + 1) / weight).upper())
    # Right v_tilde-p is a convex combination of v(R)-p and -p.
    lift_bound = max(
        lift_bound,
        ((2 / rate + 2 / dinf + carry + 1) / (1 + end.log())).upper(),
        (2 / dinf + 2 * rate / dinf**2).upper(),
    )

    # A source-tail truncation may be applied afresh in every Schur factor.
    # The exact drift and chart reconstruction remain the same throughout.
    left_src, right_src = arb(2) ** -48, arb(2) ** 68
    if not (left_src <= start and right_src >= max(end, arb(2) ** 18)):
        raise ValueError(
            "tail cuts must enclose the chart and lie in the verified asymptotic range"
        )
    p = 1 / (1 + rate)
    log_r = right_src.log()
    if not p * (1 + log_r) > 1:
        raise ArithmeticError("right density envelope must decrease")
    f_right = tail_cap * right_src ** (-p)
    tail_peak = max((slope * left_src).upper(), (f_right * (1 + log_r)).upper())
    tail_mass = 2 / arb.pi() * (slope * left_src + f_right * ((1 + log_r) / p + 1 / p**2))
    tail_vel = (tail_mass + 2 * tail_peak / arb.pi()).upper()
    # Integrate min(U, A*y) from 0 to L, or min(U,A/sqrt(y)) from R to inf.
    # Include the decaying endpoint continuation of the approximate velocity.
    left_prim = rate * tail_vel / d0**2 * (2 + (near * slope * start / tail_vel).log().max(0))
    right_prim = (
        2
        * rate
        * tail_vel
        / dinf**2
        * (2 + (far * weighted / (tail_vel * end.sqrt())).log().max(0))
    )
    tail_residual = max(
        (2 * tail_vel / d0 + 2 * left_prim).upper(),
        ((2 * tail_vel / dinf + right_prim) / (1 + end.log())).upper(),
    )

    reports = []
    for target in targets:
        threshold = arb(target)
        counts, primitive_counts, costs = [], [], []
        for slab in params:
            # Dyadic candidate sizes keep the kernel evaluations reusable.
            # Choose the fewest total coordinates among the tested meshes.
            candidates = []
            for n_corr in (
                1 << j for j in range(correction_cells.bit_length()) if (1 << j) <= correction_cells
            ):
                count = 1
                while not bound(slab, count, n_corr) < threshold:
                    count *= 2
                    if count > 2**30:
                        raise ArithmeticError("target tolerance exceeds mesh budget")
                candidates.append((count + n_corr, count, n_corr, bound(slab, count, n_corr)))
            _, count, n_corr, cost = min(candidates, key=lambda item: item[:3])
            counts.append(count)
            primitive_counts.append(n_corr)
            costs.append(cost)
        error = max([exterior, *costs])
        if not error < 1:
            raise ArithmeticError("unresolved Neumann inverse")
        # |m-p| uses the step kernel, whose signed primitive is -2/pi
        # over the left ray, plus a positive L1 remainder of mass 2/pi.
        prim_size = rate * left_size / d0**2
        for slab, count in zip(params, counts, strict=True):
            logwidth, _, _, low, _, _ = slab
            prim_size += logwidth * rate * velocity_error(slab, count) / low**2
        extraction = max((mass + 2 * peak / arb.pi()).upper(), prim_size.upper())
        tail_h = left_prim
        tail_r = tail_residual
        for slab, count, n_corr in zip(params, counts, primitive_counts, strict=True):
            logwidth, _, weight, low, _, _ = slab
            err = min((2 * tail_vel).upper(), velocity_error(slab, count))
            tail_h += logwidth * rate * err / low**2
            local_r = (
                err / low + primitive_interpolation_bound(logwidth / n_corr, rate * err / low**2)
            ) / weight
            tail_r = max(tail_r, local_r.upper())
        tail_e = max(tail_h.upper(), tail_vel)
        # For chi the finite input window, E_c=E chi and R_c=R chi. Compare
        # E R^j J with E_c R_c^j J by telescoping and sum the geometric series.
        tail_schur = lift_bound * (tail_e / (1 - error) + extraction * tail_r / (1 - error) ** 2)
        reports.append(
            dict(
                target=str(target),
                extraction_norm_upper=extraction,
                reconstruction_norm_upper=lift_bound,
                source_cuts_in_log2=[-48, 68],
                omitted_extraction_upper=tail_e,
                omitted_remainder_upper=tail_r,
                schur_source_truncation_upper=tail_schur.upper(),
                schur_tail_after_power_12=(
                    extraction * lift_bound * error**13 / (1 - error)
                ).upper(),
                rank_upper=sum(counts) + sum(primitive_counts) + 3,
                velocity_intervals_per_slab=counts,
                primitive_intervals_per_slab=primitive_counts,
                derivative_defect_upper=error,
                interior_defect_upper=max(costs),
                exterior_defect_upper=exterior,
                complement_inverse_norm_upper=(1 / (1 - error)).upper(),
                complement_inverse_tail_after_power_12=(error**13 / (1 - error)).upper(),
            )
        )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=1280)
    parser.add_argument("--targets", nargs="+", default=["0.2", "0.08", "0.03", "0.003", "0.00073"])
    parser.add_argument("--correction-cells", type=int, default=16)
    args = parser.parse_args()
    raw = FIXTURE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    source = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_bytes())
    if digest != source["fixture_sha256"]:
        raise ValueError("incompatible mesh and profile")
    with ctx.workprec(args.bits):
        setup = prepare(json.loads(raw)["profile"])
        report = estimate(
            setup,
            source["log_uniform_slabs"],
            list(map(rational, args.targets)),
            args.correction_cells,
        )
    print(
        json.dumps(
            dict(
                fixture_sha256=digest,
                scope="continuum discarded complement",
                full_inverse_verified=False,
                profiles=report,
            ),
            indent=2,
            default=lambda a: a.str(21),
        )
    )


if __name__ == "__main__":
    main()
