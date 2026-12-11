# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Bound the exact stationary Jacobian B applied to the outer residual source.

Use q=0 below y=2^18 and q equal to the signed log-flux primitive anchored
there above it. For every bounded linear P with ||P||<=300 and
||D||=||I-P(I-B)||<=0.4, Pq=(I-D)q+PBq gives the conditional estimate.
This calculation does not construct P. All unconditional norms use
sup |v(log y)|/(1+max(log y,0)) for y>0.
"""

import argparse
import hashlib
import json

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
from flint import arb, ctx


def outer_envelope(report, far, amplitude, alpha):
    # For y >= 2^18 use the primitive starting at 2^18, zero below.
    # Gather its absolute density-weighted moment, peak and origin slope.
    start, end = report["start"], report["end"]
    if (
        start != 18
        or end != 68
        or set(report["octave_L1_upper"]) != {str(k) for k in range(start, end)}
    ):
        raise ValueError("expected the complete exterior residual coverage")
    if far["cutoff_power_of_two"] != end:
        raise ValueError("outer-ray anchor and last finite octave differ")
    total = moment = peak = slope = arb(0)
    log2 = arb(2).log()
    for e in range(start, end):
        total += arb(report["octave_L1_upper"][str(e)])
        y = arb(2) ** e
        size = amplitude * y ** (-alpha) * total
        moment += size * log2
        peak = peak.max(size)
        slope = slope.max(size / y)
    y = arb(2) ** end
    wing = arb(far["weighted_log_flux_primitive_upper"])
    weight = 1 + y.log()
    if not alpha * weight > 1:
        raise ArithmeticError("exterior density-weighted envelope may grow")
    # Above y, v <= total + wing*(1+log t); integrate t^-alpha with dt/t.
    moment += amplitude * y ** (-alpha) * (total + wing * (weight + 1 / alpha)) / alpha
    size = amplitude * y ** (-alpha) * (total + wing * weight)
    peak = peak.max(size)
    slope = slope.max(size / y)
    norm = arb(report["signed_weighted_primitive_upper"]).max(
        abs(arb(report["signed_primitive_at_end"])) / weight + wing
    )
    return norm, 2 * moment / arb.pi(), peak, slope


def early_envelope(record, regions, scale, tail_amplitude, alpha):
    """Primitive anchored at 2^17, extended constantly from 2^18 to infinity."""
    if record["start"] != 17 or record["end"] != 18:
        raise ValueError("expected the preceding exterior octave")
    a, b = 2**17, 2**18
    amplitude = max(
        size for left, right, size in regions if right is not None and left < b and a < right
    )
    weight = 1 + arb(b).log()
    norm = arb(record["signed_weighted_primitive_upper"])
    end = abs(arb(record["signed_primitive_at_end"]))
    norm = norm.max(end / weight)
    # Recorded regional envelopes give |rho| <= scale*amplitude/sqrt(y).
    middle = scale * amplitude * norm * weight / arb(a).sqrt()
    tail = tail_amplitude * arb(b) ** (-alpha) * end
    mass = 2 / arb.pi() * (middle * arb(2).log() + tail / alpha)
    return norm, mass, middle.max(tail), (middle / a).max(tail / b)


def bound(model, report, far, early=None):
    with ctx.workprec(1280):
        rate = arb(rational(model["rate"]))
        p = 1 / (1 + rate)
        panels, blocks = blended_panels(model), analytic_blocks(model)
        h0 = frozen_fields(panels, blocks, arb(0), 0)[2]
        scale = (1 + rate / 2) / h0
        regions, drifts = [], []
        tail = certify_density(panels, blocks, regions=regions)
        certify_drift(panels, blocks, h0, rate, regions=drifts)
        amplitude = abs(tail["scaled_tail_range"]).upper()
        mo, po, so, _ = density_bounds(regions, amplitude, p, scale, arb(0), 0)
        corr = abs(1 - 1 / scale) * (mo + 2 * po / arb.pi())
        norm, mass, peak, slope = outer_envelope(report, far, scale * amplitude, p)
        if early is not None:
            en, em, ev, es = early_envelope(early, regions, scale, scale * amplitude, p)
            norm, mass, peak, slope = norm + en, mass + em, peak + ev, slope + es
        near, _ = kernel_constants()
        ell = 2 * mass
        # The positive log-velocity kernel is a step of height 2/pi and a
        # positive remainder of integral 2/pi. After the full signed moment
        # is subtracted, the omitted step is bounded by the absolute moment.
        delta_bound = mass + 2 * peak / arb.pi()
        delta_slope = near * slope
        carried = worst = arb(0)
        for left, right, floor in sorted(drifts, key=lambda row: row[0]):
            low = floor - corr
            if not low > 0:
                raise ArithmeticError("nonpositive frozen drift")
            y = arb(left)
            w = 1 + y.max(1).log()
            # Split delta m = m_source - M_source. The coherent coefficient of
            # ell in the integral is (d-lambda/2)/d^2. It vanishes at the
            # origin and reaches its positive maximum at d=lambda.
            b_local = (1 / rate).max(abs(1 / rate - 1 / (2 * low)))
            b_integrand = (1 / (2 * rate)).max(abs((low - rate / 2) / low**2))
            b_slope = near * so / low**2
            if right is None:
                local = ell * b_local + delta_bound / low
                interior = ell * b_integrand + rate * delta_bound / low**2
                worst = worst.max((local + carried) / w + interior)
                break
            b = arb(right)
            local = ell * b_local + delta_bound.min(delta_slope * b) / low
            weighted_moment = b_slope * (b - y)
            delta_moment = delta_slope * (b - y)
            if left:
                width = (b / y).log()
                weighted_moment = weighted_moment.min(b_integrand * width)
                delta_moment = delta_moment.min(delta_bound * width)
            carried += ell * weighted_moment + rate * delta_moment / low**2
            worst = worst.max((local + carried) / w)
        return dict(
            source_norm_upper=norm.upper(),
            jacobian_source_norm_upper=worst.upper(),
            absolute_variation_moment_upper=mass.upper(),
            density_weighted_peak_upper=peak.upper(),
            conditional_preconditioned_source_upper=((1 + arb("0.4")) * norm + 300 * worst).upper(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, choices=(17, 18), default=18)
    args = parser.parse_args()
    raw = FIXTURE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    outer = json.loads(FIXTURE.with_name("ccf2_center_outer.json").read_bytes())
    far = json.loads(FIXTURE.with_name("ccf2_continuum_bounds.json").read_bytes())
    if not digest == outer["fixture_sha256"] == far["fixture_sha256"]:
        raise ValueError("inconsistent frozen profiles")
    early = None
    if args.start == 17:
        early = json.loads(FIXTURE.with_name("ccf2_center_outer_17.json").read_bytes())
        if early["fixture_sha256"] != digest:
            raise ValueError("inconsistent earlier profile")
    result = bound(json.loads(raw)["profile"], outer, far["far_defect"], early=early)
    result.update(
        fixture_sha256=digest,
        source_anchor=f"2^{args.start}",
        assumed_inverse_norm=300,
        assumed_defect="0.4",
    )
    print(json.dumps(result, indent=2, default=lambda x: x.str(21)))


if __name__ == "__main__":
    main()
