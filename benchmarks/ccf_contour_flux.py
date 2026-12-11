# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
"""Enclose the discarded density block of the whole-line CCF eigen-equation.

For f in the smooth odd phase slice, g(y) = (1/y)∫₀ʸ f(s)ds, m(y) = V(y)/y,
and d(y) = 1+λ−U(y)/y, put t=log y and l=λ−μ. Integration of the
eigen-equation gives (Df−ΩV)'=l f, and hence

    f = (l g + Ω m)/d,        g_t = (l/d−1)g + Ω m/d.

A phase-projection forcing contributes its own scalar matching datum.
Prescribe g at panel starts, m there, and its origin limit Hf(0).
The unknown then uses m−m_i inside each panel, m−Hf(0) at the origin,
and m at infinity. This verifies I−T_μ is invertible in the weighted
sup norm at fixed matching data. The finite matching determinant and
its relation to the finite energy projection require separate bounds.
"""

import argparse
import hashlib
import json

from ccf_flux_matching import kernel_constants, kernel_modulus, profile_data_bounds
from ccf_normalized_defect import gauge_bracket, normalized_state
from ccf_proof_bounds import ROOT, potential_fields, terms
from flint import arb, ctx, fmpq


def discarded_bounds(
    data, drift_lower, growth_cap=64, panels_per_octave=4096, inner_octave=-16, outer_octave=32
):
    """Uniform half-disk bound given a verified positive lower bound on D/y."""
    if growth_cap <= 0 or panels_per_octave < 2 or not inner_octave < 0 < outer_octave:
        raise ValueError("require a positive growth cap, a fine log mesh, and cutoffs around y=1")
    lam = arb(data["lambda"])
    dilation = 1 + lam
    alpha = 1 / dilation
    blocks = terms(data, [1 - alpha, *(1 - j * alpha for j in data["tail_orders"])])
    h0 = potential_fields(blocks, arb(0), arb(1), 1)[2][0]
    envelope, _, _ = profile_data_bounds(data)
    near_moment, far_moment = kernel_constants()
    r, outer = arb(2) ** inner_octave, arb(2) ** outer_octave
    near_error, far_error = near_moment * r, far_moment / outer.sqrt()
    d_near = dilation - h0 - envelope * near_error
    d_far = dilation - envelope * far_error
    return contraction_constants(
        envelope,
        lam,
        growth_cap,
        d_near,
        drift_lower,
        d_far,
        near_error,
        far_error,
        panels_per_octave,
    )


def contraction_constants(
    envelope, rate, growth_cap, d_near, d_interior, d_far, near_error, far_error, panels_per_octave
):
    if not (d_near > 0 and d_interior > 0 and d_far > 0 and rate > 0):
        raise ArithmeticError("positive drift and rate must be verified")
    # w(y)=min(y,y^(-1/2)). The origin forcing is O(y²), since
    # |m(y)−m(0)|≤C y ||f||_w. Integrate with that extra power of y;
    # g=O(y³) on the smooth slope-zero slice removes the homogeneous term.
    gap_near = 3 - rate / d_near
    gap_far = arb(1) / 2 - rate / d_far
    if not (gap_near > 0 and gap_far > 0):
        raise ArithmeticError("an endpoint Volterra integral failed its decay condition")
    abs_l = rate + arb(growth_cap)
    near = envelope * near_error / d_near * (1 + abs_l / (d_near * gap_near))
    far = envelope * far_error / d_far * (1 + abs_l / (d_far * gap_far))
    # For s≤t in a panel of width h, w(exp(s))/w(exp(t))≤exp(h/2).
    # Re(l/d−1)≤rate/d_min−1; using rate/d_min discards a favorable -1.
    step = arb(2).log() / panels_per_octave
    middle = (
        envelope
        * kernel_modulus(step)
        / d_interior
        * (1 + abs_l * step / d_interior * ((rate / d_interior + arb(1) / 2) * step).exp())
    )
    bound = max(near.upper(), middle.upper(), far.upper())
    if not bound < 1:
        raise ArithmeticError("discarded block contraction unresolved")
    return {
        "origin_block_upper": near.upper(),
        "panel_block_upper": middle.upper(),
        "exterior_block_upper": far.upper(),
        "inverse_norm_upper": (1 / (1 - bound)).upper(),
    }


def nearby_exact_bounds(data, raw_drift_lower, density_error, rate_error, growth_cap=64):
    """Conditional spectral bound around the exactly rate- and gauge-normalized trial.

    The two error bounds are hypotheses on a smooth exact odd profile and its rate.
    The global raw drift lower bound must be certified for the supplied data.
    """
    if not (density_error >= 0 and rate_error >= 0 and raw_drift_lower > 0 and growth_cap > 0):
        raise ValueError("require nonnegative uncertainties and positive drift and growth cap")
    center, alpha, blocks = normalized_state(data)
    raw_rate = arb(data["lambda"])
    raw_alpha = 1 / (1 + raw_rate)
    lo, hi = gauge_bracket(blocks)
    amplitude, origin_slope_magnitude, _ = profile_data_bounds(data, center)
    reference_size = amplitude * max(hi, 1 / lo.sqrt())
    size = reference_size + density_error
    if not lo * origin_slope_magnitude > density_error:
        raise ArithmeticError("the density ball does not preserve the nonzero origin slope")
    lower, upper = center - rate_error, center + rate_error
    if not (lower > 0 and min(raw_alpha.lower(), alpha.lower()) > arb(1) / 2):
        raise ArithmeticError("the admissible rates must ensure the origin and tail bounds")

    # At fixed y, for z=y/s and t=1−iz the exponent derivative of U/y uses
    # |t^p log(t)/z|. For z≤1 use |log(t)|≤z. For z≥1 use 1/z≤√2/|t|
    # and sup_{T≥1} T^(−q)log(T)≤1/q, where q=1−p≥1/2.
    exponent_constant = arb(2).sqrt() * (2 + arb.pi() / 2)
    weighted_coefficients = sum(
        (
            order * sum((abs(c) for c in coeffs), arb(0))
            for order, (_, _, coeffs) in zip([1, *data["tail_orders"]], blocks, strict=True)
        ),
        arb(0),
    )
    power_drift_error = exponent_constant * abs(alpha - raw_alpha) * weighted_coefficients
    # D/y for Ω(sy) is (D/y)(sy). Spatial gauge dilation preserves the global floor.
    normalized_floor = raw_drift_lower - abs(center - raw_rate) - power_drift_error
    velocity_norm = (3 * arb(3).log() + 8) / arb.pi()
    drift_floor = normalized_floor - rate_error - velocity_norm * density_error
    near_moment, far_moment = kernel_constants()
    near_error, far_error = near_moment * arb(2) ** -16, far_moment * arb(2) ** -16
    # Exact stationarity at nonzero origin slope gives HΩ(0)=1+λ/2.
    d_near = lower / 2 - size * near_error
    d_far = 1 + lower - size * far_error
    bounds = contraction_constants(
        size, upper, growth_cap, d_near, drift_floor, d_far, near_error, far_error, 4096
    )
    return {
        "normalized_rate": center,
        "reference_envelope_upper": reference_size.upper(),
        "normalization_velocity_error_upper": power_drift_error.upper(),
        "background_envelope_upper": size.upper(),
        "global_drift_lower": drift_floor.lower(),
        "origin_drift_lower": d_near.lower(),
        "exterior_drift_lower": d_far.lower(),
        "origin_slope_magnitude_lower": (lo * origin_slope_magnitude - density_error).lower(),
        **bounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=128)
    parser.add_argument("--growth-cap", type=int, default=64)
    parser.add_argument(
        "--nearby",
        action="store_true",
        help="test the conditional 0.001 density and 1e-8 rate neighborhood of the normalized trial",
    )
    args = parser.parse_args()
    raw = (ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_bytes()
    # The cached floor D/y > 0.1275 is verified for this exact witness by
    # ccf_proof_bounds.py. Changing coefficients requires replaying that bound.
    if (
        hashlib.sha256(raw).hexdigest()
        != "22a24e2ceabfedf891f0095c2f9b7cf84588276edcadcf0622c0d3b4a78554b7"
    ):
        raise ValueError("recheck the whole-line drift bound for the changed fixture")
    data = json.loads(raw)
    with ctx.workprec(args.bits):
        floor = arb(fmpq(1275, 10000))
        if args.nearby:
            report = nearby_exact_bounds(data, floor, arb("0.001"), arb("1e-8"), args.growth_cap)
        else:
            report = discarded_bounds(data, floor, growth_cap=args.growth_cap)
        print(
            json.dumps(
                {
                    "precision_bits": ctx.prec,
                    "conditional_nearby_exact_profile": args.nearby,
                    "closed_right_half_disk_radius": args.growth_cap,
                    "panels": 48 * 4096,
                    "cutoffs": ["2^-16", "2^32"],
                    **{key: value.str(16) for key, value in report.items()},
                }
            )
        )


if __name__ == "__main__":
    main()
