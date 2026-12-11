# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Interval reduction of the CCF2 stationary and spectral flux matching problems."""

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
    potential_jet,
    rational,
)
from ccf_flux_matching import end_bounds, kernel_constants
from ccf_picard_inverse import interpolation_kernel_error
from flint import arb, ctx, fmpq


def panel_bounds(step, error, anchor, ball, floor, rate, size, spectral_floor, cap):
    """Two-endpoint interpolation of velocity and log flux. All norms use min(y,y^-1/2)."""
    low = floor - ball * error
    if not low > 0:
        return None
    image = anchor * (1 + ball * error / low) * (step * rate / (2 * low)).exp()
    stationary = image * error * (1 / low + step * rate / (2 * low**2))
    spectral = (
        size
        * error
        / spectral_floor
        * (
            1
            + (rate + cap)
            * step
            / spectral_floor
            * ((rate / spectral_floor + arb("0.5")) * step).exp()
        )
    )
    return image.upper(), stationary.upper(), spectral.upper()


def local_bound(regions, a, b, extremum):
    return extremum(v for left, right, v in regions if (right is None or a < right) and left < b)


def outer_exclusion(rate, slope, density_size, drift_floor, near, far):
    """Check CCF2 entry hypotheses and the final powers of the annular energy argument."""
    if not (
        arb("0.47") < rate < arb("0.48")
        and arb("0.17") < slope < arb("0.19")
        and density_size < 19
        and drift_floor > arb(1) / 65
        and near < 4
        and far < 3
    ):
        raise ArithmeticError("unverified high-frequency coefficient bounds")
    damping = drift_floor * (1 / (1 + rate) - arb("0.55"))
    # Constants are exponents of C=exp(40000). Expanding the estimate avoids
    # constructing the enormous inner/outer cutoffs or rounding their products.
    inner, outer, diagonal, frequency = 100, 20_000, -2_000_000, 8_000_000
    velocity = (
        4 + inner // 2 - outer // 20,
        3 + outer + diagonal // 4,
        35 + 4 * outer - 2 * diagonal - frequency,
    )
    phase = [35 - inner // 2, 35 + 4 * inner - frequency, *(35 + inner + v for v in velocity)]
    energy = [
        12 - inner // 2,
        6 + 5 * inner // 2 - outer // 20,
        *(6 + 3 * inner + v for v in velocity),
        *(8 + c for c in phase),
        21 + 11 * outer + diagonal,
        50 + 15 * outer - 2 * diagonal - frequency,
    ]
    if not (
        damping > arb("0.001") and 2 * len(energy) * (arb(40000) * max(energy)).exp() < damping
    ):
        raise ArithmeticError("high-frequency energy exclusion failed")
    return dict(
        log_outer_radius=40_000 * frequency,
        energy_largest_power_of_C=max(energy),
        conditional_damping_lower=damping.lower(),
    )


def certify(model, bits=1536):
    with ctx.workprec(bits):
        panels, blocks = blended_panels(model), analytic_blocks(model)
        rate = arb(rational(model["rate"]))
        potential_primitive_at_zero = potential_jet(blocks, arb(0))[0].real
        origin = frozen_fields(panels, blocks, potential_primitive_at_zero, 0)
        density, drifts = [], []
        certify_density(panels, blocks, regions=density)
        certify_drift(panels, blocks, origin[2], rate, regions=drifts)
        # Exact amplitude normalization at a fixed rate preserves the leading power at infinity.
        scale = (1 + rate / 2) / origin[2]
        h = max(v for _, _, v in density)
        moment_norm = 6 / arb.pi()
        velocity_norm = (3 * arb(3).log() + 8) / arb.pi()
        # This radius is a hypothesis only for transfer to a nearby exact background.
        tube = arb("1e-10")
        rate_error = 2 * moment_norm * tube
        density_error = abs(scale - 1) * h + tube
        drift_error = rate_error + velocity_norm * density_error
        rho_max = scale * h + tube
        slope = -origin[1] * scale
        if not (0 < slope < arb("0.2") and abs(scale - 1) < arb("1e-15")):
            raise ArithmeticError("trial normalization changed")
        loose = arb("1e-6")
        rate_upper, rate_lower = rate + loose, rate - loose
        if not (0 < rate_lower < rate_upper < 1 and rate_error < loose):
            raise ArithmeticError("invalid matching-parameter box")
        ball = 2 * (1 + loose) * max((h * scale).upper(), arb(2))
        near, far = kernel_constants()
        left, right = -24, 44
        near_error, far_error = near * arb(2) ** left, far * arb(2) ** (-right // 2)
        near_size, near_lip = end_bounds(
            near_error, 1, arb("0.2"), rate_lower / 2, rate_upper, ball
        )
        far_size, far_lip = end_bounds(
            far_error, arb("0.5"), arb(2), 1 + rate_lower, rate_upper, ball
        )
        cap = arb(64)
        d_near = rate_lower / 2 - rho_max * near_error
        d_far = 1 + rate_lower - rho_max * far_error
        gaps = 3 - rate_upper / d_near, arb("0.5") - rate_upper / d_far
        if not min(d_near, d_far, *gaps) > 0:
            raise ArithmeticError("unresolved endpoint spectral transport")

        def spectral_end(error, floor, gap):
            return rho_max * error / floor * (1 + (cap + rate_upper) / (floor * gap))

        image = max(near_size.upper(), far_size.upper())
        stationary = max(near_lip.upper(), far_lip.upper())
        spectral = max(
            spectral_end(near_error, d_near, gaps[0]).upper(),
            spectral_end(far_error, d_far, gaps[1]).upper(),
        )

        @cache
        def interpolation(ratio, n):
            step = arb(ratio).log() / n
            return step, interpolation_kernel_error(step).upper()

        # The integral of |k''| on either tail past log(2) is at most this number.
        tail_prime = 2 / arb.pi() * (arb("0.5") * arb("0.5").atanh() + arb(1) / 3)
        counts, slabs = [], []
        for octave in range(left, right):
            divisions = 16 if 1 <= octave <= 2 else 1
            start = fmpq(2) ** octave
            for k in range(divisions):
                a, b = start * (divisions + k) / divisions, start * (divisions + k + 1) / divisions
                raw_floor = max(
                    local_bound(drifts, a, b, min),
                    (1 + rate - origin[2] - h * near * arb(b)).lower(),
                    (1 + rate - h * far / arb(a).sqrt()).lower(),
                )
                raw_size = local_bound(density, a, b, max)
                anchor = raw_size * scale * (1 + loose)
                floor = raw_floor - abs(scale - 1) * velocity_norm * h - loose
                spectral_floor = raw_floor - drift_error
                if not min(floor, spectral_floor) > 0:
                    raise ArithmeticError("unresolved positive drift")
                end_error = 2 * min(near * arb(b), far / arb(a).sqrt())
                local_weight = min(arb(1), 2 * arb(b), (2 / arb(a)).sqrt())
                n = 1
                while n <= 2**20:
                    step, kernel = interpolation(b / a, n)
                    # On [a/2,2b] the input weight is <= local_weight. Outside,
                    # integrate the one-sided monotone |k''| bounds on both tails.
                    error = min(
                        end_error.upper(),
                        kernel,
                        (local_weight * kernel + step**2 * tail_prime / 4).upper(),
                    )
                    bounds = panel_bounds(
                        step,
                        error,
                        anchor,
                        ball,
                        floor,
                        rate_upper,
                        raw_size * scale + tube,
                        spectral_floor,
                        cap,
                    )
                    if bounds is not None and bounds[0] < ball and max(bounds[1:]) < arb("0.5"):
                        break
                    n *= 2
                else:
                    raise ArithmeticError("unresolved panel contraction")
                counts.append(n)
                slabs.append([str(a), str(b), n])
                image, stationary, spectral = (
                    max(x, y) for x, y in zip((image, stationary, spectral), bounds, strict=True)
                )
        if not (image < ball and stationary < 1 and spectral < 1):
            raise ArithmeticError("whole-line flux contraction failed")
        # Test the full integrated stationary fixed point before freezing matching data.
        test_y = fmpq(17, 4)
        yb = arb(test_y)
        _, _, _, u, vorticity_area = frozen_fields(
            panels, blocks, potential_primitive_at_zero, test_y
        )
        area = -scale * vorticity_area
        drift = 1 + rate - scale * u / yb
        # eta=y^3/(1+y²)^2 has zero slope, ||eta||_w <= 1, and delta lambda=1.
        eta_area = ((1 + yb**2).log() + 1 / (1 + yb**2) - 1) / 2
        eta_m = yb.atan() / yb - 1 / (2 * (1 + yb**2))
        derivative = (area + rate * eta_area) / (yb * drift) - rate * area * (1 - eta_m) / (
            yb * drift**2
        )
        full_derivative_lower = (abs(derivative) * yb.sqrt()).lower()
        if not full_derivative_lower > 1:
            raise ArithmeticError("the direct stationary-map obstruction failed")
        # Independent in-between-grid check of the frozen physical residual.
        y = rational(26.733333333333334)
        omega, dy, hilbert, velocity, _ = frozen_fields(panels, blocks, arb(0), y)
        defect = (1 - hilbert) * omega + ((1 + rate) * arb(y) - velocity) * dy
        if not arb("4.68e-15") < defect < arb("4.69e-15"):
            raise ArithmeticError("in-between-grid residual check failed")
        return dict(
            bits=bits,
            normalization_scale=scale,
            normalized_slope=slope,
            normalized_trial_rate=rate,
            raw_density_norm_upper=h,
            trial_ball_radius=ball,
            density_tube_hypothesis=tube,
            conditional_rate_error_upper=rate_error.upper(),
            conditional_drift_error_upper=drift_error.upper(),
            log2_cuts=[left, right],
            log_uniform_slabs=slabs,
            panels=sum(counts),
            stationary_matching_dimension=2 * sum(counts) + 4,
            full_stationary_map_derivative_norm_lower=full_derivative_lower,
            stationary_image_norm_upper=image,
            stationary_fixed_data_contraction_upper=stationary,
            conditional_high_frequency=outer_exclusion(
                rate + arb(0, rate_error),
                slope + arb(0, tube),
                rho_max,
                arb(1) / 64 - drift_error,
                near,
                far,
            ),
            spectral_right_half_disk_radius=64,
            spectral_fixed_data_contraction_upper=spectral,
            spectral_fixed_data_inverse_upper=(1 / (1 - spectral)).upper(),
            independent_raw_residual=dict(y_binary64=float(y), value=defect),
            stationary_matching_zero_verified=False,
            continuum_winding_verified=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=1536)
    args = parser.parse_args()
    raw = FIXTURE.read_bytes()
    result = certify(json.loads(raw)["profile"], args.bits)
    result["fixture_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, default=lambda v: v.str(22), indent=2))
