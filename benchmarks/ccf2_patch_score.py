# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Score the CCF2 Chebyshev patch benchmark on two held-out physical grids."""

import argparse
import json
from pathlib import Path

import numpy as np
from ccf_orientation import potential_profile, raw_residual
from numpy.polynomial import chebyshev, legendre

FIXTURE = Path(__file__).resolve().parents[1] / "docs/benchmarks/ccf2_tail_profile.json"
WIDE = np.longdouble
PI = np.arccos(WIDE(-1))


def refined_gauss(order):
    """Recompute both Legendre roots and their weights in working precision."""
    nodes = legendre.leggauss(order)[0].astype(WIDE)

    def value_and_slope(x):
        previous, current = np.ones_like(x), x
        for j in range(1, order):
            previous, current = current, ((2 * j + 1) * x * current - j * previous) / (j + 1)
        return current, order * (previous - x * current) / (1 - x * x)

    for _ in range(2):
        value, slope = value_and_slope(nodes)
        nodes -= value / slope
    _, slope = value_and_slope(nodes)
    return nodes, 2 / ((1 - nodes * nodes) * slope * slope)


def compact_fields(x, joins, polynomials, derivatives=None):
    value = np.zeros_like(x)
    slope = np.zeros_like(x)
    previous = np.ones_like(x)
    previous_derivative = np.zeros_like(x)
    left = WIDE(0)
    for j, (start, end) in enumerate(joins):
        t = np.clip((x - start) / (end - start), 0, 1)
        z = np.minimum(t, 1 - t)
        small = z**5 * (126 + z * (-420 + z * (540 + z * (-315 + 70 * z))))
        switch = np.where(t <= 0.5, small, 1 - small)
        dswitch = 630 * t**4 * (1 - t) ** 4 / (end - start)
        mask = (x >= left) & (x <= end)
        scale = (end - left) / 2 if j else end
        mid = (end + left) / 2 if j else 0
        local = (x[mask] - mid) / scale
        p = chebyshev.chebval(local, polynomials[j])
        weight = previous[mask] - switch[mask]
        value[mask] += weight * p
        if derivatives is not None:
            slope[mask] += (previous_derivative[mask] - dswitch[mask]) * p
            slope[mask] += weight * chebyshev.chebval(local, derivatives[j]) / scale
        previous, previous_derivative, left = switch, dswitch, start
    return value, slope


def log_distance(x):
    # At a shared endpoint the two principal-value log(epsilon) terms cancel
    # in physical coordinates. Drop this common term on both adjacent panels.
    return np.log(np.where(x == 0, WIDE(1), np.abs(x)))


def analytic_correction(y, correction):
    """Fields of power-law potentials and reflected, shifted rational potentials."""
    y = np.asarray(y, dtype=WIDE)
    result = [np.zeros_like(y) for _ in range(4)]
    for scale, power, coefficient in correction["powers"]:
        scale, power, coefficient = map(WIDE, (scale, power, coefficient))
        t = 1 - 1j * y / scale
        value = coefficient * t**power
        first = -1j * power * value / t
        second = -power * (power - 1) * value / (scale * t**2)
        for target, block in zip(
            result, (-first.real, -second.real, -first.imag, -scale * value.imag), strict=True
        ):
            target += block
    for group in correction["poles"]:
        scale = WIDE(group["scale"])
        center = WIDE(group["center"])
        real = np.asarray(group["real"], dtype=WIDE)
        imag = np.asarray(group["imag"], dtype=WIDE)
        if (
            scale <= 0
            or real.ndim != 1
            or not len(real)
            or imag.shape != ((len(real),) if center else (0,))
        ):
            raise ValueError("invalid width or coefficients for a reflected potential")
        # Reflection with conjugate coefficients gives an odd real vorticity.
        for location, weights in (
            ((center, real + 1j * imag), (-center, real - 1j * imag))
            if center
            else ((center, real),)
        ):
            coefficients = np.r_[0, weights / np.arange(1, len(weights) + 1)]
            evaluate = potential_profile(coefficients, 0, [], scale, 1)
            for target, block in zip(result, evaluate(y - location), strict=True):
                target += block
    return result


def profile_components(profile):
    """Return the patch geometry, Chebyshev coefficients and analytic background."""
    joins = np.asarray(profile["joins"], dtype=WIDE)
    n = np.asarray(profile["n"])
    coefficients = np.asarray(profile["c"], dtype=WIDE)
    nb = profile["base"] + 4
    if n.ndim != 1 or not len(n) or not np.issubdtype(n.dtype, np.integer) or np.any(n < 1):
        raise ValueError("expected positive Chebyshev mode counts")
    if coefficients.shape != (nb + n.sum(),) or joins.shape != (len(n), 2):
        raise ValueError("mode counts, coefficient count and patch geometry must agree")
    if np.any(joins[:, 1] <= joins[:, 0]) or np.any(np.diff(joins, axis=0) <= 0):
        raise ValueError("expected ordered transitions of positive width")
    polys = np.split(coefficients[nb:], np.cumsum(n)[:-1])
    # The origin patch contains only odd Chebyshev modes.
    polys[0] = np.column_stack((np.zeros_like(polys[0]), polys[0])).ravel()
    rate = WIDE(profile["rate"])
    alpha = 1 / (1 + rate)
    background = potential_profile(
        coefficients[:nb], 1 - alpha, 1 - alpha * np.arange(2, 6), WIDE(2.8), WIDE(10)
    )
    return joins, polys, background


def fields(profile, y, order):
    """Evaluate vorticity, its derivative, its Hilbert transform and the velocity."""
    y = np.asarray(y, dtype=WIDE)
    if y.ndim != 1 or np.any(~np.isfinite(y)) or np.any(y < 0):
        raise ValueError("expected finite nonnegative physical coordinates")
    joins, polys, background = profile_components(profile)
    derivatives = [chebyshev.chebder(p) for p in polys]
    degree = max(map(len, polys)) - 1 + 9  # degree-nine polynomial blending
    if order <= degree:
        raise ValueError("choose a quadrature order greater than the blended polynomial degree")
    omega, slope, hilbert, velocity = background(y)
    compact, compact_derivative = compact_fields(y, joins, polys, derivatives)
    nodes, weights = refined_gauss(order)
    projection = legendre.legvander(nodes, degree).T * (np.arange(degree + 1)[:, None] + WIDE(0.5))
    edges = np.unique(np.r_[WIDE(0), joins.ravel()])
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mid, half = (a + b) / 2, (b - a) / 2
        samples = mid + half * nodes
        values, _ = compact_fields(samples, joins, polys)
        weighted = weights * values
        # A constant contributes only to Legendre mode zero. Integrate it
        # exactly so its quadrature roundoff cannot enter the logarithmic kernel.
        offset = (values[0] + values[-1]) / 2
        coeff = projection @ (weights * (values - offset))
        coeff[0] += offset
        # Combine the two reflected panels before evaluation in the far field.
        far = y >= WIDE(1.5) * b
        outer = y[far, None]
        hilbert[far] += (
            2 * half / PI * ((samples / ((outer - samples) * (outer + samples))) @ weighted)
        )
        velocity[far] += half / PI * (np.log1p(-2 * samples / (outer + samples)) @ weighted)
        for sign in (1, -1):
            sy = sign * y
            q = (sy - mid) / half
            near = (abs(q) < WIDE(1.012)) & ~far
            regular = ~near & ~far
            hilbert[regular] += half / PI * ((1 / (sy[regular, None] - samples)) @ weighted)
            velocity[regular] += (
                sign * half / PI * (np.log(abs(q[regular, None] - nodes)) @ weighted)
            )
            z = q[near]
            # The first two Legendre moments of 1/(z-t) seed its recurrence.
            moment = np.empty((len(z), degree + 2), dtype=WIDE)
            moment[:, 0] = log_distance(sy[near] - a) - log_distance(sy[near] - b)
            moment[:, 1] = z * moment[:, 0] - 2
            for k in range(1, degree + 1):
                moment[:, k + 1] = ((2 * k + 1) * z * moment[:, k] - k * moment[:, k - 1]) / (k + 1)
            hilbert[near] += (moment[:, :-1] @ coeff) / PI
            log0 = (z + 1) * log_distance(z + 1) - (z - 1) * log_distance(z - 1) - 2
            log_moments = (moment[:, 2:] - moment[:, :-2]) / (2 * np.arange(1, degree + 1) + 1)
            velocity[near] += sign * half / PI * (log0 * coeff[0] + log_moments @ coeff[1:])
    state = (omega + compact, slope + compact_derivative, hilbert, velocity)
    if "analytic_correction" in profile:
        correction = analytic_correction(y, profile["analytic_correction"])
        return tuple(value + delta for value, delta in zip(state, correction, strict=True))
    return state


def residual(profile, y, order):
    return raw_residual(y, profile["rate"], *fields(profile, y, order))


def validation_grids():
    return (
        np.unique(
            np.r_[
                np.linspace(0.0007, 20, 3401),
                np.linspace(4.12, 4.45, 2200),
                np.geomspace(20.01, 2e9, 677),
            ]
        ),
        np.unique(
            np.r_[
                np.linspace(0.00032, 25, 6803),
                np.linspace(4.115, 4.462, 4400),
                np.geomspace(25.01, 1e12, 1111),
            ]
        ),
    )


def grid_score(profile, y, order):
    errors = abs(residual(profile, y, order))
    peak = np.argmax(errors)
    return dict(
        points=len(y),
        order=order,
        max_abs=float(errors[peak]),
        y=float(y[peak]),
        max_abs_near_1900=float(max(errors[(y > 1550) & (y < 2450)])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", type=Path, default=FIXTURE)
    args = parser.parse_args()
    fit = json.loads(args.profile.read_text())
    print(
        json.dumps(
            [grid_score(fit, y, q) for y, q in zip(validation_grids(), (164, 193), strict=True)],
            indent=2,
        )
    )
