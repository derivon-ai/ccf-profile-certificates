# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Weighted integrated forcing of the explicit CCF mode on the validated profile.

For m=V_f/y, g=integral_0^y f/y, the integrated residual is
E=(1+lambda-U/y)f-Omega*m-(lambda-mu)g. The forcing in the integrated
resolvent equation for (L-mu)f is -E. Given a contour resolvent bound, this
forcing and the certified lower norm of f can enter a Riesz projection estimate.
"""

import argparse
import json
import math
from bisect import bisect_left, bisect_right

import numpy as np
from ccf_picard_check import potential_values
from ccf_picard_inverse import kernel_primitive, normalized_inverse_center
from ccf_proof_bounds import ROOT, disk_fields, potential_fields, tail_fields, terms
from ccf_spectral_matching import SUBPANELS, bweight, forcing_setup
from flint import arb, arb_series, ctx, fmpq


def mode_blocks(profile, mode):
    alpha = 1 / (1 + arb(profile["lambda"]))
    beta = (1 + arb(mode["growth"])) * alpha
    return terms(
        mode,
        [
            1 - beta,
            *(1 - beta - j * alpha for j in range(1, 5)),
            *(-j * alpha for j in range(1, 5)),
        ],
    )


def jet_majorant(jet, disk_bound, skip, degree):
    # For real z in [-1,1], Cauchy on |z|=4 bounds the omitted terms.
    # Dividing by z^skip after exact low-order cancellation has the same tail.
    for k in range(skip):
        if not jet[k].contains(0):
            raise ArithmeticError("power-series parity or origin condition failed")
    return sum((jet[k].abs_upper() for k in range(skip, degree)), arb(0)) + disk_bound / (
        3 * 4 ** (degree - 1)
    )


def cell_bounds(state, mode, g0, rate, ell, center, half, degree):
    y = arb_series([center, half], prec=degree)
    omega, _, _, velocity = potential_fields(state, center, half, degree)
    f, _, _, vf = potential_fields(mode, center, half, degree)
    if center.is_zero():
        ig0 = arb(0)
    else:
        ig0 = g0 - potential_values(mode, center)[1].real
    ig = arb_series([ig0, *(half * f[k - 1] / k for k in range(1, degree))], prec=degree)
    flux = ((1 + rate) * y - velocity) * f - omega * vf - ell * ig
    radius = 4 * half
    umax, omax, _ = disk_fields(state, center, radius)
    vmax, fmax, _ = disk_fields(mode, center, radius)
    imax = abs(g0) + vmax
    flux_max = ((1 + rate) * (center + radius) + umax) * fmax + omax * vmax + abs(ell) * imax
    if center.is_zero():
        # flux and the primitive are even and vanish at zero, f and Vf are odd.
        return (
            jet_majorant(flux, flux_max, 2, degree) / half**2,
            jet_majorant(f, fmax, 1, degree) / half,
            jet_majorant(ig, imax, 2, degree) / half**2,
            jet_majorant(vf, vmax, 1, degree) / half,
            jet_majorant(omega, omax, 1, degree) / half,
        )
    low, high = center - half, center + half
    b_low = min(low.lower(), (1 / high.sqrt()).lower())
    yb_low = min((low**2).lower(), low.sqrt().lower())
    return (
        jet_majorant(flux, flux_max, 0, degree) / yb_low,
        jet_majorant(f, fmax, 0, degree) / b_low,
        jet_majorant(ig, imax, 0, degree) / yb_low,
        jet_majorant(vf, vmax, 0, degree) / low,
        jet_majorant(omega, omax, 0, degree) / b_low,
    )


def tail_bounds(state, mode, g0, rate, ell, start):
    # sqrt(y)|f| and |G|/sqrt(y) use the power envelopes at the left endpoint.
    # The slopes below prove each of those majorants decreases throughout.
    for scale, power, _ in [*state, *mode]:
        if not (
            (1 - power) * start**2 / (start**2 + scale**2) > arb(fmpq(1, 2))
            and power < arb(fmpq(1, 2))
        ):
            raise ArithmeticError("far-field monotonicity not proved")
    u, om, *_ = tail_fields(state, start, 1 + rate, arb(1))
    m, f, *_ = tail_fields(mode, start, 1 + rate, arb(1))
    weight = start.sqrt()
    gf = m * weight + abs(g0) / weight
    return (1 + rate + u) * f * weight + om * weight * m + abs(ell) * gf, f * weight, gf, m


def upward(x):
    return math.nextafter(float(x.upper()), math.inf)


def conditional_observed_radius(report, contour_inverse):
    r"""Assume the true disk has count one and ||(I-T_z)^(-1)|| <= contour_inverse.

    Set J(z)=(z-mu0) M(z-L)^(-1)f-Mf. The integrated equation has
    source -E, hence ||J|| <= H=contour_inverse * ||M f_E||. For the
    rank-one Riesz projector P, the two contour integrals give
    ||MPf-Mf|| <= rH/(r-|mu0-c|) and ||(mu*-mu0)MPf|| <= rH.
    """
    if not contour_inverse >= 0:
        raise ValueError("contour inverse norm must be nonnegative")
    radius = arb(fmpq(1, 20))
    delta = abs(arb(report["growth_of_explicit_mode"]) - fmpq(365, 1000))
    if not delta < radius:
        raise ArithmeticError("the trial eigenvalue must lie in the counting circle")
    source = report["forced_transport_on_disk"]["explicit_residual_to_velocity_sup_upper"]
    response = contour_inverse * arb(source)
    projected = arb(report["physical_velocity_sup_lower"]) - radius * response / (radius - delta)
    if not projected > 0:
        raise ArithmeticError("the projected explicit velocity lacks a positive norm bound")
    return upward(radius * response / projected)


def absolute_velocity_convolution(values, step, near, far):
    """Supremum of raw |M| on a positive log-cell envelope and two wings.

    K(t)=exp(t) log(coth(|t|/2))/pi increases on t<0 and decreases on
    t>0. For distinct input/output cells the maximizing target endpoint
    is therefore known. For overlapping cells use the union of both
    adjacent kernel intervals. Targets outside the grid give a smaller
    interior contribution than a boundary target by the same monotonicity.
    """
    n = len(values)
    if not n or not step > 0 or any(not x >= 0 for x in (near, far, *values)):
        raise ValueError("positive cell length and nonnegative envelopes are required")
    c = 2 / arb.pi()
    # tab[j+n] equals the raw positive primitive at t=j*step.
    tab = [c * j * step - kernel_primitive(j * step) for j in range(-n, n + 1)]

    def weight(j):
        i = n + j
        if j < 0:
            return tab[i + 1] - tab[i]
        if j > 0:
            return tab[i] - tab[i - 1]
        return tab[i + 1] - tab[i - 1]

    kernel = np.asarray([upward(weight(j)) for j in range(1 - n, n)])
    source = np.asarray([upward(v) for v in values])
    if np.any(kernel < 0) or not np.isfinite(kernel).all() or not np.isfinite(source).all():
        raise ArithmeticError("the log-kernel table is unresolved")
    highest = max(kernel[n - 1 - i : 2 * n - 1 - i] @ source for i in range(n))
    # A positive n-term dot accumulates at most gamma_(2n). Cover subnormals
    # additively. Near e^(q-L) / far e^((R-q)/2) cost their L1 mass+sup.
    if n * np.finfo(float).eps > 0.001:
        raise ArithmeticError("too many terms for the dot product contract")
    core = arb(float(highest)) * (1 + 8 * n * arb(float(np.finfo(float).eps)))
    return (
        core
        + n * arb(float(np.finfo(float).tiny))
        + c * (near + 2 * far + max(near.upper(), far.upper()))
    ).upper()


def transport_gains(profile, density_error, rate_error, forcing_cells):
    """Gains for (z-L)u, given separately its integrated forcing and M u.

    Write d f = (lambda-z)g + Omega*m + E, g_q=f-g. Propagate upper
    envelopes for |g|/b for each of the two source inputs m and E/b.
    This includes the infinite starting/ending wings of the growing mode.
    """
    left, right = -10, 20
    radius = arb(fmpq(1, 20))
    setup = forcing_setup(profile, left, right, radius, density_error, rate_error)
    ell, dfar, mf, _, _, _, _, panels = setup
    blocks, _, moment = normalized_inverse_center(profile)
    rate = 2 * moment - 2
    real = rate + rate_error - arb(fmpq(365, 1000)) + radius
    second = disk_fields(blocks, arb(0), arb(0))[2]
    near = moment - 1 - second * arb(left).exp() / 2 - rate_error - 8 * density_error / arb.pi()
    a0, a1 = real / near - 2, real / dfar - arb(fmpq(1, 2))
    if not (near > 0 and a0 < 0 and a1 < 0):
        raise ArithmeticError("exterior transport failed")
    starts = [math.nextafter(float(low.lower()), -math.inf) for low, _, _ in forcing_cells]
    ends = [upward(high) if high is not None else math.inf for _, high, _ in forcing_cells]
    magnitudes = [v for _, _, v in forcing_cells]

    def cell_forcing(lo, hi):
        i = bisect_left(ends, math.nextafter(float(lo.lower()), -math.inf))
        j = len(starts) if hi is None else bisect_right(starts, upward(hi))
        return max(magnitudes[i:j])

    source0 = (second + density_error, arb(1), cell_forcing(arb(0), arb(left).exp()))
    g = [v / (near * -a0) for v in source0]
    gains = [(ell * gi + v) / near for gi, v in zip(g, source0, strict=True)]
    # The physical velocity of a density bounded by a nonconstant F satisfies
    # ||M f|| <= (2/pi)(integral F dq + sup F), with F in unweighted units.
    largest = mass = gains[2] * arb(left).exp()
    near_density = largest
    density_cells = []
    for j, slab in enumerate(panels, start=left):
        for k, (acceleration, forcing, ell_d, om_d) in enumerate(slab):
            qlo, qhi = arb(j) + fmpq(k, SUBPANELS), arb(j) + fmpq(k + 1, SUBPANELS)
            local = cell_forcing(qlo.exp(), qhi.exp())
            inv_d = ell_d / ell.lower()
            time = max(arb(1), acceleration.upper()) / SUBPANELS
            inputs = ((forcing, om_d), (time * inv_d, inv_d), (time * inv_d * local, inv_d * local))
            for i, (a, b) in enumerate(inputs):
                end = acceleration * g[i] + a
                envelope = (ell_d * max(g[i].upper(), end.upper()) + b).upper()
                gains[i] = max(gains[i].upper(), envelope)
                if i == 2:
                    value = max(bweight(qlo).upper(), bweight(qhi).upper()) * envelope
                    largest = max(largest.upper(), value.upper())
                    mass += value / SUBPANELS
                    density_cells.append(value.upper())
                g[i] = end
    for i, v in enumerate((mf, arb(1), cell_forcing(arb(right).exp(), None))):
        scale = max(g[i].upper(), (v / (dfar * -a1)).upper())
        envelope = ((ell * scale + v) / dfar).upper()
        gains[i] = max(gains[i].upper(), envelope)
        if i == 2:
            value = envelope * bweight(arb(right))
            largest = max(largest.upper(), value.upper())
            mass += 2 * value
            far_density = value
    rough = 2 * (mass + largest) / arb.pi()
    direct = absolute_velocity_convolution(
        density_cells, 1 / arb(SUBPANELS), near_density, far_density
    )
    return {
        "unit_velocity_to_density_b_upper": upward(gains[0]),
        "unit_integrated_forcing_b_to_density_b_upper": upward(gains[1]),
        "explicit_residual_to_density_b_upper": upward(gains[2]),
        "explicit_residual_to_velocity_sup_upper": upward(min(rough.upper(), direct)),
        "velocity_l1_plus_sup_upper": upward(rough),
        "velocity_direct_convolution_upper": upward(direct),
        "disk_center": 0.365,
        "disk_radius": 0.05,
    }


def certify(
    profile,
    mode,
    density_error,
    rate_error,
    *,
    degree=26,
    subdivisions=8,
    tail_exponent=80,
    log_radius=None,
):
    if degree < 4 or subdivisions < 4 or tail_exponent < 4 or density_error < 0 or rate_error < 0:
        raise ValueError("invalid proof parameters")
    state, _, moment = normalized_inverse_center(profile)
    rate = 2 * moment - 2
    growth = arb(mode["growth"])
    ell = rate - growth
    perturbation = mode_blocks(profile, mode)
    g0 = potential_values(perturbation, 0)[1].real
    start_exp = -7
    origin = arb(2) ** start_exp
    if log_radius is not None and not log_radius >= 0:
        raise ValueError("logarithmic profile radius must be nonnegative")
    rows = []

    def register(low, high, bounds):
        delta = density_error
        if log_radius is not None and high is not None:
            weight = 1 + (1 + high**2).log() / 2
            delta = min(density_error.upper(), (bounds[4] * (log_radius * weight).expm1()).upper())
        if high is None:
            cap = 1 / low.sqrt()
            integral = 2 * cap
        elif high <= 1:
            cap, integral = high, high - low
        elif low >= 1:
            cap, integral = 1 / low.sqrt(), 2 * (1 / low.sqrt() - 1 / high.sqrt())
        else:
            cap, integral = arb(1), 1 - low + 2 * (1 - 1 / high.sqrt())
        rows.append((low, high, bounds[:4], delta, delta * cap, delta * integral))

    initial = cell_bounds(state, perturbation, g0, rate, ell, arb(0), origin, degree)
    maxima = initial[:4]
    register(arb(0), origin, initial)
    cells = 2
    for j in range(start_exp, tail_exponent):
        left = arb(2) ** j
        # Both polynomial Hardy cores use scale 3. On disks of this size
        # their degree-180 Cauchy majorant overshoots near y=3.
        n = 4 * subdivisions if 0 <= j <= 3 else subdivisions
        half = left / (2 * n)
        cells += n
        for k in range(n):
            center = left + (2 * k + 1) * half
            bounds = cell_bounds(state, perturbation, g0, rate, ell, center, half, degree)
            register(center - half, center + half, bounds)
            maxima = [max(a.upper(), b.upper()) for a, b in zip(maxima, bounds[:4], strict=True)]
    tail = tail_bounds(state, perturbation, g0, rate, ell, arb(2) ** tail_exponent)
    register(arb(2) ** tail_exponent, None, tail)
    flux, fnorm, gnorm, mnorm = (
        max(a.upper(), b.upper()) for a, b in zip(maxima, tail, strict=True)
    )
    # Delta d = 2 M_delta(-infinity) - M_delta(q). The step kernel
    # gives weight two below q and one above it; its integrable remainder
    # costs (2/pi) sup |delta Omega|. The same physical sign determines
    # delta lambda = -(4/pi) integral delta Omega dq.
    mass = sum((row[5] for row in rows), arb(0))
    amplitude = max(row[4].upper() for row in rows)
    delta_lambda = min(rate_error.upper(), (4 * mass / arb.pi()).upper())
    prefix, forcing = arb(0), []
    for low, high, (residual, f, g, m), delta, _, piece in rows:
        prefix += piece
        dd = min(
            (rate_error + 8 * density_error / arb.pi()).upper(),
            (2 * (mass + prefix + amplitude) / arb.pi()).upper(),
        )
        forcing.append((low, high, (residual + dd * f + delta * m + delta_lambda * g).upper()))
    true_forcing = max(v for _, _, v in forcing)
    observed_lower = max(
        (abs(potential_values(perturbation, arb(k) / 8)[1].imag) / (arb(k) / 8)).lower()
        for k in range(1, 65)
    )
    f_at_four = abs(potential_values(perturbation, arb(4))[0].imag) * 2
    return {
        "growth_of_explicit_mode": float(growth),
        "frozen_integrated_residual_b_upper": upward(flux),
        "far_field_frozen_residual_b_upper": upward(tail[0]),
        "true_integrated_residual_b_upper": upward(true_forcing),
        "mode_b_upper": upward(fnorm),
        "mode_b_lower": math.nextafter(float(f_at_four.lower()), -math.inf),
        "primitive_average_b_upper": upward(gnorm),
        "physical_velocity_sup_upper": upward(mnorm),
        "physical_velocity_sup_lower": math.nextafter(float(observed_lower), -math.inf),
        "forced_transport_on_disk": transport_gains(profile, density_error, rate_error, forcing),
        "density_error_b_upper": upward(density_error),
        "log_density_radius_upper": upward(log_radius) if log_radius is not None else None,
        "stationary_rate_error_upper": upward(rate_error),
        "positive_cells_including_origin_and_tail": cells,
        "degree": degree,
        "precision_bits": ctx.prec,
        "tail_exponent": tail_exponent,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, default=26)
    parser.add_argument("--subdivisions", type=int, default=8)
    parser.add_argument("--tail-exponent", type=int, default=80)
    parser.add_argument("--bits", type=int, default=128)
    parser.add_argument(
        "--contour-inverse",
        help="conditional radius given a true simple count and a uniform velocity inverse bound",
    )
    args = parser.parse_args()
    ctx.prec, ctx.cap = args.bits, args.degree + 2
    profile = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    mode = json.loads((ROOT / "docs/benchmarks/ccf_mode_cpu.json").read_text())
    # Conservative outward rounding of the independent refinement-64 profile proof.
    density_error, rate_error = arb("1.016571e-6"), arb("3.279062e-7")
    result = certify(
        profile,
        mode,
        density_error,
        rate_error,
        degree=args.degree,
        subdivisions=args.subdivisions,
        tail_exponent=args.tail_exponent,
        log_radius=arb("4.090807e-8"),
    )
    if args.contour_inverse:
        result["conditional_observed_growth_radius_upper"] = conditional_observed_radius(
            result, arb(args.contour_inverse)
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
