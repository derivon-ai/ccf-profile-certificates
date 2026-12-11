# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
r"""Verify finite Newton preconditioners for the full normalized CCF Picard derivative.

Let q=log(y/a), m=H(Ωv)(0), r=V_{Ωv}/y-m, ρ=U/y-M and d=M-1-ρ.
In the integrated derivative the singular Hilbert term can be removed exactly:

  DP[v](q) = [(r-m)/d]_0^q + ∫₀^q [(2M-2)r - 2mρ]/d² dq.

This follows from the quotient rule and V'=H(Ωv), D'=2M-1-HΩ. The integrals
for m and r act on f=Ωv with the constant kernel -2/π and the logarithmic
kernel [exp(z) log|tanh(z/2)| + 2]/π respectively, z=q_input-q_output.
The finite operator integrates these kernels exactly on each constant source
cell. The outer q integral uses the composite trapezoid. Input samples are
v(q_j)/w_j, w=1+log(1+y²)/2, and output is divided by the same weight.
There are n cells on each side of the gauge, plus its central cell. We set
v(0)=0 and take the source zero outside their union.

Finite input point sampling cannot approximate DP in weighted sup operator
norm. Given any finite nodes y_j, multiply the shape direction v from
ccf_picard_check by the smooth notch product
Π_j (y²-y_j²)²/[(y²-y_j²)²+ε²]. Every sample now vanishes, the norm
is bounded by ||v||, and the output at y=7/2 tends to the original by
dominated convergence in the integrated logarithmic kernel. Thus every
linear map through those samples differs from DP by norm >1.79. The
cell-mean estimate instead acts on integrated input sources. Passage
from the finite inverses to a continuum inverse remains open.

Arb encloses the coefficients and transcendental cell integrals. The matrix
assembly uses binary64 outward-rounded IntervalArray. A rounded dyadic
matrix inverse serves as a proposal; int64 products with checked overflow
prove the defect and the absolute inverse bound for the specified finite
operator under the IEEE-754 arithmetic contract of IntervalArray.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ccf_normalized_defect import gauge_bracket, normalized_state
from ccf_picard_check import cauchy_value, potential_values
from ccf_proof_bounds import disk_fields, polynomial_majorants, tail_fields
from flint import arb, ctx, fmpq
from omnibias.core.verified.interval_array import IntervalArray
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
DYADIC_SCALE = 2**24
INT_MAX = np.iinfo(np.int64).max


def _box(values):
    lo = np.array([float(v.lower()) for v in values])
    hi = np.array([float(v.upper()) for v in values])
    return IntervalArray(np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf))


def kernel_primitive(z):
    """Antiderivative of the regularized velocity kernel on log coordinates."""
    t = z.exp()
    a = abs(t - 1)
    first = arb(0) if z.is_zero() else (t - 1) * a.log()
    return (first - (t + 1) * (t + 1).log() + 2 * z) / arb.pi()


def normalized_inverse_center(data):
    """Use the same origin-normalized exponent and spatially gauged trial as Y."""
    rate, alpha, blocks = normalized_state(data)
    left, right = gauge_bracket(blocks)
    target = arb(fmpq(-1, 20))
    # Keep a certified sign-changing bracket even at low requested precision.
    for _ in range(60):
        midpoint = (left + right) / 2
        value = -cauchy_value(blocks, midpoint / 2).imag
        if value > target:
            left = midpoint
        elif value < target:
            right = midpoint
        else:
            break
    dilation = left.union(right)
    scaled = [(arb(s) / dilation, p, cs) for s, p, cs in blocks]
    # Replacing s by s/dilation gives G(dilation*y)/dilation, so the
    # Cauchy signal is translated in log y and its origin moment is fixed.
    return scaled, alpha, (2 + rate) / 2


def finite_jacobian(data, span, n):
    """Dyadic approximation to I-DP on 2n+1 nodes and a rigorous ∞ error bound."""
    if span <= 0 or n < 2:
        raise ValueError("positive integer log span and at least two cells per side required")
    step = arb(fmpq(span, n))
    indices = np.arange(2 * n + 1)
    msize = len(indices)
    blocks, _, moment = normalized_inverse_center(data)
    gauge = arb(fmpq(1, 2))
    correction = arb(1)
    samples, weights, drifts, offsets = [], [], [], []
    for j in range(-n, n + 1):
        y = gauge * (step * j).exp()
        signal, potential = potential_values(blocks, y)
        rhs = -correction * potential.imag / y - moment
        weight = 1 + (1 + y**2).log() / 2
        samples.append(-correction * signal.imag * weight if j else arb(0))
        weights.append(weight)
        drifts.append(moment - 1 - rhs)
        offsets.append(rhs)
    if not all(value > 0 for value in drifts):
        raise ArithmeticError("a sampled drift contains zero")

    endpoints = [kernel_primitive(step * fmpq(2 * j - 1, 2)) for j in range(-2 * n, 2 * n + 2)]
    kernels = _box(
        [right - left for left, right in zip(endpoints[:-1], endpoints[1:], strict=True)]
    )
    source = _box(samples)
    m = _box([-2 * step / arb.pi()]) * source

    def row(i):
        k = indices - i + 2 * n
        r = IntervalArray(kernels.lo[k], kernels.hi[k]) * source
        d = drifts[i]
        boundary = (r - m) * _box([1 / d])
        integrand = r * _box([(2 * moment - 2) / d**2]) - m * _box([2 * offsets[i] / d**2])
        return boundary, integrand

    center, integrand0 = row(n)
    dyadics = np.empty((msize, msize), dtype=np.int64)
    largest_error = 0.0
    for direction in (-1, 1):
        integrated = IntervalArray.point(np.zeros(msize))
        previous = integrand0
        halfstep = _box([direction * step / 2])
        for i in range(n + direction, (-1 if direction < 0 else msize), direction):
            boundary, integrand = row(i)
            integrated = integrated + halfstep * (previous + integrand)
            previous = integrand
            picard = (boundary - center + integrated) * _box([1 / weights[i]])
            identity = (indices == i).astype(float)
            jacobian = IntervalArray.point(identity) - picard
            integers = np.rint(jacobian.mid * DYADIC_SCALE)
            if not np.all(np.isfinite(integers)) or np.max(np.abs(integers)) >= 2**52:
                raise ArithmeticError(
                    "Jacobian coefficients outside the exact dyadic conversion range"
                )
            dyadics[i] = integers.astype(np.int64)
            difference = jacobian - IntervalArray.point(integers / DYADIC_SCALE)
            largest_error = max(
                largest_error, float(np.max(np.maximum(-difference.lo, difference.hi)))
            )
    dyadics[n] = (indices == n).astype(np.int64) * DYADIC_SCALE
    return dyadics, msize * arb(largest_error)


def log_weight(y):
    return 1 + (1 + y**2).log() / 2


def exterior_amplitude(blocks, correction, y_high):
    """Bound |Ω| at y≥y_high by amplitude*(y/y_high)^(-α)."""
    amplitude = arb(0)
    for scale, power, coefficients in blocks:
        t = y_high / scale
        if not t > 1:
            raise ValueError("the exterior must start above every potential scale")
        p, dp, _ = polynomial_majorants(coefficients, arb(1))
        amplitude += correction * t ** (power - 1) * (abs(power) * p + 2 * dp / t)
    return amplitude


def whole_line_bounds(blocks, correction, moment, alpha, first, second):
    """Bound d from below and the weighted source Ωw in L¹(dq) and L∞."""
    b = 2 * moment - 1
    # On the real line the |G'|, |G''| majorants used at y=0 apply at
    # every y because |w|=1 and all participating powers of |t| are negative.
    left = arb(fmpq(1, 64))
    low = (moment - 1 - second * left / 2).lower()

    def reciprocal_jet(floor, d1, d2):
        if not floor > 0:
            raise ArithmeticError("a reciprocal drift cell contains zero")
        return (d1 / floor**2).upper(), (d2 / floor**2 + 2 * d1**2 / floor**3).upper()

    def jet_max(a, b):
        return tuple(max(x, y) for x, y in zip(a, b, strict=True))

    slopes = reciprocal_jet(low, second * left / 2, 3 * second * left / 2)
    source_sup = second * left * log_weight(left)
    source_mass = source_sup
    for power in range(-6, 9):
        start = arb(2) ** power
        step = start / 256
        # On this dyadic block the real-line majorant for |G''| is largest
        # at its left endpoint, since every differentiated power is negative.
        slope = correction * disk_fields(blocks, start, arb(0))[2]
        # With q=log(y/a), |d(U/y)/dq|=|h-U/y|≤2*first.
        # Every cell point is at log-distance ≤step/(2*start) from its center.
        for j in range(256):
            y = start + (2 * j + 1) * step / 2
            signal, potential = potential_values(blocks, y)
            u = -correction * potential.imag
            lower_y, upper_y = y - step / 2, y + step / 2
            local = (correction * abs(signal.imag) + slope * step / 2) * log_weight(upper_y)
            source_mass += local * (upper_y / lower_y).log()
            source_sup = max(source_sup.upper(), local.upper())
            floor = (b - u / y - first / 256).lower()
            low = min(low, floor)
            # d'=U/y-HΩ, d''=-d'-y(HΩ)' in the log coordinate.
            d1 = abs(u / y - correction * signal.real) + first / 256 + slope * step / 2
            slopes = jet_max(slopes, reciprocal_jet(floor, d1, d1 + upper_y * slope))
    tail_u, tail_h, tail_dh, _ = tail_fields(blocks, arb(512), b, arb(1))
    amplitude = exterior_amplitude(blocks, correction, arb(512))
    w_far = log_weight(arb(512))
    if not alpha * w_far > 1:
        raise ValueError("tail threshold too small to bound the source maximum")
    source_mass += amplitude * (w_far / alpha + 1 / alpha**2)
    source_sup = max(source_sup.upper(), (amplitude * w_far).upper())
    floor = (b - correction * tail_u).lower()
    d1 = correction * (tail_u + tail_h)
    slopes = jet_max(slopes, reciprocal_jet(floor, d1, d1 + correction * tail_dh))
    return min(low, floor), source_mass, source_sup, slopes


def exterior_input_gain(blocks, correction, moment, alpha, gauge, span, drift, second):
    r"""Bound every output from inputs with norm ≤1 supported on |log(y/a)|>span.

    Put f=Ωv in q coordinates, F₁=∫|f| and F∞=sup|f|. The regularized
    velocity kernel k=(exp(z)log|tanh(z/2)|+2)/π equals (2/π)1_{z<0}+ℓ,
    where ℓ≤0 and ∫|ℓ|=2/π by the explicit cell primitive (on each side
    of z=0). Thus ||r||∞≤(2/π)(F₁+F∞), and on q≤0,
    ∫|r(q)|dq≤(2/π)(F₁+∫_{s<0}|s f(s)|ds). The latter avoids integrating
    a constant to minus infinity. At the other end, q/w(q)≤1 for q≥0
    and a=1/2. Both tails are included for each output on the real line.
    """
    span = arb(span)
    y_low, y_high = gauge * (-span).exp(), gauge * span.exp()
    f_neg = second * y_low * log_weight(y_low)
    amplitude = exterior_amplitude(blocks, correction, y_high)
    # For q=span+s, |Ω|≤amplitude exp(-αs), w≤w(y_high)+s.
    # For q<−span the odd profile gives |Ω|≤second*y.
    w_high = log_weight(y_high)
    if not alpha * w_high > 1:
        raise ValueError("increase log span for the monotone exterior envelope")
    f_pos_sup = amplitude * w_high
    f1 = f_neg + amplitude * (w_high / alpha + 1 / alpha**2)
    f_sup = max(f_neg.upper(), f_pos_sup.upper())
    m = 2 * f1 / arb.pi()
    r = 2 * (f1 + f_sup) / arb.pi()
    r1_neg = 2 * (f1 + (span + 1) * f_neg) / arb.pi()
    # ∫_{q<0}|ρ|dq ≤ a*second/2 by the first-derivative bound on HΩ.
    negative = ((2 * moment - 2) * r1_neg + m * second * gauge) / drift**2
    # ρ=(M−1)-d; the positive-side estimate divides by w(q)≥q.
    positive = (2 * moment - 2) * r / drift**2 + 2 * m * ((moment - 1) / drift**2 + 1 / drift)
    return 2 * (m + r) / drift + max(negative.upper(), positive.upper())


def cell_averaging_gain(step, moment, drift, source_mass, source_sup):
    r"""Bound DP source-integration error when f=Ωv is replaced by cell means.

    On cells of width h the moment m integrates exactly. With Q the cell
    mean, ||k*(I-Q)f||∞≤2 D(h)||f||∞ and ||k*(I-Q)f||₁≤D(h)||f||₁.
    For the first inequality average over source point changes |t|≤h and
    integrate the shifted kernel difference on the whole line. For the
    second, integrate in the output coordinate at fixed input cell first.
    D(h) bounds every L¹ translate difference of k at distance ≤h.
    Its step component contributes 2h/π. The remainder ℓ≤0 has a single
    trough at zero, as follows from the power series of log|tanh(z/2)|
    on either side. Each superlevel of |ℓ| is an interval, so layer cake
    bounds its translate difference by twice the integral on [-h,h].
    The estimate covers every output q and bounded measurable input, without
    assuming point samples approximate the cell averages.
    """
    if not step > 0:
        raise ValueError("positive log cell width required")
    step_mass = 2 * step / arb.pi()
    remainder = kernel_primitive(-step) - kernel_primitive(step) + step_mass
    translate = step_mass + 2 * remainder
    return translate * (4 * source_sup / drift + (2 * moment - 2) * source_mass / drift**2)


def regularized_kernel(z):
    t = z.exp()
    return (t * abs((t - 1) / (t + 1)).log() + 2) / arb.pi()


def interpolation_kernel_error(step):
    r"""Uniform L¹ linear-interpolation error for k at any fraction of a cell.

    k''<0 on each half-axis by the series of log|tanh(z/2)|. Thus the
    negative part of k(s-q)-interpolated k(s-q) is confined to the output
    cell. Its total signed integral is zero by linear reproduction and the
    finite constant limits of k at both infinities. On the crossing cell
    both endpoint kernels are at most max(k(-h),k(h)); the negative part
    is therefore bounded by integrating this maximum minus k on [-h,h].
    The logarithms in this primitive difference cancel at leading order,
    giving O(h) uniformly in the location within a cell.
    """
    high = max(regularized_kernel(step).upper(), regularized_kernel(-step).upper())
    return 2 * (2 * step * high - kernel_primitive(step) + kernel_primitive(-step))


def sharp_interpolation_kernel_error(step, bins=128):
    r"""Uniform velocity-kernel interpolation norm by isolating sign changes.

    For 0<t<1 the negative of the interpolation error on 0<x<h is
    F(x)=(1-t)k(x)+t k(x-h)-k(x-th). It increases from -∞ to +∞ on
    (0,th) and decreases to -∞ on (th,h). Indeed k' is negative and
    decreasing on the negative half-line, and positive and decreasing
    on the positive half-line. The two zeros determine the entire L¹
    error: its signed integral vanishes and it is nonnegative outside
    the crossing cell. Enclose roots and integrate F's explicit primitive
    between them. Nearby t change this norm by at most D(h|Δt|)+|Δt|D(h),
    where D is the global L¹ translation bound.
    """
    if bins < 1:
        raise ValueError("positive fraction subdivision count required")

    def translate(h):
        return 6 * h / arb.pi() + 2 * (kernel_primitive(-h) - kernel_primitive(h))

    def fraction_norm(t):
        pole = t * step

        def excess(x):
            return (
                (1 - t) * regularized_kernel(x)
                + t * regularized_kernel(x - step)
                - regularized_kernel(x - pole)
            )

        def anti(x):
            return (
                (1 - t) * kernel_primitive(x)
                + t * kernel_primitive(x - step)
                - kernel_primitive(x - pole)
            )

        def root(left, right, increasing):
            for _ in range(32):
                mid = (left + right) / 2
                value = excess(mid)
                if value > 0:
                    if increasing:
                        right = mid
                    else:
                        left = mid
                elif value < 0:
                    if increasing:
                        left = mid
                    else:
                        right = mid
                else:
                    break
            return left.union(right)

        lo = root(arb(0), pole, True)
        hi = root(pole, step, False)
        # At extreme t a root can round all the way to an endpoint of
        # the cell. The existing global bound remains valid in that case.
        if not (lo > 0 and lo < pole and hi > pole and hi < step):
            return min(
                (translate(pole) + t * translate(step)).upper(),
                (translate(step - pole) + (1 - t) * translate(step)).upper(),
            )
        return (2 * (anti(hi) - anti(lo))).upper()

    delta = arb(fmpq(1, 2 * bins))
    sampled = max(fraction_norm((2 * j + 1) * delta) for j in range(bins))
    return min(
        interpolation_kernel_error(step).upper(),
        (sampled + translate(step * delta) + delta * translate(step)).upper(),
    )


def core_output_interpolation(
    step, span, moment, drift, reciprocal_slopes, source_mass, source_sup
):
    r"""Bound (I-PE)K over every retained cell of width at most h.

    Write J/w = A(r-m)+(I-T₀)W, where a=1/d, W=1/w, A=aW, I'=g,
    g=(2M-2)a²r-2m[(M-1)a²-a]. The centered product identity for linear
    interpolation bounds Δ(FG) by |F|·|ΔG|+|G|·|ΔF| plus the endpoint
    covariances. The latter cost ≤h||F'||osc(G)/2, or ≤h²||F'||||G'||/4.
    The Peano bounds |ΔF|≤h²||F''||/8 and |ΔI|≤h osc(g)/4 complete
    the smooth terms. For r use the L¹ interpolation and translate bounds.
    """
    a = 1 / drift
    a1, a2 = reciprocal_slopes
    # w'=y²/(1+y²), 0≤w'≤1, 0≤w''≤1/2, w≥1, so |W'|≤1,
    # |W''|≤2. The two terms in W''=2(w')²/w³-w''/w² have opposite signs.
    A1, A2 = a1 + a, a2 + 2 * a1 + 2 * a
    m = 2 * source_mass / arb.pi()
    r = 2 * (source_sup + source_mass) / arb.pi()
    c = 2 * moment - 2
    d_step = 2 * step / arb.pi()
    dr = source_sup * (3 * d_step + 2 * (kernel_primitive(-step) - kernel_primitive(step)))
    g = c * a**2 * r + 2 * m * ((moment - 1) * a**2 + a)
    osc_g = c * a**2 * dr + step * (c * 2 * a * a1 * r + 2 * m * ((moment - 1) * 2 * a * a1 + a1))
    boundary = a * source_sup * interpolation_kernel_error(step)
    boundary += step * A1 * dr / 2 + step**2 * (r + m) * A2 / 8
    integrated = step * osc_g / 4 + step**2 * ((span * g + (r + m) * a) * 2 / 8 + g / 4)
    return boundary + integrated


def local_drift(blocks, correction, b, first, q, radius=0):
    y = arb(fmpq(1, 2)) * q.exp()
    value = b + correction * potential_values(blocks, y)[1].imag / y
    return value + arb(0, (2 * first * radius).upper()) if radius else value


def spike_interpolation_witness(blocks, correction, moment, first, drift, step):
    r"""Lower-bound ||(I-PE)DP|| for weighted linear output interpolation.

    Use a constant positive source f=Ωv on the middle two thirds of a cell,
    its negative on the rest of a centered triple-width window, and zero
    elsewhere, near the maximum of |Ω|/d. Its exact signed mass
    and kernel primitive compute r at all three output points. Shrinking
    continuous end ramps recovers the same lower bound on continuous inputs,
    by dominated convergence. P linearly interpolates the normalized output.
    """
    b = 2 * moment - 1
    j = int(np.floor(float(arb(2) / step)))
    left, center, right = (step * (j + fmpq(i, 2)) for i in range(3))
    lo, hi = center - step / 3, center + step / 3
    gauge = arb(fmpq(1, 2))
    outer_lo, outer_hi = center - 3 * step / 2, center + 3 * step / 2
    width = outer_hi - outer_lo
    y_lo = gauge * outer_lo.exp()
    slope = correction * disk_fields(blocks, y_lo, arb(0))[2]
    n = 64
    amplitudes = []
    for k in range(n):
        q0, q1 = outer_lo + width * k / n, outer_lo + width * (k + 1) / n
        y0, y1 = gauge * q0.exp(), gauge * q1.exp()
        omega = abs(correction * cauchy_value(blocks, (y0 + y1) / 2).imag)
        amplitudes.append(((omega - slope * (y1 - y0) / 2) * log_weight(y0)).lower())
    amplitude = min(amplitudes)
    if not (amplitude > 0 and left > 0):
        raise ArithmeticError("the local pulse requires a one-signed profile away from the gauge")
    m = -2 * amplitude * (2 * (hi - lo) - width) / arb.pi()

    def response(q):
        inner = kernel_primitive(hi - q) - kernel_primitive(lo - q)
        outer = kernel_primitive(outer_hi - q) - kernel_primitive(outer_lo - q)
        return amplitude * (2 * inner - outer)

    def weight(q):
        return log_weight(gauge * q.exp())

    def boundary(q):
        return (response(q) - m) / local_drift(blocks, correction, b, first, q)

    # Left anchor I(left)-T(0) enters only times the second difference of 1/w.
    r_sup = 2 * amplitude * (1 + width) / arb.pi()
    anchor = abs(boundary(arb(0))) + left * (
        (2 * moment - 2) * r_sup / drift**2 + 2 * abs(m) * ((moment - 1) / drift**2 + 1 / drift)
    )
    halfstep = step / (4 * n)
    # A kernel translate over distance ≤δ changes its L¹ norm by at most
    # 2δ/π + 2 ∫_{-δ}^δ|ℓ| for k=(2/π)1_{z<0}+ℓ.
    step_mass = 2 * halfstep / arb.pi()
    change = amplitude * (
        3 * step_mass + 2 * (kernel_primitive(-halfstep) - kernel_primitive(halfstep))
    )
    integrals = []
    for start in (left, center):
        total = arb(0)
        for k in range(n):
            q = start + (2 * k + 1) * halfstep
            r = response(q) + arb(0, change.upper())
            d = local_drift(blocks, correction, b, first, q, halfstep)
            if not d > 0:
                raise ArithmeticError("the pulse integration panel contains zero drift")
            total += 2 * halfstep * ((2 * moment - 2) * r - 2 * m * (moment - 1 - d)) / d**2
        integrals.append(total)
    wl, wc, wr = (1 / weight(q) for q in (left, center, right))
    error = wc * boundary(center) - (wl * boundary(left) + wr * boundary(right)) / 2
    error += (wc - wr / 2) * integrals[0] - wr * integrals[1] / 2
    error += (wc - (wl + wr) / 2) * arb(0, anchor.upper())
    return abs(error).lower(), center


def tail_output_interpolation(blocks, correction, moment, alpha, second, source_mass, span):
    r"""Uniform sup error for extending the normalized output across both tails.

    Extend the unweighted output J from -L by a constant and from +L by a
    line with slope 2m/b². Then divide by w on both tails. For q≥L use
    r+m=-(2/π)∫_{s>q}f+ℓ*f and split ℓ*f at s=3q/4. For q≤-L
    split at s=q/2 and use r=(2/π)∫_{s<q}f+ℓ*f. Integrate the resulting
    exponentially decaying envelopes in q to bound the integral term in J.
    """
    span = arb(span)
    gauge, c, b = arb(fmpq(1, 2)), 2 / arb.pi(), 2 * moment - 1
    m = c * source_mass
    # For z≥0, |ℓ(z)|≤(2/π)*exp(-2z)/(1-exp(-2z)); for z<0 the
    # analogous geometric bound has exp(2z). Its full integral is 2/π.
    yn = gauge * (-span).exp()
    wn = log_weight(gauge * (-span / 2).exp())
    amp_n = second * gauge * wn
    small = (-span).exp()
    nf = c * amp_n * small
    near = c * amp_n * small.sqrt()
    far = c * source_mass * small / (1 - small)
    neg_sup, neg_mass = nf + near + far, nf + 2 * near + far
    rho = second * yn / 2
    dneg = moment - 1 - rho
    if not dneg > 0:
        raise ValueError("increase the negative output span to separate the drift")
    negative = 2 * (neg_sup + m * rho / (moment - 1)) / dneg
    negative += ((2 * moment - 2) * neg_mass + 2 * m * rho) / dneg**2

    eta = arb(fmpq(3, 4))
    yp = gauge * span.exp()
    wp = log_weight(yp)
    amp_p = exterior_amplitude(blocks, correction, yp)
    inner_y = gauge * (eta * span).exp()
    amp_inner = exterior_amplitude(blocks, correction, inner_y)
    inner_w = log_weight(inner_y)
    if not alpha * inner_w > 1:
        raise ValueError("increase the positive output span for source monotonicity")
    mass_p = c * amp_p * (wp / alpha + 1 / alpha**2)
    weighted_mass_p = c * amp_p * (wp / alpha**2 + 2 / alpha**3)
    near = c * amp_inner * inner_w
    near_integral = c * amp_inner * (inner_w / alpha + 1 / alpha**2) / eta
    rate = 2 * (1 - eta)
    small = (-span * rate).exp()
    far = c * source_mass * small / (1 - small)
    pos_sup = mass_p + near + far
    pos_mass = weighted_mass_p + near_integral + far / rate
    velocity = arb(0)
    for scale, power, coefficients in blocks:
        ratio = yp / scale
        if not ratio > 1:
            raise ValueError("output tail starts below a Hardy scale")
        p, _, _ = polynomial_majorants(coefficients, arb(1))
        velocity += arb(2).sqrt() * correction * ratio ** (power - 1) * p
    # |U/y| ≤ velocity*exp(-α(q-L)), since every power is ≤1-α.
    dpos = b - velocity
    if not dpos > 0:
        raise ValueError("increase the positive output span to separate the drift")
    positive = 2 * (pos_sup + 2 * m * velocity / b) / dpos
    positive += (2 * moment - 2) * pos_mass / dpos**2
    positive += 2 * m * velocity / alpha * (1 / dpos**2 + 1 / (dpos**2 * b) + 1 / (dpos * b**2))
    return negative, positive / wp


def log_slab_bounds(blocks, moment, first, second, j, divisions=1):
    """Certified profile and reciprocal-drift bounds on q∈[j,j+1/divisions]."""
    gauge = arb(fmpq(1, 2))
    n = max(4, 128 // divisions)
    step = arb(fmpq(1, n * divisions))
    start, stop = gauge * arb(j).exp(), gauge * arb(j + fmpq(1, divisions)).exp()
    slope = disk_fields(blocks, start, arb(0))[2]
    tu, th, *_ = tail_fields(blocks, start, 2 * moment - 1, arb(1))
    dwide = min((second * stop / 2).upper(), (tu + th).upper(), (2 * first).upper())
    sup = a = a1 = a2 = arb(0)
    for k in range(n):
        y = start * ((k + fmpq(1, 2)) * step).exp()
        right = y * (step / 2).exp()
        signal, potential = potential_values(blocks, y)
        u = -potential.imag / y
        floor = (2 * moment - 1 - u - dwide * step / 2).lower()
        if not floor > 0:
            raise ArithmeticError("local log-slab drift contains zero")
        delta = slope * (right - y)
        d1 = min(dwide, (abs(u - signal.real) + dwide * step / 2 + delta).upper())
        d2 = d1 + right * slope
        sup = max(sup, ((abs(signal.imag) + delta) * log_weight(right)).upper())
        a = max(a, (1 / floor).upper())
        a1 = max(a1, (d1 / floor**2).upper())
        a2 = max(a2, (d2 / floor**2 + 2 * d1**2 / floor**3).upper())
    w = log_weight(start)
    w1 = stop**2 / (1 + stop**2)
    w2 = min(arb(fmpq(1, 2)), (2 * stop**2).upper(), (2 / start**2).upper())
    W = 1 / w
    W1 = w1 / w**2
    W2 = max((2 * w1**2 / w**3).upper(), (w2 / w**2).upper())
    return sup, a, a1, a2, W, W1, W2


def adaptive_output_mesh(blocks, moment, first, second, source_mass, source_sup, span, target):
    r"""Dyadic cells in unit q slabs; bound the same output projector on each.

    For source points ≥1 outside the current slab, k and all derivatives
    are smooth. By the one-sided exponential series, |k'| and |k''|
    decrease with distance from zero. After integrating over those external
    sources the translate term costs at most h F∞(2/π-k(-1)-k(1)), and
    the linear interpolation costs h² F∞(|k'(-1)|+|k'(1)|)/8.
    All near-source singular terms use the maximum of |Ωw| on the
    adjacent three unit slabs. The output tails are checked separately.
    """

    def derivative(z):
        t = z.exp()
        return (t * abs((t - 1) / (t + 1)).log() + 2 * t**2 / (t**2 - 1)) / arb.pi()

    slabs = {
        j: log_slab_bounds(blocks, moment, first, second, j) for j in range(-span - 1, span + 1)
    }
    far1 = 2 / arb.pi() - regularized_kernel(arb(-1)) - regularized_kernel(arb(1))
    far2 = abs(derivative(arb(-1))) + abs(derivative(arb(1)))
    m = 2 * source_mass / arb.pi()
    r = 2 * (source_sup + source_mass) / arb.pi()
    c = 2 * moment - 2

    def gsup(a):
        return c * a**2 * r + 2 * m * ((moment - 1) * a**2 + a)

    # Retain the original grid selection. For its error certificate, replace
    # the global far-source size by integrals of the kernel derivatives
    # against the actual slabwise |Ωw| bounds.
    ck = 2 / arb.pi()
    kernel_values = {}
    for distance in range(1, 2 * span + 3):
        x = arb(-distance).exp()
        e = x**2
        # On either half-line the negative-side absolute derivatives dominate
        # termwise. Integrals of |k'| and |k''| over a far unit slab are
        # differences of |ℓ| and |k'| at the slab ends, respectively.
        size = ck * x * x.atanh()
        slope = size + ck * e / (1 - e)
        kernel_values[distance] = (size, slope, ck * e / (2 * (1 - e)))
    y_left = arb(-span - 1).exp() / 2
    left_source = second * y_left * log_weight(y_left)
    localized = {}
    local_g = {}
    for j in range(-span, span):
        near = max(slabs[i][0] for i in (j - 1, j, j + 1))
        mass = left_source + sum(slabs[i][0] for i in slabs if i <= j)
        vel = ck * (min(source_mass.upper(), mass.upper()) + near)
        grad = curv = arb(0)
        for i, slab in slabs.items():
            dist = abs(i - j) - 1
            if dist >= 1:
                size, slope, _ = kernel_values[dist]
                next_size, next_slope, _ = kernel_values[dist + 1]
                vel += slab[0] * size
                grad += slab[0] * (size - next_size)
                curv += slab[0] * (slope - next_slope)
        for dist in (j + span + 1, span - j):
            size, slope, area = kernel_values[dist]
            vel += source_sup * area
            grad += source_sup * size
            curv += source_sup * slope
        localized[j] = (vel, grad, curv)
        a = slabs[j][1]
        rho_a2 = min(
            (second * arb(j + 1).exp() * a**2 / 4).upper(),
            max((1 / (4 * (moment - 1))).upper(), ((moment - 1) * a**2 - a).upper()),
        )
        local_g[j] = c * a**2 * vel + 2 * m * rho_a2

    bounds = {}
    sharp = {}
    for j in range(-span, span):
        _, a, a1, a2, W, W1, W2 = slabs[j]
        near = max(slabs[i][0] for i in (j - 1, j, j + 1))
        # Integrate g from the gauge to either end of this slab.
        anchor = (r + m) * slabs[0][1] + sum(
            gsup(slabs[i][1]) for i in range(min(0, j), max(0, j + 1))
        )
        g = gsup(a)
        for power in range(18):
            h = arb(2) ** -power
            dh = 2 * h / arb.pi()
            dr = (
                near * (3 * dh + 2 * (kernel_primitive(-h) - kernel_primitive(h)))
                + h * source_sup * far1
            )
            dr2 = near * interpolation_kernel_error(h) + h**2 * source_sup * far2 / 8
            A1 = a1 * W + a * W1
            A2 = a2 * W + 2 * a1 * W1 + a * W2
            boundary = a * W * dr2 + h * A1 * dr / 2 + h**2 * (r + m) * A2 / 8
            osc = c * a**2 * dr + h * (
                c * 2 * a * a1 * r + 2 * m * ((moment - 1) * 2 * a * a1 + a1)
            )
            integ = W * h * osc / 4 + h**2 * (anchor * W2 / 8 + W1 * g / 4)
            error = boundary + integ
            if error < target:
                # Preserve this projector: only sharpen the proof at the selected width.
                if power not in sharp:
                    sharp[power] = sharp_interpolation_kernel_error(h)
                vel, grad, curv = localized[j]
                dr = near * (3 * dh + 2 * (kernel_primitive(-h) - kernel_primitive(h))) + h * grad
                dr2 = near * sharp[power] + h**2 * curv / 8
                anchor = (localized[0][0] + m) * slabs[0][1] + sum(
                    local_g[i] for i in range(min(0, j), max(0, j + 1))
                )
                g = local_g[j]
                rho_slope = max(arb(1), (2 * (moment - 1) * a - 1).upper()) * a1
                osc = c * a**2 * dr + h * (c * 2 * a * a1 * vel + 2 * m * rho_slope)
                revised = (
                    a * W * dr2
                    + h * A1 * dr / 2
                    + h**2 * (vel + m) * A2 / 8
                    + W * h * osc / 4
                    + h**2 * (anchor * W2 / 8 + W1 * g / 4)
                )
                revised = min(error.upper(), revised.upper())
                bounds[j] = (2**power, revised)
                break
        else:
            raise ArithmeticError("adaptive dyadic width exhausted")
    return bounds


def exterior_report(data, spans, cell_widths=(), adaptive_span=None):
    gauge = arb(fmpq(1, 2))
    blocks, alpha, moment = normalized_inverse_center(data)
    correction = arb(1)
    if not (correction > 0 and moment > 1 and alpha > 0):
        raise ValueError("the proof requires a positive gauge multiplier, M>1 and decay")
    _, c1, c2 = disk_fields(blocks, arb(0), arb(0))
    second = correction * c2
    drift, source_mass, source_sup, slopes = whole_line_bounds(
        blocks, correction, moment, alpha, correction * c1, second
    )
    if not drift > 0:
        raise ArithmeticError("the normalized continuum drift was not enclosed above zero")
    gains = {}
    for span in spans:
        gain = exterior_input_gain(blocks, correction, moment, alpha, gauge, span, drift, second)
        gains[str(span)] = float(np.nextafter(float(gain.upper()), np.inf))

    def upper(value):
        return float(np.nextafter(float(value.upper()), np.inf))

    interpolation = {}
    if cell_widths:
        h = arb(cell_widths[0])
        witness, center = spike_interpolation_witness(
            blocks, correction, moment, correction * c1, drift, h
        )
        interpolation = {
            "pulse_center_log_y_over_gauge": float(center),
            "output_interpolation_norm_lower": float(np.nextafter(float(witness), -np.inf)),
            "velocity_kernel_interpolation_L1_upper": upper(interpolation_kernel_error(h)),
        }
    extended = {}
    for span in spans:
        neg, pos = tail_output_interpolation(
            blocks, correction, moment, alpha, second, source_mass, span
        )
        extended[str(span)] = {"negative": upper(neg), "positive": upper(pos)}
    adaptive = {}
    if adaptive_span is not None:
        if adaptive_span not in spans:
            raise ValueError("the adaptive span must include output tail bounds")
        cells = adaptive_output_mesh(
            blocks,
            moment,
            correction * c1,
            second,
            source_mass,
            source_sup,
            adaptive_span,
            arb("0.04"),
        )
        adaptive = {
            "adaptive_output_projection": {
                "log_span": adaptive_span,
                "subdivisions_per_unit_slab": [n for n, _ in cells.values()],
                "interpolation_error_per_slab_upper": [upper(error) for _, error in cells.values()],
                "finite_nodes": sum(n for n, _ in cells.values()) + 1,
                "whole_line_interpolation_norm_upper": max(
                    *[upper(value) for _, value in cells.values()],
                    *extended[str(adaptive_span)].values(),
                ),
            }
        }
    return {
        **adaptive,
        "center": "origin-normalized exponent, exact spatial gauge",
        **interpolation,
        "output_tail_extension_error_upper": extended,
        "output_interpolation_whole_line_upper": {
            str(span): {
                str(width): max(
                    upper(
                        core_output_interpolation(
                            arb(width), arb(span), moment, drift, slopes, source_mass, source_sup
                        )
                    ),
                    *extended[str(span)].values(),
                )
                for width in cell_widths
            }
            for span in spans
        },
        "normalized_continuum_drift_lower": float(np.nextafter(float(drift.lower()), -np.inf)),
        "exterior_to_whole_line_gain_upper": gains,
        "weighted_source_L1_upper": float(np.nextafter(float(source_mass.upper()), np.inf)),
        "weighted_source_sup_upper": float(np.nextafter(float(source_sup.upper()), np.inf)),
        "source_cell_mean_to_whole_line_error_upper": {
            str(width): float(
                np.nextafter(
                    float(
                        cell_averaging_gain(
                            arb(width), moment, drift, source_mass, source_sup
                        ).upper()
                    ),
                    np.inf,
                )
            )
            for width in cell_widths
        },
    }


def integer_infinity_norm(matrix):
    """Exact integer ∞ norm after proving the reductions cannot overflow."""
    largest = max(abs(int(matrix.min())), abs(int(matrix.max())))
    if largest * matrix.shape[1] > INT_MAX:
        return max(sum(abs(int(x)) for x in row) for row in matrix)
    return int(np.max(np.sum(np.abs(matrix), axis=1, dtype=np.int64)))


def verify_inverse(proposal, a_mid, a_error):
    """Certify both a dyadic inverse proposal and the true finite inverse norm."""
    rounded = np.rint(proposal * DYADIC_SCALE)
    if not np.all(np.isfinite(rounded)) or np.max(np.abs(rounded)) >= 2**52:
        raise ArithmeticError("inverse proposal outside the exact dyadic conversion range")
    b_grid = rounded.astype(np.int64)
    b_norm = integer_infinity_norm(b_grid)
    a_max = max(abs(int(a_mid.min())), abs(int(a_mid.max())))
    if b_norm * a_max + DYADIC_SCALE**2 > INT_MAX:
        raise ArithmeticError("int64 verification product may overflow")
    product = -(b_grid @ a_mid)
    np.fill_diagonal(product, np.diag(product) + DYADIC_SCALE**2)
    error = arb(fmpq(integer_infinity_norm(product), DYADIC_SCALE**2))
    norm = arb(fmpq(b_norm, DYADIC_SCALE))
    defect = error + norm * a_error
    return {
        "inverse_proposal_norm_upper": float(np.nextafter(float(norm.upper()), np.inf)),
        "defect_upper": float(np.nextafter(float(defect.upper()), np.inf)),
        "inverse_norm_upper": float(np.nextafter(float((norm / (1 - defect)).upper()), np.inf))
        if defect < 1
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span", type=int, default=18)
    parser.add_argument("--nodes-per-side", type=int, default=640)
    parser.add_argument("--bits", type=int, default=128)
    settings = parser.parse_args()
    n = settings.nodes_per_side
    if n < 4 or n % 2:
        raise ValueError("nodes per side must be even and at least four")
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    with ctx.workprec(settings.bits):
        coarse, coarse_error = finite_jacobian(data, settings.span, n // 2)
        fine, fine_error = finite_jacobian(data, settings.span, n)
        eye = np.eye(len(fine))
        coarse_inv = solve(coarse / DYADIC_SCALE, np.eye(len(coarse)))
        fine_inv = solve(fine / DYADIC_SCALE, eye)
        # Prolong a coarse nodal vector by piecewise linear interpolation.
        prolong = np.zeros((len(fine), len(coarse)))
        prolong[::2] = np.eye(len(coarse))
        prolong[1::2] = (prolong[:-1:2] + prolong[2::2]) / 2
        restrict_k = (eye - fine / DYADIC_SCALE)[::2]
        lifted = eye + prolong @ (coarse_inv @ restrict_k)
        galerkin = eye + prolong @ solve(np.eye(len(coarse)) - restrict_k @ prolong, restrict_k)
        print(
            json.dumps(
                {
                    "log_span": settings.span,
                    **exterior_report(
                        data,
                        sorted({settings.span, 24, 32, 40}),
                        (
                            fmpq(settings.span, n),
                            fmpq(1, 1024),
                            fmpq(1, 2048),
                            fmpq(1, 2**12),
                            fmpq(1, 2**20),
                        ),
                        adaptive_span=32,
                    ),
                    "fine_nodes": len(fine),
                    "coarse_nodes": len(coarse),
                    "coarse_inverse": verify_inverse(coarse_inv, coarse, coarse_error),
                    "fine_inverse": verify_inverse(fine_inv, fine, fine_error),
                    "coarse_inverse_lifted_to_fine": verify_inverse(lifted, fine, fine_error),
                    "galerkin_lifted_to_fine": verify_inverse(galerkin, fine, fine_error),
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
