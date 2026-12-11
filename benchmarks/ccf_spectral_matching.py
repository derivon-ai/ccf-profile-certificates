# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Global transport elimination and a certified velocity trace complement on a CCF disk.

In q=log y, write b=min(y,y^-1/2), d=1+λ-U/y and ℓ=λ-μ.
The integrated spectral equation is f=(ℓg+Ωm-cJ_W)/d, g'=f-g.
Solve g forward from q=-∞; only the nodal velocities and the phase c
remain as matching variables. In the discarded block c cancels. Interpolate
m=V_f/y linearly between log nodes, extend affinely in y to its origin
moment, and proportionally to y^-1/2 beyond the outer node. At a unit
density input the two exterior errors are ≤2C₀y and ≤2C∞/√y.

For fixed complex μ, transport of g/b admits scalar comparison with rate
Re(ℓ)/d-1-b'/b. Both exterior rates are negative on the closed test disk.
Arb evaluates the comparison over every interior subpanel. This is an
operator bound for complex densities on the entire half-line. The proposed
trace grid is chosen numerically and independently checked in this bound.
"""

import argparse
import json

import numpy as np
from ccf_flux_matching import kernel_constants
from ccf_picard_inverse import (
    ROOT,
    disk_fields,
    exterior_amplitude,
    normalized_inverse_center,
    potential_values,
    sharp_interpolation_kernel_error,
    tail_fields,
)
from flint import acb, arb, ctx, fmpq

SUBPANELS = 64
DISK_RADIUS = fmpq(1, 20)


def bweight(q):
    return q.exp() if q <= 0 else (-q / 2).exp()


def forcing_setup(data, left, right, radius, profile_error, rate_error):
    """Coefficient enclosures for every profile in the stated b-norm ball."""
    blocks, _, moment = normalized_inverse_center(data)
    center_rate = 2 * moment - 2
    rate = center_rate + rate_error
    center = arb(fmpq(365, 1000))
    ell = abs(center_rate - center) + rate_error + radius
    real = rate - center + radius
    if not real > 0 or not left < 0 < right:
        raise ValueError("need a positive upper transport exponent and both exterior regions")
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    # ||V_δΩ/y||∞ ≤(2/π)(||δΩ||₁+||δΩ||∞) plus the moment.
    # For the physical kernel k-2/π the step lies on z>0 instead, so the
    # same bound applies directly. ∫b dq=3, sup b=1.
    c = 2 / arb.pi()
    drift_error = rate_error + 4 * c * profile_error
    cn, cf = kernel_constants()
    yl, yr = arb(left).exp(), arb(right).exp()
    dnear = moment - 1 - second * yl / 2 - drift_error
    vu, _, _, _ = tail_fields(blocks, yr, 2 * moment - 1, arb(1))
    dfar = 2 * moment - 1 - vu - drift_error
    mn = second + profile_error
    mf = exterior_amplitude(blocks, arb(1), yr) * yr.sqrt() + profile_error
    low_error, high_error = 2 * cn * yl, 2 * cf / yr.sqrt()
    a0 = real / dnear - 2
    a1 = real / dfar - arb(fmpq(1, 2))
    if not (dnear > 0 and dfar > 0 and a0 < 0 and a1 < 0):
        raise ArithmeticError("endpoint transport is not eliminated")
    start_g = mn / dnear * low_error / (1 - a0)
    start_f = (ell * start_g + mn * low_error) / dnear
    end_forcing = mf * high_error / (dfar * (-a1))
    end_f = (ell * end_forcing + mf * high_error) / dfar
    delta = arb(fmpq(1, SUBPANELS))
    interior = []
    for j in range(left, right):
        start = arb(j).exp()
        s2 = disk_fields(blocks, start, arb(0))[2]
        tu, th, *_ = tail_fields(blocks, start, 2 * moment - 1, arb(1))
        d1 = min((second * arb(j + 1).exp() / 2).upper(), (tu + th).upper(), (2 * first).upper())
        rows = []
        for k in range(SUBPANELS):
            q = arb(j) + (k + fmpq(1, 2)) * delta
            y = q.exp()
            sig, g = potential_values(blocks, y)
            floor = (2 * moment - 1 + g.imag / y - d1 * delta / 2 - drift_error).lower()
            if not floor > 0:
                raise ArithmeticError("interior transport drift contains zero")
            bmin = min(bweight(q - delta / 2).lower(), bweight(q + delta / 2).lower())
            om = (abs(sig.imag) + s2 * y * ((delta / 2).exp() - 1)) / bmin + profile_error
            a = real / floor - (arb(2) if j < 0 else arb(fmpq(1, 2)))
            accel = (a * delta).exp()
            # Integral of exp(a t) over the subpanel. Use a bounded integral
            # if the exponent's enclosure crosses zero.
            area = delta * max(arb(1), accel.upper()) if a.contains(0) else (a * delta).expm1() / a
            rows.append(
                (
                    accel.upper(),
                    (area * om / floor).upper(),
                    (ell / floor).upper(),
                    (om / floor).upper(),
                )
            )
        interior.append(rows)
    return ell, dfar, mf, high_error, start_g, start_f, end_f, interior


def velocity_caps(left, right, max_power):
    """L∞ interpolation error for all inputs |f(y)|≤b(y) on each log slab."""
    c = 2 / arb.pi()
    cn, cf = kernel_constants()

    def prime(s):
        t = arb(-s).exp()
        e = t**2
        return c * (t * t.atanh() + e / (1 - e))

    def sup_b(j):
        return max(bweight(arb(j)).upper(), bweight(arb(j + 1)).upper())

    shapes = [sharp_interpolation_kernel_error(arb(2) ** -p) for p in range(max_power + 1)]
    result = []
    for j in range(left, right):
        near = max(sup_b(i) for i in (j - 1, j, j + 1))
        # The negative-side kernel series dominates the positive one termwise.
        # A far unit source slab contributes its b envelope times an integral
        # of |k''|. Include the infinite exterior intervals with sup b≤1.
        far = prime(j - left + 1) + prime(right - j)
        for i in range(left - 1, right + 1):
            d = abs(i - j) - 1
            if d >= 1:
                far += sup_b(i) * (prime(d) - prime(d + 1))
        # The spatial endpoint bounds also control linear interpolation
        # between samples on a slab by positivity of its barycentric weights.
        end = 2 * cn * arb(j + 1).exp() if j < 0 else 2 * cf * (-arb(j) / 2).exp()
        result.append(
            [
                min(end.upper(), (near * shapes[p] + arb(2) ** (-2 * p) * far / 8).upper())
                for p in range(max_power + 1)
            ]
        )
    return result


def transfer(weights, setup):
    """Run the positive scalar comparison and include both infinite wings."""
    ell, dfar, mf, high_error, g, start_f, end_f, panels = setup
    bound = max(start_f.upper(), end_f.upper())
    for e, slab in zip(weights, panels, strict=True):
        for acceleration, forcing, ell_d, om_d in slab:
            after = acceleration * g + forcing * e
            bound = max(bound, (ell_d * max(g.upper(), after.upper()) + om_d * e).upper())
            g = after
    return max(bound, ((ell * g + mf * high_error) / dfar).upper())


def proposed_mesh(setup, caps, target):
    """Greedy finite proposals; none of these floating calculations enters the proof."""
    ell, dfar, mf, outer, start_g, start_f, end_f, panels = setup
    dim = len(panels)
    rows = []
    basis = np.zeros(dim + 1)
    basis[-1] = float(start_g)
    for i, slab in enumerate(panels):
        for aa, bb, ee, oo in slab:
            prior = basis.copy()
            basis = basis * float(aa)
            basis[i] += float(bb)
            for v in (prior, basis):
                f = v * float(ee)
                f[i] += float(oo)
                rows.append(f)
    f = basis * float(ell / dfar)
    f[-1] += float(mf * outer / dfar)
    rows.append(f)
    # Each column of this array represents a one-slab forcing. Reducing
    # its interpolation error updates the full global transport response.
    rows = np.asarray(rows)
    caps = np.array([[float(x) for x in r] for r in caps])
    powers = np.zeros(dim, dtype=int)
    idx = np.arange(dim)
    values = rows[:, -1] + rows[:, :-1] @ caps[:, 0]
    while max(values) > target:
        can = powers + 1 < caps.shape[1]
        if not np.any(can):
            break
        gain = caps[idx, powers] - caps[idx, np.minimum(powers + 1, caps.shape[1] - 1)]
        # Emphasize all nearly active constraints to avoid ties across slabs.
        worst = values >= max(values) * 0.9
        benefit = np.mean(rows[worst, :-1], axis=0) * gain / (2.0**powers)
        benefit[~can] = -1
        j = int(np.argmax(benefit))
        if benefit[j] <= 0:
            break
        powers[j] += 1
        values -= rows[:, j] * gain[j]
    return powers.tolist()


def certify(data, left=-10, right=20, radius=DISK_RADIUS, profile_error=0, rate_error=0):
    if profile_error < 0 or rate_error < 0:
        raise ValueError("uncertainty bounds must be nonnegative")
    setup = forcing_setup(data, left, right, arb(radius), arb(profile_error), arb(rate_error))
    caps = velocity_caps(left, right, 13)
    reports = {}
    for target in (0.5, 0.2, 0.1, 0.05):
        p = proposed_mesh(setup, caps, target)
        bound = transfer([cap[j] for cap, j in zip(caps, p, strict=True)], setup)

        def upper(v):
            return float(np.nextafter(float(v.upper()), np.inf))

        counts = [2**i for i in p]
        reports[str(target)] = {
            "log_panels": sum(counts),
            "velocity_nodes": sum(counts) + 1,
            "subdivisions_per_unit_log_slab": counts,
            "whole_line_discarded_operator_upper": upper(bound),
            "discarded_inverse_norm_upper": upper(1 / (1 - bound)) if bound < 1 else None,
        }
    return {
        "log_range": [left, right],
        "disk_center": 0.365,
        "disk_radius": float(radius),
        "density_uncertainty": str(profile_error),
        "rate_uncertainty": str(rate_error),
        "trace_meshes": reports,
    }


def stationary_velocity_chart(
    data, left, right, radius, density_error, rate_error, divisions=8, *, fixed_chart=None
):
    r"""Direct sup-norm complement for velocity-to-velocity spectral matching.

    At an exact stationary profile, write u=m/d, h=(μ/λ)g_f/g_Ω and v=f/Ω.
    Then h'=(μ/d)(u-h), v=u+(λ/μ-1)h. Causal integration gives
    |h|≤(|μ|/Re μ)||u||. Compute this bound locally with a positive
    scalar comparison, then apply the weak-log interpolation directly to
    the resulting certified density envelopes. The same estimates cover
    the surrogate defined by this conjugated formula on the rational center.
    """
    from ccf_hat_quadrature import omega_slope, third_bound, translation
    from ccf_picard_inverse import log_slab_bounds, log_weight, whole_line_bounds

    blocks, alpha, moment = normalized_inverse_center(data)
    center_rate = 2 * moment - 2
    mu0 = arb(fmpq(365, 1000))
    s = mu0 - radius
    if not s > 0:
        raise ValueError("the disk must exclude zero")
    ell = abs(center_rate - mu0) + rate_error + radius
    c = 2 / arb.pi()
    de = rate_error + 4 * c * density_error
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    floor, _, _, _ = whole_line_bounds(blocks, arb(1), moment, alpha, first, second)
    common = 1 / (floor - de)
    if not floor > de:
        raise ArithmeticError("exact drift uncertainty contains zero")
    yl, yr = arb(left).exp(), arb(right).exp()
    low_d = moment - 1 - second * yl / 2 - de
    tail_u, _, tail_slope, _ = tail_fields(blocks, yr, 2 * moment - 1, arb(1))
    high_d = 2 * moment - 1 - tail_u - de
    # H=(Re μ/|μ|)|h| obeys a positive stable filter with forcing ≤1/d.
    # At its left endpoint H≤1/d_near. If H is above the slab forcing,
    # its decay to that forcing is at least Re μ/d_upper. Otherwise its
    # solution is bounded by the forcing directly.
    H = 1 / low_d
    low_slope = abs(omega_slope(blocks, arb(0))) + yl * third_bound(blocks, arb(0)) / 2
    left_density = (low_slope + density_error) * (1 / low_d + ell / s * H)
    amps, rough, smooth_slope = {}, {}, {}

    # The continuous center times the transport memory is Lipschitz even
    # for arbitrary bounded velocity input. Isolate the C⁰ uncertainty
    # in the only term that must use the weak-log interpolation norm.
    def split(profile, error, q_slope, a, hmax):
        direct = profile * a + error * ell * hmax / s
        derivative = ell * (q_slope * hmax / s + profile * a * (a + (mu0 + radius) * hmax / s))
        return direct.upper(), derivative.upper()

    left_split = split(
        (low_slope + density_error) * yl,
        density_error * yl,
        (low_slope + yl * third_bound(blocks, arb(0))) * yl,
        1 / low_d,
        H,
    )
    delta = arb(fmpq(1, divisions))
    for i in range(left * divisions, right * divisions):
        q = arb(fmpq(i, divisions))
        # log_slab_bounds uses log(2y), whereas these traces use log(y).
        sup, inv, *_ = log_slab_bounds(blocks, moment, first, second, q + arb(2).log(), divisions)
        dmin = 1 / inv - de
        bmax = max(bweight(q).upper(), bweight(q + delta).upper())
        profile = sup / log_weight(q.exp()) + density_error * bmax
        local = 1 / dmin
        hmax = min(common.upper(), max(H.upper(), local.upper()))
        amps[i] = (profile * (local + ell / s * hmax)).upper()
        end = (q + delta).exp()
        q_slope = end * disk_fields(blocks, q.exp(), arb(0))[2]
        rough[i], smooth_slope[i] = split(profile, density_error * bmax, q_slope, local, hmax)
        # |U/y|≤first on the reference, and the exact drift differs by de.
        dmax = 2 * moment - 1 + first + de
        decay = (-s * delta / dmax).exp()
        H = min(hmax, (local + max(arb(0), (H - local).upper()) * decay).upper())
    high_density = (exterior_amplitude(blocks, arb(1), yr) * yr.sqrt() + density_error) * (
        1 / high_d + ell / s * min(common.upper(), max(H.upper(), (1 / high_d).upper()))
    )
    right_split = split(
        exterior_amplitude(blocks, arb(1), yr) + density_error / yr.sqrt(),
        density_error / yr.sqrt(),
        tail_slope,
        1 / high_d,
        min(common.upper(), max(H.upper(), (1 / high_d).upper())),
    )

    first_i, last_i = left * divisions, right * divisions - 1

    def kernel_far(distance):
        x = (-distance).exp()
        e = x**2
        size = c * x * x.atanh()
        return size, size + c * e / (1 - e)

    lookup = {k: kernel_far(delta * k) for k in range(1, last_i - first_i + 3)}
    left_amp = left_density * yl
    right_amp = high_density / yr.sqrt()
    # On the near exterior the constant limit was removed, and on the
    # far exterior the physical kernel tends to zero: their step parts
    # cost c∫_{s<q}|f| and c∫_{s>q}|f| respectively. The integrated
    # |ℓ| mass is c. Separate all source slabs at positive distance.
    left_tail = c * (left_amp + max(left_amp.upper(), amps[first_i]))
    right_tail = c * (2 * right_amp + max(right_amp.upper(), amps[last_i]))
    for i, v in amps.items():
        if i > first_i:
            left_tail += delta * v * lookup[i - first_i][0]
        if i < last_i:
            right_tail += delta * v * lookup[last_i - i][0]
    width = (right - left) * divisions
    left_tail += 2 * right_amp * lookup[width][0]
    right_tail += left_amp * lookup[width][0]
    tails = max((2 * left_tail).upper(), (2 * right_tail).upper())
    sharp = {}
    tight_kernel = {}

    def kernel_error(n):
        if n not in sharp:
            sharp[n] = sharp_interpolation_kernel_error(1 / arb(n))
        return sharp[n]

    cap_data, smooth_data = {}, {}
    for i in amps:
        adjacent = [amps[j] for j in (i - 1, i, i + 1) if j in amps]
        if i == first_i:
            adjacent.append(left_amp.upper())
        if i == last_i:
            adjacent.append(right_amp.upper())
        near = max(adjacent)
        far = arb(0)
        for j, v in amps.items():
            gap = abs(i - j) - 1
            if gap >= 1:
                far += v * (lookup[gap][1] - lookup[gap + 1][1])
        # At the extreme output slab the adjacent exterior piece of width
        # delta is included in near. Its remaining half-line starts one
        # proof width away; use the monotonically decreasing |k'| at that cut.
        far += left_amp * lookup[max(1, i - first_i)][1] + right_amp * lookup[max(1, last_i - i)][1]
        cap_data[i] = (near, far)
        near_rough = max(rough[j] for j in (i - 1, i, i + 1) if j in amps)
        near_deriv = max(smooth_slope[j] for j in (i - 1, i, i + 1) if j in amps)
        if i == first_i:
            near_rough = max(near_rough, left_split[0])
            near_deriv = max(near_deriv, left_split[1])
        if i == last_i:
            near_rough = max(near_rough, right_split[0])
            near_deriv = max(near_deriv, right_split[1])
        far_rough = arb(0)
        far_deriv = arb(0)
        for j in amps:
            gap = abs(i - j) - 1
            if gap >= 1:
                far_rough += rough[j] * (lookup[gap][1] - lookup[gap + 1][1])
                far_deriv += smooth_slope[j] * (lookup[gap][0] - lookup[gap + 1][0])
        for dist, side in ((max(1, i - first_i), left_split), (max(1, last_i - i), right_split)):
            far_rough += side[0] * lookup[dist][1]
            far_deriv += side[1] * lookup[dist][0]
        smooth_data[i] = (near_rough, far_rough, near_deriv, far_deriv)

    def upper(x):
        return float(np.nextafter(float(x.upper()), np.inf))

    reports = {}
    for target in (0.025, 0.015, 0.01, 0.005):
        counts = []
        caps = []
        for j in range(left, right):
            # A whole unit slab has uniform trace width. Prove the error
            # separately on each smaller proof slab with aligned nodes.
            if fixed_chart is None:
                candidates = [divisions * 2**p for p in range(14)]
            else:
                prior = fixed_chart["velocity_projectors"][str(target)]
                n = prior["panels_per_unit_log_slab"][j - left]
                old_div = fixed_chart["proof_slab_divisions"]
                if n < divisions:
                    counts.append(n)
                    for k in range(divisions):
                        index = (j - left) * old_div + k * old_div // divisions
                        caps.append(arb(prior["interpolation_error_per_proof_slab_upper"][index]))
                    continue
                candidates = [n]
            for n in candidates:
                h = 1 / arb(n)
                vals = [
                    x * kernel_error(n) + h**2 * z / 8
                    for x, z in (cap_data[i] for i in range(j * divisions, (j + 1) * divisions))
                ]
                if max(v.upper() for v in vals) < arb(str(target)):
                    break
            counts.append(n)
            # Keep the retained chart fixed. For the smooth source f₂,
            # (M f₂)'=M f₂' and the interpolation cost is at most
            # h osc((M f₂)')/4, with no endpoint jump on the whole line.
            for off, value in enumerate(vals):
                nr, fr, nd, fd = smooth_data[j * divisions + off]
                if fixed_chart is not None and n not in tight_kernel:
                    tight_kernel[n] = sharp_interpolation_kernel_error(h, bins=512)
                gamma = tight_kernel.get(n, kernel_error(n))
                improved = nr * gamma + fr * h**2 / 8 + h * (nd * translation(h) + h * fd) / 4
                caps.append(min(value.upper(), improved.upper()))
        reports[str(target)] = {
            "retained_dimension_including_origin_moment": sum(counts) + 2,
            "panels_per_unit_log_slab": counts,
            "interpolation_error_upper": max(upper(tails), max(upper(x) for x in caps)),
            "interpolation_error_per_proof_slab_upper": [upper(x) for x in caps],
        }
    result = {
        "proof_slab_divisions": divisions,
        "left_extension_error_upper": upper(2 * left_tail),
        "right_extension_error_upper": upper(2 * right_tail),
        "velocity_projectors": reports,
    }
    if fixed_chart is None and divisions == 8:
        # Source variation on each eighth can be much smaller than on its
        # two neighbors. Recheck the identical output projector on four
        # smaller proof slabs wherever its nodes permit this; coarser
        # interpolation cells retain their original certified cap.
        finer = stationary_velocity_chart(
            data, left, right, radius, density_error, rate_error, 4 * divisions, fixed_chart=result
        )
        for key, report in reports.items():
            earlier = report["interpolation_error_per_proof_slab_upper"]
            small = finer["velocity_projectors"][key]["interpolation_error_per_proof_slab_upper"]
            merged = [min(x, max(small[4 * i : 4 * i + 4])) for i, x in enumerate(earlier)]
            report["interpolation_error_per_proof_slab_upper"] = merged
            report["interpolation_error_upper"] = max(max(merged), upper(tails))
    return result


def approximate_trace_pencil(data, left, counts, refinement):
    """Unprojected velocity matching proposal. The left moment is an extra trace."""
    from ccf_schur_profile import normalized_model, primitive
    from scipy.special import exprel

    counts = np.asarray(counts)
    right = left + len(counts)

    def grid(start, subdivisions):
        return np.r_[
            np.concatenate([j + np.arange(n) / n for j, n in enumerate(subdivisions, start=start)]),
            start + len(subdivisions),
        ]

    trace = grid(left, counts)
    extra = 16
    quads = np.r_[
        np.full(extra, 8 * refinement),
        np.maximum(counts, 32) * refinement,
        np.full(24, 8 * refinement),
    ]
    edges = grid(left - extra, quads)
    mid = (edges[1:] + edges[:-1]) / 2
    widths = np.diff(edges)
    n = len(trace) + 1
    p = np.zeros((len(mid), n))
    for i, x in enumerate(mid):
        if x < left:
            point = np.exp(x - left)
            p[i, 0], p[i, -1] = point, 1 - point
        elif x >= right:
            p[i, -2] = np.exp((right - x) / 2)
        else:
            j = np.searchsorted(trace, x, side="right") - 1
            frac = (x - trace[j]) / (trace[j + 1] - trace[j])
            p[i, j], p[i, j + 1] = 1 - frac, frac
    evaluate, rate, _ = normalized_model(data)
    y = np.exp(mid)
    omega, _, _, u = evaluate(y)
    rate = float(rate)
    d = 1 + rate - np.asarray(u / y, dtype=float)
    force = np.asarray(omega, dtype=float)[:, None] * p / d[:, None]
    # Physical m=V/y uses k-2/π; at the left end it limits to the moment.
    h = np.zeros((n, len(mid)))
    for i, q in enumerate(trace):
        h[i] = -np.diff(primitive(edges - q))
    h[-1] = -2 / np.pi * widths
    eye = np.eye(n)

    def pencil(mu):
        ell = rate - mu
        steps = (ell / d - 1) * widths

        def exponential_integral(z):
            if not np.iscomplexobj(z):
                return exprel(z)
            # All z here have nonzero imaginary part when μ is nonreal.
            return np.expm1(z) / z if np.all(z != 0) else np.where(z == 0, 1, np.expm1(z) / z)

        after = np.exp(np.cumsum(steps))
        before = np.r_[1, after[:-1]]
        integral = (exponential_integral(steps) * widths / after)[:, None] * force
        integrated = np.cumsum(integral, axis=0)
        gstart = np.vstack((np.zeros(n), integrated[:-1])) * before[:, None]
        gmid = (
            np.exp(steps / 2)[:, None] * gstart
            + (exponential_integral(steps / 2) * widths / 2)[:, None] * force
        )
        samples = (ell / d)[:, None] * gmid + force
        return eye - h @ samples

    return pencil


def finite_matching(data, left, counts, refinement, angles=24):
    """Numerical diagnostic of the actual unprojected integrated trace system."""
    from scipy.linalg import solve

    pencil = approximate_trace_pencil(data, left, counts, refinement)
    lo, hi = 0.315, 0.415
    left_matrix, right_matrix = pencil(lo), pencil(hi)
    s0, s1 = np.linalg.slogdet(left_matrix)[0], np.linalg.slogdet(right_matrix)[0]
    norms = [
        float(np.max(np.sum(np.abs(solve(a, np.eye(len(a)))), axis=1)))
        for a in (left_matrix, right_matrix)
    ]
    root = None
    if s0 * s1 < 0:
        for _ in range(29):
            z = (lo + hi) / 2
            if np.linalg.slogdet(pencil(z))[0] == s0:
                lo = z
            else:
                hi = z
        root = (lo + hi) / 2
    phase = []
    if angles:
        for t in np.linspace(0, 2 * np.pi, angles, endpoint=False):
            z = 0.365 + 0.05 * np.exp(1j * t)
            phase.append(np.linalg.slogdet(pencil(z))[0])
        phase.append(phase[0])
    increments = np.angle(np.asarray(phase[1:]) / np.asarray(phase[:-1])) if phase else []
    return {
        "refinement": refinement,
        "retained_dimension": len(left_matrix),
        "real_left_det_sign": int(s0),
        "real_right_det_sign": int(s1),
        "positive_real_root": root,
        "endpoint_inverse_inf_norms": norms,
        "sampled_winding": float(np.sum(increments) / (2 * np.pi)) if angles else None,
        "largest_phase_increment": float(np.max(np.abs(increments))) if angles else None,
    }


def positive_density_envelope(
    data, left, right, mu, density_error, rate_error, chart, target, integration_counts=None
):
    """Bound the stationary velocity-to-density response to the discarded envelope."""
    from ccf_hat_quadrature import omega_slope, third_bound
    from ccf_picard_inverse import log_slab_bounds, log_weight

    blocks, alpha, moment = normalized_inverse_center(data)
    rate = 2 * moment - 2
    ell = abs(rate - mu) + rate_error
    # s R_s is the unit-mass dominating filter for the complex resolvent.
    s = mu.real.lower() if isinstance(mu, acb) else mu
    if not s > 0:
        raise ValueError("the velocity envelope requires positive real growth")
    div = chart["proof_slab_divisions"]
    caps = chart["velocity_projectors"][target]["interpolation_error_per_proof_slab_upper"]
    lower = arb(chart["left_extension_error_upper"])
    upper = arb(chart["right_extension_error_upper"])
    c = 2 / arb.pi()
    shift = rate_error + 4 * c * density_error
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    yl, yr = arb(left).exp(), arb(right).exp()
    d_near = moment - 1 - second * yl / 2 - shift
    H = lower / d_near
    origin = abs(omega_slope(blocks, arb(0))) + yl * third_bound(blocks, arb(0)) / 2 + density_error
    origin *= yl * (lower / d_near + ell / s * H)
    values = []
    if integration_counts is None:
        integration_counts = [div] * (right - left)
    if len(integration_counts) != right - left or any(n % div for n in integration_counts):
        raise ValueError("transport panels must subdivide the interpolation proof slabs")
    subpanels = (
        (j, k, int(n)) for j, n in enumerate(integration_counts, start=left) for k in range(int(n))
    )
    for j, k, n in subpanels:
        cap = caps[(j - left) * div + k * div // n]
        delta = 1 / arb(n)
        q = arb(j) + k * delta
        y = q.exp()
        sup, inv, *_ = log_slab_bounds(blocks, moment, first, second, q + arb(2).log(), n)
        dmin = 1 / inv - shift
        u = -potential_values(blocks, (q + delta / 2).exp())[1].imag / (q + delta / 2).exp()
        dmax = min(
            (2 * moment - 1 + rate_error).upper(),
            (2 * moment - 1 - u + first * delta + shift).upper(),
        )
        local = arb(cap) / dmin
        diff = H - local
        # Max of the two endpoint exponentials also covers either sign
        # of the interval-valued initial condition minus the constant input.
        next_h = local + max(
            (diff * (-s * delta / dmin).exp()).upper(), (diff * (-s * delta / dmax).exp()).upper()
        )
        bmax = max(bweight(q).upper(), bweight(q + delta).upper())
        profile = sup / log_weight(y) + density_error * bmax
        values.append((profile * (local + ell / s * max(H.upper(), next_h.upper()))).upper())
        H = next_h.upper()
    vu, *_ = tail_fields(blocks, yr, 2 * moment - 1, arb(1))
    dfar = 2 * moment - 1 - vu - shift
    far = (exterior_amplitude(blocks, arb(1), yr) + density_error / yr.sqrt()) * (
        upper / dfar + ell / s * max(H.upper(), (upper / dfar).upper())
    )
    return values, c * (origin + 3 * far)


def complex_dyadic_magnitudes(real, imag, scale):
    """Outward Euclidean magnitudes, with integer components and a dyadic scale."""
    if np.any(real == np.iinfo(np.int64).min) or np.any(imag == np.iinfo(np.int64).min):
        raise OverflowError("cannot take an int64 endpoint magnitude")

    def squared(component):
        value = np.nextafter(np.abs(component).astype(float) / scale, np.inf)
        return np.nextafter(value * value, np.inf)

    squares = np.nextafter(squared(real) + squared(imag), np.inf)
    return np.nextafter(np.sqrt(squares), np.inf)


def signed_velocity_numerator(
    data,
    left,
    right,
    mu,
    density_error,
    rate_error,
    chart,
    target,
    refine=2,
    *,
    proposal=None,
    row_bounds=False,
):
    r"""Certify ||C E T (I-PE)T|| for a concrete dyadic inverse proposal C.

    Apply the exact physical log kernel to the scalar positive density
    envelope F_e. On each source cell bound the signed row by its absolute
    signed cell mass plus |C| times kernel mean oscillations. This retains
    cancellation between evaluation rows before taking absolute values.
    """
    from functools import cache

    from ccf_kernel_variation import slab_variation
    from ccf_output_inverse import exact_product, proposal_digest
    from ccf_output_roundoff import box, kernel_primitive, kernel_table
    from omnibias.core.verified.interval_array import IntervalArray
    from scipy.linalg import solve

    report = chart["velocity_projectors"][target]
    counts = np.array(report["panels_per_unit_log_slab"], dtype=int)

    def grid(n):
        return np.r_[
            np.concatenate([j + np.arange(p) / p for j, p in enumerate(n, start=left)]), right
        ]

    nodes = grid(counts)
    mid_edges = grid(counts * refine)
    tick_scale = int(max(counts) * refine)
    # The reference row matrix merely proposes a dyadic C, which the
    # independent signed integral below treats as exactly specified.
    is_complex = isinstance(mu, acb) and not mu.imag.is_zero()
    parameter = (
        complex(float(mu.real), float(mu.imag))
        if is_complex
        else float(arb(mu.real) if isinstance(mu, acb) else mu)
    )
    n = len(nodes) + 1
    fixed = 2**24
    if proposal is None:
        matrix = approximate_trace_pencil(data, left, counts, 1)(parameter)
        scaled = solve(matrix, np.eye(n)) * fixed
        if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) >= 2**52:
            raise OverflowError("the proposed velocity preconditioner is outside its dyadic range")
        bg = np.rint(scaled.real).astype(np.int64)
        bi = np.rint(scaled.imag).astype(np.int64) if is_complex else None
        del scaled, matrix
    else:
        bg = np.asarray(proposal)
        if (
            is_complex
            or bg.shape != (n, n)
            or bg.dtype != np.int64
            or np.any(bg <= -(2**52))
            or np.any(bg >= 2**52)
        ):
            raise ValueError("a compatible exact real dyadic proposal is required")
        bi = None
    div = chart["proof_slab_divisions"]
    n_per_slab = np.repeat(counts * refine // div, div)
    if np.any(n_per_slab <= 0) or not np.all(counts * refine % div == 0):
        raise ValueError("source subcells must align with proof slabs")
    transport_counts = np.minimum(counts * refine, max(64, div))
    values, tail = positive_density_envelope(
        data,
        left,
        right,
        mu,
        density_error,
        rate_error,
        chart,
        target,
        integration_counts=transport_counts,
    )
    amp = np.array([box(v)[1] for v in values])
    cell_amp = np.repeat(amp, np.repeat(counts * refine // transport_counts, transport_counts))
    if len(cell_amp) != len(mid_edges) - 1:
        raise ArithmeticError("cell amplitude coverage failed")
    # Signed masses use the fine transport envelope. For the smaller within-
    # cell variation term the maximum on each interpolation proof slab suffices.
    slab_amp = np.maximum.reduceat(cell_amp, np.r_[0, np.cumsum(n_per_slab)[:-1]])
    # Integrate the physical kernel using an Arb interval on a dyadic lattice.
    table, et, qt = kernel_table(mid_edges, nodes, tick_scale)
    hs = np.empty((n, len(cell_amp)), dtype=np.int64)
    width = np.diff(mid_edges)
    minus_c = IntervalArray(*box(-2 / arb.pi()))
    moment = minus_c * IntervalArray.point(width)
    osc = np.empty(n)
    roundoff = np.empty(n)

    @cache
    def kernel(i):
        z = arb(i) / tick_scale
        return (2 - 2 * z.exp() * (-abs(z)).exp().atanh()) / arb.pi()

    @cache
    def primitive(kind, i):
        z = arb(i) / tick_scale
        return z if kind == "width" else kernel_primitive(z)

    bound_factor = 1 + 8 * len(cell_amp) * np.finfo(float).eps
    for r in range(n):
        if r < len(nodes):
            inds = et - qt[r]
            mass = (
                IntervalArray(table.lo[inds[1:]], table.hi[inds[1:]])
                - IntervalArray(table.lo[inds[:-1]], table.hi[inds[:-1]])
                + moment
            )
            osc_sum = arb(0)
            for k, h in enumerate(n_per_slab):
                start = (left * tick_scale + k * (tick_scale // div)) - int(qt[r])
                stop = start + tick_scale // div
                osc_sum += arb(float(slab_amp[k])) * slab_variation(
                    start, stop, (tick_scale // div) // int(h), kernel, primitive
                )
            osc[r] = box(osc_sum + tail)[1]
        else:
            mass = moment
            osc[r] = box(tail)[1]
        hs[r] = np.rint(mass.mid * fixed).astype(np.int64)
        err = (mass - IntervalArray.point(hs[r] / fixed)).mag
        roundoff[r] = np.nextafter(
            float(err @ cell_amp) * bound_factor + len(cell_amp) * np.finfo(float).tiny, np.inf
        )
    # Signed cell masses use overflow-checked integer GEMM; subsequent
    # reductions are nonnegative and inflated for all conversion/sum errors.
    weighted = arb(0)
    total = arb(0)
    bounds = []
    factor = 1 + 8 * (n + len(cell_amp)) * np.finfo(float).eps
    for i in range(0, n, 32):
        block = bg[i : i + 32]
        product = exact_product(block, hs)
        if bi is None:
            positive = np.nextafter(np.abs(product).astype(float) / fixed**2, np.inf)
            magnitude = np.abs(block).astype(float) / fixed
        else:
            imaginary = bi[i : i + 32]
            positive = complex_dyadic_magnitudes(product, exact_product(imaginary, hs), fixed**2)
            magnitude = complex_dyadic_magnitudes(block, imaginary, fixed)
        rows = positive @ cell_amp
        residual = magnitude @ (osc + roundoff)
        if row_bounds:
            caps = np.nextafter(
                (rows + residual) * factor + (n + len(cell_amp)) * np.finfo(float).tiny, np.inf
            )
            bounds.extend(caps.tolist())
        weighted = max(weighted, (arb(float(np.max(rows))) * factor).upper())
        val = float(np.max(rows + residual))
        total = max(
            total,
            (arb(val) * factor + (n + len(cell_amp)) * arb(float(np.finfo(float).tiny))).upper(),
        )
    return {
        **({"signed_numerator_row_upper": bounds} if row_bounds else {}),
        "dyadic_proposal_sha256": proposal_digest(bg if bi is None else np.stack((bg, bi))),
        "parameter": str(mu),
        "retained_dimension": n,
        "source_cells": len(cell_amp),
        "signed_cell_mass_bound": box(weighted)[1],
        "continuum_signed_numerator_upper": box(total)[1],
        "additional_constant_outside_retained_inverse": report["interpolation_error_upper"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--density-error", type=str, default="0")
    p.add_argument("--rate-error", type=str, default="0")
    p.add_argument("--velocity-interpolation", action="store_true")
    p.add_argument("--signed-endpoints", action="store_true")
    p.add_argument(
        "--signed-top",
        action="store_true",
        help="verify the signed continuum coupling at 0.365+0.05i",
    )
    p.add_argument("--finite-refinements", type=int, nargs="*", default=[])
    args = p.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    with ctx.workprec(128):
        result = certify(
            data, profile_error=arb(args.density_error), rate_error=arb(args.rate_error)
        )
        if args.velocity_interpolation or args.signed_endpoints or args.signed_top:
            result["stationary_velocity_interpolation"] = stationary_velocity_chart(
                data,
                *result["log_range"],
                arb(DISK_RADIUS),
                arb(args.density_error),
                arb(args.rate_error),
            )
        if args.signed_endpoints:
            result["signed_velocity_numerators"] = [
                signed_velocity_numerator(
                    data,
                    *result["log_range"],
                    arb(fmpq(t, 1000)),
                    arb(args.density_error),
                    arb(args.rate_error),
                    result["stationary_velocity_interpolation"],
                    "0.025",
                )
                for t in (315, 415)
            ]
        if args.signed_top:
            result["signed_top_of_circle"] = signed_velocity_numerator(
                data,
                *result["log_range"],
                acb(fmpq(365, 1000), DISK_RADIUS),
                arb(args.density_error),
                arb(args.rate_error),
                result["stationary_velocity_interpolation"],
                "0.025",
            )
        if args.finite_refinements:
            best = result["trace_meshes"]["0.5"]
            result["finite_diagnostics"] = [
                finite_matching(
                    data, result["log_range"][0], best["subdivisions_per_unit_log_slab"], n
                )
                for n in args.finite_refinements
            ]
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
