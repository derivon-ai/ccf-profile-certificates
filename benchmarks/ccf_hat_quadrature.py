# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose the exact EKP defect of the real-arithmetic midpoint/Simpson quadrature.

P includes both normalized exterior branches and the slope degree of freedom.
On each source microcell split f-f(mid) into f-average(f), which has zero
mass, and average(f)-f(mid), bounded by h²||f''||/24. Bound the log
velocity response slab by slab, using the one-sided kernel derivative in
the far slabs. Bound the outer Simpson quadrature through the error in its
two constituent trapezoids and local convex interpolation of the kernel.
For Simpson compare against the exact hat source at its sample points. The
continuous source has an integrable weak first derivative, allowing an
additional factor of h in the log-kernel interpolation term.
The proposal's own floating-point roundoff is an independent obligation.
"""

import argparse
import json

import numpy as np
from ccf_output_inverse import SPAN, SUBDIVISIONS
from ccf_picard_inverse import (
    ROOT,
    disk_fields,
    exterior_input_gain,
    interpolation_kernel_error,
    kernel_primitive,
    log_slab_bounds,
    log_weight,
    normalized_inverse_center,
    polynomial_majorants,
    regularized_kernel,
    whole_line_bounds,
)
from flint import acb, arb, ctx, fmpq


def third_bound(blocks, start):
    """Real-line |G'''| bound for every y≥start."""
    total = arb(0)
    for scale, power, coefficients in blocks:
        t = (1 + (start / scale) ** 2).sqrt()
        p, dp, d2p = polynomial_majorants(coefficients, arb(1))
        d3p = sum(k * (k - 1) * (k - 2) * abs(v) for k, v in enumerate(coefficients) if k >= 3)
        total += (
            t ** (power - 3)
            / scale**2
            * (
                abs(power * (power - 1) * (power - 2)) * p
                + 6 * abs((power - 1) * (power - 2)) * dp / t
                + 12 * abs(power - 2) * d2p / t**2
                + 8 * d3p / t**3
            )
        )
    return total


def omega_slope(blocks, y):
    result = arb(0)
    for sc, p, cs in blocks:
        t = 1 - acb(0, 1) * y / sc
        w = 2 / t - 1
        poly, dp, d2p = acb(0), acb(0), acb(0)
        for coeff in reversed(cs):
            d2p = d2p * w + 2 * dp
            dp = dp * w + poly
            poly = poly * w + coeff
        result += (
            t ** (p - 2) * (p * (p - 1) * poly - 4 * (p - 1) * dp / t + 4 * d2p / t**2) / sc
        ).real
    return result


def source_bounds(blocks, second, j, parent_n, divisions, visible_sup=None):
    """Sup norms of f and its two within-parent derivatives for all unit nodal inputs."""
    width = fmpq(1, divisions)
    start, stop = arb(j).exp() / 2, arb(j + width).exp() / 2
    _, first_here, second_here = disk_fields(blocks, start, arb(0))
    omega = min(first_here.upper(), (second * stop).upper())
    o1 = stop * second_here
    third = third_bound(blocks, start)
    if visible_sup is not None:
        omega = min(omega, (visible_sup / log_weight(start)).upper())
        o1 = arb(0)
        panels = max(4, 64 // divisions)
        half = arb(width / (2 * panels))
        for k in range(panels):
            y = start * ((2 * k + 1) * half).exp()
            end = y * half.exp()
            o1 = max(o1, (end * (abs(omega_slope(blocks, y)) + third * (end - y))).upper())
    o2 = o1 + stop**2 * third
    if j < -SPAN:
        raw, raw1, raw2 = log_weight(arb(-SPAN).exp() / 2), arb(0), arb(0)
    elif j >= SPAN:
        raw = log_weight(arb(SPAN).exp() / 2) + j + width - SPAN
        raw1, raw2 = arb(1), arb(0)
    else:
        raw = log_weight(stop)
        wp = stop**2 / (1 + stop**2)
        wpp = min(arb(fmpq(1, 2)), (2 * stop**2).upper(), (2 / start**2).upper())
        raw1 = wp + 2 * parent_n * raw
        raw2 = wpp + 4 * parent_n * wp
    f = omega * raw
    if visible_sup is not None:
        f = min(f.upper(), visible_sup.upper())
        # In the interior, raw=z*w and |z|≤1, |z'|≤2n. Use the
        # independently bounded sup of |Ωw| in the single z' term.
        f1 = o1 * raw + omega * wp + 2 * parent_n * f
    else:
        f1 = o1 * raw + omega * raw1
    # (Ω raw)''=Ω'' raw+2 Ω' raw'+Ω raw'' in the log coordinate.
    f2 = o2 * raw + 2 * o1 * raw1 + omega * raw2
    if visible_sup is None:
        return f, f1, f2, None
    # f=S z with S=Ωw, z linear on each retained parent.
    return f, f1, f2, (o1 * raw + omega * wp, o2 * raw + 2 * o1 * wp + omega * wpp)


def translation(h):
    return 6 * h / arb.pi() + 2 * (kernel_primitive(-h) - kernel_primitive(h))


def prepare(data, divisions=1):
    if divisions < 1 or divisions & (divisions - 1):
        raise ValueError("the slab subdivisions must be a positive dyadic integer")
    blocks, alpha, moment = normalized_inverse_center(data)
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    drift, _, _, _ = whole_line_bounds(blocks, arb(1), moment, alpha, first, second)
    local = {
        i: log_slab_bounds(blocks, moment, first, second, fmpq(i, divisions), divisions)
        for i in range(-SPAN * divisions, SPAN * divisions)
    }
    parents = {
        i: SUBDIVISIONS[i // divisions + SPAN] if i in local else 4
        for i in range(-48 * divisions, 64 * divisions)
    }
    sources = {
        i: source_bounds(
            blocks, second, fmpq(i, divisions), n, divisions, local[i][0] if i in local else None
        )
        for i, n in parents.items()
    }
    # |Pz|≤1+2^-80 in both tails by w(q)≥q+1-log 2 and
    # w(L)-(L+1-log 2)=log(1+4 exp(-2L))/2 at L=32.
    tail_error = (1 + arb(2) ** -80) * exterior_input_gain(
        blocks, arb(1), moment, alpha, arb(fmpq(1, 2)), 48, drift, second
    )
    return moment, local, parents, sources, tail_error, second, divisions


def certify(prepared, refinement, row_bounds=True):
    if refinement < 1:
        raise ValueError("a positive source refinement is required")
    moment, local, parents, sources, tail_error, second, divisions = prepared
    if refinement % divisions and 2 * refinement != divisions:
        raise ValueError("proof slabs must consist of whole quadrature cells or half cells")
    length = arb(fmpq(1, divisions))
    pi = arb.pi()
    c = 2 / pi
    msup = c * length * sum(b[0] for b in sources.values())

    # The z<0 exponential series of |ℓ| has termwise larger coefficients
    # than on z>0. On a source slab at distance [d,d+length], integrate
    # the derivative majorants exactly: the differences of the preceding
    # absolute derivatives enclose both signed half-lines.
    def kernel_far(distance):
        x = (-distance).exp()
        e = x**2
        ell = c * x * x.atanh()
        dk = ell + c * e / (1 - e)
        return ell, dk

    far = {}
    for k in range(2, 98 * divisions):
        ell, dk = kernel_far((k - 1) * length)
        ell_end, dk_end = kernel_far(k * length)
        far[k] = (ell, (ell - ell_end) / length, (dk - dk_end) / length, dk)
    means, mean_zero, mass_zero, widths = {}, {}, {}, {}
    mean_mass, mean_partial, errors_width, groups = {}, {}, {}, {}
    for i, (sup, d1, d2, source_jet) in sources.items():
        h = 1 / arb(parents[i] * refinement)
        widths[i] = h
        groups[i] = max(parents[i] * refinement, divisions)
        errors_width[i] = 1 / arb(groups[i])
        # In a half quadrature cell, recenter the source on the proof
        # midpoint, bounding its shift from the actual midpoint separately.
        offset = arb(0)
        if parents[i] * refinement < divisions:
            pair_start = i - (i % 2)
            full_slope = max(sources[pair_start][1].upper(), sources[pair_start + 1][1].upper())
            offset = full_slope * (h - length) / 2
        h = errors_width[i]
        means[i] = min((h**2 * d2 / 24).upper(), (h * d1 / 4).upper(), (2 * sup).upper())
        means[i] = (means[i] + offset).upper()
        block_mass = (length * means[i]).upper()
        mean_mass[i] = block_mass
        if source_jet is not None:
            s1, s2 = source_jet
            # On each microcell the midpoint-error Peano kernel W has
            # average h²/24 and 0≤W≤h²/8. For 2S'z', pull out that
            # average and integrate S'z' by parts across the whole slab.
            # For the rest, subtract S'(mid) in each cell and use
            # ∫|s-mid|=h²/4, |z'|≤2n. This bound holds for every
            # prefix ending at a full cell boundary, including parent knots.
            signed = h**2 * (3 * length * s2 + 4 * s1) / 24 + parents[i] * h**3 * length * s2 / 8
            mean_mass[i] = min(block_mass, (signed + length * offset).upper())
        mean_partial[i] = min(block_mass, (mean_mass[i] + h * means[i]).upper())
        mean_zero[i] = min((h * d1 / 2).upper(), (2 * sup).upper())
        mass_zero[i] = min((h * d1 / 3).upper(), (2 * sup).upper())
    m = c * sum(mean_mass.values())

    # On each source cell e=f-avg(f) has an antiderivative vanishing at
    # both endpoints. Its sup norm is ≤h²||f'||/8 by the Lipschitz bound
    # |∫_a^x(f-avg f)|≤(x-a)(b-x)||f'||/2. Transfer the derivative to k
    # except for cells touching |s-q|≤h, where the local log is integrable.
    prim = {i: errors_width[i] ** 2 * sources[i][1] / 8 for i in parents}
    spike_integrals = {}
    for n in set(groups.values()):
        h = 1 / arb(n)
        high = max(regularized_kernel(-2 * h).upper(), regularized_kernel(2 * h).upper())
        spike_integrals[n] = (
            4 * h * high - kernel_primitive(2 * h) + kernel_primitive(-2 * h),
            c - regularized_kernel(-h) - regularized_kernel(h),
            2 * translation(h),
        )

    def error_envelopes(j):
        close = (j - 1, j, j + 1)
        mean = c * max(means[i] for i in close)
        primitive = c * max(prim[i].upper() for i in close)
        zero = arb(0)
        for n in {groups[i] for i in close}:
            group = [i for i in close if groups[i] == n]
            e = max(mean_zero[i] for i in group)
            v = max(prim[i].upper() for i in group)
            near, away, translate = spike_integrals[n]
            zero += min((near * e + away * v).upper(), (translate * e).upper())
        for i in parents:
            dist = abs(i - j)
            if i <= j:
                mean += c * (mean_mass[i] if i < j else mean_partial[i])
                primitive += c * length * prim[i]
            if dist > 1:
                l1, dk, _, _ = far[dist]
                mean += length * l1 * means[i]
                zero += length * dk * min(prim[i].upper(), (errors_width[i] * mass_zero[i]).upper())
                primitive += length * l1 * prim[i]
        return mean, zero, primitive

    # ∫ |s-mid| / H = H/4; ∫|s-t| ds dt /H²=H/3.
    # Far mean-zero cells satisfy |∫k e|≤H sup|k'| ∫|e|.
    errors = {j: error_envelopes(j) for j in local}
    r = {j: mean + zero for j, (mean, zero, _) in errors.items()}
    gamma = 2 * moment - 2

    def simpson_integrand(j, h, half_cell=False):
        _, a, a1, a2, *_ = local[j]
        close = max(sources[i][0].upper() for i in (j - 1, j, j + 1))
        rsup = c * close + c * length * sum(sources[i][0] for i in parents if i <= j)
        dif = close * translation(h)
        lin = close * interpolation_kernel_error(h)
        # For the continuous exact hat source truncated to [-48,64],
        # r'=k*f' including jump measures at the two cutoff endpoints.
        # |linear interpolation error of r|≤h osc(r')/4. Unlike the
        # piecewise-constant midpoint source, there are no internal jumps.
        close_d1 = max(sources[i][1].upper() for i in (j - 1, j, j + 1))
        derivative_osc = close_d1 * translation(h)
        for i, (f, f1, _, _) in sources.items():
            dist = abs(i - j)
            if dist > 1:
                _, dk, d2k, _ = far[dist]
                rsup += length * f * far[dist][0]
                derivative_osc += h * length * f1 * dk
                dif += h * length * f * dk
                lin += h**2 * length * f * d2k / 8
        # The exterior endpoint jump magnitudes are bounded by their
        # adjacent source slabs. The true source is continuous elsewhere.
        derivative_osc += h * (
            sources[-48 * divisions][0] * far[j + 48 * divisions][3]
            + sources[64 * divisions - 1][0] * far[64 * divisions - 1 - j][3]
        )
        lin = min(lin.upper(), (h * derivative_osc / 4).upper())
        if half_cell:
            # The two Simpson half-cell contributions have weights (1,2)/3
            # or (2,1)/3. They are positive and sum to one; their error
            # is bounded by the oscillation on that entire half-cell.
            return gamma * (a**2 * dif + 2 * h * a * a1 * rsup) + 2 * h * msup * (
                2 * (moment - 1) * a * a1 + a1
            )
        a2s = 2 * (a1**2 + a * a2)
        return (
            gamma * (a**2 * lin + h * a * a1 * dif + h**2 * rsup * a2s / 8)
            + h**2 * 2 * msup * ((moment - 1) * a2s + a2) / 8
        )

    def simpson_zero(j, h, half_cell=False):
        _, a, a1, a2, *_ = local[j]
        nearby = max(mean_zero[i] for i in (j - 1, j, j + 1))
        dif = nearby * translation(h)
        lin = nearby * interpolation_kernel_error(h)
        for i in parents:
            dist = abs(i - j)
            if dist > 1:
                _, dk, d2k, _ = far[dist]
                dif += h * length * mass_zero[i] * dk
                lin += h**2 * length * mass_zero[i] * d2k / 8
        if half_cell:
            return gamma * (a**2 * dif + 2 * h * a * a1 * errors[j][1])
        return gamma * (
            a**2 * lin + h * a * a1 * dif + h**2 * errors[j][1] * 2 * (a1**2 + a * a2) / 8
        )

    def rho_over_d2(j):
        a = local[j][1]
        # ρa²=(M-1)a²-a. For 0≤a≤1/(M-1), its absolute value
        # is at most 1/(4(M-1)); for larger a it increases.
        algebraic = max((1 / (4 * (moment - 1))).upper(), ((moment - 1) * a**2 - a).upper())
        return min(algebraic, (second * ((j + 1) * length).exp() / 4 * a**2).upper())

    g = {j: gamma * local[j][1] ** 2 * r[j] + 2 * m * rho_over_d2(j) for j in local}

    def panel_errors(integrand):
        return {
            j: integrand(j, length, True)
            if parents[j] * refinement < divisions
            else (4 * integrand(j, widths[j] / 2) + integrand(j, widths[j])) / 3
            for j in local
        }

    sim = panel_errors(simpson_integrand)
    sim_zero = panel_errors(simpson_zero)

    # The signed Simpson kernel gives an independent bound on the entire
    # panel, retaining cancellation between its three samples. Use the
    # exact finite L¹ proof for the local source and smooth fourth derivative
    # bounds at positive distance for remote source slabs.
    from ccf_kernel_variation import simpson_log_error

    signed_kernels = {}
    for n in set(parents.values()):
        if n * refinement >= divisions:
            signed_kernels[n] = simpson_log_error(1 / arb(n * refinement))

    far4 = {}
    for k in far:
        t = (-2 * (k - 1) * length).exp()
        far4[k] = 16 * c * t * (1 + 4 * t + t**2) / (1 - t) ** 4

    def signed_cost(j, zero=False):
        h = widths[j]
        _, a, a1, a2, *_ = local[j]
        n = parents[j]
        A2 = 2 * (a1**2 + a * a2)
        if zero:
            amps = mass_zero
            near = max(mean_zero[i] for i in (j - 1, j, j + 1))
            rmax = errors[j][1]
            mass = arb(0)
        else:
            amps = {i: f[0] for i, f in sources.items()}
            near = max(amps[i] for i in (j - 1, j, j + 1))
            rmax = c * (near + length * sum(amps[i] for i in parents if i <= j))
            mass = msup
        dr = near * translation(h / 2)
        logcost = near * signed_kernels[n] / h
        for i in parents:
            dist = abs(i - j)
            if dist <= 1:
                continue
            area = length * amps[i]
            dr += h / 2 * area * far[dist][1]
            logcost += h**4 * area * far4[dist] / 2880
            if not zero:
                rmax += area * far[dist][0]
        return (
            gamma * a**2 * logcost
            + 5 * h / 12 * (2 * gamma * a * a1) * dr
            + h**2 / 12 * (gamma * A2 * rmax + 2 * mass * ((moment - 1) * A2 + a2))
        )

    for j in local:
        if parents[j] * refinement >= divisions:
            sim[j] = min(sim[j].upper(), signed_cost(j).upper())
            sim_zero[j] = min(sim_zero[j].upper(), signed_cost(j, True).upper())
    # Integrate along the path from the gauge to any retained node, allowing
    # a partial unit slab. Product-integration at the slope row is exactly 2m/b².
    anchor = (r[0] + m) * local[0][1]
    source_error = 2 * m / (2 * moment - 1) ** 2
    sim_error = arb(0)
    combined = source_error
    row_errors = {}
    slope_error = source_error + tail_error
    for j, (_, a, _, _, W, _, _) in local.items():
        path = range(min(0, j), max(0, j + 1))
        # For the mean-zero source integral move one derivative in s onto
        # L(s)=∫₀^q a(t)² k(s-t)dt. In distributions,
        # L'=a(0)² k(s)-a(q)² k(s-q)+∫₀^q (a²)'k(s-t)dt.
        # Its only singularities are integrable logs, so the cell primitive
        # vanishes at all integration-by-parts boundaries. Add back the
        # Simpson discretization of this mean-zero error explicitly.
        mean_integral = length * sum(
            gamma * local[i][1] ** 2 * errors[i][0] + 2 * m * rho_over_d2(i) for i in path
        )
        zero_integral = gamma * (
            local[0][1] ** 2 * errors[0][2]
            + a**2 * errors[j][2]
            + length * sum(2 * local[i][1] * local[i][2] * errors[i][2] for i in path)
        )
        direct = length * sum(g[i] for i in path)
        weak = mean_integral + zero_integral + length * sum(sim_zero[i] for i in path)
        s = W * (anchor + a * (r[j] + m) + min(direct.upper(), weak.upper()))
        q = W * length * sum(sim[i] for i in path)
        source_error = max(source_error.upper(), s.upper())
        sim_error = max(sim_error.upper(), q.upper())
        combined = max(combined.upper(), (s + q).upper())
        row_errors[j] = (s + q + tail_error).upper()

    def up(z):
        return float(np.nextafter(float(z.upper()), np.inf))

    localized = {}
    if row_bounds:
        localized = {
            "log_slab_width": str(fmpq(1, divisions)),
            "EKP_error_per_log_slab_upper": [up(row_errors[j]) for j in local],
            "slope_row_error_upper": up(slope_error),
        }
    return {
        **localized,
        "real_arithmetic_EKP_defect_upper": up(combined + tail_error),
        "midpoint_source_upper": up(source_error),
        "outer_Simpson_upper": up(sim_error),
        "omitted_source_tails_upper": up(tail_error),
        "moment_midpoint_error_upper": up(m),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refinements", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--slab-divisions", type=int, default=1)
    p.add_argument("--row-bounds", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    with ctx.workprec(128):
        setup = prepare(data, args.slab_divisions)
        print(
            json.dumps(
                {n: certify(setup, n, args.row_bounds) for n in args.refinements},
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
