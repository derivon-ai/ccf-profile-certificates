# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Real determinant signs for the raw velocity trace on the gauged rational CCF trial.

For real 0<mu<lambda the conjugated transport W'=mu*a*(a*m-W), a=1/d,
 is positive. Two integrating factors bound it componentwise for every trace
 hat. Kernel masses are Arb primitive differences. The signed first moment
 of each source cell accounts for linear interpolation across that cell.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ccf_hat_quadrature import omega_slope, third_bound
from ccf_output_inverse import proposal_digest
from ccf_output_roundoff import box, kernel_primitive
from ccf_picard_inverse import (
    disk_fields,
    exterior_amplitude,
    normalized_inverse_center,
    potential_values,
    tail_fields,
)
from ccf_schur_profile import FIXTURE
from flint import arb, ctx, fmpq
from scipy.linalg import lu_factor, lu_solve, solve

COARSE = (1, 1, 1, 1, 1, 2, 8, 16, 32, 64, 128, 256, 4, *([1] * 17))
FINE = (8, 8, 8, 8, 8, 8, 8, 8, 16, 64, 512, 1024, 256, 64, 32, 16, *([8] * 14))


def grid(left, counts):
    return np.r_[
        np.concatenate([j + np.arange(n) / n for j, n in enumerate(counts, left)]),
        left + len(counts),
    ]


def kernel_tables(first, last, size):
    """Enclose the physical primitive and positive kernel on a dyadic lattice."""
    ticks = np.arange(first, last + 1)
    values = np.empty((4, len(ticks)))
    # Far-tail series bounds avoid millions of redundant Arb logarithms.
    # For z<-18, G(z) has coefficients 1/[n(2n-1)π] in e^(2z).
    # For z>18, G(z)=(2z+2)/π minus the series with coefficients
    # 1/[n(2n+1)π] in e^(-2z). The derivative is the physical kernel.
    tail = arb(-36).exp()
    geometric = tail / (1 - tail)
    invpi = 1 / arb.pi()
    lt = ticks < -18 * size
    gt = ticks > 18 * size
    values[0, lt], values[1, lt] = 0, box(geometric * invpi)[1]
    values[2, lt], values[3, lt] = 0, box(2 * geometric * invpi)[1]
    z = ticks[gt] / size
    cl, ch = box(invpi)
    affine = 2 * z + 2
    values[0, gt] = np.nextafter(
        np.nextafter(affine * cl, -np.inf) - box(geometric * invpi / 3)[1], -np.inf
    )
    values[1, gt] = np.nextafter(affine * ch, np.inf)
    values[2, gt], values[3, gt] = box(2 * invpi)[0], box(2 * invpi * (1 + geometric / 3))[1]
    for k in range(max(first, -18 * size), min(last, 18 * size) + 1):
        i = k - first
        z = arb(fmpq(k, size))
        primitive = 2 * z / arb.pi() - kernel_primitive(z)
        values[:2, i] = box(primitive)
        if k:
            x = (-abs(z)).exp()
            ker = z.exp() * (x.log1p() - (-x).log1p()) / arb.pi()
            values[2:, i] = box(ker)
        else:
            values[2:, i] = np.inf
    return values


def coefficients(data, counts, refinement, left=-10, start=-32, stop=52):
    if (
        refinement <= 0
        or refinement & (refinement - 1)
        or any(n <= 0 or n & (n - 1) for n in counts)
    ):
        raise ValueError("the proof needs positive dyadic subdivisions")
    trace = grid(left, counts)
    right = left + len(counts)
    if not start < left < right < stop:
        raise ValueError("source truncation must strictly contain trace support")
    subdivisions = (
        np.r_[np.full(left - start, 4), np.maximum(16, counts), np.full(stop - right, 4)]
        * refinement
    )
    size = int(max(subdivisions))
    edges = grid(start, subdivisions)
    mid = (edges[:-1] + edges[1:]) / 2
    dt = np.diff(edges)
    n = len(trace) + 1
    cells = len(mid)
    source = np.empty((4, cells))  # lower/upper phi=-Omega, lower/upper 1/d
    indices = np.empty((2, cells), dtype=np.intp)
    pm = np.empty((2, 2, cells))  # bounds on midpoint shape
    avg = np.empty_like(pm)  # exact mean for the causal forcing
    slope, curvature = np.zeros(cells), np.zeros(cells)
    blocks, alpha, moment = normalized_inverse_center(data)
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    rate = 2 * moment - 2
    # The far density and drift bounds also apply to the exterior transport.
    yl, yr = arb(start).exp(), arb(stop).exp()
    dn = moment - 1 - second * yl / 2
    df = 1 + rate - tail_fields(blocks, yr, 1 + rate, arb(1))[0]
    if not min(dn.lower(), df.lower()) > 0:
        raise ArithmeticError("unresolved exterior drift")
    c = 0
    for j, sub in enumerate(subdivisions, start):
        half = arb(fmpq(1, 2 * int(sub)))
        lo, hi = arb(j).exp(), arb(j + 1).exp()
        _, _, sec = disk_fields(blocks, lo, arb(0))
        third = third_bound(blocks, lo)
        vu, hu, o_q, _ = tail_fields(blocks, lo, 1 + rate, arb(1))
        d_q = min((second * hi / 2).upper(), (vu + hu).upper(), (2 * first).upper())
        for _ in range(sub):
            x = arb(float(mid[c]))
            y = x.exp()
            signal, potential = potential_values(blocks, y)
            d = 1 + rate + potential.imag / y
            # Refine |d'| through |d''| <= |d'| + y |(H Omega)'|.
            delta_y = y * half.expm1()
            phi_err = min(
                (sec * delta_y).upper(),
                (o_q * half).upper(),
                ((abs(omega_slope(blocks, y)) + third * delta_y / 2) * delta_y).upper(),
            )
            d1 = min(
                d_q,
                (
                    abs(-potential.imag / y - signal.real) + d_q * half + sec * y * half.expm1()
                ).upper(),
            )
            lower_d, upper_d = (d - d1 * half).lower(), (d + d1 * half).upper()
            if not lower_d > 0:
                raise ArithmeticError("unresolved cell drift; refine the source grid")
            source[:, c] = (
                box(signal.imag - phi_err)[0],
                box(signal.imag + phi_err)[1],
                box(1 / upper_d)[0],
                box(1 / lower_d)[1],
            )
            if j < left:
                val = (x - left).exp()
                av = val * half.sinh() / half
                ids, weights, means = (0, n - 1), (val, 1 - val), (av, 1 - av)
                slope[c] = curvature[c] = box(2 * (x + half - left).exp())[1]
            elif j >= right:
                val = ((right - x) / 2).exp()
                av = val * (half / 2).sinh() / (half / 2)
                ids, weights, means = (n - 2, 0), (val, arb(0)), (av, arb(0))
                slope[c] = box(((right - x + half) / 2).exp() / 2)[1]
                curvature[c] = slope[c] / 2
            else:
                ix = np.searchsorted(trace, mid[c]) - 1
                span = trace[ix + 1] - trace[ix]
                val = (x - arb(float(trace[ix]))) / arb(float(span))
                ids, weights = (ix, ix + 1), (1 - val, val)
                means = weights
                slope[c] = 2 / span
            indices[:, c] = ids
            for k in (0, 1):
                pm[:, k, c] = np.maximum(0, box(weights[k]))
                avg[:, k, c] = np.maximum(0, box(means[k]))
            c += 1
    # k(s-q)<1 on both omitted tails since distance from the last trace
    # exceeds 1; the same is true for the moment kernel 2/pi.
    if not (left - start >= 2 and stop - right >= 2):
        raise ValueError("tail kernel bound requires two log units of separation")
    tail_mass = second * yl + exterior_amplitude(blocks, arb(1), yr) / alpha
    glob = max(box(1 / dn)[1], box(1 / df)[1], np.max(source[3]))
    ix = np.rint(edges * size).astype(int)
    qx = np.rint(trace * size).astype(int)
    first_tick, last_tick = ix[0] - qx[-1], ix[-1] - qx[0]
    if not (np.all(ix / size == edges) and np.all(qx / size == trace)):
        raise ArithmeticError("source lattice does not contain all trace nodes")
    tables = kernel_tables(first_tick, last_tick, size)
    return dict(
        trace=trace,
        dt=dt,
        source=source,
        pm=pm,
        avg=avg,
        indices=indices,
        slope=slope,
        curvature=curvature,
        rate=rate,
        tail=tail_mass,
        glob=glob,
        initial=box(1 / dn)[1],
        ticks=ix - first_tick,
        qx=qx,
        table=tables,
    )


def velocity_masses(prepared, row):
    """Bounds on physical kernel mass and its unsigned centered first moment."""
    dt = prepared["dt"]
    if row == len(prepared["trace"]):
        lo, hi = box(2 / arb.pi())
        return lo * dt, hi * dt, 0
    table = prepared["table"]
    idx = prepared["ticks"] - prepared["qx"][row]
    h0 = np.maximum(0, table[0, idx[1:]] - table[1, idx[:-1]])
    h1 = np.maximum(0, table[1, idx[1:]] - table[0, idx[:-1]])
    variation = np.maximum(
        table[3, idx[:-1]] - table[2, idx[1:]], table[3, idx[1:]] - table[2, idx[:-1]]
    )
    return h0, h1, np.minimum(dt * h1 / 2, dt**2 * np.maximum(variation, 0) / 8)


def endpoint(prepared, mu):
    """Enclose rows in l1 and certify the orientation by a checked LU path."""
    d = prepared
    mu = arb(str(mu))
    k = d["rate"] / mu - 1
    if not (mu > 0 and k > 0):
        raise ValueError("positive transport comparison requires 0<mu<lambda")
    klo, khi = box(k)
    phi0, phi1, a0, a1 = d["source"]
    dt = d["dt"]
    # Bound the adjoint product ratios by true Arb primitive integrating
    # factors. Incidence and all row multiplications below are nonnegative.
    prefix = np.empty((2, 2, len(dt) + 1))
    prefix[:, :, 0] = 1
    atten, input_bounds = np.empty((2, len(dt))), np.empty((2, len(dt)))
    for kside, (den, force) in enumerate(((a1, a0), (a0, a1))):
        integral = arb(0)
        for i, h in enumerate(dt):
            dx = arb(float(h))
            increment = mu * arb(float(den[i])) * dx
            integral += increment
            prefix[kside, :, i + 1] = box((-integral).exp())
            atten[kside, i] = box((-increment).exp())[kside]
            b = mu * arb(float(force[i])) ** 2 * dx
            input_bounds[kside, i] = box(b * (-increment).exp() if not kside else b)[kside]
    n = len(d["trace"]) + 1
    center, radii = np.empty((n, n)), np.empty(n)
    # Standard gamma bound for positive cumulative sums, dot products,
    # histogram additions, and the two linear forms. Unit roundoff is 2^-53.
    eps = 2.0**-52
    gamma = (8 * len(dt) + 128) * eps
    if gamma >= 1e-5 or not np.all(prefix > 1e-100):
        raise ArithmeticError("integration outside the verified arithmetic range")
    tail = box(d["tail"] * d["glob"] * (1 + k))[1]
    for row in range(n):
        h0, h1, firstmoment = velocity_masses(d, row)
        component_bounds = []
        for side, (h, phi, a, ratio) in enumerate(
            ((h0, np.maximum(phi0, 0), a0, klo), (h1, np.maximum(phi1, 0), a1, khi))
        ):
            direct = h * phi * a
            weight = h * phi * ratio
            wstart = weight * (atten[side] if not side else 1)
            # S_j=sum_{i>=j} w_i prefix_i/prefix_j, propagate to B_j
            # using S_{j+1}. The upper comparison also lets W(s) acquire
            # the full source from its own cell before the evaluation time.
            acc = np.r_[np.cumsum((wstart * prefix[side, side, :-1])[::-1])[::-1], 0]
            future = acc[1:] / prefix[side, 1 - side, 1:]
            iw = (future + (weight if side else 0)) * input_bounds[side]
            bounds = np.zeros(n)
            for col in (0, 1):
                val = direct * d["pm"][side, col] + iw * d["avg"][side, col]
                bounds += np.bincount(d["indices"][col], weights=val, minlength=n)
            if side:
                # Before start only the first node and origin moment are
                # nonzero, and each state value is <=sup_{q<start}1/d.
                bounds[[0, -1]] += acc[0] * d["initial"]
            component_bounds.append(bounds)
        lo, hi = component_bounds
        central = (lo + hi) / 2
        center[row] = -central
        center[row, row] += 1
        shape_error = np.sum(
            np.maximum(phi1, 0) * a1 * (d["slope"] * firstmoment + d["curvature"] * dt**2 * h1 / 8)
        )
        signed_error = np.sum(np.maximum(-phi0, 0) * h1) * (1 + khi) * d["glob"]
        radii[row] = (
            np.sum(np.maximum(0, hi - lo)) / 2
            + (shape_error + signed_error + tail) * (1 + gamma)
            + gamma * (1 + np.sum(lo + hi))
            + 1e-160
        )
    return center, radii


def verify_orientation(matrix, radii, profile_error=0, proposal=None):
    """Verify an entire row enclosure has the orientation of a floating LU."""
    n = len(radii)
    if matrix.shape != (n, n) or np.any(radii < 0) or profile_error < 0:
        raise ValueError("expected a square matrix and nonnegative error radii")
    if proposal is not None and (
        proposal.shape != matrix.shape
        or proposal.dtype != np.int64
        or np.any(proposal >= 2**53)
        or np.any(proposal <= -(2**53))
    ):
        raise ValueError(
            "the 2^-24 dyadic proposal must have exactly representable integer coefficients"
        )
    factors, piv = lu_factor(matrix)
    inverse = (
        lu_solve((factors, piv), np.eye(n))
        if proposal is None
        else proposal.astype(float) * 2.0**-24
    )
    identity = np.eye(n)

    def rownorm(x):
        return np.max(np.sum(np.abs(x), axis=1))

    normc, norma = rownorm(inverse), rownorm(matrix)
    unit = 2.0**-52
    gamma = (8 * n + 64) * unit
    # Exact candidate C applied to the stored matrix plus an arbitrary
    # perturbation with the given individual row caps.
    backward = rownorm(identity - inverse @ matrix) + gamma * (1 + normc * norma)
    rows = np.abs(inverse) @ (radii + profile_error)
    correction = (backward + max(rows)) * (1 + gamma)
    low, up = np.tril(factors, -1) + identity, np.triu(factors)
    perm = np.arange(n)
    for i, p in enumerate(piv):
        perm[i], perm[p] = perm[p], perm[i]
    luerr = rownorm(matrix[perm] - low @ up) + gamma * (norma + rownorm(low) * rownorm(up))
    checked = (backward + normc * luerr) * (1 + gamma)
    if not (np.isfinite(correction) and checked < 1):
        raise ArithmeticError("stored LU factors failed orientation check")
    sign = int((-1) ** (int(np.sum(piv != np.arange(n))) + int(np.sum(np.diag(factors) < 0))))
    return dict(
        dimension=n,
        proposal_sha256=proposal_digest(proposal) if proposal is not None else None,
        stored_matrix_preconditioned_defect=float(backward),
        quadrature_preconditioned_radius=float(np.max(np.abs(inverse) @ radii) * (1 + gamma)),
        max_row_radius=float(max(radii)),
        midpoint_sign=sign,
        preconditioner_norm_upper=float(normc * (1 + gamma)),
        midpoint_inverse_norm_upper=float(
            np.nextafter(normc * (1 + gamma) / (1 - backward), np.inf)
        ),
        checked_lu_defect=float(checked),
        preconditioned_interval_error=float(correction),
        certified_sign=sign if correction < 1 else None,
        inverse_norm_upper=float(normc * (1 + gamma) / (1 - correction))
        if correction < 1
        else None,
    )


def dyadic_proposal(data, counts, mu):
    from ccf_spectral_matching import approximate_trace_pencil

    proposed = approximate_trace_pencil(data, -10, np.asarray(counts), 1)(float(mu))
    return np.rint(solve(proposed, np.eye(len(proposed))) * 2**24).astype(np.int64)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mesh", choices=["coarse", "fine"], default="fine")
    cli.add_argument("--refinement", type=int, default=32)
    cli.add_argument("--profile-error", type=float, default=0)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.profile_error < 0:
        raise ValueError("profile operator error must be nonnegative")
    ctx.prec = 160
    data = json.loads(FIXTURE.read_text())
    counts = COARSE if args.mesh == "coarse" else FINE
    prepared = coefficients(data, counts, args.refinement)
    report = {
        mu: verify_orientation(
            *endpoint(prepared, mu), args.profile_error, dyadic_proposal(data, counts, mu)
        )
        for mu in ("0.315", "0.415")
    }
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n")
    print(output)
    if [report[mu]["certified_sign"] for mu in ("0.315", "0.415")] != [1, -1]:
        raise SystemExit("the selected mesh and refinement did not certify both endpoint signs")


if __name__ == "__main__":
    main()
