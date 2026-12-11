# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Check a fixed Schur proposal for the CCF2 continuum chart on midpoint grids.

The reported matrix products have verified dyadic roundoff bounds. The input
matrices themselves are floating-point approximations to continuous kernel
integrals, so the certificate is conditional on a separate consistency bound.
No disk-resident square matrices are needed.
"""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ccf2_matching_newton import DATA, Matching
from ccf2_origin_jet import CUT, RADIUS, origin_model
from ccf2_patch_score import WIDE, fields
from ccf_schur_profile import primitive
from flint import arb, ctx
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.special import spence


def chart_points(slabs, counts):
    pieces = []
    for (a, b, _), count in zip(slabs, counts, strict=True):
        lo, hi = np.log(float(Fraction(a))), np.log(float(Fraction(b)))
        pieces.append(np.linspace(lo, hi, count + 1)[:-1])
    return np.r_[np.concatenate(pieces), hi]


def aligned_grid(model, slabs, counts, refinement, origin, linear):
    """Include each change of slope of every chart column as a source edge."""
    grid = chart_points(slabs, [refinement * n for n in counts])
    wings = 24
    wing_count = wings * 8 * refinement
    shift = wings * np.log(2)
    edges = np.r_[
        np.linspace(grid[0] - shift, grid[0], wing_count + 1)[:-1],
        grid,
        np.linspace(grid[-1], grid[-1] + shift, wing_count + 1)[1:],
    ]
    mid = edges if linear else (edges[:-1] + edges[1:]) / 2
    y = np.exp(mid.astype(WIDE))
    g, d, _, summary = origin
    rate = WIDE(model["rate"])
    with ctx.workprec(160):
        scale = WIDE(summary["normalization_scale"].mid().str(30, radius=False))
        polys = [[WIDE(c.mid().str(30, radius=False)) for c in poly.coeffs()] for poly in (g, d)]
    rho, drift = np.empty_like(mid), np.empty_like(mid)
    near = y <= float(CUT)
    rho[near] = -y[near] * np.polynomial.polynomial.polyval(y[near] / float(RADIUS), polys[0])
    drift[near] = np.polynomial.polynomial.polyval(y[near] / float(RADIUS), polys[1])
    indices = np.flatnonzero(~near)
    for block in np.array_split(indices, (len(indices) + 499) // 500):
        omega, _, _, velocity = fields(model, y[block], 173)
        rho[block] = -scale * omega
        drift[block] = 1 + rate - scale * velocity / y[block]
    return SimpleNamespace(
        mid=mid, edges=edges, step=np.diff(edges), rho=rho, d=drift, rate=float(rate)
    )


def interpolate(grid, query, kind):
    # Each chart field stores its actual value. Velocity is m-p, where
    # p is the input moment. Its continuation to the right contains p too.
    j = np.clip(np.searchsorted(grid, query, side="right") - 1, 0, len(grid) - 2)
    theta = np.clip((query - grid[j]) / (grid[j + 1] - grid[j]), 0, 1)
    vals = np.column_stack((1 - theta, theta))
    left, right = query < grid[0], query > grid[-1]
    if kind in ("velocity", "primitive"):
        vals[left] *= np.exp(query[left, None] - grid[0])
    moment = np.zeros(len(query))
    if kind == "velocity":
        decay = np.exp((grid[-1] - query[right]) / 2)
        vals[right] *= decay[:, None]
        moment[right] = decay - 1
    columns = np.column_stack((j, j + 1))
    mat = csr_matrix(
        (vals.ravel(), columns.ravel(), 2 * np.arange(len(query) + 1)),
        shape=(len(query), len(grid)),
    )
    return mat, moment


def regularized_rows(edges, points, amplitudes):
    z = edges[None, :] - points[:, None]
    p = primitive(z) - 2 * z / np.pi
    outer = z > 6
    t = np.exp(-2 * z[outer])
    p[outer] = (2 - t / 3 - t**2 / 10 - t**3 / 21) / np.pi
    return np.diff(p, axis=1) * amplitudes


def linear_rows(edges, points, start, stop, amplitudes):
    """Mass and first moment of the regularized kernel on each nodal hat.

    If z=s−x, P' is the positive velocity kernel, and P_reg=P−2z/pi,
    Q_reg'=P_reg. Integrating P by parts gives a dilogarithm; invert
    its argument on the positive ray to keep the evaluation real.
    """
    left, right = max(0, start - 1), min(len(edges), stop + 1)
    e = edges[left:right]
    z = e[None, :] - points[:, None]
    base = primitive(z)
    dilog = spence(-np.expm1(-2 * np.abs(z)))
    q = np.where(
        z <= 0, base - dilog / (2 * np.pi) - z * z / np.pi, base - np.pi / 6 + dilog / (2 * np.pi)
    )
    preg = base - 2 * z / np.pi
    avg = np.diff(q, axis=1) / np.diff(e)
    hats = np.zeros_like(z)
    hats[:, :-1] += avg - preg[:, :-1]
    hats[:, 1:] += preg[:, 1:] - avg
    return hats[:, start - left : stop - left] * amplitudes


def prefix_area(grid, integrand, linear):
    if linear:
        areas = grid.step[:, None] * (integrand[:-1] + integrand[1:]) / 2
    else:
        areas = grid.step[:, None] * integrand
    prefix = np.vstack((np.zeros((1, integrand.shape[1])), np.cumsum(areas, axis=0)))
    at_nodes = prefix if linear else (prefix[:-1] + prefix[1:]) / 2
    return prefix, at_nodes


def assembly(grid, xs, knots, power, linear, signed_candidate=None, factor_callback=None):
    x, w, step, d = grid.mid, 1 + np.maximum(0, grid.mid), grid.step, grid.d
    n = len(x)
    rate = grid.rate
    den = grid.rho * w
    weights = (np.r_[0, step] + np.r_[step, 0]) / 2 if linear else step
    moment = 2 / np.pi * weights * den
    interp, period = interpolate(xs, x, "velocity")
    htrace, _ = interpolate(grid.edges, knots, "integral")
    prim, _ = interpolate(knots, x, "primitive")
    # J reconstructs each column in the same weighted log-density coordinates.
    sub = np.column_stack((period, interp.toarray()))
    local = sub.copy()
    local[:, 0] += 2 * (d - rate / 2) / rate
    local /= d[:, None]
    integ = rate * sub
    integ[:, 0] += 2 * (d - rate / 2)
    if linear:
        _, integrated = prefix_area(grid, integ / d[:, None] ** 2, True)
        lift = np.column_stack((local + integrated, prim.toarray())) / w[:, None]
        del integrated
    else:
        integ *= (step / d**2)[:, None]
        lift = (
            np.column_stack((local + np.cumsum(integ, axis=0) - integ / 2, prim.toarray()))
            / w[:, None]
        )
    del sub, local, integ
    rank = lift.shape[1]
    measurement = np.empty((rank, n))
    measurement[0] = moment
    rmat = np.empty((n, n))
    # R is assembled directly through the discarded velocity. This avoids
    # the cancellation in subtracting two separately large feedback maps.
    for j in range(0, n, 64):
        stop = min(j + 64, n)
        ed = grid.edges[j : stop + 1]
        m = moment[j:stop]
        amp = den[j:stop]
        if linear:
            node_vel = linear_rows(grid.edges, xs, j, stop, amp)
            full_vel = linear_rows(grid.edges, x, j, stop, amp)
        else:
            node_vel = regularized_rows(ed, xs, amp)
            full_vel = regularized_rows(ed, x, amp)
        measurement[1 : 1 + len(xs), j:stop] = node_vel
        delta = full_vel - interp @ node_vel - period[:, None] * m
        if linear:
            prefix, at_nodes = prefix_area(grid, rate * delta / d[:, None] ** 2, True)
        else:
            area = (rate * step / d**2)[:, None] * delta
            prefix = np.vstack((np.zeros((1, stop - j)), np.cumsum(area, axis=0)))
            at_nodes = (prefix[1:] + prefix[:-1]) / 2
        node_prim = htrace @ prefix
        measurement[1 + len(xs) :, j:stop] = node_prim
        rmat[:, j:stop] = (delta / d[:, None] + at_nodes - prim @ node_prim) / w[:, None]
    iterated = lift.copy()
    for _ in range(power):
        iterated = lift + rmat @ iterated
    matrix = np.eye(rank) - measurement @ iterated
    report = dict(
        cells=len(grid.edges) - 1,
        input_coordinates=n,
        rank=rank,
        omitted_norm_observed=float(np.linalg.norm(rmat, np.inf)),
        lift_norm_observed=float(np.linalg.norm(lift, np.inf)),
        extraction_norm_observed=float(np.linalg.norm(measurement, np.inf)),
        iterated_lift_norm_observed=float(np.linalg.norm(iterated, np.inf)),
    )

    if signed_candidate is not None:
        with ctx.workprec(160):
            report["signed_original_coordinates"] = signed_norms(
                rmat, measurement, iterated, signed_candidate, report, power, x
            )
    if factor_callback is not None:
        factor_callback(rmat, measurement, lift, iterated, grid)
    return matrix, report


def signed_norms(rem, e, u, c, report, power, nodes):
    """Norm of finite (I+Q J C E) Q, retaining the signed rows before summing."""
    n, rank = u.shape
    dim = max(n, rank)
    g = 16 * dim * arb(2) ** -53
    tau = 32 * dim**2 * arb(2) ** -1022

    def norm(a):
        return ((arb(float(np.linalg.norm(a, np.inf))) + tau) / (1 - g)).upper()

    rmax = norm(rem)
    if not rmax < 1:
        raise ArithmeticError("actual stored dyadic remainder norm must be below one")
    emax, umax, cmax = norm(e), norm(u), norm(c)
    uerr = neumann_roundoff(report, power, iterate_only=True)
    uc = u @ c
    egain = np.abs(e).sum(axis=1)
    diagonal = float(np.max(np.abs(uc) @ egain))
    ce = (uerr * cmax + g * umax * cmax + tau).upper()
    # Bound the loss from estimating each E row separately, using the
    # actual row l1 norms of this finite source rule before rounding.
    diagonal_err = (ce * emax + 4 * g * (1 + umax * cmax * emax) + tau).upper()
    w = np.eye(n) + uc @ e
    werror = (ce * emax + g * (1 + 2 * norm(uc) * emax) + tau).upper()
    wmax = norm(w)
    x = w
    err = werror
    steps = min(3, power)
    for _ in range(steps):
        xnorm = norm(x)
        x = w + x @ rem
        err = (werror + err * rmax + g * (1 + wmax + 2 * xnorm * rmax) + tau).upper()
    if steps < power:
        err += (wmax + werror) * rmax ** (steps + 1) / (1 - rmax)
    value = arb(float(np.linalg.norm(x, np.inf)))
    # Include both the last node at/below the physical cutoff and its
    # immediate left neighbor. Endpoints are monotone in physical order.
    first_tail = max(0, int(np.searchsorted(nodes, 17 * np.log(2), side="right")) - 2)
    x = x.copy()
    x.flat[:: n + 1] -= 1
    sub_error = err + g * (1 + value) + tau
    raw_tail = np.abs(x[:, first_tail:]).sum(axis=1)
    tail_upper = (arb(float(max(raw_tail))) + tau) / (1 - g) + sub_error
    full_upper = norm(x) + sub_error
    return dict(
        diagonal_row_bound_lower=(arb(diagonal) - diagonal_err).lower(),
        diagonal_row_bound_upper=(arb(diagonal) + diagonal_err).upper(),
        signed_preconditioner_norm_lower=(value * (1 - g) - tau - err).lower(),
        signed_preconditioner_norm_upper=((value + tau) / (1 - g) + err).upper(),
        preconditioner_minus_identity_norm_upper=full_upper.upper(),
        tail_columns_preconditioner_minus_identity_norm_upper=tail_upper.upper(),
        first_tail_input=first_tail,
        first_tail_log_node=float(nodes[first_tail]),
        previous_to_threshold_nodes=2,
        candidate_sha256=hashlib.sha256(c.astype("<f8", copy=False).tobytes()).hexdigest(),
    )


def neumann_roundoff(report, power, iterate_only=False):
    """Enclose the floating power recurrence for stored dyadic E, D, J matrices.

    The n-by-r iterates are J + D X. Treat the input factors as exactly their
    stored values; consistency of the underlying product quadrature is separate.
    """
    n = max(report.get("input_coordinates", report["cells"]), report["rank"])
    if power < 0 or n >= 65536:
        raise ValueError("unsupported dense product dimension or power")
    g = 16 * n * arb(2) ** -53
    tau = 16 * n * n * arb(2) ** -1022

    def norm(key):
        return (arb(report[key]) + tau) / (1 - g)

    d = norm("omitted_norm_observed")
    j = norm("lift_norm_observed")
    e = norm("extraction_norm_observed")
    if not (d < arb(10) and j < 1e12 and e < 1e12):
        raise ArithmeticError("nonfinite or excessive stored factor norm")
    exact = j
    err = arb(0)
    for _ in range(power):
        # Dot-product error, elementwise addition and possible underflow,
        # followed by transporting the preceding error through D.
        err = (d * err + g * (1 + j + 2 * d * (exact + err)) + tau).upper()
        exact = (j + d * exact).upper()
    if iterate_only:
        return err.upper()
    return (e * err + g * (1 + 2 * e * (exact + err)) + tau).upper()


def scaled_defect(c, a, residual, allowance, tiny, cmax):
    """Componentwise roundoff before weighting an exact I-C A product."""
    n = len(a)
    positive = np.abs(residual)
    w = np.ones(n)
    best = w.copy()
    bestval = np.inf
    for _ in range(140):
        y = positive @ w
        val = np.max(y / w)
        if val < bestval:
            bestval = val
            best = w.copy()
        scale = float(np.max(y))
        if scale == 0:
            break
        # Damping handles an imprimitive pattern. Keep every coordinate >0.
        w = 0.2 * w + 0.8 * np.maximum(y / scale, 2**-28)
        w /= np.max(w)
    w = best
    weighted = positive @ w
    magnitudes = np.abs(c) @ (np.abs(a) @ w)
    crows = np.abs(c).sum(axis=1)
    tau = 16 * n * n * tiny * (1 + cmax)
    lo = arb(1) - allowance
    worst = arb(0)
    cinv = arb(0)
    for wi, yi, ai, ci in zip(w, weighted, magnitudes, crows, strict=True):
        wi = arb(float(wi))
        # Each nonnegative dot uses at most n binary64 products/additions.
        # Summing entrywise roundoff in C A against w introduces at most
        # gamma*(|C| |A| w + w) plus the accumulated underflow allowance.
        roundoff = allowance * (wi + (arb(float(ai)) + tau) / lo**2) + tau
        row = ((arb(float(yi)) + tau) / lo + roundoff) / wi
        worst = max(worst, row.upper())
        cinv = max(cinv, ((arb(float(ci)) + tau) / lo / wi).upper())
    report = dict(
        weighted_defect_upper=worst,
        weight_min=float(min(w)),
        weight_max=float(max(w)),
        weighted_proposal_norm_upper=cinv,
        weight_sha256=hashlib.sha256(w.astype("<f8", copy=False).tobytes()).hexdigest(),
    )
    if worst < 1:
        report["unscaled_admissible_error_lower"] = (
            (1 - worst) / (cinv * arb(float(max(w))))
        ).lower()
    return report


def powered_defect(residual, initial_error, allowance, tiny):
    """Check exact powers through signed squaring with infinity-norm error bounds."""
    size = len(residual)
    x = residual
    error = initial_error
    records = []
    tau = 16 * size * size * tiny
    for k in (2, 4, 8, 16):
        norm = (arb(float(np.linalg.norm(x, np.inf))) + tau) / (1 - allowance)
        if not norm < 1e30:
            break
        error = (error * (2 * norm + error) + allowance * (1 + norm**2) + tau).upper()
        if not error < 1:  # The propagated rounding uncertainty alone exceeds the target.
            break
        x = x @ x
        bounded = ((arb(float(np.linalg.norm(x, np.inf))) + tau) / (1 - allowance) + error).upper()
        records.append(
            dict(power=k, defect_power_norm_upper=bounded, propagation_error_upper=error)
        )
        if bounded < 1:
            break
    return records


def check_product(c, a):
    """Enclose ||I-C A|| for exact stored dyadic matrices."""
    n = len(a)
    if a.shape != (n, n) or c.shape != a.shape or not 0 < n < 65536:
        raise ValueError("expected finite conforming matrices")
    cn = float(np.linalg.norm(c, np.inf))
    an = float(np.linalg.norm(a, np.inf))
    if not max(cn, an) < 1e12:
        raise ArithmeticError("matrix values exceed roundoff model")
    residual = np.eye(n) - c @ a
    observed = float(np.linalg.norm(residual, np.inf))
    if not np.isfinite(observed):
        raise ArithmeticError("nonfinite inverse-defect estimate")
    u = arb(2) ** -53
    allowance = 16 * n * u
    tiny = arb(2) ** -1022

    def upper(y):
        return ((arb(y) + 4 * n * n * tiny) / (1 - allowance)).upper()

    cmax, amax = upper(cn), upper(an)
    # Includes row sums, dot products, final subtraction and flush-to-zero.
    margin = (allowance + 16 * n * n * tiny) * (1 + amax) * (1 + cmax)
    z = (upper(observed) + margin).upper()
    report = dict(
        quadrature_matrix_sha256=hashlib.sha256(a.astype("<f8", copy=False).tobytes()).hexdigest(),
        dyadic_product_roundoff_upper=margin.upper(),
        dyadic_inverse_defect_upper=z,
        dyadic_inverse_defect_lower=(arb(observed) * (1 - allowance) - margin - 4 * n * n * tiny)
        .max(0)
        .lower(),
        proposal_norm_upper=cmax,
    )
    if not z < 1 or observed > 1e-5:
        report["positive_diagonal_check"] = scaled_defect(c, a, residual, allowance, tiny, cmax)
        report["signed_power_checks"] = powered_defect(residual, margin, allowance, tiny)
    if z < 1:
        report["admissible_consistency_error_lower"] = ((1 - z) / cmax).lower()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--power", type=int, default=4)
    p.add_argument("--coarsen", type=int, nargs="+", default=[2, 1])
    p.add_argument("--aligned-refinements", type=int, nargs="+")
    p.add_argument("--linear", action="store_true")
    p.add_argument("--save-matrices", type=Path)
    p.add_argument("--signed-candidate", type=Path)
    args = p.parse_args()
    candidate = np.load(args.signed_candidate) if args.signed_candidate else None
    if args.save_matrices:
        args.save_matrices.mkdir(parents=True, exist_ok=True)
    if args.linear and not args.aligned_refinements:
        raise ValueError("affine product integration needs an aligned source grid")
    if args.power < 0 or min(args.aligned_refinements or args.coarsen) < 1:
        raise ValueError("nonnegative power and positive coarsening required")
    raw = (DATA / "ccf2_polished_modes.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rec = json.loads((DATA / "ccf2_flux_reduction.json").read_bytes())
    charts = json.loads((DATA / "ccf2_inverse_projection.json").read_bytes())
    if digest != rec["fixture_sha256"] or digest != charts["fixture_sha256"]:
        raise ValueError("profile and projection records disagree")
    chosen = charts["profiles"][0]
    xs = chart_points(rec["log_uniform_slabs"], chosen["velocity_intervals_per_slab"])
    knots = chart_points(rec["log_uniform_slabs"], chosen["primitive_intervals_per_slab"])
    records = []
    c = None
    model = json.loads(raw)["profile"]
    origin = origin_model(model) if args.aligned_refinements else None
    counts = [
        max(v, h)
        for v, h in zip(
            chosen["velocity_intervals_per_slab"],
            chosen["primitive_intervals_per_slab"],
            strict=True,
        )
    ]
    for stride in args.aligned_refinements or args.coarsen:
        if args.aligned_refinements:
            grid = aligned_grid(
                model, rec["log_uniform_slabs"], counts, stride, origin, args.linear
            )
        else:
            gridrec = {
                **rec,
                "log_uniform_slabs": [
                    (a, b, max(1, (n + stride - 1) // stride))
                    for a, b, n in rec["log_uniform_slabs"]
                ],
            }
            grid = Matching(model, gridrec, 1, 24)
        s, report = assembly(grid, xs, knots, args.power, args.linear, candidate)
        if args.save_matrices:
            np.save(args.save_matrices / f"matrix-{stride}.npy", s)
        if c is None:
            c = solve(s, np.eye(len(s)))
        if args.save_matrices:
            np.save(args.save_matrices / "candidate.npy", c)
        with ctx.workprec(160):
            report.update(check_product(c, s))
            ae = neumann_roundoff(report, args.power)
            report["dyadic_power_assembly_error_upper"] = ae
            report["dyadic_factor_inverse_defect_upper"] = (
                report["dyadic_inverse_defect_upper"] + ae * report["proposal_norm_upper"]
            ).upper()
            if candidate is not None:
                if not np.array_equal(c, candidate):
                    raise ValueError(
                        "signed factors and Schur inverse refer to different candidates"
                    )
                n = report["input_coordinates"]
                g = 16 * max(n, report["rank"]) * arb(2) ** -53
                tau = 32 * max(n, report["rank"]) ** 2 * arb(2) ** -1022

                keys = (
                    "omitted_norm_observed",
                    "extraction_norm_observed",
                    "iterated_lift_norm_observed",
                )
                dmax, emax, umax = ((arb(report[key]) + tau) / (1 - g) for key in keys)
                umax += neumann_roundoff(report, args.power, iterate_only=True)
                cmax = report["proposal_norm_upper"]
                report["original_state_finite_defect_upper"] = (
                    umax * report["dyadic_factor_inverse_defect_upper"] * emax
                    + (1 + umax * cmax * emax) * dmax ** (args.power + 1)
                ).upper()
        report["aligned_refinement" if args.aligned_refinements else "coarsening"] = stride
        records.append(report)
    result = dict(
        fixture_sha256=digest,
        scope="dyadic quadrature matrices",
        schur_power=args.power,
        source_basis="piecewise linear" if args.linear else "piecewise constant",
        proposal_sha256=hashlib.sha256(c.astype("<f8", copy=False).tobytes()).hexdigest(),
        continuum_schur_inverse_verified=False,
        checks=records,
    )
    print(json.dumps(result, indent=2, default=lambda x: x.str(21)))


if __name__ == "__main__":
    main()
