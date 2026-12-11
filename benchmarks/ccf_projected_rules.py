# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Compress the adaptive CCF product-integration matrix before the source-cell expansion.

Each elementary midpoint rule is represented by opposite charges on its two
faces. Each retained panel accumulates both boundary velocities and its
local Simpson integral. Distant source/target panels interpolate the kernel
primitive, and the near diagonal uses the uncompressed subgrid. Equal panel
sizes and offsets share the same kernel table. Use --verify to enclose model
sampling, kernel and interpolation errors, matrix arithmetic, and the
preconditioned transfer to the ideal real-arithmetic high-refinement rule.
"""

import argparse
import json

import numpy as np
from ccf_output_inverse import (
    SUBDIVISIONS,
    exact_norm,
    exact_product,
    nodes,
    proposal_digest,
    reg_primitive,
    row_norm,
    weight,
)
from ccf_schur_profile import FIXTURE, normalized_model
from scipy.linalg import solve
from scipy.sparse import csr_matrix


def compressed_roundoff(refinement, fields, cardinals, kernel):
    """Infinity error between the compressed matrix and the ideal high-r rule.

    Each dot product is a conventional binary64 sum, bounded by γ_n times
    the sum of the absolute products. Bounds for independent panel outputs
    use the sum of their Simpson weights before prefix summation.
    """
    from flint import arb

    u = arb(2) ** -53

    def gamma(n):
        return (n * u) / (1 - n * u)

    if refinement > 256 or refinement < 1:
        raise ValueError("the operation counts cover refinements from one to 256")
    # The column at either cutoff can aggregate up to 128 exterior panels
    # plus an adjacent interior panel; zero-weight duplicate columns on the
    # left can occur twice. This also bounds the final moment bincount.
    n = len(nodes(SUBDIVISIONS))
    support = 2 * 128 + 2
    widths = len(set(SUBDIVISIONS) | {4})
    # Per coefficient path there are two cardinal projections, the kernel
    # and target dots (each length <=max(25,2r+1)), sparse summation of
    # repeated source coordinates, and additions over sides and widths.
    contractions = 4 * max(25, 2 * refinement + 1) + support + 2 * widths + 12
    leb = max(
        arb(x["sampled_lebesgue_constant_upper"]) + arb(x["cardinal_l1_evaluation_error_upper"])
        for x in cardinals.reports.values()
    ).upper()
    amplitude = fields["input_density_max"] + fields["input_density_error"]
    m = 2 * 112 * amplitude / arb.pi() + fields["signed_moment_error"]
    signal = (
        2 * 113 * amplitude / arb.pi()
        + 64 * fields["charge_formation_error"]
        + fields["signed_moment_error"]
    )
    charge = fields["source_charge_total_variation"]
    a = fields["endpoint_reciprocal_drift_max"]
    sr = fields["outer_source_coefficient_mass"]
    sm = fields["outer_moment_coefficient_mass"]
    # On [-80,96] the real primitive has magnitude <64, including its
    # affine part. Remote negative panels are calculated from stored m.
    row_scale = 64 * max(1, leb) ** 2 * charge + m
    dots = gamma(contractions) * row_scale
    kernel_error = arb(cardinals.kernel_error(refinement, kernel)) * charge
    per_target = dots + kernel_error
    moment_roundoff = gamma(support) * m
    interior = (2 * a + sr) * per_target + (2 * a + sm) * moment_roundoff
    # Bound rounding of local moment addition, anchored cumsum subtraction,
    # boundary differences, division by w>=1, addition of the identity
    # and the slope output. The two prefix sums introduce at most twice
    # γ_n times the unsigned mass of all local scalar integral rows.
    boundary_scale = 2 * (a + 1) * (signal + m + per_target + moment_roundoff + 1)
    integral_scale = sr * (signal + per_target + 1) + sm * (m + moment_roundoff + 1)
    final = 4 * gamma(n + 16) * (1 + boundary_scale + integral_scale)
    # The supported dimensions have fewer than 10^20 elementary operations,
    # and total intermediate absolute amplification is below 10^30.
    if not row_scale < arb("1e15") or not final < 1:
        raise ArithmeticError("compressed arithmetic envelope exceeds its stated scale")
    total = fields["matrix_model_and_weight_error_upper"] + interior + final + arb("1e-250")
    return {
        "contraction_roundoff_per_unit_target": dots.upper(),
        "primitive_and_tensor_error_per_unit_target": kernel_error.upper(),
        "prefix_and_final_roundoff": final.upper(),
        "ideal_reference_matrix_error_upper": total.upper(),
    }


def interpolation(x, degree):
    # Dyadic rounding retains the ability to verify these fixed bases in rational arithmetic.
    grid = np.rint(2**23 * (1 - np.cos(np.arange(degree + 1) * np.pi / degree))) / 2**24
    distance = grid[:, None] - grid[None, :]
    np.fill_diagonal(distance, 1)
    bary = 1 / np.prod(distance, axis=1)
    d = x[:, None] - grid
    hit = d == 0
    d[hit] = 1
    weights = bary / d
    weights /= np.sum(weights, axis=1)[:, None]
    weights[hit.any(axis=1)] = hit[hit.any(axis=1)]
    return grid, weights


def basis(data, refinement, field_audit=None):
    evaluate, rate, _ = normalized_model(data)
    rate = float(rate)
    g = nodes(SUBDIVISIONS)
    src = np.r_[np.arange(-48.0, -32.0, 0.25), g, np.arange(32.25, 64.01, 0.25)]
    sr = np.diff(src)
    x = (np.arange(refinement) + 0.5) / refinement
    sx = src[:-1, None] + sr[:, None] * x
    field = np.asarray(evaluate(0.5 * np.exp(sx))[0], dtype=float) * weight(sx)
    nearest = np.clip(np.searchsorted(g, src[:-1], side="right") - 1, 0, len(g) - 2)
    ids = np.c_[nearest, nearest + 1]
    values = np.empty((*sx.shape, 2))
    values[:, :, 0] = field * (1 - x)
    values[:, :, 1] = field * x
    left = src[1:] <= g[0]
    right = src[:-1] >= g[-1]
    ids[left] = 0
    ids[right] = [len(g) - 1, len(g)]
    values[left, :, 0] = field[left] * weight(g[0]) / weight(sx[left])
    values[left, :, 1] = 0
    values[right, :, 0] = field[right] * weight(g[-1]) / weight(sx[right])
    values[right, :, 1] = field[right] * (sx[right] - g[-1]) / weight(sx[right])
    charges = np.zeros((len(sr), refinement + 1, 2))
    charges[:, 1:] += values
    charges[:, :-1] -= values
    m = -2 / np.pi * sr[:, None] * np.mean(values, axis=1)
    tx = g[:-1, None] + np.diff(g)[:, None] * np.arange(2 * refinement + 1) / (2 * refinement)
    y = 0.5 * np.exp(tx)
    d = 1 + rate - np.asarray(evaluate(y)[3] / y, dtype=float)
    sw = np.full(2 * refinement + 1, 2.0)
    sw[1::2] = 4
    sw[[0, -1]] = 1
    base = sw * np.diff(g)[:, None] / (6 * refinement)
    targets = np.zeros((*tx.shape, 3))
    targets[:, 0, 0] = 1
    targets[:, -1, 1] = 1
    targets[:, :, 2] = base * rate / d**2
    moment = 1 + rate / 2
    m_integrated = np.sum(base * (-2 * (moment - 1 - d)) / d**2, axis=1)
    if field_audit is not None:
        field_audit(data, refinement, g, src, values, charges, m, targets, d, m_integrated, rate)
    return g, src, charges, m, ids, targets, np.r_[d[:, 0], d[-1, -1]], m_integrated, rate


def projected_matrix(
    data,
    refinement,
    *,
    kernel_evaluator=reg_primitive,
    interpolation_evaluator=interpolation,
    field_audit=None,
):
    g, src, charges, m, ids, targets, d, mi, rate = basis(data, refinement, field_audit)
    n = len(g)
    source_h = np.diff(src)
    target_h = np.diff(g)
    answer = np.zeros((n - 1, 3, n + 1))
    # Three interpolation orders depending on separation measured in panel widths.
    # For separation >=H, 5H, 30H, a univariate Bernstein ellipse with respective
    # radius 5, 16, 64 remains in the same open half-plane as the kernel argument.
    # The nonaffine primitive has modulus <1 there by its geometric series.
    projections = {}
    for order in (10, 16, 24):
        basex, source_l = interpolation_evaluator(np.arange(refinement + 1) / refinement, order)
        _, target_l = interpolation_evaluator(
            np.arange(2 * refinement + 1) / (2 * refinement), order
        )
        projections[order] = (
            basex,
            np.einsum("pl,spb->slb", source_l, charges, optimize=True),
            np.einsum("pl,tpc->tlc", target_l, targets, optimize=True),
        )
    for ht in np.unique(target_h):
        ti = np.where(target_h == ht)[0]
        starts_t = g[ti]
        tw = np.sum(targets[ti], axis=1)
        for hs in np.unique(source_h):
            sj = np.where(source_h == hs)[0]
            offsets = src[sj][None, :] - starts_t[:, None]
            gap = np.maximum(offsets - ht, -offsets - hs)
            vals = np.zeros((len(ti), len(sj), 3, 2))
            # Drop only the exponentially small remainder beyond distance 20.
            # Charges sum to zero. On the negative half-axis the affine primitive
            # contributes exactly -m to each boundary row.
            remote = gap >= 20
            rr, cc = np.where(remote & (offsets < 0))
            vals[rr, cc] = tw[rr, :, None] * (-m[sj[cc], None, :])
            hmax = max(hs, ht)
            order_map = np.select(
                [gap < hmax, gap < 5 * hmax, gap < 30 * hmax], [0, 24, 16], default=10
            )
            for degree in (0, 10, 16, 24):
                rr, cc = np.where(~remote & (order_map == degree))
                if not len(rr):
                    continue
                delta = offsets[rr, cc]
                sorting = np.argsort(delta)
                rr, cc, delta = rr[sorting], cc[sorting], delta[sorting]
                split = np.r_[0, np.flatnonzero(np.diff(delta)) + 1, len(delta)]
                if degree:
                    sx, sm, tm = projections[degree]
                    tx = sx
                else:
                    sx = np.arange(refinement + 1) / refinement
                    tx = np.arange(2 * refinement + 1) / (2 * refinement)
                    sm, tm = charges, targets
                # All the pairs at a fixed dyadic offset share one primitive table.
                differences = hs * sx[None, :] - ht * tx[:, None]
                for begin, end in zip(split[:-1], split[1:], strict=True):
                    rows, cols = rr[begin:end], cc[begin:end]
                    kernel = kernel_evaluator(delta[begin] + differences)
                    mass = sm[sj[cols]].transpose(1, 0, 2).reshape(len(sx), -1)
                    response = (kernel @ mass).reshape(len(tx), len(rows), 2).transpose(1, 0, 2)
                    vals[rows, cols] = np.einsum("bmc,bmk->bck", tm[ti[rows]], response)
            for side in range(2):
                proj = csr_matrix(
                    (np.ones(len(sj)), (np.arange(len(sj)), ids[sj, side])), shape=(len(sj), n + 1)
                )
                packed = vals[:, :, :, side].transpose(0, 2, 1).reshape(-1, len(sj))
                answer[ti] += np.asarray((proj.T @ packed.T).T).reshape(len(ti), 3, n + 1)
    moment = np.bincount(ids.ravel(), weights=m.ravel(), minlength=n + 1)
    r = np.vstack([answer[:, 0, :], answer[-1, 1, :]])
    zero = np.where(g == 0)[0][0]
    bound = (r - moment) / d[:, None]
    integrals = answer[:, 2, :] + mi[:, None] * moment
    integrals = np.vstack([np.zeros(n + 1), np.cumsum(integrals, axis=0)])
    op = (bound - bound[zero] + integrals - integrals[zero]) / weight(g)[:, None]
    retained = np.r_[g != 0, True]
    op = np.vstack([op, 2 * moment / (1 + rate) ** 2])[retained][:, retained]
    return np.eye(len(op)) - op


def base_proposal(data):
    from ccf_output_inverse import kernel_cells

    _, _, h, p = kernel_cells(data, 2)
    base = np.eye(len(h)) - (p.T @ h.T).T
    c = np.rint(solve(base, np.eye(len(base))) * 2**24).astype(np.int64)
    return base, c


def reference_report(data, refinement, base, c, verify):
    from fractions import Fraction

    cn = exact_norm(c) / 2**24
    audit_report = {}
    if verify:
        from ccf_compressed_kernel import CertifiedInterpolation, CertifiedKernel
        from ccf_projected_fields import audit
        from flint import ctx

        with ctx.workprec(128):
            kernel, cardinals = CertifiedKernel(), CertifiedInterpolation()
            field_report = {}

            def save_fields(*xs, report=field_report):
                report.update(audit(*xs))

            actual = projected_matrix(
                data,
                refinement,
                kernel_evaluator=kernel,
                interpolation_evaluator=cardinals,
                field_audit=save_fields,
            )
            audit_report = compressed_roundoff(refinement, field_report, cardinals, kernel)
            audit_report = {
                key: float(np.nextafter(float(val), np.inf)) for key, val in audit_report.items()
            }
    else:
        actual = projected_matrix(data, refinement)
    diff = actual - base
    scale = 2**36
    increment = exact_norm(exact_product(c, np.rint(diff * scale).astype(np.int64))) / (
        2**24 * scale
    )
    # Cover rounding of actual-base as well as conversion to the integer
    # grid. The row-sum bound is inflated for summation of nonnegative terms.
    subtraction = (
        (row_norm(actual) + row_norm(base)) * (1 + 2 * len(base) * np.finfo(float).eps) * 2**-51
    )
    upper = np.nextafter(increment + cn * (len(base) / (2 * scale) + subtraction), np.inf)
    if verify:
        total = Fraction(float(upper)) + Fraction(exact_norm(c), 2**24) * Fraction(
            audit_report["ideal_reference_matrix_error_upper"]
        )
        audit_report["dyadic_preconditioned_ideal_reference_difference_upper"] = float(
            np.nextafter(float(total), np.inf)
        )
    if verify:
        ag = np.rint(base * 2**24).astype(np.int64)
        max_product = exact_norm(c) * max(abs(int(ag.min())), abs(int(ag.max()))) + 2**48
        if max_product > np.iinfo(np.int64).max:
            raise OverflowError("integer residual may overflow")
        residual = -exact_product(c, ag)
        residual.flat[:: len(base) + 1] += 2**48
        z = Fraction(exact_norm(residual), 2**48) + Fraction(exact_norm(c) * len(base), 2**49)
        audit_report["dyadic_preconditioned_ideal_reference_defect_upper"] = float(
            np.nextafter(float(z + total), np.inf)
        )
    return {
        "refinement": refinement,
        "dyadic_proposal_sha256": proposal_digest(c),
        "dyadic_proposal_norm_upper": float(np.nextafter(cn, np.inf)),
        "binary64_matrix_difference": row_norm(diff),
        "dyadic_preconditioned_binary64_difference_upper": upper,
        **audit_report,
    }


def verified_reference(data, refinement):
    """Certify I−C₂ A_ref in the retained chart, including the gauge and terminal slope."""
    base, c = base_proposal(data)
    return reference_report(data, refinement, base, c, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinements", type=int, nargs="+", default=[2, 32])
    parser.add_argument(
        "--verify", action="store_true", help="enclose kernel, fields and matrix assembly"
    )
    args = parser.parse_args()
    data = json.loads(FIXTURE.read_text())
    base, c = base_proposal(data)
    for r in args.refinements:
        print(json.dumps(reference_report(data, r, base, c, args.verify)), flush=True)


if __name__ == "__main__":
    main()
