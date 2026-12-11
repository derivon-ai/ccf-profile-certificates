# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Verify the action of the refinement-two inverse on a finer CCF Simpson rule.

The dyadic primitive table encloses each signed kernel integral. Projecting
each instantaneous velocity onto the retained hats bounds the whole Simpson
path with O(retained dimension) integration state. The normalized hats have
their exact cell averages in every interior cell; boundary cells enclose
both exact averages and midpoint samples of the raw extrapolations.
"""

import argparse
import hashlib
import json
from fractions import Fraction

import numpy as np
from ccf_output_inverse import (
    SUBDIVISIONS,
    exact_norm,
    exact_product,
    kernel_cells,
    outward,
    simpson_nodes,
)
from ccf_output_roundoff import (
    FIXTURE,
    box,
    ideal_coefficients,
    interpolation_entries,
    kernel_table,
    row_error,
)
from flint import arb, ctx
from omnibias.core.verified.interval_array import IntervalArray
from scipy.linalg import solve


def grouped_sum(terms, groups, size, max_depth):
    """Enclose sums in each bin, including rounding in the computed absolute sums."""
    low = np.bincount(groups, weights=terms.lo, minlength=size)
    high = np.bincount(groups, weights=terms.hi, minlength=size)
    absolute = np.bincount(groups, weights=terms.mag, minlength=size)
    # A bin with at most n items incurs at most γ_n Σ|x| plus underflow.
    # The factor four covers γ_n, the relative error of the absolute bin
    # sum, and inflation arithmetic, for n*eps < 1/10.
    eps = np.finfo(float).eps
    if max_depth * eps >= 0.1:
        raise OverflowError("bin too deep for the summation bound")
    inflation = 4 * max_depth * eps * absolute + 4 * max_depth * np.finfo(float).tiny
    return IntervalArray(
        np.nextafter(low - inflation, -np.inf), np.nextafter(high + inflation, np.inf)
    )


def projected_rows(data, refinement, grid):
    q = simpson_nodes(refinement)
    edges = np.r_[
        np.arange(-48.0, -32.0, 0.25 / refinement),
        q[::2],
        np.arange(32 + 0.25 / refinement, 64.001, 0.25 / refinement),
    ]
    mid = (edges[:-1] + edges[1:]) / 2
    source, scalars, slope = ideal_coefficients(data, q, mid)
    table, et, qt = kernel_table(edges, q, 2 * max(SUBDIVISIONS) * refinement)
    rows, cols, weights = interpolation_entries(grid, mid, averaging_edges=edges)
    amplitude = IntervalArray(source.lo[rows], source.hi[rows]) * weights
    depth = int(np.bincount(cols).max())

    def project(boxes):
        terms = amplitude * IntervalArray(boxes.lo[rows], boxes.hi[rows])
        return grouped_sum(terms, cols, len(grid), depth)

    moments = project(IntervalArray.point(np.diff(edges)) * IntervalArray(*box(-2 / arb.pi())))

    def field(i):
        indices = et - qt[i]
        delta = IntervalArray(
            np.nextafter(table.lo[indices[1:]] - table.hi[indices[:-1]], -np.inf),
            np.nextafter(table.hi[indices[1:]] - table.lo[indices[:-1]], np.inf),
        )
        r = project(delta)
        reciprocal, curvature, m_coefficient, _ = scalars[i]
        return (r - moments) * reciprocal, r * curvature + moments * m_coefficient

    gauge = int(np.flatnonzero(q == 0)[0])
    selected = {np.searchsorted(q, x): i for i, x in enumerate(grid[grid != 0])}
    base, initial = field(gauge)
    for direction, stop in ((1, len(q)), (-1, -1)):
        prior = initial
        integral = IntervalArray.point(np.zeros(len(grid)))
        for i in range(gauge + 2 * direction, stop, 2 * direction):
            _, inner = field(i - direction)
            boundary, rhs = field(i)
            step = IntervalArray.point(q[i] - q[i - 2 * direction]) / 6
            integral += step * (prior + 4 * inner + rhs)
            prior = rhs
            if i in selected:
                yield selected[i], (boundary - base + integral) * scalars[i][-1]
    yield len(grid) - 1, moments * slope


def certify(data, refinement):
    if refinement < 1 or refinement & (refinement - 1):
        raise ValueError("positive dyadic refinement required")
    grid, _, h, p = kernel_cells(data, 2)
    base = np.eye(len(grid)) - (p.T @ h.T).T
    del h, p
    c_scale, a_scale, diff_scale = 2**24, 2**28, 2**36
    proposal = np.rint(solve(base, np.eye(len(base))) * c_scale)
    if not np.isfinite(proposal).all() or np.max(np.abs(proposal)) >= 2**52:
        raise OverflowError("unrepresentable inverse proposal")
    c = proposal.astype(np.int64)
    cn = Fraction(exact_norm(c), c_scale)
    aq = np.empty(base.shape, dtype=np.int64)
    dq = np.empty_like(aq)
    ea = ed = 0.0
    seen = set()
    for i, action in projected_rows(data, refinement, grid):
        identity = np.zeros(len(grid))
        identity[i] = 1
        a = identity - action
        diff = base[i] - a
        for value, scale, array in ((a, a_scale, aq), (diff, diff_scale, dq)):
            integers = np.rint(value.mid * scale)
            if not np.isfinite(integers).all() or np.max(np.abs(integers)) >= 2**52:
                raise OverflowError("unrepresentable dyadic entry")
            array[i] = integers.astype(np.int64)
        ea = max(ea, row_error(a, aq[i] / a_scale))
        ed = max(ed, row_error(diff, dq[i] / diff_scale))
        seen.add(i)
    if len(seen) != len(grid) or not np.isfinite([ea, ed]).all():
        raise ArithmeticError("the projected matrix enclosure is incomplete")
    if (
        exact_norm(c) * max(abs(int(aq.min())), abs(int(aq.max()))) + c_scale * a_scale
        > np.iinfo(np.int64).max
    ):
        raise OverflowError("integer identity residual may overflow")
    residual = -exact_product(c, aq)
    residual.flat[:: len(grid) + 1] += c_scale * a_scale
    z = Fraction(exact_norm(residual), c_scale * a_scale) + cn * Fraction(ea)
    diff = exact_product(c, dq)
    delta = Fraction(exact_norm(diff), c_scale * diff_scale) + cn * Fraction(ed)
    return {
        "precision_bits": ctx.prec,
        "refinement": refinement,
        "dyadic_proposal_sha256": hashlib.sha256(c.astype("<i8").tobytes(order="C")).hexdigest(),
        "retained_dimension": len(grid),
        "simpson_nodes": len(simpson_nodes(refinement)),
        "inverse_dyadic_norm_upper": outward(cn),
        "ideal_A_minus_dyadic_A_inf_upper": ea,
        "stored_A2_minus_ideal_Ar_minus_dyadic_difference_inf_upper": ed,
        "I_minus_C2_ideal_Ar_inf_upper": outward(z),
        "C2_times_stored_A2_minus_ideal_Ar_inf_upper": outward(delta),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=int, default=8)
    parser.add_argument("--bits", type=int, default=160)
    args = parser.parse_args()
    with ctx.workprec(args.bits):
        print(json.dumps(certify(json.loads(FIXTURE.read_text()), args.refinement), indent=2))


if __name__ == "__main__":
    main()
