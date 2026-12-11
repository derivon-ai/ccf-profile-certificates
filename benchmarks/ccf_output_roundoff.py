# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Outward row-norm errors of the stored CCF Simpson matrices at the normalized center.

Compare the arrays assembled by ccf_output_inverse.kernel_cells and its caller
with exact evaluation of the same source midpoint and output Simpson rules.
Arb encloses the center, kernel primitives and tail interpolation weights.
IntervalArray streams signed Simpson rows, then sparse_matvec forms each exact
retained Jacobian row. This certifies finite quadrature assembly only.
"""

import argparse
import json

import numpy as np
from ccf_normalized_defect import gauge_bracket, normalized_state
from ccf_output_inverse import SUBDIVISIONS, kernel_cells, simpson_nodes
from ccf_picard_check import potential_values
from ccf_picard_inverse import normalized_inverse_center
from ccf_proof_bounds import potential_fields
from ccf_schur_profile import FIXTURE
from flint import arb, ctx
from omnibias.core.verified.interval_array import IntervalArray, sparse_matvec


def box(value):
    return (
        np.nextafter(float(value.lower()), -np.inf),
        np.nextafter(float(value.upper()), np.inf),
    )


def kernel_primitive(z):
    """Stable primitive of (2+exp(z)log|tanh(z/2)|)/π, continuous at zero."""
    if z.is_zero():
        return -2 * arb(2).log() / arb.pi()
    t = z.exp()
    if z > 0:
        v = (-z).exp()
        return ((t - 1) * (-v).log1p() - (t + 1) * v.log1p()) / arb.pi()
    return ((t - 1) * (-t).log1p() - (t + 1) * t.log1p() + 2 * z) / arb.pi()


def kernel_table(edges, q, resolution):
    def ticks(x):
        t = (x * resolution).astype(np.int64)
        if not np.array_equal(t / resolution, x):
            raise ValueError("all quadrature coordinates must lie on the requested dyadic lattice")
        return t

    et, qt = ticks(edges), ticks(q)
    first, last = int(et[0] - qt[-1]), int(et[-1] - qt[0])
    table = np.empty((last - first + 1, 2))
    for k in range(first, last + 1):
        table[k - first] = box(kernel_primitive(arb(k) / resolution))
    return IntervalArray(table[:, 0], table[:, 1]), et - first, qt


def ideal_coefficients(data, q, mid):
    _, _, original = normalized_state(data)
    lo, hi = gauge_bracket(original)
    if not potential_fields(original, lo.union(hi) / 2, arb(1), 1)[1][0] < 0:
        raise ArithmeticError("could not establish uniqueness of the gauge dilation")
    blocks, _, moment = normalized_inverse_center(data)
    b = 2 * moment - 1
    lookups = np.union1d(q, mid)
    fields = np.empty((len(lookups), 5, 2))
    for i, point in enumerate(lookups):
        y = arb(float(point)).exp() / 2
        signal, potential = potential_values(blocks, y)
        w = 1 + (y * y).log1p() / 2
        d = b + potential.imag / y
        if not d > 0:
            raise ArithmeticError("a Simpson drift contains zero")
        values = (-signal.imag * w, 1 / d, (b - 1) / d**2, -2 * (moment - 1 - d) / d**2, 1 / w)
        fields[i] = [box(v) for v in values]
    j = np.searchsorted(lookups, mid)
    source = IntervalArray(fields[j, 0, 0], fields[j, 0, 1])
    j = np.searchsorted(lookups, q)
    scalars = [[IntervalArray(low, high) for low, high in row] for row in fields[j, 1:]]
    return source, scalars, IntervalArray(*box(2 / b**2))


def interpolation_entries(grid, mid, *, averaging_edges=None):
    """Independent COO triplets of ideal P, including both exact tail rules."""
    gauge = int(np.flatnonzero(grid == 0)[0])
    cols, rows, intervals = [], [], []
    last = len(grid) - 1

    def w(q):
        return 1 + ((2 * arb(float(q))).exp() / 4).log1p() / 2

    wl, wr = w(grid[0]), w(grid[-1])
    for i, x in enumerate(mid):
        # Interior normalized hats are affine on each aligned source cell;
        # their integral mean equals their value at its midpoint. A whole-
        # cell enclosure includes both on the two nonlinear exterior pieces.
        q = arb(float(x))
        if averaging_edges is not None:
            left, right = averaging_edges[i : i + 2]
            q = arb(float(left)).union(arb(float(right)))
        if x <= grid[0]:
            wx = 1 + ((2 * q).exp() / 4).log1p() / 2
            entries = [(0, wl / wx)]
        elif x >= grid[-1]:
            wx = 1 + ((2 * q).exp() / 4).log1p() / 2
            entries = [(last, wr / wx), (last + 1, (q - grid[-1]) / wx)]
        else:
            j = np.searchsorted(grid, x, side="right") - 1
            if averaging_edges is not None and not (grid[j] <= left < right <= grid[j + 1]):
                raise ValueError("an averaging cell crosses an interior hat knot")
            a, b = arb(float(grid[j])), arb(float(grid[j + 1]))
            frac = (arb(float(x)) - a) / (b - a)
            entries = [(j, 1 - frac), (j + 1, frac)]
        for k, v in entries:
            if k != gauge:
                cols.append(k - int(k > gauge))
                rows.append(i)
                intervals.append(box(v))
    endpoints = np.asarray(intervals)
    return np.asarray(rows), np.asarray(cols), IntervalArray(endpoints[:, 0], endpoints[:, 1])


def row_error(enclosure, stored):
    """Upper bound on a sum of nonnegative absolute errors."""
    d = (enclosure - stored).mag
    n = len(d)
    # Any binary tree summing n terms has depth at most n. 2*n*eps
    # also covers the rounding of this inflation and accumulated underflow.
    if n * np.finfo(float).eps >= 0.1:
        raise OverflowError("row too large for the summation bound")
    return np.nextafter(
        np.sum(d) * (1 + 2 * n * np.finfo(float).eps) + n * np.finfo(float).tiny, np.inf
    )


def ideal_rows(data, refinement, grid, mid, q, edges):
    """Yield each gauge-reduced Simpson row together with its matrix index."""
    source, scalars, slope = ideal_coefficients(data, q, mid)
    table, et, qt = kernel_table(edges, q, 2 * max(SUBDIVISIONS) * refinement)
    moments = source * IntervalArray.point(np.diff(edges)) * IntervalArray(*box(-2 / arb.pi()))

    def field(i):
        indices = et - qt[i]
        r = source * (
            IntervalArray(table.lo[indices[1:]], table.hi[indices[1:]])
            - IntervalArray(table.lo[indices[:-1]], table.hi[indices[:-1]])
        )
        reciprocal, curvature, m_coefficient, _ = scalars[i]
        return (r - moments) * reciprocal, r * curvature + moments * m_coefficient

    gauge = int(np.flatnonzero(q == 0)[0])
    selected = {np.searchsorted(q, x): i for i, x in enumerate(grid[grid != 0])}
    base, initial = field(gauge)
    for direction, stop in ((1, len(q)), (-1, -1)):
        integrated = IntervalArray.point(np.zeros(len(mid)))
        prior = initial
        for i in range(gauge + 2 * direction, stop, 2 * direction):
            _, inner = field(i - direction)
            boundary, rhs = field(i)
            step = IntervalArray.point(q[i] - q[i - 2 * direction]) / 6
            integrated += (prior + 4 * inner + rhs) * step
            prior = rhs
            if i in selected:
                yield selected[i], (boundary - base + integrated) * scalars[i][-1]
    yield len(grid) - 1, moments * slope


def certify(data, refinement=2):
    if refinement < 1 or refinement & (refinement - 1):
        raise ValueError("positive dyadic refinement required")
    grid, mid, h, p = kernel_cells(data, refinement)
    a = np.eye(len(grid)) - np.asarray((p.T @ h.T).T, order="C")
    q = simpson_nodes(refinement)
    # Stationary rule endpoints are dyadic. Reconstruct and check the exact
    # partition used for the midpoint source, including both exterior strips.
    edges = np.r_[
        np.arange(-48.0, -32.0, 0.25 / refinement),
        q[::2],
        np.arange(32.0 + 0.25 / refinement, 64.001, 0.25 / refinement),
    ]
    if not np.array_equal(mid, (edges[:-1] + edges[1:]) / 2):
        raise ArithmeticError("the stored source midpoints differ from the verified partition")
    rows, cols, weights = interpolation_entries(grid, mid)
    max_h, max_a = 0.0, 0.0
    seen = set()
    for i, ideal in ideal_rows(data, refinement, grid, mid, q, edges):
        projected = sparse_matvec(cols, rows, weights, ideal, (len(grid), len(mid)))
        unit = np.zeros(len(grid))
        unit[i] = 1
        max_h = max(max_h, row_error(ideal, h[i]))
        max_a = max(max_a, row_error(unit - projected, a[i]))
        seen.add(i)
    if len(seen) != len(grid) or not np.isfinite([max_h, max_a]).all():
        raise ArithmeticError("incomplete finite-matrix enclosure")
    return {
        "precision_bits": ctx.prec,
        "refinement": refinement,
        "retained_dimension": len(grid),
        "source_cells": len(mid),
        "simpson_nodes": len(q),
        "ideal_H_minus_stored_H_inf_upper": float(max_h),
        "ideal_I_minus_HP_minus_stored_A_inf_upper": float(max_a),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=int, default=2)
    parser.add_argument("--bits", type=int, default=160)
    args = parser.parse_args()
    with ctx.workprec(args.bits):
        result = certify(json.loads(FIXTURE.read_text()), args.refinement)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
