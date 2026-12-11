# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Numerical inverse for the stationary CCF output interpolation chart.

Use the output mesh from ccf_picard_inverse.py's adaptive whole-line bound.
At lookup nodes E measures the normalized output after convolution against
the input. P extends the unweighted left output by a constant and the right
output by a line with independently retained slope. The gauge is removed.
The norm of the continuum correction on unconstrained inputs is the total
variation of each signed kernel row. We approximate it by integrated cell
masses. Unresolved sign changes inside source cells, coefficient variation,
exterior source tails and integration errors still need bounds.
"""

import argparse
import hashlib
import json
from fractions import Fraction

import numpy as np
from ccf_picard_check import potential_values
from ccf_picard_inverse import normalized_inverse_center
from ccf_schur_profile import FIXTURE, normalized_model, primitive
from flint import arb, ctx
from omnibias.core.verified.interval_array import IntervalArray
from scipy.linalg import solve
from scipy.sparse import csr_matrix, vstack

SUBDIVISIONS = (
    (8,) * 27
    + (16, 16, 32, 64, 128, 512, 1024, 512, 64, 32, 16, 8, 8, 8)
    + (4,) * 5
    + (2,) * 8
    + (1,) * 10
)
SPAN = 32


def nodes(counts):
    return np.r_[
        np.concatenate([q + np.arange(n) / n for q, n in enumerate(counts, start=-SPAN)]), SPAN
    ]


def weight(q):
    return 1 + np.logaddexp(0, 2 * (q - np.log(2))) / 2


def interpolation(grid, retained, query):
    """Sparse P including the separately prescribed right slope."""
    ids, cols, values = [], [], []
    last = len(grid) - 1
    for i, x in enumerate(query):
        if x <= grid[0]:
            entries = [(0, weight(grid[0]) / weight(x))]
        elif x >= grid[-1]:
            entries = [(last, weight(grid[-1]) / weight(x)), (last + 1, (x - grid[-1]) / weight(x))]
        else:
            j = np.searchsorted(grid, x, side="right") - 1
            frac = (x - grid[j]) / (grid[j + 1] - grid[j])
            entries = [(j, 1 - frac), (j + 1, frac)]
        for j, value in entries:
            ids.append(i)
            cols.append(j)
            values.append(value)
    return csr_matrix((values, (ids, cols)), shape=(len(query), len(grid) + 1))[:, retained]


def reg_primitive(z):
    v = 2 * z / np.pi - primitive(z)
    large = z > 6
    e = np.exp(-2 * z[large])
    v[large] = (-2 + e / 3 + e**2 / 10 + e**3 / 21) / np.pi
    return v


def kernel_cells(data, refinement=1):
    evaluate, rate, _ = normalized_model(data)
    b, moment = 1 + float(rate), 1 + float(rate) / 2
    grid = nodes(SUBDIVISIONS)
    fine_grid = nodes(np.asarray(SUBDIVISIONS) * refinement)
    aux = np.r_[
        np.arange(-48.0, -32.0, 0.25 / refinement),
        fine_grid,
        32.0 + np.arange(1, 128 * refinement + 1) * (0.25 / refinement),
    ]
    mid = (aux[:-1] + aux[1:]) / 2
    fm = np.asarray(evaluate(np.exp(mid) / 2)[0] * weight(mid), dtype=float)
    m = -2 / np.pi * np.diff(aux) * fm
    # Simpson integration in output q, resolving each source cell boundary
    # in [-L,L]. Use exact signed kernel primitive for the boundary term.
    half_grid = np.empty(2 * len(fine_grid) - 1)
    half_grid[::2] = fine_grid
    half_grid[1::2] = (fine_grid[:-1] + fine_grid[1:]) / 2
    y = np.exp(half_grid) / 2
    drift = b - np.asarray(evaluate(y)[3] / y, dtype=float)

    def field(i):
        r = np.diff(reg_primitive(aux - half_grid[i])) * fm
        return (r - m) / drift[i], ((b - 1) * r - 2 * m * (moment - 1 - drift[i])) / drift[i] ** 2

    at_zero = np.flatnonzero(half_grid == 0)[0]
    base, integrand = field(at_zero)
    at_nodes = np.searchsorted(half_grid, grid)
    selected = {p: i for i, p in enumerate(at_nodes)}
    result = np.empty((len(grid) + 1, len(mid)))
    result[selected[at_zero]] = 0.0
    for direction, stop in ((1, len(half_grid)), (-1, -1)):
        accumulated = np.zeros_like(m)
        prior = integrand
        for i in range(at_zero + 2 * direction, stop, 2 * direction):
            _, inner = field(i - direction)
            boundary, rhs = field(i)
            accumulated += (
                (half_grid[i] - half_grid[i - 2 * direction]) / 6 * (prior + 4 * inner + rhs)
            )
            prior = rhs
            if i in selected:
                result[selected[i]] = (boundary - base + accumulated) / weight(half_grid[i])
    result[-1] = 2 * m / b**2
    retained = np.r_[grid != 0, True]
    return grid, mid, result[retained], interpolation(grid, retained, mid)


def row_norm(a):
    return float(np.max(np.sum(np.abs(a), axis=1)))


def exact_norm(a):
    """Exact integer row norm under an explicit overflow test."""
    limit = np.iinfo(np.int64).max
    if max(abs(int(a.min())), abs(int(a.max()))) * a.shape[1] > limit:
        return max(sum(abs(int(v)) for v in row) for row in a)
    return int(np.max(np.sum(np.abs(a), axis=1, dtype=np.int64)))


def exact_product(x, y):
    """Multiply integer inputs with two signed limbs and exact binary64 dot products.

    An IEEE-754 conventional GEMM sums integer products, with every possible
    partial sum (including both cross terms) below 2^53. Signed digit
    decomposition preserves each summand's sign during integer recombination.
    """
    radix = 2**16
    limit = np.iinfo(np.int64).max
    if exact_norm(x) * max(abs(int(y.min())), abs(int(y.max()))) > limit:
        raise OverflowError("int64 recombination may overflow")

    def limbs(a):
        high = np.sign(a) * (np.abs(a) // radix)
        return high.astype(float), (a - high * radix).astype(float)

    xh, xl = limbs(x)
    yh, yl = limbs(y)
    mx = max(radix - 1, np.max(np.abs(xh)), np.max(np.abs(yh)))
    if 2 * x.shape[1] * int(mx) ** 2 >= 2**53:
        raise OverflowError("integer dot products may round")
    out = (xh @ yh).astype(np.int64) * radix
    out += (xh @ yl + xl @ yh).astype(np.int64)
    out *= radix
    out += (xl @ yl).astype(np.int64)
    return out


def outward(x):
    return float(np.nextafter(float(x), np.inf))


def proposal_digest(bg):
    return hashlib.sha256(np.ascontiguousarray(bg, dtype="<i8").tobytes()).hexdigest()


def retained_quadrature_error(bg, grid, report):
    """Bound |C| times the certified operator error in each retained row."""
    errors = np.asarray(report["EKP_error_per_log_slab_upper"], dtype=float)
    divisions = len(errors) // (2 * SPAN)
    if (
        divisions < 1
        or len(errors) != 2 * SPAN * divisions
        or Fraction(report["log_slab_width"]) != Fraction(1, divisions)
    ):
        raise ValueError("quadrature proof and target grid have different extents")
    if grid[0] != -SPAN or grid[-1] != SPAN or len(grid) != len(bg):
        raise ValueError("incompatible retained grid")
    rows = np.r_[np.zeros(len(grid) - 1), report["slope_row_error_upper"]]
    for i, q in enumerate(grid[grid != 0]):
        index = (q + SPAN) * divisions
        lo, hi = max(0, int(np.ceil(index)) - 1), min(len(errors) - 1, int(np.floor(index)))
        rows[i] = min(errors[lo], errors[hi])
    if np.any(~np.isfinite(rows)) or np.any(rows < 0):
        raise ValueError("invalid retained row bound")
    # C has exactly representable dyadic entries. Cover each nonnegative dot,
    # including subnormal underflow and the final conversion to binary64.
    if np.max(np.abs(bg)) >= 2**52 or 2 * len(bg) * np.finfo(float).eps >= 0.1:
        raise OverflowError("the retained error product exceeds the roundoff budget")
    products = np.abs(bg).astype(float) @ rows / 2**24
    return outward(
        products.max() * (1 + 4 * len(bg) * np.finfo(float).eps) + len(bg) * np.finfo(float).tiny
    )


def finite_certificate(a, h, inverse, oscillation_rows=None, relative_mean=None, envelopes=None):
    """Enclose inverse and kernel norm for this binary64 finite matrix pair."""
    scale = 2**24

    def grid(x):
        scaled = np.rint(x * scale)
        if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) >= 2**52:
            raise OverflowError("dyadic conversion could round integers")
        return scaled.astype(np.int64)

    bg = grid(inverse)
    b = Fraction(exact_norm(bg), scale)
    ag = grid(a)
    if (
        exact_norm(bg) * max(abs(int(ag.min())), abs(int(ag.max()))) + scale**2
        > np.iinfo(np.int64).max
    ):
        raise OverflowError("integer identity residual may overflow")
    residual = -exact_product(bg, ag)
    residual.flat[:: len(a) + 1] += scale**2
    z = Fraction(exact_norm(residual), scale**2) + b * Fraction(a.shape[1], 2 * scale)
    if z >= 1:
        raise ArithmeticError("finite dyadic inverse did not close")
    product = exact_product(bg, grid(h))
    d = Fraction(exact_norm(product), scale**2) + b * Fraction(h.shape[1], 2 * scale)
    # The finite matrices use H against independent bounded cell masses.
    # For further continuum errors δ_A,δ_H, a sufficient bound is
    # 1+||P||(d+b*δ_H)/(1-z-b*δ_A), provided z+b*δ_A<1.
    report = {
        "dyadic_proposal_sha256": proposal_digest(bg),
        "dyadic_proposal_norm_upper": outward(b),
        "finite_matrix_defect_upper": outward(z),
        "preconditioned_signed_cell_mass_norm_upper": outward(d),
        "finite_inverse_norm_upper": outward(b / (1 - z)),
        "finite_inverse_times_cell_mass_norm_upper": outward(d / (1 - z)),
    }
    if oscillation_rows is not None:
        totals = []
        weighted_max = {}
        prepared = {}
        for name, (cell_weights, global_upper) in (envelopes or {}).items():
            factors = np.nextafter(np.asarray(cell_weights, dtype=float), np.inf)
            cap = outward(float(global_upper))
            if (
                factors.shape != (h.shape[1],)
                or not np.all(np.isfinite(factors))
                or np.any(factors < 0)
                or not np.isfinite(cap)
                or cap < 0
            ):
                raise ValueError("invalid source envelope")
            prepared[name] = factors, cap
            weighted_max[name] = Fraction(0)
        if relative_mean is not None:
            weights = np.nextafter(np.asarray(relative_mean, dtype=float), np.inf)
            if (
                weights.shape != (h.shape[1],)
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
            ):
                raise ValueError(
                    "one finite relative midpoint bound per signed source cell is required"
                )
            sum_w = outward(
                float(weights.sum()) * (1 + 2 * len(weights) * np.finfo(float).eps)
                + len(weights) * np.finfo(float).tiny
            )
        for i, o in enumerate(oscillation_rows):
            di = Fraction(exact_norm(product[i : i + 1]), scale**2)
            di += Fraction(exact_norm(bg[i : i + 1]) * h.shape[1], 2 * scale**2)
            base_norm = di
            if relative_mean is not None:
                # Outward conversion of exact integer products to binary64.
                products = np.nextafter(np.abs(product[i]).astype(float) / scale**2, np.inf)
                weighted = np.nextafter(products * weights, np.inf)
                upper = outward(
                    float(weighted.sum()) * (1 + 2 * len(weights) * np.finfo(float).eps)
                    + len(weights) * np.finfo(float).tiny
                )
                di += Fraction(upper) + Fraction(
                    exact_norm(bg[i : i + 1]), 2 * scale**2
                ) * Fraction(sum_w)
            total = di + Fraction(float(o))
            totals.append(total)
            for name, (factors, cap) in prepared.items():
                weights_per_row = np.nextafter(np.abs(product[i]).astype(float) / scale**2, np.inf)
                # Each rounded H coefficient costs ≤1/(2*scale) before C.
                weights_per_row = np.nextafter(
                    weights_per_row + outward(Fraction(exact_norm(bg[i : i + 1]), 2 * scale**2)),
                    np.inf,
                )
                terms = np.nextafter(weights_per_row * factors, np.inf)
                bound = outward(
                    float(terms.sum()) * (1 + 2 * len(terms) * np.finfo(float).eps)
                    + len(terms) * np.finfo(float).tiny
                )
                weighted_max[name] = max(
                    weighted_max[name], Fraction(bound) + Fraction(cap) * (total - base_norm)
                )
        for name, value in weighted_max.items():
            report[name] = outward(value)
        report["true_coefficient_simpson_kernel_oscillation_upper"] = float(max(oscillation_rows))
        report["binary64_cell_masses_plus_true_coefficient_oscillation_upper"] = outward(
            max(totals)
        )
    return report


def simpson_nodes(refinement):
    """Log coordinates, ordered left-to-right, for the retained integration rule."""
    g = nodes(np.asarray(SUBDIVISIONS) * refinement)
    q = np.empty(2 * len(g) - 1)
    q[::2] = g
    q[1::2] = (g[1:] + g[:-1]) / 2
    return q


def _coefficient_boxes(data, q):
    """Outward enclosures for 1/d, λ/d² and 1/w at every dyadic q."""
    lo = np.empty((3, len(q)))
    hi = np.empty_like(lo)
    with ctx.workprec(128):
        blocks, _, moment = normalized_inverse_center(data)
        b = 2 * moment - 1
        for j, point in enumerate(q):
            y = arb(float(point)).exp() / 2
            d = b + potential_values(blocks, y)[1].imag / y
            if not d > 0:
                raise ArithmeticError("a retained drift contains zero")
            for i, v in enumerate((1 / d, (b - 1) / d**2, 1 / (1 + (1 + y * y).log() / 2))):
                lo[i, j] = np.nextafter(float(v.lower()), -np.inf)
                hi[i, j] = np.nextafter(float(v.upper()), np.inf)
    return [IntervalArray(low, high) for low, high in zip(lo, hi, strict=True)]


def _select(box, indices):
    return IntervalArray(box.lo[..., indices], box.hi[..., indices])


def _prefix(box, inflation, reverse):
    order = slice(None, None, -1) if reverse else slice(None)
    low = np.cumsum(box.lo[:, order], axis=1)[:, order]
    high = np.cumsum(box.hi[:, order], axis=1)[:, order]
    return IntervalArray(
        np.nextafter(low - inflation, -np.inf), np.nextafter(high + inflation, np.inf)
    )


def combined_oscillation_rows(data, refinement, bg, oscillations, panel_costs=None):
    """Enclose Σ_q |β_iq| O_q for each dyadic inverse row i.

    Here β is the coefficient of the regularized kernel in the exact-center
    Simpson rule and C=bg/2^24. O_q must be caller-certified nonnegative
    binary64 upper bounds on the weighted kernel oscillations, in simpson_nodes
    order. The separate right-slope functional has only a moment coefficient.
    """
    grid = nodes(SUBDIVISIONS)
    q = simpson_nodes(refinement)
    o = np.nextafter(np.asarray(oscillations, dtype=float), np.inf)
    if bg.shape != (len(grid), len(grid)) or bg.dtype != np.int64:
        raise ValueError("a 2703-square int64 dyadic proposal is required")
    if o.shape != q.shape or not np.isfinite(o).all() or np.any(o < 0):
        raise ValueError("one finite nonnegative oscillation upper bound per Simpson node required")
    if max(abs(int(bg.min())), abs(int(bg.max()))) >= 2**52:
        raise ValueError("dyadic entries exceed exact binary64 integer conversion")
    if panel_costs is not None:
        costs = np.nextafter(np.asarray(panel_costs, dtype=float), np.inf)
        if costs.shape != (len(q) // 2,) or not np.isfinite(costs).all() or np.any(costs < 0):
            raise ValueError("one error bound per Simpson panel is required")
    reciprocal, curvature, inv_weight = _coefficient_boxes(data, q)
    core = np.searchsorted(q, grid)
    source_weights = _select(inv_weight, core)
    zero = int(np.flatnonzero(grid == 0)[0])
    left = np.searchsorted(grid, q[:-1:2], side="right") - 1
    positive = q[:-1:2] >= 0
    halfsteps = IntervalArray.point(np.diff(q[::2])) / 6
    retained = grid != 0
    result = np.empty(len(grid))
    for row in range(0, len(grid), 16):
        stop = min(row + 16, len(grid))
        c = np.zeros((stop - row, len(grid)))
        c[:, retained] = bg[row:stop, :-1] / 2**24
        u = IntervalArray.point(c) * source_weights
        # Each ordinary prefix and suffix sum is enclosed using an absolute
        # γ_n bound. The 1/w factors are <=1 for exact input, and their boxed
        # endpoints are <2. The dyadic absolute row sums are exact integers.
        row_sums = np.sum(np.abs(bg[row:stop]), axis=1, dtype=np.int64)
        if exact_norm(bg[row:stop]) != int(row_sums.max()) or np.any(row_sums < 0):
            raise OverflowError("dyadic row sum overflow")
        inflation = np.nextafter(
            (row_sums / 2**24) * (4 * len(grid) * np.finfo(float).eps)
            + len(grid) * np.finfo(float).tiny,
            np.inf,
        )[:, None]

        sums = _prefix(u, inflation, False)
        suffix = _prefix(u, inflation, True)
        paths = IntervalArray(
            np.where(positive, suffix.lo[:, left + 1], -sums.hi[:, left]),
            np.where(positive, suffix.hi[:, left + 1], -sums.lo[:, left]),
        )
        panels = paths * halfsteps
        vl = np.zeros((stop - row, len(q)))
        vh = np.zeros_like(vl)
        vl[:, 1::2], vh[:, 1::2] = 4 * panels.lo, 4 * panels.hi
        vl[:, :-1:2], vh[:, :-1:2] = panels.lo, panels.hi
        vl[:, 2::2] = np.nextafter(vl[:, 2::2] + panels.lo, -np.inf)
        vh[:, 2::2] = np.nextafter(vh[:, 2::2] + panels.hi, np.inf)
        vol = IntervalArray(vl, vh) * curvature
        # The boundary is [ (r-m)/d ]_0^q. Add its signed coefficients
        # to the outer-integral coefficients before taking absolute values.
        ul, uh = u.lo.copy(), u.hi.copy()
        ul[:, zero], uh[:, zero] = -sums.hi[:, -1], -sums.lo[:, -1]
        boundary = IntervalArray(ul, uh) * _select(reciprocal, core)
        lo, hi = vol.lo.copy(), vol.hi.copy()
        lo[:, core] = np.nextafter(lo[:, core] + boundary.lo, -np.inf)
        hi[:, core] = np.nextafter(hi[:, core] + boundary.hi, np.inf)
        terms = np.nextafter(np.maximum(-lo, hi) * o, np.inf)
        total = np.sum(terms, axis=1)
        if panel_costs is not None:
            errors = np.nextafter(np.maximum(-paths.lo, paths.hi) * costs, np.inf)
            total = np.nextafter(total + np.sum(errors, axis=1), np.inf)
        result[row:stop] = np.nextafter(
            total * (1 + 2 * len(q) * np.finfo(float).eps) + len(q) * np.finfo(float).tiny, np.inf
        )
    return result


def inspect(
    data,
    refinement,
    caps,
    certify_finite=False,
    certify_oscillation=False,
    certify_numerator=False,
    envelopes=None,
    retained_error=None,
):
    grid, mid, h, p = kernel_cells(data, refinement)
    f = np.asarray((p.T @ h.T).T, order="C")
    a = np.eye(len(f)) - f
    inverse = solve(a, np.eye(len(a)))
    correction = inverse @ h
    # P is a convex interpolation on the interior. The two unweighted
    # extensions have coefficients summing to 1+O(exp(-2L)).
    report = {
        "source_cells": len(mid),
        "retained_dimension": len(a),
        "finite_inverse_norm": row_norm(inverse),
        "integrated_correction_norm": row_norm(correction),
        "estimated_continuum_B_norm": 1 + row_norm(correction),
        "finite_inverse_residual": row_norm(np.eye(len(a)) - inverse @ a),
    }
    del correction
    if retained_error is not None:
        bg = np.rint(inverse * 2**24).astype(np.int64)
        report["preconditioned_quadrature_error_upper"] = retained_quadrature_error(
            bg, grid, retained_error
        )
    if certify_finite or certify_oscillation or certify_numerator:
        o = None
        if certify_oscillation:
            from ccf_kernel_variation import source_oscillations

            with ctx.workprec(128):
                oscillations = source_oscillations(data, refinement)
            o = combined_oscillation_rows(
                data, refinement, np.rint(inverse * 2**24).astype(np.int64), oscillations
            )
        report["binary64_matrix_certificate"] = finite_certificate(a, h, inverse, o)
    if certify_numerator:
        from ccf_kernel_variation import simpson_costs, source_oscillations

        with ctx.workprec(128):
            oscillations, relative = source_oscillations(data, refinement, include_midpoint=True)
            panel_costs = simpson_costs(data, refinement)
            row_bounds = combined_oscillation_rows(
                data,
                refinement,
                np.rint(inverse * 2**24).astype(np.int64),
                oscillations,
                panel_costs,
            )
            numerator = finite_certificate(a, h, inverse, row_bounds, relative, envelopes)
            mixed = numerator["binary64_cell_masses_plus_true_coefficient_oscillation_upper"]
            # Uncertainty of H_float relative to exact midpoint masses still
            # enters at (1 + max(relative error)) times the operator rounding bound.
            report["truncated_continuum_numerator"] = {
                **{name: numerator[name] for name in (envelopes or {})},
                "upper_before_finite_rounding_transfer": mixed,
                "source_mean_relative_error_maximum": outward(float(max(relative))),
                "row_integration_and_oscillation_maximum": float(max(row_bounds)),
            }
    nested = []
    row_ids = np.r_[grid[grid != 0], np.inf]
    for cap in caps:
        coarse = nodes(np.minimum(SUBDIVISIONS, cap))
        row_c = np.r_[coarse[coarse != 0], np.inf]
        lookup = np.searchsorted(row_ids, row_c)
        prolong = interpolation(coarse, np.r_[coarse != 0, True], row_ids[:-1])
        # At infinity the prolonged output has the prescribed slope.
        prolong = vstack(
            [prolong, csr_matrix(([1.0], ([0], [len(row_c) - 1])), shape=(1, len(row_c)))],
            format="csr",
        )
        fp = (prolong.T @ f.T).T
        ac = np.eye(len(row_c)) - fp[lookup]
        dc = solve(ac, h[lookup])
        # (I-Π_f K)(I+P_c D_c)-I=P_f [(Q-FQ)D_c - H].
        # All rows here are signed source-cell masses, so high-frequency
        # inputs contribute through their total variation, not point samples.
        difference = np.asarray(prolong.toarray() - fp, order="C")
        defect = row_norm(difference @ dc - h)
        bc = 1 + row_norm(dc)
        nested.append(
            {
                "cap": cap,
                "coarse_dimension": len(row_c),
                "approximate_B_norm": bc,
                "estimated_right_defect": defect,
                "estimated_fine_inverse_bound": bc / (1 - defect) if defect < 1 else None,
            }
        )
    report["nested_proposals"] = nested
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-refinements", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--caps", nargs="*", type=int, default=[16, 32, 64, 128])
    parser.add_argument(
        "--certify-finite",
        action="store_true",
        help="verify dyadic products for the assembled finite matrices",
    )
    parser.add_argument(
        "--certify-oscillation",
        action="store_true",
        help="include preconditioned within-cell variation of the weighted kernel",
    )
    parser.add_argument(
        "--certify-numerator",
        action="store_true",
        help="enclose source-cell variation and Simpson error for arbitrary inputs",
    )
    args = parser.parse_args()
    if any(n < 1 or n & (n - 1) for n in args.caps) or any(n < 1 for n in args.source_refinements):
        parser.error("positive source refinements and dyadic coarse caps are required")
    data = json.loads(FIXTURE.read_text())
    report = {
        n: inspect(
            data,
            n,
            args.caps,
            args.certify_finite,
            args.certify_oscillation,
            args.certify_numerator,
        )
        for n in args.source_refinements
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
