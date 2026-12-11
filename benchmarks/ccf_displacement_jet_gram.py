# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Certify the displacement form by integrating signed cell polynomials in Legendre coordinates."""

from fractions import Fraction

import numpy as np
from ccf_outer_gram import IA, interval
from flint import arb, arb_mat, fmpq


def legendre_weights(degree):
    """Coefficients of t^k in sqrt(2j+1) P_j(t), orthonormal for dt/2."""
    previous = [Fraction(1)]
    out = []
    for _ in range(degree + 1):
        out.append(
            [
                arb(fmpq(v.numerator, v.denominator)) / arb(2 * j + 1).sqrt()
                for j, v in enumerate(previous)
            ]
        )
        used = [Fraction(0)] * (len(previous) + 1)
        for j, v in enumerate(previous):
            used[j + 1] += v * Fraction(j + 1, 2 * j + 1)
            if j:
                used[j - 1] += v * Fraction(j, 2 * j + 1)
        previous = used
    return out


def as_matrix_interval(v):
    return IA(np.stack([a.lo for a in v]), np.stack([a.hi for a in v]))


def interval_gram(v):
    """Entrywise interval Gram of possibly signed columns under binary64 dot products."""
    mid = v.mid
    radius = np.nextafter(np.maximum(mid - v.lo, v.hi - mid), np.inf)
    absolute = np.abs(mid)
    gr = mid @ mid.T
    cross = absolute @ radius.T
    n = v.shape[1]
    gamma = (16 * n + 128) * 2.0**-52
    if gamma >= 0.01:
        raise ValueError("split the quadrature into smaller blocks")
    cap = (absolute + radius) @ (absolute + radius).T
    error = (cross + cross.T + radius @ radius.T + gamma * (cap + abs(gr))) * (1 + gamma) + 1e-160
    return IA(np.nextafter(gr - error, -np.inf), np.nextafter(gr + error, np.inf))


def wing_norm_sq(table, rows):
    n, f = table.near, table.far
    sn = n.rho * n.y / (n.p.lower() * n.A.lower())
    sf = 2 * f.rho / (f.y.sqrt() * f.p.lower() * f.A.lower())
    return (sn * sum(r.near**2 for r in rows) + sf * sum(r.far**2 for r in rows)).upper()


def polynomial_gram(table, rows):
    """Return a Loewner upper bound via a polynomial Gram and a residual norm.

    On each covered panel, dx has density rho/(2y p A). Replace it by
    its positive upper bound and extend to the full Taylor interval.
    Both steps increase every scalar quadratic form. The Legendre integrals
    are exact for the nominal polynomial. The independent row remainders
    bound the dual operator by the norm of their nonnegative Gram.
    """
    if not (np.all(table.A.lo > 0) and table.near.A > 0 and table.far.A > 0):
        raise ValueError("the energy Gram requires positive damping on the entire line")
    coeffs, remainders = zip(*(r.jet for r in rows), strict=True)
    degree = len(coeffs[0]) - 1
    if any(len(c) != degree + 1 for c in coeffs):
        raise ValueError("all rows must use the same Taylor coordinate and degree")
    # Freeze one dyadic polynomial per row. Some coefficients contain a
    # shared uncertain parameter (in particular the rate). Treat their
    # widths once as an operator perturbation, before forming cross products.
    coeff_mid = []
    error_rows = []
    for row, rem in zip(coeffs, remainders, strict=True):
        mid = [IA.point(c.mid) for c in row]
        extra = sum((IA.point((c - m).mag) for c, m in zip(row, mid, strict=True)), IA.point(0))
        coeff_mid.append(mid)
        error_rows.append(rem + extra)
    coeffs, remainders = coeff_mid, error_rows
    center = table.x.mid
    rad = IA.point(np.nextafter(np.maximum(table.x.hi - center, center - table.x.lo), np.inf))
    upper_mass = (rad * table.rho / (table.y * table.p * table.A)).hi
    root = IA.point(upper_mass).sqrt()
    weights = legendre_weights(degree)
    gg = IA.point(np.zeros((len(rows), len(rows))))
    for j in range(degree + 1):
        feature = [
            sum((interval(weights[k][j]) * row[k] for k in range(j, degree + 1, 2)), IA.point(0.0))
            * root
            for row in coeffs
        ]
        gg += interval_gram(as_matrix_interval(feature))
    error = as_matrix_interval([IA.point(r.mag) * root for r in remainders])
    cap = interval_gram(error).hi
    # For a symmetric nonnegative error majorant, any positive trial vector
    # yields a rigorous upper bound by the Collatz inequality.
    _, v = np.linalg.eigh(cap)
    test = np.maximum(np.abs(v[:, -1]), 1e-30)
    error_bound = max(
        (
            sum(arb(float(c)) * arb(float(x)) for c, x in zip(row, test, strict=True))
            / arb(float(t))
        ).upper()
        for row, t in zip(cap, test, strict=True)
    )
    return gg, error_bound, wing_norm_sq(table, rows)


def matrix_margin(D, gram, remainder_sq, wing_sq, delta):
    """Strict lower bound on D−Gram(true rows), including both infinite rays."""
    n = D.nrows()
    delta = arb(delta)
    if not delta > 0 or not (remainder_sq >= 0 and wing_sq >= 0):
        raise ValueError("invalid Gram perturbation bound")
    M = arb_mat(n, n)
    loss = (1 + 1 / delta) * remainder_sq + wing_sq
    for i in range(n):
        for j in range(n):
            z = arb(float(gram.lo[i, j])).union(arb(float(gram.hi[i, j])))
            M[i, j] = D[i, j] - (1 + delta) * z - (loss if i == j else 0)
    mid = np.array([[float(M[i, j].mid()) for j in range(n)] for i in range(n)])
    mid = (mid + mid.T) / 2
    _, basis = np.linalg.eigh(mid)
    midpoint = arb_mat([[arb(float(v)) for v in row] for row in mid])
    uncertainty = max(
        sum(abs(M[i, j] - midpoint[i, j]) for j in range(n)).upper() for i in range(n)
    )
    C = arb_mat([[arb(float(z)) for z in row] for row in basis])
    CT = C.transpose()
    gram_c = CT * C
    # Near-orthogonality verified independently of the eigensolver, which supplies only C.
    floor = min(
        (gram_c[i, i] - sum(abs(gram_c[i, j]) for j in range(n) if j != i)).lower()
        for i in range(n)
    )
    if not floor > 0:
        raise ArithmeticError("singular congruence test")
    upper = max(sum(abs(gram_c[i, j]) for j in range(n)).upper() for i in range(n))
    H = CT * midpoint * C
    lower = min((H[i, i] - sum(abs(H[i, j]) for j in range(n) if j != i)).lower() for i in range(n))
    # A negative result is an inconclusive lower bound.
    return (lower / (upper if lower > 0 else floor) - uncertainty).lower()


def verify(table, rows, D):
    gg, err, wing = polynomial_gram(table, rows)
    gr = np.linalg.eigvalsh(gg.mid)[-1]
    if not np.isfinite(gr) or not np.isfinite(float(err)):
        raise ArithmeticError("nonfinite dissipation test")
    trial = float(np.sqrt(max(float(err), 1e-30) / max(gr, 1e-30)))
    lower = matrix_margin(D, gg, err, wing, arb(trial))
    return dict(
        nominal_gram_largest_sampled=gr,
        remainder_norm_upper=np.nextafter(float(err.sqrt().upper()), np.inf),
        wing_squared_norm_upper=np.nextafter(float(wing), np.inf),
        dominance_lower=np.nextafter(float(lower), -np.inf),
        true_energy_strictly_negative=bool(lower > 0),
    )
