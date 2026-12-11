# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Verified winding of the discrete stationary-surrogate velocity pencil.

The velocity trace, exponential extensions, normalized profile, source edges
and integrated Hilbert kernel match ccf_real_reference. The finite spatial
rule below freezes profile and hat values at cell midpoints, integrates the
physical kernel exactly and uses a backward-Euler causal resolvent in log y.
The input left of the first cell sets its limiting moment state. The source
integral is truncated to the indicated edges. The winding pertains to this
specified finite rule. All subsequent spectral-parameter bounds are uniform
on the complex disk.
"""

import argparse
import json

import numpy as np
from ccf_output_roundoff import box
from ccf_picard_inverse import normalized_inverse_center, potential_values
from ccf_real_reference import COARSE, coefficients
from ccf_schur_profile import FIXTURE
from flint import arb, ctx, fmpq
from scipy.linalg import eig, lu_factor, lu_solve, solve

EPS = np.finfo(float).eps
TINY = np.finfo(float).tiny
C = fmpq(73, 200)
R = fmpq(1, 20)


def upper(x):
    return float(np.nextafter(float(x.upper()), np.inf))


def rownorm(m):
    """Rigorous max row sum for an actual represented binary64 matrix."""
    n = m.shape[1]
    if not np.isfinite(m).all() or n * EPS >= 0.01:
        raise ArithmeticError("invalid or oversized matrix")
    v = arb(float(np.max(np.sum(np.abs(m), axis=1))))
    return (v * (1 + 4 * n * arb(EPS)) + 2 * n * arb(TINY)).upper()


class MatrixBall:
    """Represent a matrix with one induced infinity-norm error bound."""

    def __init__(self, value, error=0):
        if np.iscomplexobj(value):
            raise ValueError("real Taylor coefficient matrices are required")
        self.value = np.asarray(value, dtype=float)
        self.norm = rownorm(self.value)
        self.error = arb(error).upper()
        if not self.error >= 0:
            raise ArithmeticError("negative enclosure radius")

    def total(self):
        return self.norm + self.error

    def __add__(self, other):
        m = self.value + other.value
        error = (
            self.error
            + other.error
            + 2 * arb(EPS) * (self.norm + other.norm)
            + m.shape[1] * arb(TINY)
        )
        return MatrixBall(m, error)

    def __neg__(self):
        return MatrixBall(-self.value, self.error)

    def __matmul__(self, other):
        n = self.value.shape[1]
        if n * EPS >= 0.01:
            raise ArithmeticError("dot product too long")
        # Covers every multiply/add tree of depth <= 2n with gradual underflow.
        rnd = 4 * n * arb(EPS) * self.norm * other.norm + 4 * n * other.value.shape[1] * arb(TINY)
        err = self.norm * other.error + self.error * (other.norm + other.error) + rnd
        return MatrixBall(self.value @ other.value, err)


def from_endpoints(lo, hi):
    if np.any(lo > hi) or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ArithmeticError("invalid matrix endpoints")
    mid = (lo + hi) / 2
    err = np.nextafter(np.maximum(mid - lo, hi - mid), np.inf)
    return MatrixBall(mid, rownorm(err))


def positive_product(lo, hi, xlo, xhi):
    n = lo.shape[1]
    if n * EPS >= 0.01:
        raise ArithmeticError("positive dot product too long")
    # All inputs are nonnegative, so each endpoint sum has a relative
    # enclosure plus at most 4n times the smallest normal for underflow.
    left = np.maximum(0, np.nextafter((lo @ xlo) * (1 - 4 * n * EPS) - 4 * n * TINY, -np.inf))
    right = np.nextafter((hi @ xhi) * (1 + 4 * n * EPS) + 4 * n * TINY, np.inf)
    return left, right


def causal_power(xlo, xhi, beta, atten):
    """T=c R_c, where R solves the discrete transport resolvent."""
    lo, hi = np.empty_like(xlo), np.empty_like(xhi)
    lo[0], hi[0] = xlo[0], xhi[0]
    for i in range(1, len(lo)):
        k = i - 1
        a = np.nextafter(atten[0, k] * lo[i - 1], -np.inf)
        b = np.nextafter(beta[0, k] * xlo[i], -np.inf)
        lo[i] = np.maximum(0, np.nextafter(a + b, -np.inf))
        a = np.nextafter(atten[1, k] * hi[i - 1], np.inf)
        b = np.nextafter(beta[1, k] * xhi[i], np.inf)
        hi[i] = np.nextafter(a + b, np.inf)
    return lo, hi


def taylor(data, counts, refinement, degree):
    d = coefficients(data, counts, refinement)
    dt, trace = d["dt"], d["trace"]
    mid = -32 + np.cumsum(dt) - dt / 2
    blocks, _, moment = normalized_inverse_center(data)
    rate = 2 * moment - 2
    kappa = (rate - arb(C)) / arb(C)
    if not kappa > 0:
        raise ArithmeticError("Taylor positivity requires lambda > disk center")
    alpha = arb(R) / arb(C)
    n = len(trace) + 1
    phi, a, beta, atten = (np.empty((2, len(dt))) for _ in range(4))
    for j, q in enumerate(mid):
        y = arb(float(q)).exp()
        signal, potential = potential_values(blocks, y)
        inv = 1 / (1 + rate + potential.imag / y)
        if not min(signal.imag.lower(), inv.lower()) > 0:
            raise ArithmeticError("unsigned quadrature requires a positive density and drift")
        phi[:, j], a[:, j] = box(signal.imag), box(inv)
        step = arb(C) * inv * float(dt[j])
        beta[:, j], atten[:, j] = box(step / (1 + step)), box(1 / (1 + step))
    xlo, xhi = np.zeros((len(dt) + 1, n)), np.zeros((len(dt) + 1, n))
    xlo[0, -1], xhi[0, -1] = box(2 / rate)
    source_ids = np.arange(1, len(dt) + 1)
    for side in range(2):
        ids = d["indices"][side]
        v = np.nextafter(d["pm"][0, side] * a[0], -np.inf)
        xlo[source_ids, ids] = np.maximum(0, np.nextafter(xlo[source_ids, ids] + v, -np.inf))
        v = np.nextafter(d["pm"][1, side] * a[1], np.inf)
        xhi[source_ids, ids] = np.nextafter(xhi[source_ids, ids] + v, np.inf)
    h0, h1 = np.empty((n, len(dt))), np.empty((n, len(dt)))
    for i in range(n):
        if i == n - 1:
            low, high = box(2 / arb.pi())
            low, high = np.nextafter(low * dt, -np.inf), np.nextafter(high * dt, np.inf)
        else:
            idx = d["ticks"] - d["qx"][i]
            low = np.nextafter(d["table"][0, idx[1:]] - d["table"][1, idx[:-1]], -np.inf)
            high = np.nextafter(d["table"][1, idx[1:]] - d["table"][0, idx[:-1]], np.inf)
        h0[i] = np.maximum(0, np.nextafter(low * phi[0], -np.inf))
        h1[i] = np.nextafter(high * phi[1], np.inf)
    # The extra initial state persists on applying T and is never included
    # directly in the Hilbert integral. Every row of T is a convex sum.
    tail = rownorm(h1) * rownorm(xhi) * (1 + kappa) * alpha ** (degree + 1) / (1 - alpha)
    kl, ku = box(kappa)
    result = []
    for k in range(degree + 1):
        yl, yu = causal_power(xlo, xhi, beta, atten)
        zl = np.maximum(0, np.nextafter(xlo[1:] + np.nextafter(kl * yl[1:], -np.inf), -np.inf))
        zu = np.nextafter(xhi[1:] + np.nextafter(ku * yu[1:], np.inf), np.inf)
        mass_lo, mass_hi = positive_product(h0, h1, zl, zu)
        if k == 0:
            eye = np.eye(n)
            result.append(
                from_endpoints(
                    np.nextafter(eye - mass_hi, -np.inf), np.nextafter(eye - mass_lo, np.inf)
                )
            )
        else:
            low, high = box(alpha**k)
            b = from_endpoints(
                np.nextafter(low * mass_lo, -np.inf), np.nextafter(high * mass_hi, np.inf)
            )
            result.append(b if k % 2 else -b)
        xlo, xhi = yl, yu
    return result, tail.upper()


def poly_residual(left, right, target):
    """Wiener norm of target - left(z)*right(z), for represented matrix balls."""
    total = arb(0)
    for j in range(len(left) + len(right) - 1):
        products = [
            left[i] @ right[j - i] for i in range(max(0, j + 1 - len(right)), min(j + 1, len(left)))
        ]
        coeff = products[0]
        for p in products[1:]:
            coeff = coeff + p
        if j == 0:
            coeff = coeff + (-target)
        total += coeff.total()
    return total


def arc_bound(detector, inv, x, y, ex, ey, eg, stabilized_norm, z, arcs=128):
    """Enclose |detector| and ||detector*S^-1+x*y|| on each unit-circle arc."""
    operator = []
    for k in range(max(len(detector) + len(inv), len(x) + len(y)) - 1):
        terms = []
        for i in range(len(x)):
            if 0 <= k - i < len(y):
                terms.append(x[i] @ y[k - i])
        for i, coeff in enumerate(detector):
            if 0 <= k - i < len(inv):
                scale = float(coeff.value[0, 0])
                a = inv[k - i]
                rnd = 2 * arb(EPS) * abs(arb(scale)) * a.norm + a.value.shape[1] * arb(TINY)
                terms.append(MatrixBall(scale * a.value, coeff.error * a.norm + rnd))
        total = terms[0]
        for j in terms[1:]:
            total = total + j
        operator.append(total)
    step = arb.pi() / arcs
    max_frequency = sum(k * b.norm for k, b in enumerate(operator))
    op_err = sum(b.error for b in operator) + step * max_frequency
    op_err += eg * stabilized_norm + sum(g.total() for g in detector) * z * stabilized_norm
    op_err += ex * (sum(b.norm for b in y) + ey) + sum(b.norm for b in x) * ey
    gerr = (
        eg + sum(b.error for b in detector) + step * sum(k * b.norm for k, b in enumerate(detector))
    )
    upper_bound = arb(0)
    # Real coefficient pencils are invariant under complex conjugation.
    for i in range(arcs // 2):
        theta = (2 * i + 1) * step
        phases = [(k * theta).sin_cos() for k in range(len(operator))]
        real = np.zeros_like(operator[0].value)
        imag = real.copy()
        approximation = arb(0)
        for a, (s, c) in zip(operator, phases, strict=True):
            sf, cf = float(s), float(c)
            real += cf * a.value
            imag += sf * a.value
            approximation += (abs(c - cf) + abs(s - sf)) * a.norm
        rounding = 8 * len(operator) * arb(EPS) * sum(b.norm for b in operator)
        # Binary64 sqrt is an IEEE arithmetic operation. Absolute subnormal
        # loss while squaring is bounded before passing to the row sum.
        mag = rownorm(np.sqrt(real**2 + imag**2)) * (1 + 8 * arb(EPS))
        mag += real.shape[1] * 8 * arb(TINY).sqrt()
        gr = sum(arb(float(g.value[0, 0])) * p[1] for g, p in zip(detector, phases, strict=False))
        gi = sum(arb(float(g.value[0, 0])) * p[0] for g, p in zip(detector, phases, strict=False))
        den = (gr**2 + gi**2).sqrt() - gerr
        if not den > 0:
            return None
        upper_bound = max(upper_bound, ((mag + op_err + rounding + approximation) / den).upper())
    return upper_bound


def winding(series, tail, inverse_degree=2, vector_degree=6, arcs=128):
    """Stabilize by one real rank-one matrix, then apply scalar Rouché."""
    a = series
    n = len(a[0].value)
    if n <= 600:
        w, left, right = eig(a[0].value, left=True, right=True)
        index = np.argmin(abs(w))
        b = right[:, index].real.copy()
        v = left[:, index].real.copy()
    else:
        # Only one pair of candidate vectors is needed. Inverse iteration
        # reuses one factorization and every subsequent inference about the
        # resulting rank-one stabilization is verified by its residual.
        factors = lu_factor(a[0].value)
        b, v = np.ones(n), np.ones(n)
        for _ in range(8):
            b = lu_solve(factors, b)
            v = lu_solve(factors, v, trans=1)
            b /= np.max(np.abs(b))
            v /= np.max(np.abs(v))
    b /= np.max(abs(b))
    v /= v @ b
    b, v = MatrixBall(b[:, None]), MatrixBall(v[None, :])
    s = [a[0] + (b @ v), *a[1:]]
    eye = MatrixBall(np.eye(n))
    base = solve(s[0].value, eye.value)
    # Only the residuals below certify these binary64 polynomial proposals.
    inv = [MatrixBall(base)]
    for k in range(1, inverse_degree + 1):
        p = sum(inv[k - j].value @ s[j].value for j in range(1, min(k, len(a) - 1) + 1))
        inv.append(MatrixBall(-p @ base))
    invnorm = sum(x.norm for x in inv)
    z = poly_residual(inv, s, eye) + invnorm * tail
    if not z < 1:
        raise ArithmeticError(f"stabilized matrix failed the disk Neumann bound: {z}")
    snorm = invnorm / (1 - z)
    x = [MatrixBall(base @ b.value)]
    y = [MatrixBall(v.value @ base)]
    for k in range(1, vector_degree + 1):
        js = range(1, min(k, len(a) - 1) + 1)
        x.append(MatrixBall(-base @ sum(s[j].value @ x[k - j].value for j in js)))
        y.append(MatrixBall(-sum(y[k - j].value @ s[j].value for j in js) @ base))
    xn = sum(i.norm for i in x)
    yn = sum(i.norm for i in y)
    rx = poly_residual(s, x, b) + xn * tail
    ex = snorm * rx
    ey = snorm * (poly_residual(y, s, v) + yn * tail)
    eg = min((v.norm * ex).upper(), ((yn + ey) * rx).upper())
    detector = [-(v @ item) for item in x]
    detector[0] = detector[0] + MatrixBall([[1]])
    linear = (abs(arb(float(detector[1].value[0, 0]))) - detector[1].error).lower()
    remainder = detector[0].total() + sum(d.total() for d in detector[2:]) + eg
    if not linear > remainder:
        raise ArithmeticError(f"scalar Rouché inequality failed: {linear} <= {remainder}")
    inverse = snorm + (xn + ex) * (yn + ey) / (linear - remainder)
    if arcs:
        if arcs < 2 or arcs % 2:
            raise ValueError("the circle subdivision must be positive and even")
        local = arc_bound(detector, inv, x, y, ex, ey, eg, snorm, z, arcs)
        if local is not None:
            inverse = min(inverse.upper(), local.upper())
    return {
        "stabilized_disk_defect_upper": upper(z),
        "stabilized_inverse_norm_upper": upper(snorm),
        "detector_linear_term_lower": float(np.nextafter(float(linear), -np.inf)),
        "detector_remainder_upper": upper(remainder),
        "boundary_inverse_norm_upper": upper(inverse),
        "same_chart_perturbation_strict_threshold": float(
            np.nextafter(float((1 / inverse).lower()), -np.inf)
        ),
        "disk_winding": 1,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refinement", type=int, default=1)
    cli.add_argument("--degree", type=int, default=8)
    cli.add_argument("--bits", type=int, default=160)
    args = cli.parse_args()
    if args.degree < 2:
        cli.error("degree must be at least two")
    with ctx.workprec(args.bits):
        data = json.loads(FIXTURE.read_text())
        s, tail = taylor(data, COARSE, args.refinement, args.degree)
        report = {
            "model": "backward Euler stationary surrogate on the normalized trial",
            "retained_dimension": len(s[0].value),
            "source_refinement": args.refinement,
            "center": "73/200",
            "radius": "1/20",
            "taylor_degree": args.degree,
            "precision_bits": args.bits,
            "disk_taylor_tail_upper": upper(tail),
            **winding(s, tail),
        }
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
