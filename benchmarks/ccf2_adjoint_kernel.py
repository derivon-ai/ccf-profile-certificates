# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Verified action of the adjoint stationary logarithmic velocity kernel.

With k(z)=exp(z) log(coth(|z|/2))/pi, each source cell [a,b] contributes
beta * integral_a^b [k(t-q)-2/pi] dq. Input coordinates and coefficients
are interpreted as exact binary64. The result includes all kernel, polynomial
interpolation, coordinate-subtraction, BLAS, and accumulation rounding errors.

P has derivative k-2/pi. The bounded part F=P+(2/pi) min(z,0) is

    2/pi - sum_{j>=1} exp(-2jz)/(pi*j*(2j+1))    for Re z>0,
    sum_{j>=1} exp(2jz)/(pi*j*(2j-1))             for Re z<0.

Each series is bounded by 1 on its half-plane. A target interval of length
h a distance at least h from a source interval can thus use a Bernstein
ellipse of parameter 5. Its analytic extension only reaches 0.8h past either
target endpoint. Approximation is in the target variable and has no dependence
on the number of source knots. The affine contribution to the resulting
matrix action is the negative suffix integral from the target to the right
edge. All blocks touching the log singularity use the primitive directly.
"""

import numpy as np
from ccf_compressed_kernel import CertifiedKernel
from ccf_output_roundoff import kernel_primitive
from flint import arb, ctx

UNIT = 2.0**-53
C0 = 2 / np.pi
CUT = 20.0


def gamma(n):
    # Double the usual n*u/(1-n*u) to enclose the binary64 evaluation itself.
    if n * UNIT >= 0.1:
        raise ValueError("arithmetic path too long")
    return 2 * n * UNIT


def number(x):
    a = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError("nonfinite kernel input")
    return a


class Primitive:
    """Regularized primitive and affine-subtracted bounded primitive."""

    def __init__(self):
        self.kernel = CertifiedKernel()
        with ctx.workprec(192):
            if not abs(arb(C0) - 2 / arb.pi()) < 2 * UNIT:
                raise ArithmeticError("unexpected binary64 constant")
        # |z|<=192. Subtracting the affine branch of the Arb-Taylor evaluator on
        # |z|<=20 costs <= 3*u*(2*20/pi+1). On remote regions the residual is
        # bounded by exp(-40)/(1-exp(-40)). Bound P at the rounded difference:
        # for |z|<1, |z|e^z log coth(|z|/2)/pi < 2; above 1 both derivatives
        # have absolute value <2. Relative subtraction error costs <= 400*u.
        self.bounded_error = np.nextafter(self.kernel.error_upper + 64 * UNIT, np.inf)
        self.coordinate_error = 400 * UNIT
        self.regular_error = self.bounded_error + 600 * UNIT

    def bounded(self, z):
        z = number(z)
        x = z.ravel()
        if np.any(np.abs(x) > 192):
            raise ValueError("kernel coordinates outside verified range")
        out = np.where(x > 0, C0, 0.0)
        local = np.flatnonzero(np.abs(x) <= CUT)
        for start in range(0, len(local), 32768):
            i = local[start : start + 32768]
            a = x[i]
            tiny = (a != 0) & (np.abs(a) < 2**-48)
            w = -self.kernel(np.where(tiny, 0.0, a)) + C0 * np.minimum(a, 0)
            if np.any(tiny):
                with ctx.workprec(192):
                    for u in np.unique(a[tiny & (np.abs(a) >= 2**-100)]):
                        val = (
                            -kernel_primitive(arb(float(u)))
                            + 2 * min(arb(float(u)), arb(0)) / arb.pi()
                        )
                        w[a == u] = float(val)
                        if not abs(val - arb(float(val))) < 2 * UNIT:
                            raise ArithmeticError("unresolved near-coincident kernel arguments")
                    # On |z|<2^-100, integrate k over the short segment.
                    # Its mass is <= 2 |z| (2+log(4/|z|)) < 2^-90.
            out[i] = w
        return out.reshape(z.shape)

    def preg(self, z):
        z = number(z)
        return self.bounded(z) - C0 * np.minimum(z, 0), self.regular_error

    def difference(self, t, q):
        vals, err = self.preg(number(t) - number(q))
        return vals, err + self.coordinate_error


def cardinal(points, degree):
    """Evaluate cardinal polynomials on exactly the stored rounded nodes."""
    t = np.asarray(points)
    left, right = t[0], t[-1]
    roots = (1 - np.cos(np.pi * np.arange(degree + 1) / degree)) / 2
    nodes = left + (right - left) * roots
    nodes[0], nodes[-1] = left, right
    if np.any(np.diff(nodes) <= 0):
        raise ArithmeticError("coincident interpolation nodes")
    exponent = int(np.frexp(right - left)[1])
    diff = np.ldexp(t[:, None] - nodes[None, :], -exponent)
    den = np.ldexp(nodes[:, None] - nodes[None, :], -exponent)
    np.fill_diagonal(den, 1)
    den = den.prod(axis=1)
    leftp = np.cumprod(diff, axis=1)
    rightp = np.cumprod(diff[:, ::-1], axis=1)[:, ::-1]
    # Every exact factor has magnitude <=1. This check excludes underflow
    # (zeros are allowed only at coincident coordinates).
    for prod, zeros in (
        (leftp, np.maximum.accumulate(diff == 0, axis=1)),
        (rightp, np.maximum.accumulate((diff == 0)[:, ::-1], axis=1)[:, ::-1]),
        (den, np.zeros(len(den), bool)),
    ):
        if np.any((abs(prod) < 1e-250) & ~zeros):
            raise ArithmeticError("underflow in cardinal products")
    weights = np.ones_like(diff)
    weights[:, 1:] *= leftp[:, :-1]
    weights[:, :-1] *= rightp[:, 1:]
    exact_zeros = np.any(diff == 0, axis=1)[:, None] & (diff != 0)
    if np.any((abs(weights) < 1e-250) & ~exact_zeros):
        raise ArithmeticError("underflow in cardinal pair products")
    weights /= den
    # Each exact cardinal product is enclosed by its computed value times
    # (1 +/- gamma(6*d+8)), including all subtractions, products, and division.
    leb = np.nextafter(abs(weights).sum(axis=1).max() * (1 + gamma(10 * degree + 20)), np.inf)
    if not leb <= 10:
        raise ArithmeticError("poorly separated interpolation nodes")
    return nodes, weights, leb


class Convolver:
    def __init__(self, q_edges, t_targets, degree=24, *, primitive=None):
        self.edges, self.targets = e, t = number(q_edges), number(t_targets)
        if (
            e.ndim != 1
            or t.ndim != 1
            or len(e) < 2
            or not len(t)
            or np.any(np.diff(e) <= 0)
            or np.any(np.diff(t) < 0)
            or np.max(abs(e)) > 96
            or np.max(abs(t)) > 96
            or not 10 <= degree <= 32
        ):
            raise ValueError("expected sorted binary64 coordinates in [-96,96] and degree 10..32")
        self.primitive = Primitive() if primitive is None else primitive
        self.degree = degree
        self.blocks = []
        self.errors = np.zeros(len(e) - 1)
        self.paths = np.zeros(len(e) - 1)
        visits = np.zeros(len(t), dtype=np.int32)
        cards = {}
        zero_tail = 1e-17  # 2 exp(-40)/(1-exp(-40)) < 1e-17.

        def block(i, j, a, b):
            qt, qs = t[i:j], e[a : b + 1]
            zmin = np.nextafter(qt[0] - qs[-1], -np.inf)
            zmax = np.nextafter(qt[-1] - qs[0], np.inf)
            if zmin >= CUT or zmax <= -CUT:
                self.errors[a:b] = np.maximum(self.errors[a:b], zero_tail)
                return
            width = np.nextafter(qt[-1] - qt[0], np.inf)
            gap = max(zmin, -zmax)
            compress = j - i > degree + 1 and b - a > degree and gap >= width
            if not compress and j - i > 32 and b - a > 24:
                if width > qs[-1] - qs[0] or j - i > 2 * (b - a):
                    m = (i + j) // 2
                    block(i, m, a, b)
                    block(m, j, a, b)
                else:
                    m = (a + b) // 2
                    block(i, j, a, m)
                    block(i, j, m, b)
                return
            interp = None
            pts = qt
            leb = 1.0
            error = 0.0
            if compress:
                if (i, j) not in cards:
                    cards[i, j] = cardinal(qt, degree)
                pts, interp, leb = cards[i, j]
                # The Bernstein ellipse with rho=5 extends 0.8*width from
                # either endpoint. On either half-plane the bounded primitive
                # has modulus <1, by its absolutely convergent exponential series.
                # Chebyshev truncation error <=2/[(5-1)*5^degree], twice for
                # the two cell endpoints, followed by interpolation projection.
                error = (1 + leb) / 5.0**degree
            f = self.primitive.bounded(pts[:, None] - qs[None, :])
            weights = f[:, :-1] - f[:, 1:]
            mag = np.max(abs(weights), axis=0)
            up = leb * mag
            # Coefficientwise comparison with the exact represented cell integral.
            # The cardinal roundoff multiplies the actual difference, avoiding
            # a near-diagonal loss on very small source cells.
            error = (
                error
                + 2
                * leb
                * (self.primitive.bounded_error + self.primitive.coordinate_error + 2 * UNIT)
                + up * gamma(6 * degree + 12 if compress else 1)
            )
            roundoff = up * gamma(b - a + degree + 5)
            self.errors[a:b] = np.maximum(self.errors[a:b], (error + roundoff) * (1 + 64 * UNIT))
            self.paths[a:b] = np.maximum(self.paths[a:b], up * (1 + 64 * UNIT))
            self.blocks.append((slice(i, j), slice(a, b), interp, weights))
            visits[i:j] += 1

        block(0, len(t), 0, len(e) - 1)
        self.visits = int(visits.max())
        self.errors = (self.errors + gamma(self.visits + 10) * self.paths) * (
            1 + 64 * UNIT
        ) + 1e-240
        self.lebesgue = max((v[2] for v in cards.values()), default=1)
        # Exact affine contribution: -(2/pi) integral_{q>t} beta(q) dq.
        self.index = np.clip(np.searchsorted(e, t, side="right") - 1, 0, len(e) - 2)
        self.width = np.diff(e)
        self.partial = np.maximum(0, e[self.index + 1] - np.maximum(t, e[self.index]))

    def preg(self, z):
        return self.primitive.preg(z)

    def difference(self, t, q):
        return self.primitive.difference(t, q)

    def apply(self, beta):
        beta = number(beta)
        if beta.ndim != 2 or len(beta) != len(self.width):
            raise ValueError("beta must have one row per source cell")
        out = np.zeros((len(self.targets), beta.shape[1]))
        for t, s, interp, w in self.blocks:
            v = w @ beta[s]
            out[t] += v if interp is None else interp @ v
        mass = beta * self.width[:, None]
        suffix = np.vstack((np.cumsum(mass[::-1], axis=0)[::-1], np.zeros((1, beta.shape[1]))))
        affine = suffix[self.index + 1] + self.partial[:, None] * beta[self.index]
        out -= C0 * affine
        # Error relative to signed affine integral, including width and
        # partial-cell subtraction, suffix sums, constant and final subtraction.
        # Gamma bounds above assume normal relative arithmetic. The absolute
        # allowance dominates all possible gradual underflow, including its
        # amplification by beta via the per-coefficient 1e-240 term.
        err = (
            self.errors @ abs(beta)
            + gamma(len(beta) + 12) * np.sum(abs(mass), axis=0)
            + gamma(4) * np.max(abs(out), axis=0)
            + 1e-190
        )
        if not (np.isfinite(out).all() and np.isfinite(err).all()):
            raise ArithmeticError("overflow in signed convolution")
        return out, np.nextafter(err * (1 + gamma(len(beta) + 20)), np.inf)
