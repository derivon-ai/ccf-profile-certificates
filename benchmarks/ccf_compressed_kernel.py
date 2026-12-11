# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Certified kernel and cardinal values for the compressed CCF Simpson rule.

On each real half-line subtract the affine part of the regularized primitive.
In the right half-plane its remainder after adding 2/π has series
Σ exp(-2jz)/(πj(2j+1)). In the left half-plane the remainder after
subtracting 2z/π is -Σ exp(2jz)/(πj(2j-1)). Both sums have modulus <1.
This gives uniform Cauchy and Bernstein bounds without approaching the log
singularity at the origin. All interpolation nodes and arguments are dyadic.
"""

import argparse
import json

import numpy as np
from ccf_output_inverse import outward
from ccf_output_roundoff import kernel_primitive
from ccf_projected_rules import interpolation
from flint import arb, arb_series, ctx

TERMS = 12
FIRST = -48
LAST = 4  # Nonremote panel pairs satisfy |z| < 20 + 2*max(panel width) ≤ 22.


class CertifiedKernel:
    """Binary64 Horner evaluator with a verified uniform absolute error."""

    def __init__(self):
        # Positive F itself has |F|≤(2+Σ 1/(j(2j+1)))/π<1. The
        # affine negative branch contributes zero Cauchy tail for TERMS≥2.
        worst = arb(0)
        self.table = np.empty((2, LAST - FIRST + 1, 16, TERMS))
        old_cap = ctx.cap
        try:
            ctx.cap = max(TERMS, ctx.cap)
            with ctx.workprec(384):
                self.zero = float(kernel_primitive(arb(0)))
                worst = abs(arb(self.zero) - kernel_primitive(arb(0)))
                for sign in (0, 1):
                    for exponent in range(FIRST, LAST + 1):
                        half = arb(2) ** (exponent - 5)
                        for k in range(16):
                            z = arb_series([half * (33 + 2 * k), half], prec=TERMS)
                            t = (-z).exp()
                            if sign:
                                # F(-z), expanded in the positive |z| coordinate.
                                part = (t - 1) * (1 - t).log() - (t + 1) * (1 + t).log() - 2 * z
                            else:
                                it = z.exp()
                                part = (it - 1) * (1 - t).log() - (it + 1) * (1 + t).log()
                            jet = part / arb.pi()
                            cs = [float(jet[j]) for j in range(TERMS)]
                            self.table[sign, exponent - FIRST, k] = cs
                            mass = sum((2 * j + 1) * abs(arb(c)) for j, c in enumerate(cs))
                            rounding = sum(abs(arb(c) - jet[j]) for j, c in enumerate(cs))
                            # Each coefficient contributes after at most 2*TERMS
                            # binary64 operations on |u|≤1. The gamma inflation
                            # includes gradual underflow. On |u|≤32 the complex
                            # disk remains in one half-plane.
                            err = rounding + 2 * arb(2) ** -53 * mass + 4 * TERMS * arb(2) ** -1022
                            err += 1 / (arb(31) * 32 ** (TERMS - 1))
                            worst = max(worst.upper(), err.upper())
                self.error_upper = outward(worst.upper())
        finally:
            ctx.cap = old_cap

    def __call__(self, z):
        z = np.asarray(z, dtype=float)
        fraction, e = np.frexp(np.abs(z))
        nonzero = z != 0
        if not np.isfinite(z).all() or np.any(nonzero & ((e - 1 < FIRST) | (e - 1 > LAST))):
            raise ValueError("primitive argument outside certified dyadic octaves")
        # All transformations through coefficients selection are exact for
        # binary64 input, by power-of-two scaling and Sterbenz subtraction.
        fraction = np.where(nonzero, fraction, 0.5)
        k = (32 * fraction - 16).astype(np.intp)
        u = 64 * fraction - (33 + 2 * k)
        cs = self.table[(z < 0).astype(np.intp), np.where(nonzero, e - 1 - FIRST, 0), k]
        result = cs[..., -1]
        for j in range(TERMS - 2, -1, -1):
            result = result * u + cs[..., j]
        return np.where(nonzero, result, self.zero)


class CertifiedInterpolation:
    """Cardinal values on exact stored nodes, including finite Lebesgue bounds."""

    def __init__(self):
        self.reports = {}

    def __call__(self, points, degree):
        if degree not in (10, 16, 24):
            raise ValueError("unrecognized separation bucket")
        points = np.asarray(points, dtype=float)
        if points.ndim != 1 or not np.all((0 <= points) & (points <= 1)):
            raise ValueError("the cardinal sample points must lie in [0,1]")
        nodes, _ = interpolation(np.array([0.0]), degree)
        ns = [arb(float(v)) for v in nodes]
        if (
            nodes[0] != 0
            or nodes[-1] != 1
            or not np.array_equal(nodes * 2**24, np.rint(nodes * 2**24))
            or np.any(np.diff(nodes) <= 0)
        ):
            raise ArithmeticError("expected distinct dyadic interpolation nodes")
        weights = np.empty((len(points), degree + 1))
        error, lebesgue = arb(0), arb(0)
        with ctx.workprec(192):
            for k, value in enumerate(points):
                x = arb(float(value))
                cardinal = []
                for j, node in enumerate(ns):
                    term = arb(1)
                    for i, other in enumerate(ns):
                        if i != j:
                            term *= (x - other) / (node - other)
                    cardinal.append(term)
                weights[k] = [float(v) for v in cardinal]
                row_error = sum(
                    abs(v - arb(float(a))) for v, a in zip(cardinal, weights[k], strict=True)
                )
                error = max(error.upper(), row_error.upper())
                lebesgue = max(lebesgue.upper(), sum(abs(v) for v in cardinal).upper())
        self.reports[degree, len(points)] = {
            "cardinal_l1_evaluation_error_upper": outward(error),
            "sampled_lebesgue_constant_upper": outward(lebesgue),
        }
        return nodes, weights

    def kernel_error(self, refinement, primitive):
        """Uniform absolute error before source and target weighted sums."""
        errors = [arb(float(primitive.error_upper)), (-arb(40)).exp()]
        for d, rho, gap in ((24, 5, 1), (16, 16, 5), (10, 64, 30)):
            if (arb(rho) + 1 / arb(rho) - 2) / 4 >= gap:
                raise ArithmeticError("the Bernstein ellipse reaches the opposite half-plane")
            s = self.reports[d, refinement + 1]
            t = self.reports[d, 2 * refinement + 1]
            ls, lt = (arb(v["sampled_lebesgue_constant_upper"]) for v in (s, t))
            es, et = (arb(v["cardinal_l1_evaluation_error_upper"]) for v in (s, t))
            # Univariate degree-d Chebyshev truncation has sup error ≤E.
            # Apply source interpolation then target interpolation. At affine
            # terms both interpolation operators are exact in exact arithmetic.
            e = 2 / (arb(rho - 1) * arb(rho) ** d)
            approximation = ((1 + ls) + ls * (1 + lt)) * e
            basis = 64 * (es * (lt + et) + ls * et)
            evaluation = (ls + es) * (lt + et) * arb(primitive.error_upper)
            errors.append(approximation + basis + evaluation)
        return outward(max(x.upper() for x in errors))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--refinement", type=int, default=64)
    r = args.parse_args().refinement
    if r < 1 or r & (r - 1):
        raise ValueError("expected a positive dyadic refinement")
    kernel, cardinals = CertifiedKernel(), CertifiedInterpolation()
    with ctx.workprec(128):
        for d in (10, 16, 24):
            for n in (r, 2 * r):
                cardinals(np.arange(n + 1) / n, d)
        print(
            json.dumps(
                {
                    "refinement": r,
                    "primitive_evaluation_error_upper": kernel.error_upper,
                    "cardinal_bounds": {str(k): v for k, v in cardinals.reports.items()},
                    "uniform_tensor_primitive_error_upper": cardinals.kernel_error(r, kernel),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
