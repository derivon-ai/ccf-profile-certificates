# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Validated polynomial charts of the normalized CCF2 density and velocity on physical cells."""

import json
from pathlib import Path

from ccf2_interval_proof import FIXTURE
from ccf2_patch_flux import Flux, absolute_sum, cosines, roots
from flint import arb, arb_poly, ctx, fmpq


def real_polynomial(values):
    """Chebyshev interpolation with coefficient uncertainty carried in sup norm."""
    n = len(values)
    cs = cosines(n)
    previous, current = arb_poly([]), arb_poly([1])
    x = arb_poly([0, 1])
    out = arb_poly([])
    error = arb(0)
    for k in range(n):
        v = (
            sum(y * cs[((2 * j + 1) * k) % (4 * n)] for j, y in enumerate(values))
            * (2 if k else 1)
            / n
        )
        out += v.mid() * current
        error += v.rad()
        previous, current = current, x if not k else 2 * x * current - previous
    return out, error.upper()


class Chart:
    def __init__(self, model):
        self.flux = Flux(model)
        for p in self.flux.sources:
            cs = p.p.coeffs()
            p.hquot = arb_poly(
                [
                    sum(2 * cs[i + j + 1] / (j + 1) for j in range(0, len(cs) - i - 1, 2))
                    for i in range(len(cs) - 1)
                ]
            )
            p.far_derivative = p.far_series.derivative()

    def point(self, y, active):
        f = self.flux
        pot, deriv = f.block_fields(y)
        u, hil, rho = -pot.imag, -deriv.imag, deriv.real
        if active:
            rho -= active.p((y - arb(active.mid)) / arb(active.half))
        for p in f.sources:
            q = (y - arb(p.mid)) / arb(p.half)
            if abs(q) > 3:
                inv = 1 / q
                u += (
                    p.mass * abs(y - arb(p.mid)).log() + p.far_series(inv) + arb(0, p.error.upper())
                ) / arb.pi()
                # Geometric Cauchy kernel tail after the leading mass and moments 1..order.
                err = p.variation / (2 * arb(p.half) * 3 ** (p.order + 1))
                hil += (
                    (p.mass - inv * p.far_derivative(inv)) * inv / arb(p.half) + arb(0, err.upper())
                ) / arb.pi()
            else:
                left, right = abs(y - arb(p.left)), abs(y - arb(p.right))
                # Nodes are strictly inside chart cells; chart edges include all knots.
                ll, lr = left.log(), right.log()
                anti = p.anti(q)
                u += arb(p.half) * (anti * ll + (p.q_one - anti) * lr - p.quot(q)) / arb.pi()
                hil += (p.p(q) * (ll - lr) - p.hquot(q)) / arb.pi()
        return tuple(f.scale * v for v in (rho, u / y, hil))

    def bounds(self, c, h, active):
        """Bound the analytic remainder on |y-c|<=3h and omitted logs on the real cell."""
        radius = 3 * h
        if c <= radius:
            return None
        f = self.flux
        y = arb_poly([arb(c), arb(radius)])
        pot = density = arb(0)
        for s, shift, p, poly, dpoly in f.prepared:
            t = (1 + ((arb(c) - shift) / s) ** 2).sqrt()
            lo, hi = t - arb(radius) / s, t + arb(radius) / s
            if not (lo > 0 and (arb(radius) < s or abs(arb(c) - shift) > arb(radius))):
                return None
            w = 1 + 2 * arb(radius) / (s * t * lo)
            for power, coeff, scale, kind in [(p, poly, s, 0), (p - 1, dpoly, 1, 1)]:
                val = (
                    scale
                    * max((lo**power).upper(), (hi**power).upper())
                    * sum(abs(v) * w**j for j, v in enumerate(coeff.coeffs()))
                )
                if kind:
                    density += val
                else:
                    pot += val
        hil = density
        if active:
            density += absolute_sum(active.p((y - arb(active.mid)) * arb(1 / active.half)))
        singular = set()
        for p in f.sources:
            distance = max(p.left - c, c - p.right)
            if distance > radius:
                gap, far = (
                    arb(distance - radius),
                    arb(max(abs(c - p.left), abs(c - p.right)) + radius),
                )
                pot += (
                    p.variation
                    * (max(abs(gap.log()).upper(), abs(far.log()).upper()) + arb.pi())
                    / arb.pi()
                )
                hil += p.variation / gap / arb.pi()
                continue
            q = (y - arb(p.mid)) * arb(1 / p.half)
            hp, up = p.p(q), p.anti(q)
            hil += absolute_sum(p.hquot(q)) / arb.pi()
            pot += arb(p.half) * absolute_sum(p.quot(q)) / arb.pi()
            for edge, u in [(p.left, up), (p.right, p.q_one - up)]:
                d = abs(c - edge)
                if d <= radius:
                    singular.add(edge)
                else:
                    log_bound = (
                        max(abs(arb(d - radius).log()).upper(), abs(arb(d + radius).log()).upper())
                        + arb.pi()
                    )
                    pot += arb(p.half) * absolute_sum(u) * log_bound / arb.pi()
                    hil += absolute_sum(hp) * log_bound / arb.pi()
        su = sh = arb(0)
        for edge in singular:
            extent = arb(abs(c - edge) + h)
            jump = arb_poly([])
            for sign, p in f.knots[edge]:
                q = arb_poly([arb((edge - p.mid) / p.half), extent / arb(p.half)])
                jump += sign * p.p(q)
            # These coefficients vanish by construction of the C^4 patch blending.
            if any(not jump[j].contains(0) for j in range(5)):
                raise ArithmeticError("unmatched density junction")
            for j in range(5, len(jump)):
                sh += abs(jump[j]) * (abs(extent.log()) + arb(1) / j) / arb.pi()
                su += (
                    extent
                    * abs(jump[j])
                    * (abs(extent.log()) + arb(1) / (j + 1))
                    / (arb.pi() * (j + 1))
                )
        return (
            [f.scale * density, f.scale * pot / arb(c - radius), f.scale * hil],
            [arb(0), f.scale * su / arb(c - h), f.scale * sh],
        )

    def cells(self, a, b, n, tolerance):
        c, h = (a + b) / 2, (b - a) / 2
        f = self.flux
        active = f.select(c)
        bounds = self.bounds(c, h, active)
        if bounds:
            # Ellipse parameter 4 fits in the radius-three disk. The n-root
            # interpolant aliases each omitted Chebyshev mode to one of norm <=1.
            # For arbitrary bounded removed log terms, ||I_n|| <= 2n-1 by the DCT.
            rem = [6 * M / 4**n + 2 * n * e for M, e in zip(*bounds, strict=True)]
            if max(v.upper() for v in rem) < tolerance * min(arb(1), arb(b)):
                vals = [self.point(arb(c) + arb(h) * t, active) for t in roots(n)]
                coeffs = [real_polynomial(v) for v in zip(*vals, strict=True)]
                if any(not p[0].is_finite() or not err.is_finite() for p, err in coeffs):
                    raise ArithmeticError(f"unresolved finite chart at {c}")
                yield (
                    a,
                    b,
                    [(poly, (u + err).upper()) for (poly, u), err in zip(coeffs, rem, strict=True)],
                )
                return
        if h < c * fmpq(1, 2**36):
            raise ArithmeticError(f"failed to resolve profile at {c}")
        yield from self.cells(a, c, n, tolerance)
        yield from self.cells(c, b, n, tolerance)

    def cover(self, left, right, n, tolerance):
        a, b = fmpq(2) ** left, fmpq(2) ** right
        edges = {fmpq(2) ** j for j in range(left, right + 1)}
        edges.update(k for k in self.flux.knots if a < k < b)
        edges = sorted(edges)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            yield from self.cells(lo, hi, n, tolerance)


def dump_chart(path, left, right, order=32, tolerance="2e-10"):
    import hashlib

    raw = FIXTURE.read_bytes()
    cc = Chart(json.loads(raw)["profile"])
    with path.open("w") as fp:
        print(
            json.dumps(
                dict(
                    sha=hashlib.sha256(raw).hexdigest(),
                    left=left,
                    right=right,
                    order=order,
                    tolerance=tolerance,
                )
            ),
            file=fp,
        )
        for a, b, fields in cc.cover(left, right, order, arb(tolerance)):
            row = [
                str(a),
                str(b),
                [[[v.str(24) for v in p.coeffs()], e.str(24)] for p, e in fields],
            ]
            print(json.dumps(row), file=fp, flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--left", type=int, default=-30)
    cli.add_argument("--right", type=int, default=55)
    cli.add_argument("--order", type=int, default=32)
    cli.add_argument("--tolerance", default="2e-10")
    cli.add_argument("--bits", type=int, default=256)
    args = cli.parse_args()
    with ctx.workprec(args.bits):
        dump_chart(args.path, args.left, args.right, args.order, args.tolerance)
