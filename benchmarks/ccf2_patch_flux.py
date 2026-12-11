# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose the stationary integrated flux on contiguous intervals of the CCF2 fit.

Use Chebyshev roots for the flux numerator. On each cell remove the compact
potential's interior endpoint logarithms before invoking Cauchy's estimate.
At each such knot the coefficient of log|y-e| has a sixth-order zero since
both density pieces have the same four derivatives and value there.
"""

import argparse
import hashlib
import json
from functools import cache

from ccf2_interval_proof import FIXTURE, analytic_blocks, blended_panels, frozen_fields, rational
from flint import acb, acb_poly, arb, arb_poly, ctx, fmpq


def absolute_sum(poly):
    return sum((v.abs_upper() for v in poly.coeffs()), arb(0))


class Source:
    def __init__(self, mid, half, p):
        self.mid, self.half = mid, half
        self.left, self.right = mid - half, mid + half
        self.p = p
        self.anti = p.integral()
        self.anti -= self.anti(-1)
        self.q_one = self.anti(1)
        self.mass = arb(half) * self.q_one
        self.variation = 2 * arb(half) * absolute_sum(p)
        coeff = self.anti.coeffs()
        self.quot = arb_poly(
            [
                sum(
                    (2 * coeff[i + j + 1] / (j + 1) for j in range(0, len(coeff) - i - 1, 2)),
                    arb(0),
                )
                for i in range(len(coeff) - 1)
            ]
        )
        # Far logarithm uses moments of P against powers in [-1,1].
        ps = p.coeffs()
        self.order = 96
        self.far_series = arb_poly(
            [0]
            + [
                -arb(half)
                * sum((2 * ps[i] / (j + i + 1) for i in range(j % 2, len(ps), 2)), arb(0))
                / j
                for j in range(1, self.order + 1)
            ]
        )
        self.error = self.variation / ((self.order + 1) * 2 * 3**self.order)

    def velocity(self, y):
        q = (y - arb(self.mid)) / arb(self.half)
        if abs(q) > 3:
            return (
                self.mass * abs(y - arb(self.mid)).log()
                + self.far_series(1 / q)
                + arb(0, self.error.upper())
            )
        value = self.anti(q)
        # The corresponding coefficient vanishes identically at its own endpoint.
        distance_left, distance_right = abs(y - arb(self.left)), abs(y - arb(self.right))
        left = value * distance_left.log() if not distance_left.is_zero() else arb(0)
        right = (
            (self.q_one - value) * distance_right.log() if not distance_right.is_zero() else arb(0)
        )
        return arb(self.half) * (left + right - self.quot(q))


class Flux:
    def __init__(self, model):
        self.rate = arb(rational(model["rate"]))
        with ctx.workprec(max(ctx.prec, 1536)):
            p = blended_panels(model)
            self.blocks = analytic_blocks(model)
            self.scale = (1 + self.rate / 2) / frozen_fields(p, self.blocks, arb(0), 0)[2]
            if not arb("0.99999999") < self.scale < arb("1.00000001"):
                raise ArithmeticError("origin amplitude normalization did not resolve")
        self.sources = [Source(m, h, f) for m, h, f in p]
        self.sources += [Source(-m, h, -f(arb_poly([0, -1]))) for m, h, f in reversed(p)]
        self.prepared = []
        for s, c, power, coeff in self.blocks:
            z = acb_poly(coeff)
            derivative = power * z - acb_poly([1, 1]) * z.derivative()
            self.prepared.append((s, c, power, z, derivative))
        self.at_zero = self.block_fields(arb(0))[0].real
        self.knots = {}
        for panel in self.sources:
            self.knots.setdefault(panel.left, []).append((1, panel))
            self.knots.setdefault(panel.right, []).append((-1, panel))

    def block_fields(self, y):
        potential, derivative = acb(0), acb(0)
        for s, c, p, poly, dpoly in self.prepared:
            t = acb(1, -(y - c) / s)
            w = 2 / t - 1
            factor = t**p
            potential += s * factor * poly(w)
            derivative -= acb(0, 1) * factor / t * dpoly(w)
        return potential, derivative

    def fields(self, y, active):
        potential, derivative = self.block_fields(y)
        rho = -derivative.real
        area = self.at_zero - potential.real
        if active is not None:
            q = (y - arb(active.mid)) / arb(active.half)
            rho += active.p(q)
            area += arb(active.half) * active.anti(q)
        area += self.past
        vel = -potential.imag + sum((s.velocity(y) for s in self.sources), arb(0)) / arb.pi()
        return rho, area, vel

    def select(self, y):
        positive = [s for s in self.sources if s.left >= 0]
        self.past = sum((s.mass for s in positive if s.right <= y), arb(0))
        return next((s for s in positive if s.left <= y < s.right), None)

    def disk(self, c, h, active):
        """Modulus of analytic numerator with all close endpoint logs removed."""
        center, radius = arb(c), arb(3 * h)
        local = arb_poly([center, radius])
        pmax, dmax = arb(0), arb(0)
        for s, shift, p, poly, dpoly in self.prepared:
            magnitude = (1 + ((center - shift) / s) ** 2).sqrt()
            lo, hi = magnitude - radius / s, magnitude + radius / s
            if not lo > 0 or not (radius < s or abs(center - shift) > radius):
                return None
            # |2/t-1|=1 on the real axis. Use its excursion over this disk.
            w = 1 + 2 * radius / (s * magnitude * lo)
            for value, exp, coeff, fac in [(0, p, poly, s), (1, p - 1, dpoly, 1)]:
                bound = (
                    fac
                    * (lo**exp).max(hi**exp)
                    * sum((v.abs_upper() * w**j for j, v in enumerate(coeff.coeffs())), arb(0))
                )
                if value == 0:
                    pmax += bound
                else:
                    dmax += bound
        obs = pmax
        amax = abs(self.at_zero) + pmax + abs(self.past)
        if active is not None:
            q = (local - arb(active.mid)) * arb(1 / active.half)
            dmax += absolute_sum(active.p(q))
            amax += arb(active.half) * absolute_sum(active.anti(q))
        logs = {}
        for panel in self.sources:
            a, b = panel.left, panel.right
            distance = max(a - c, c - b)
            if distance > 3 * h:
                gap = arb(distance - 3 * h)
                high = arb(max(abs(a - c), abs(b - c)) + 3 * h)
                log_bound = abs(gap.log()).max(abs(high.log())) + arb.pi()
                obs += panel.variation * log_bound / arb.pi()
                continue
            q = (local - arb(panel.mid)) * arb(1 / panel.half)
            s = arb(panel.half)
            ant = panel.anti(q)
            obs += s * absolute_sum(panel.quot(q)) / arb.pi()
            for edge, poly in [(a, ant), (b, panel.q_one - ant)]:
                dist = abs(c - edge)
                if dist <= 3 * h:
                    logs[edge] = None
                else:
                    small, big = arb(dist - 3 * h), arb(dist + 3 * h)
                    size = abs(small.log()).max(abs(big.log())) + arb.pi()
                    obs += s * absolute_sum(poly) * size / arb.pi()
        # For real points, bound each removed endpoint term using the exact
        # junction difference re-expanded in units of the maximum distance.
        removed = arb(0)
        singular = []
        for edge in logs:
            extent = arb(abs(c - edge) + h)
            delta = arb_poly([arb(edge), extent])
            jump = arb_poly([])
            for sign, panel in self.knots[edge]:
                q = (delta - arb(panel.mid)) * arb(1 / panel.half)
                jump += sign * panel.p(q)
            # Compact density is C^4 by the matching endpoint jets of the
            # degree-nine transition. All coefficients up to degree four vanish.
            if any(not jump[j].contains(0) for j in range(5)):
                raise ArithmeticError("compact density endpoint jets disagree")
            primitive = arb_poly(
                [0] * 6 + [extent * jump[j] / (j + 1) for j in range(5, len(jump))]
            )
            singular.append((arb(edge), extent, primitive))
            for j in range(5, len(jump)):
                n = j + 1
                # max_{0<=u<=1} u^n |log u|=1/(e*n) <= 1/n.
                removed += extent * abs(jump[j]) * (abs(extent.log()) + arb(1) / n) / n
        full = (
            (1 + self.rate) * (abs(center) + radius) + self.scale * obs
        ) * dmax + self.rate * amax
        # Sobolev H^1(R) bound: ||barOmega||_infty <= sqrt(||barOmega||2 ||barOmega'||2).
        # Use the local analytic bound as well, without relying on the archived norm.
        return full.upper(), (self.scale * dmax * removed / arb.pi()).upper(), singular

    def prepare(self, a, b, degree, tol, depth=0):
        c, h = (a + b) / 2, (b - a) / 2
        active = self.select(c)
        disk = self.disk(c, h, active)
        if disk is None or not 2 * (disk[0] + disk[1]) / 4**degree < tol / 8:
            if depth >= 45:
                raise ArithmeticError(f"unresolved analytic disk on {a} .. {b}")
            return self.prepare(a, c, degree, tol, depth + 1) + self.prepare(
                c, b, degree, tol, depth + 1
            )
        major, removed, logs = disk
        order = degree
        while order > 28 and 2 * (major + removed) / 4 ** (order - 4) < tol / 8:
            order -= 4
        ts = roots(order)
        center, half = arb(c), arb(h)

        def singular(y):
            total = arb(0)
            for edge, extent, poly in logs:
                dist = y - edge
                if not dist.is_zero():
                    total += poly(dist / extent) * abs(dist).log()
            return self.scale * total / arb.pi()

        regular, density = [], []
        for t in ts:
            y = center + half * t
            rho, area, vel = self.fields(y, active)
            regular.append(
                ((1 + self.rate) * y - self.scale * vel + singular(y)) * rho - self.rate * area
            )
            density.append(rho)
        # Eval at roots encloses the exact interpolants. Restricting their
        # coefficients to their midpoints would invalidate the reconstruction.
        reg = interpolant(regular)
        profile = interpolant(density)
        uncertainty = arb(0, (2 * (major + removed) / 4**order).upper())

        def surrogate(y):
            t = (y - center) / half
            return reg(t) - profile(t) * singular(y) + uncertainty

        return self.scan(a, b, degree, tol, surrogate)

    def scan(self, a, b, degree, tol, surrogate, depth=0):
        c, h = (a + b) / 2, (b - a) / 2
        active = self.select(c)
        data = self.disk(c, h, active)
        if data is not None:
            major, removed, _ = data
            # D_N interpolation remainder from the monic product at Chebyshev roots:
            # |prod(y-y_j)| <= 2^(1-N) h^N. Disk of radius 2h about any
            # intermediate real point lies in the disk of radius 3h about c.
            lebesgue = 1 + 2 * arb(degree).log() / arb.pi()
            error = 2 * major / 4**degree + (1 + lebesgue) * removed
            if error < tol:
                return [self.cell(a, b, active, degree, error, lebesgue, surrogate)]
        if depth >= 45:
            raise ArithmeticError(f"failed analytic inclusion at {a} .. {b}")
        return self.scan(a, c, degree, tol, surrogate, depth + 1) + self.scan(
            c, b, degree, tol, surrogate, depth + 1
        )

    def cell(self, a, b, active, degree, error, lebesgue, surrogate):
        c, h = (a + b) / 2, (b - a) / 2
        values = []
        for t in roots(degree):
            y = arb(c) + arb(h) * t
            values.append(surrogate(y))
        low, high = min(x.lower() for x in values), max(x.upper() for x in values)
        if not all(v.is_finite() for v in values):
            raise ArithmeticError("nonfinite flux sample or interpolant radius")
        middle = (low + high) / 2
        residual = middle + arb(0, (lebesgue * (high - low) / 2 + error).upper())
        _, al, ul = self.fields(arb(a), active)
        _, ar, ur = self.fields(arb(b), active)
        if not (al < 0 and ar < 0):
            raise ArithmeticError("integrated odd density lacks a sign")
        # Fitted vorticity is strictly negative on the positive half-line.
        eta = residual / (self.rate * al.union(ar))
        if not eta > -1:
            raise ArithmeticError("the log-flux ratio lost positivity")
        # Bound the normalized drift by its known global floor and by integrating
        # |U'|=|H barOmega| <= sqrt(||barOmega||2 ||barOmega'||2) < 36.
        mlo = (
            (
                1
                + self.rate
                - self.scale * (ul + arb(0, (36 * arb(b - a)).upper())) / arb(a).union(arb(b))
            )
            .lower()
            .max(arb("0.01562499975"))
        )
        mhi = (
            1
            + self.rate
            - self.scale * (ul + arb(0, (36 * arb(b - a)).upper())) / arb(a).union(arb(b))
        ).upper()
        drift_endpoints = (1 + self.rate - self.scale * ul / arb(a)).union(
            1 + self.rate - self.scale * ur / arb(b)
        )
        width = arb(b - a)
        # The L2 norm of the Dirichlet Green kernel is at most h^(3/2)/(4 sqrt(3)).
        # The linear interpolant of U divided by y is a convex combination of
        # its endpoint U/y values. ||U''||2=||barOmega'||2<68.937.
        drift_linear = drift_endpoints + arb(
            0,
            (
                self.scale * arb("68.937") * width * width.sqrt() / (4 * arb(3).sqrt() * arb(a))
            ).upper(),
        )
        mlo = mlo.max(drift_linear.lower())
        mhi = mhi.min(drift_linear.upper())
        if not (mlo > 0 and mlo <= mhi):
            raise ArithmeticError("inconsistent positive drift enclosure")
        drift = mlo.union(mhi)
        increment = (arb(b) / arb(a)).log() * self.rate / drift * eta
        average = sum((w * v for w, v in zip(mean_weights(degree), values, strict=True)), arb(0))
        average += arb(0, error.upper())
        inverse = flux_reciprocal(al, ar, mlo, mhi, a, b)
        # Split H=1/(A*d*y) into its interval midpoint plus deviation. The
        # signed mean of the flux polynomial then survives integration.
        signed = arb(b - a) * (
            inverse.mid() * average + arb(0, (inverse.rad() * abs(residual)).upper())
        )
        if not (increment.is_finite() and signed.is_finite() and increment.overlaps(signed)):
            raise ArithmeticError("inconsistent or nonfinite signed flux increment")
        return a, b, eta, increment.intersection(signed), increment.union(arb(0))


@cache
def roots(n):
    return [arb.cos_pi_fmpq(fmpq(2 * j + 1, 2 * n)) for j in range(n)]


def flux_reciprocal(left_area, right_area, drift_floor, drift_ceiling, left, right):
    """Bound 1/(A*d*y) using positivity of -A, d and y before multiplication."""
    area_min, area_max = -left_area.upper(), -right_area.lower()
    if not (area_min > 0 and area_max > 0 and drift_floor > 0 and drift_ceiling > 0):
        raise ArithmeticError("positive factors of the integrated flux are unresolved")
    return (-1 / (area_min * drift_floor * arb(left))).union(
        -1 / (area_max * drift_ceiling * arb(right))
    )


@cache
def cosines(n):
    return [arb.cos_pi_fmpq(fmpq(j, 2 * n)) for j in range(4 * n)]


@cache
def mean_weights(n):
    """Average each cardinal polynomial on [-1,1] at first-kind Chebyshev roots."""
    table = cosines(n)
    return [
        (
            1
            + sum(
                (2 * table[((2 * j + 1) * k) % (4 * n)] / (1 - k * k) for k in range(2, n, 2)),
                arb(0),
            )
        )
        / n
        for j in range(n)
    ]


def interpolant(values):
    """Put midpoint Chebyshev coefficients in a polynomial, carrying radii in sup norm."""
    n = len(values)
    table = cosines(n)
    err = arb(0)
    result = arb_poly([])
    previous, current = arb_poly([0]), arb_poly([1])
    x = arb_poly([0, 1])
    for k in range(n):
        ck = (
            sum(
                (value * table[((2 * j + 1) * k) % (4 * n)] for j, value in enumerate(values)),
                arb(0),
            )
            * (1 if k == 0 else 2)
            / n
        )
        result += ck.mid() * current
        err += ck.rad()
        previous, current = current, (x if k == 0 else 2 * x * current - previous)
    uncertainty = arb(0, err.upper())
    return lambda t: result(t) + uncertainty


def run(a, b, n, tol):
    raw = FIXTURE.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "73d95ca37920f87c3f51eeb35a2125eba4bb0c300e08fd3f5a16a4ed93b0f4fa"
    ):
        raise ValueError("expected the profile with validated density, drift and Sobolev bounds")
    model = json.loads(raw)["profile"]
    flux = Flux(model)
    points = sorted({a, b, *(x for x in flux.knots if a < x < b)})
    cells = []
    for lo, hi in zip(points, points[1:], strict=False):
        # Source normalization divides by a small integrated density here.
        cell_tol = tol.min(arb("1e-23")) if hi <= rational(0.315) else tol
        part = flux.prepare(lo, hi, n, cell_tol)
        cells.extend(part)

    # r(b)-r(a) = G(b)-G(a)+integral(lambda*expm1(G)/d) dx.
    def endpoint(y):
        act = flux.select(y)
        rho, area, vel = flux.fields(arb(y), act)
        return ((((1 + flux.rate) * arb(y) - flux.scale * vel) * rho) / (flux.rate * area)).log()

    ga = endpoint(a)
    integral = worst = arb(0)
    for lo, _hi, eta, inc, partial in cells:
        possible = (eta.log1p() - ga + integral + partial) / (1 + arb(lo).max(1).log())
        worst = worst.max(abs(possible))
        integral += inc
    return dict(
        fixture_sha256=hashlib.sha256(raw).hexdigest(),
        left=str(a),
        right=str(b),
        cells=len(cells),
        degree=n,
        bits=ctx.prec,
        numerator_remainder_tolerance=tol.str(8),
        small_y_tolerance="min(tolerance,1e-23) through first transition ending at 0.315",
        left_G=ga.str(15),
        right_G=endpoint(b).str(15),
        integrated_correction=integral.str(15),
        anchored_weighted_displacement_upper=worst.upper().str(15),
        endpoint_displacement=(endpoint(b) - ga + integral).str(15),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--degree", type=int, default=80)
    parser.add_argument("--bits", type=int, default=384)
    parser.add_argument("--tolerance", default="1e-18")
    args = parser.parse_args()
    a, b = fmpq(args.left), fmpq(args.right)
    if not (0 < a < b and args.degree >= 8 and args.bits >= 256):
        raise ValueError("expected a positive interval, degree >= 8 and precision >= 256")
    with ctx.workprec(args.bits):
        print(json.dumps(run(a, b, args.degree, arb(args.tolerance)), indent=2))
