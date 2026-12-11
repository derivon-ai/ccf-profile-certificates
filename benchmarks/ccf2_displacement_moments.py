# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line rational sensors of the CCF2 patched profile, including confluent moments."""

import argparse
import hashlib
import json
from math import comb

from ccf2_interval_proof import FIXTURE, analytic_blocks, blended_panels, frozen_fields, rational
from flint import acb, acb_series, arb, ctx


def evaluate(coefficients, x):
    out = acb(0)
    for c in reversed(coefficients):
        out = out * x + c
    return out


class PanelTransform:
    """Integral of a polynomial in (y-mid)/half against dy/(y-z)."""

    def __init__(self, mid, half, polynomial, terms=192):
        self.mid, self.half = arb(mid), arb(half)
        self.coeff = polynomial.coeffs()
        self.quot = [
            sum(2 * c / (j + 1) for j, c in enumerate(self.coeff[i + 1 :]) if j % 2 == 0)
            for i in range(len(self.coeff) - 1)
        ]
        self.norm = 2 * sum(abs(c) for c in self.coeff)
        self.moments = [
            sum(2 * self.coeff[i] / (i + j + 1) for i in range(j % 2, len(self.coeff), 2))
            for j in range(terms)
        ]

    def __call__(self, z):
        q = (z - self.mid) / self.half
        jet = isinstance(q, acb_series)
        base = q[0] if jet else q
        if not abs(base) > 2:
            # For a pole off the real axis the path stays on one side of
            # the branch cut in these two endpoint logarithms.
            logs = (1 - q).log() - (-1 - q).log()
            return evaluate(self.coeff, q) * logs + evaluate(self.quot, q)
        inv = 1 / base
        count = len(self.moments)
        order = q.prec if jet else 1
        coeff = []
        for j in range(order):
            m = j + 1
            ratio = (1 + arb(j) / (count + 1)) * abs(inv)
            if not ratio < 1:
                raise ArithmeticError("unresolved moment series tail")
            poly = [comb(i + j, j) * v for i, v in enumerate(self.moments)]
            core = (-inv) ** m * evaluate(poly, inv)
            tail = self.norm * comb(count + j, j) * abs(inv) ** (count + m) / (1 - ratio)
            err = arb(0, tail.upper())
            coeff.append(core + acb(err, err))
        if not jet:
            return coeff[0]
        increment = acb_series([0, *[q[i] for i in range(1, order)]], prec=order)
        return evaluate(coeff, increment)


class ProfileMoments:
    def __init__(self, blocks, density_panels, normalization):
        self.blocks = blocks
        self.scale = normalization
        self.panels = []
        mass = arb(0)
        previous = 0
        for mid, half, poly in density_panels:
            if not (mid - half == previous and half > 0):
                raise ValueError("density panels must be contiguous from the origin")
            primitive = poly.integral()
            integral = arb(half) * (primitive - primitive(-1)) + mass
            self.panels.append(
                (PanelTransform(mid, half, poly), PanelTransform(mid, half, integral))
            )
            mass = integral(1)
            previous = mid + half
        self.mass = mass
        self.end = arb(previous)
        self.origin = self.analytic(acb(0))[1]

    @classmethod
    def from_model(cls, model):
        with ctx.workprec(max(1536, ctx.prec)):
            p = blended_panels(model)
            b = analytic_blocks(model)
            h0 = frozen_fields(p, b, arb(0), 0)[2]
            norm = (1 + arb(rational(model["rate"])) / 2) / h0
        return cls(b, [(m, h, -v) for m, h, v in p], norm)

    def analytic(self, z):
        derivative = potential = acb(0)
        for scale, center, power, coeff in self.blocks:
            t = 1 - acb(0, 1) * (z - center) / scale
            w = 2 / t - 1
            value = slope = acb(0)
            for c in reversed(coeff):
                slope, value = slope * w + value, value * w + c
            factor = t ** (power - 1)
            derivative += factor * (power * value - 2 * slope / t)
            potential += scale * t * factor * value
        return derivative, potential

    def moments(self, a, *, phase=True):
        """h_a=(2/π)∫yρ/(y²+a), w_a=∫(2∫₀ʸρ−yρ)/(y²+a)."""
        root = a.sqrt()
        r0 = root[0] if isinstance(root, acb_series) else root
        if not r0.real > 0:
            raise ValueError("poles must avoid the physical half-line")
        z = acb(0, 1) * root
        h, potential = self.analytic(z)
        comp = acb(0)
        integral = acb(0)
        for density, primitive in self.panels:
            comp += (density(z) + density(-z)) / arb.pi()
            if phase:
                integral += (primitive(z) - primitive(-z)) / z
        if not phase:
            return self.scale * (h + comp)
        if self.panels:
            integral += 2 * self.mass * (root / self.end).atan() / root
        w = arb.pi() * ((potential - self.origin) / root - (h + comp) / 2) + integral
        return self.scale * (h + comp), self.scale * w

    def boxes(self, a, epsilon):
        a = acb(a)
        if not epsilon >= 0:
            raise ValueError("the density radius must be nonnegative")
        h, w = self.moments(a)
        root = a.sqrt()
        loss = abs(root) / root.real
        power_mass = arb.pi() / (arb(2).sqrt() * abs(root).sqrt())
        eh = 2 * epsilon * loss * min(arb(3), power_mass.upper()) / arb.pi()
        ew = 5 * epsilon * loss * power_mass

        def inflate(z, e):
            r = arb(0, e.upper())
            return z + acb(r, arb(0) if a.imag.is_zero() else r)

        return inflate(h, eh), inflate(w, ew)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=256)
    args = ap.parse_args()
    raw = FIXTURE.read_bytes()
    with ctx.workprec(args.bits):
        m = ProfileMoments.from_model(json.loads(raw)["profile"])
        records = []
        for a in (acb(1), acb(16), acb(-18, 2), acb(2000000)):
            h, w = m.boxes(a, arb("1e-10"))
            records.append(dict(a=str(a), h=str(h), w=str(w)))
        print(
            json.dumps(
                dict(
                    fixture_sha256=hashlib.sha256(raw).hexdigest(),
                    conditional_density_radius="1e-10",
                    moments=records,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
