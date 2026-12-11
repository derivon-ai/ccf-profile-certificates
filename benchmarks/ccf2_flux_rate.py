# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Recover the CCF2 dilation rate from the integrated flux at regular physical points.

The fixed-field diagnostic does not use either stored mode or an origin rate
identity in its quotient. The continuum intervals assume an exact stationary
profile within the specified weighted density distance of the normalized fit.
"""

import argparse
import hashlib
import json
from fractions import Fraction

from ccf2_patch_flux import FIXTURE, Flux
from flint import arb, ctx, fmpq

FLUX_POINTS = ("1.73", "3.80", "6.21", "9.5", "16", "25")


def weighted_primitive(y):
    if y <= 1:
        return y**2 / 2
    return 2 * y.sqrt() - arb(3) / 2


def rate_ratio(y, omega, area, velocity):
    denominator = y * omega - area
    if denominator.contains(0):
        raise ArithmeticError("singular flux-rate observable")
    return (velocity - y) * omega / denominator


def rates(model, radius, abscissae):
    if not radius >= 0 or not radius.is_finite():
        raise ValueError("a finite nonnegative density radius is required")
    flux = Flux(model)
    shape = (3 * arb(3).log() + 8) / arb.pi()
    points = []
    joined = None
    for a in abscissae:
        if not a > 0:
            raise ValueError("positive dyadic or rational abscissa required")
        y = arb(a)
        omega, area, velocity = flux.fields(y, flux.select(a))
        fixed = rate_ratio(y, omega, area, velocity)

        def inflate(v, error):
            return flux.scale * v + arb(0, error.upper())

        # The positive odd log-velocity kernel maps t^(-1/2) to
        # 2 sqrt(y) in U. This follows from the boundary values of
        # (-iz)^(-1/2), whose real and imaginary parts coincide at y>0.
        e_omega = radius * min(y, (1 / y.sqrt()).upper())
        e_area = radius * weighted_primitive(y)
        e_vel = radius * min((y * shape).upper(), (2 * y.sqrt()).upper())
        omega_ball, area_ball = inflate(omega, e_omega), inflate(area, e_area)
        candidate = rate_ratio(y, omega_ball, area_ball, inflate(velocity, e_vel))
        # Subtract the reference equation before bounding the perturbation
        # of the quotient; the same local density occurs in both factors.
        reference = rate_ratio(y, flux.scale * omega, flux.scale * area, flux.scale * velocity)
        denom = abs(y * omega_ball - area_ball).lower()
        defect = (
            e_vel * abs(omega_ball)
            + abs((1 + reference) * y - flux.scale * velocity) * e_omega
            + abs(reference) * e_area
        ) / denom
        candidate = candidate.intersection(reference + arb(0, defect.upper()))
        joined = candidate if joined is None else joined.intersection(candidate)
        points.append((str(a), fixed, candidate))
    if joined is None:
        raise ValueError("one or more rate observations required")
    return points, joined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--radius", default="1e-10")
    p.add_argument("--points", nargs="+", default=FLUX_POINTS)
    args = p.parse_args()

    with ctx.workprec(384):
        data = FIXTURE.read_bytes()
        points, joined = rates(
            json.loads(data)["profile"],
            arb(args.radius).upper(),
            [fmpq(Fraction(v).numerator, Fraction(v).denominator) for v in args.points],
        )
        print(
            json.dumps(
                dict(
                    fixture_sha256=hashlib.sha256(data).hexdigest(),
                    density_radius=args.radius,
                    stationary_existence_verified=False,
                    conditional_rate_open_interval=[joined.lower().str(30), joined.upper().str(30)],
                    observations=[
                        dict(y=y, frozen_rate=a.str(24), conditional_rate=b.str(24))
                        for y, a, b in points
                    ],
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
