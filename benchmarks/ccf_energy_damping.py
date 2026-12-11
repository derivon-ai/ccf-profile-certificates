# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose the physical transport damping D theta'/theta at the validated CCF profile."""

import argparse
import hashlib
import json

from ccf_picard_inverse import disk_fields, normalized_inverse_center, potential_values, tail_fields
from ccf_schur_profile import FIXTURE
from flint import arb, ctx, fmpq


def damping_floor(data, drift_error, rate_error, panels=128, left=-10, right=14):
    """Assume errors on the exactly normalized reference rate and d=1+lambda-U/y."""
    if panels < 1 or not left < 0 < right or not (drift_error >= 0 and rate_error >= 0):
        raise ValueError("require positive panel count, both tails and nonnegative input radii")
    blocks, _, moment = normalized_inverse_center(data)
    b = 2 * moment - 1
    c = 1 / (b + rate_error) - fmpq(11, 20)
    if not 0 < c < 1:
        raise ArithmeticError("theta log derivative requires 0<alpha-sigma<1")

    def factor(y):
        return (1 + c * y * y) / (1 + y * y)

    _, first, second = disk_fields(blocks, arb(0), arb(0))
    yl, yr = arb(left).exp(), arb(right).exp()
    # U_c'(0)=H Omega_c(0)=moment and |U_c''|<=second. The same
    # velocity bound on the far ray follows from the rational potential.
    origin = ((moment - 1 - second * yl / 2 - drift_error) * factor(yl)).lower()
    vu = tail_fields(blocks, yr, b, arb(1))[0]
    exterior = ((b - vu - drift_error) * c).lower()
    low = min(origin, exterior)
    interior = None
    half = arb(fmpq(1, 2 * panels))
    for j in range(left, right):
        start, stop = arb(j).exp(), arb(j + 1).exp()
        vu, hu, *_ = tail_fields(blocks, start, b, arb(1))
        sec = disk_fields(blocks, start, arb(0))[2]
        dwide = min((second * stop / 2).upper(), (2 * first).upper(), (vu + hu).upper())
        for i in range(panels):
            mid = arb(j) + fmpq(2 * i + 1, 2 * panels)
            y = mid.exp()
            signal, potential = potential_values(blocks, y)
            velocity = -potential.imag / y
            # d'_q=U/y-H Omega. Enclose both terms around the panel midpoint.
            local = (abs(velocity - signal.real) + dwide * half + sec * y * half.expm1()).upper()
            floor = (b - velocity - drift_error - min(dwide, local) * half).lower()
            if not floor > 0:
                raise ArithmeticError("drift unresolved on a log panel")
            # factor(q) decreases because c<1, so its lower endpoint value
            # for the full panel occurs at the larger y.
            bound = (floor * factor((mid + half).exp())).lower()
            interior = bound if interior is None else min(interior, bound)
    low = min(low, interior)
    if not low > 0:
        raise ArithmeticError("positive transport damping was not verified")
    return {
        "origin_lower": origin,
        "finite_lower": interior,
        "exterior_lower": exterior,
        "damping_lower": low,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, default=128)
    args = parser.parse_args()
    ctx.prec = 160
    raw = FIXTURE.read_bytes()
    certificate = json.loads(FIXTURE.with_name("ccf_whole_line_cpu.json").read_text())
    if hashlib.sha256(raw).hexdigest() != certificate["profile_fixture_sha256"]:
        raise ValueError("profile fixture differs from the certified background")
    profile = certificate["profile"]
    result = damping_floor(
        json.loads(raw),
        arb(profile["drift_error_upper"]).upper(),
        arb(profile["rate_error_upper"]).upper(),
        args.panels,
    )
    for key, value in result.items():
        print(f"{key} = {value}")


if __name__ == "__main__":
    main()
