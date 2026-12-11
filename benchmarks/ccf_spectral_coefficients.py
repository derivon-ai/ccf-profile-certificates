# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose Taylor coefficients of the stationary CCF velocity matrix on a disk.

With mu=c+r*w, T=(d/dtau+c)^(-1)*c, k=lambda/c-1 and a=1/d, the
coefficient of w^j in K is (-r/c)^j M_phi (T^j+k*T^(j+1)) a, including
j=0. Each T is the same positive causal average. Apply its interval
transpose to the physical kernel weights for each retained trace, including
the independent origin moment. Enclosures are relative to the continuous
retained rational-background pencil, before any profile perturbation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ccf_output_roundoff import box
from ccf_real_reference import COARSE, FINE, FIXTURE, coefficients, velocity_masses
from flint import arb, ctx


def clock_transitions(prepared, center):
    """Positive comparisons for T acting on nonnegative source cell means."""
    _, _, alo, ahi = prepared["source"]
    dt = prepared["dt"]
    prefix = np.empty((2, 2, len(dt) + 1))
    prefix[:, :, 0] = 1
    atten, scale = np.empty((2, len(dt))), np.empty((2, len(dt)))
    for side, (decay, force) in enumerate(((ahi, alo), (alo, ahi))):
        integral = arb(0)
        for j, h in enumerate(dt):
            dx = arb(float(h))
            delta = center * arb(float(decay[j])) * dx
            integral += delta
            prefix[side, :, j + 1] = box((-integral).exp())
            low = (-delta).exp() if not side else arb(1)
            atten[side, j] = box(low)[side]
            scale[side, j] = box(center * arb(float(force[j])) * dx * low)[side]
    return prefix, atten, scale


def project(prepared, weights, shapes, side):
    n = len(prepared["trace"]) + 1
    row = np.zeros(n)
    for col in (0, 1):
        row += np.bincount(
            prepared["indices"][col], weights=weights * shapes[side, col], minlength=n
        )
    return row


def taylor_matrices(prepared, degree=5, center="0.365", radius="0.05"):
    """Return A=I-EKP coefficient midpoints, l1 row radii, and tail row bounds."""
    d = prepared
    c, rad = arb(center), arb(radius)
    rho, k = rad / c, d["rate"] / c - 1
    if not (0 <= degree <= 10 and 0 < rho < 1 and k > 0):
        raise ValueError("require positive kappa, 0<radius<center and degree 0..10")
    prefix, atten, scale = clock_transitions(d, c)
    n, cells = len(d["trace"]) + 1, len(d["dt"])
    # Each comparison maps a unit L-infinity cell input to a bound at most
    # sum(scale)+1. Positive sums incur a relative gamma bound at each
    # transpose. Subnormal absolute errors may be amplified once by the
    # reciprocal prefix, then by at most this operator norm per stage.
    if not (
        np.min(prefix) > 1e-90
        and np.max(scale.sum(axis=1)) < 999
        and cells < 10**6
        and d["glob"] < 100
    ):
        raise ArithmeticError("comparison outside summation error bounds")
    gamma = (16 * (degree + 3) * (cells + n) + 1024) * 2.0**-52
    philo, phihi, alo, ahi = d["source"]
    phipos = np.maximum([philo, phihi], 0)
    phineg = np.maximum(-philo, 0)
    klo, khi = box(k)
    powers = [box(rho**j) for j in range(degree + 1)]
    tail_factor = box(d["glob"] * (1 + k) * rho ** (degree + 1) / (1 - rho))[1]
    exterior = box(d["tail"])[1]
    mats = np.empty((degree + 1, n, n))
    radii = np.empty((degree + 1, n))
    tail = np.empty(n)
    for row in range(n):
        h0, h1, m1 = velocity_masses(d, row)
        multiplicity = np.empty((2, degree + 2, n))
        for side, (h, a) in enumerate(((h0, alo), (h1, ahi))):
            w = h * phipos[side]
            multiplicity[side, 0] = project(d, w * a, d["pm"], side)
            exterior_state = 0.0
            for j in range(1, degree + 2):
                # A lower image on cell i is A_lo W(left), an upper image
                # is W(left)+nu_hi*h*avg(input). The right endpoint obeys
                # the integrating-factor recurrence on these same cell means.
                acc = np.r_[np.cumsum((w * atten[side] * prefix[side, side, :-1])[::-1])[::-1], 0]
                future = acc[1:] / prefix[side, 1 - side, 1:]
                w = (future + (w if side else 0)) * scale[side]
                out = project(d, w * a, d["avg"], side)
                if side:
                    # Each T^j starts on the known two active exterior hats.
                    exterior_state += acc[0] * d["initial"]
                    out[[0, -1]] += exterior_state
                multiplicity[side, j] = out
        direct_error = np.sum(
            phipos[1] * ahi * (d["slope"] * m1 + d["curvature"] * d["dt"] ** 2 * h1 / 8)
        )
        signed_tail = d["glob"] * (h1 @ phineg + exterior)
        total_mass = h1 @ np.maximum(np.abs(philo), np.abs(phihi)) + exterior
        tail[row] = (1 + gamma) * tail_factor * total_mass + 1e-100
        for j, (pl, pu) in enumerate(powers):
            lo = pl * (multiplicity[0, j] + klo * multiplicity[0, j + 1])
            hi = pu * (multiplicity[1, j] + khi * multiplicity[1, j + 1])
            avg = (lo + hi) / 2
            mats[j, row] = avg if j % 2 else -avg
            if not j:
                mats[j, row, row] += 1
            absolute = pu * ((1 + khi) * signed_tail + (direct_error if j == 0 else 0.0))
            radii[j, row] = (
                np.sum(np.maximum(0, hi - lo)) / 2
                + absolute * (1 + gamma)
                + gamma * (1 + np.sum(lo + hi))
                + 1e-100
            )
    if not (np.isfinite(mats).all() and np.isfinite(radii).all() and np.isfinite(tail).all()):
        raise ArithmeticError("Taylor coefficient integration generated nonfinite bounds")
    return mats, radii, tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=["coarse", "fine"], default="coarse")
    parser.add_argument("--refinement", type=int, default=16)
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--table", type=Path, help="write the full coefficient table as numeric NPZ arrays"
    )
    args = parser.parse_args()
    ctx.prec = 160
    data = json.loads(FIXTURE.read_text())
    counts = COARSE if args.mesh == "coarse" else FINE
    prepared = coefficients(data, counts, args.refinement)
    mats, radii, tail = taylor_matrices(prepared, args.degree)
    if args.table:
        np.savez(
            args.table,
            coeffs=mats,
            radii=radii,
            tail=tail,
            counts=np.asarray(counts),
            refinement=np.asarray(args.refinement),
            center=np.asarray("0.365"),
            radius=np.asarray("0.05"),
        )
    gamma = (4 * len(tail) + 64) * 2.0**-52
    report = dict(
        mesh=args.mesh,
        refinement=args.refinement,
        dimension=len(tail),
        degree=args.degree,
        coefficient_row_radii_upper=radii.max(axis=1).tolist(),
        coefficient_norms_upper=(
            (np.abs(mats).sum(axis=-1) + radii).max(axis=1) * (1 + gamma)
        ).tolist(),
        retained_matrix_uniform_error_upper=float(np.max(radii.sum(axis=0) + tail) * (1 + gamma)),
        geometric_tail_upper=float(max(tail)),
    )
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
