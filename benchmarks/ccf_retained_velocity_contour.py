# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Verify the retained stationary CCF contour with continuous source integrals.

The dyadic Taylor midpoint polynomial serves as a finite-dimensional pencil.
The source quadrature radii, analytic Taylor remainder and an optional uniform
profile perturbation transfer its determinant winding to the exact matrix of
retained velocity traces. The unresolved spatial complement is separate.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ccf_real_reference import COARSE, FINE, coefficients
from ccf_schur_profile import FIXTURE
from ccf_spectral_coefficients import taylor_matrices
from ccf_velocity_contour import C, MatrixBall, R, upper, winding
from flint import arb, ctx


def midpoint_digest(mats):
    """SHA-256 of row-major little-endian float64 Taylor coefficients in order."""
    digest = hashlib.sha256()
    for coefficient in mats:
        digest.update(np.ascontiguousarray(coefficient, dtype="<f8").view(np.uint8))
    return digest.hexdigest()


def midpoint_winding(mats, arcs):
    return {
        "midpoint_coefficients_sha256": midpoint_digest(mats),
        "midpoint_polynomial": winding([MatrixBall(m) for m in mats], arb(0), arcs=arcs),
    }


def retained_winding(mats, radii, tail, profile_error="0", arcs=128):
    """Certify the normalized trial and any analytic profile perturbation."""
    if not np.isfinite(radii).all() or not np.isfinite(tail).all():
        raise ArithmeticError("nonfinite velocity integration error")
    if np.any(radii < 0) or np.any(tail < 0) or not arb(profile_error) >= 0:
        raise ValueError("operator error bounds must be nonnegative")
    if radii.shape != (len(mats), len(tail)) or any(
        m.shape != (len(tail), len(tail)) for m in mats
    ):
        raise ValueError("velocity Taylor coefficients and radii must have matching dimensions")
    proof = midpoint_winding(mats, arcs)
    # The same row supplies every coefficient of the analytic matrix error.
    err = max(
        (arb(float(tail[j])) + sum(arb(float(r)) for r in radii[:, j])).upper()
        for j in range(len(tail))
    )
    tot = err + arb(profile_error)
    norm = arb(proof["midpoint_polynomial"]["boundary_inverse_norm_upper"])
    if not norm * tot < 1:
        raise ArithmeticError(f"retained contour transfer failed: {norm} * {tot} >= 1")
    inverse = norm / (1 - norm * tot)
    return {
        **proof,
        "integration_and_taylor_error_upper": upper(err),
        "profile_error_upper": upper(arb(profile_error)),
        "exact_retained_boundary_inverse_norm_upper": upper(inverse),
        "remaining_uniform_perturbation_strict_threshold": float(
            np.nextafter(float((1 / inverse).lower()), -np.inf)
        ),
        "retained_disk_winding": 1,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mesh", choices=("coarse", "fine"), default="coarse")
    cli.add_argument("--refinement", type=int, default=16)
    cli.add_argument("--degree", type=int, default=5)
    cli.add_argument("--arcs", type=int, default=128)
    cli.add_argument("--bits", type=int, default=160)
    cli.add_argument(
        "--midpoint-only", action="store_true", help="certify degree of the stored polynomial alone"
    )
    cli.add_argument(
        "--coefficient-table", type=Path, help="reuse a saved ccf_spectral_coefficients table"
    )
    # Uniform disk error established for the exact profile by the
    # refinement-64 CCF contraction and stationary velocity transfer.
    cli.add_argument("--profile-error", default="0.000178")
    args = cli.parse_args()
    if args.degree < 2:
        cli.error("degree must be at least two")
    with ctx.workprec(args.bits):
        data = json.loads(FIXTURE.read_text())
        counts = COARSE if args.mesh == "coarse" else FINE
        if args.coefficient_table is None:
            prep = coefficients(data, counts, args.refinement)
            mats, radii, tail = taylor_matrices(prep, args.degree)
        else:
            with np.load(args.coefficient_table, allow_pickle=False) as table:
                mats, radii, tail = table["coeffs"], table["radii"], table["tail"]
                if not (
                    tuple(table["counts"]) == counts
                    and len(mats) == args.degree + 1
                    and int(table["refinement"]) == args.refinement
                    and str(table["center"]) == "0.365"
                    and str(table["radius"]) == "0.05"
                ):
                    raise ValueError("table metadata disagrees with selected chart or disk")
        result = (
            midpoint_winding(mats, args.arcs)
            if args.midpoint_only
            else retained_winding(mats, radii, tail, args.profile_error, args.arcs)
        )
        print(
            json.dumps(
                {
                    "mesh": args.mesh,
                    "retained_dimension": len(tail),
                    "refinement": args.refinement,
                    "taylor_degree": args.degree,
                    "center": str(C),
                    "radius": str(R),
                    "precision_bits": args.bits,
                    **result,
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
