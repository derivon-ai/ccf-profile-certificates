# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Uniform boundary homotopy from the finite velocity trace to the CCF operator.

The inverse proposal is a real Laurent polynomial C(w), |w|=1. All four
matrices are chosen numerically and rounded onto a dyadic grid. The verified
residual uses the Taylor coefficients of the same retained pencil and the
signed kernel norm of each real proposal. Only correlation within each
output row is needed for the final two Neumann tests.
"""

import numpy as np
from ccf_output_inverse import proposal_digest
from ccf_spectral_matching import approximate_trace_pencil, signed_velocity_numerator
from flint import arb
from scipy.linalg import solve

SCALE = 2**24
EPS = np.finfo(float).eps


def proposals(data, counts):
    p = approximate_trace_pencil(data, -10, np.asarray(counts), 1)
    identity = np.eye(sum(counts) + 2)
    left, right = (solve(p(z), identity) for z in (0.315, 0.415))
    top = solve(p(0.365 + 0.05j), identity)
    values = {
        -1: (right - left - 2 * top.imag) / 4,
        0: (right + left + 2 * top.real) / 4,
        1: (right - left + 2 * top.imag) / 4,
        2: (right + left - 2 * top.real) / 4,
    }
    result = {}
    for j, v in values.items():
        x = np.rint(v * SCALE)
        if not np.isfinite(x).all() or np.max(np.abs(x)) >= 2**52:
            raise ArithmeticError("the Laurent inverse exceeds the dyadic range")
        result[j] = x.astype(np.int64)
    return result


def up(v):
    return np.nextafter(v, np.inf)


def row_sums(m):
    n = m.shape[1]
    return up(np.sum(np.abs(m), axis=1) * (1 + 4 * n * EPS) + n * np.finfo(float).tiny)


def boundary_residual(proposal, centers, radii, tail, profile_error):
    """Enclose ||I-C(w)A(w)|| on every point of the counting circle.

    radii[k,i] bounds the l1 error of the ith row of the kth real Taylor
    matrix. tail is a uniform operator-norm cap, or a vector of row caps.
    """
    d = len(centers) - 1
    n = len(centers[0])
    if (
        not proposal
        or np.shape(centers) != (d + 1, n, n)
        or np.shape(radii) != (d + 1, n)
        or np.shape(tail) not in ((), (n,))
        or any(
            c.shape != (n, n) or c.dtype != np.int64 or np.any(c <= -(2**52)) or np.any(c >= 2**52)
            for c in proposal.values()
        )
    ):
        raise ValueError("the Taylor rows and exact dyadic matrices must belong to the same chart")
    cs = {j: v.astype(float) / SCALE for j, v in proposal.items()}
    gram_scale = 1 + 8 * n * EPS
    asum = sum(max(row_sums(v)) for v in centers)
    csize = sum(max(row_sums(c)) for c in cs.values())
    if n * EPS > 0.001 or any(not np.all(np.isfinite(v)) for v in centers):
        raise ArithmeticError("invalid spectral Taylor table")
    err = np.zeros(n)
    for k in range(min(cs), max(cs) + d + 1):
        poly = np.eye(n) if k == 0 else np.zeros((n, n))
        for j, c in cs.items():
            if 0 <= k - j <= d:
                poly -= c @ centers[k - j]
        err += row_sums(poly)
    # Each dot and accumulation is covered in induced infinity norm.
    err += (
        16 * (n + len(cs) + d + 1) * EPS * (1 + csize * asum)
        + 32 * (d + 1) * n * n * np.finfo(float).tiny
    )
    row_error = np.sum(radii, axis=0) + np.asarray(tail) + profile_error
    for c in cs.values():
        err += np.abs(c) @ row_error
    result = up(err * gram_scale + (d + 1) * n * np.finfo(float).tiny)
    if (
        not np.isfinite(result).all()
        or np.any(np.asarray(radii) < 0)
        or np.any(np.asarray(tail) < 0)
        or profile_error < 0
    ):
        raise ArithmeticError("the retained spectral boundary error is unresolved")
    return float(max(result))


def boundary_coupling(data, chart, density, rate, target, proposal):
    """Apply the worst disk transport envelope (the left real endpoint) to all rows."""
    caps = []
    for c in proposal.values():
        result = signed_velocity_numerator(
            data, -10, 20, arb("0.315"), density, rate, chart, target, proposal=c, row_bounds=True
        )
        if result["dyadic_proposal_sha256"] != proposal_digest(c):
            raise ArithmeticError("the spectral contour proposal changed")
        caps.append(result["signed_numerator_row_upper"])
    return float(
        up(
            np.max(np.sum(caps, axis=0)) * (1 + 8 * len(caps) * EPS)
            + len(caps) * np.finfo(float).tiny
        )
    )


def disk_test(
    data,
    density,
    rate,
    drift,
    center,
    floor,
    refinement,
    degree=5,
    target="0.025",
    *,
    mode=None,
    log_radius=None,
):
    from ccf_output_roundoff import box
    from ccf_real_reference import coefficients
    from ccf_retained_velocity_contour import midpoint_winding
    from ccf_spectral_coefficients import taylor_matrices
    from ccf_spectral_matching import DISK_RADIUS, stationary_velocity_chart
    from ccf_spectral_transfer import stationary_transfer

    eb = max(density.upper(), arb("1.119e-6").upper())
    er = max(rate.upper(), arb("3.610e-7").upper())
    chart = stationary_velocity_chart(data, -10, 20, arb(DISK_RADIUS), eb, er)
    mesh = chart["velocity_projectors"][target]
    counts = mesh["panels_per_unit_log_slab"]
    centers, radii, tail = taylor_matrices(coefficients(data, counts, refinement), degree)
    # The Laurent test supplies its own boundary inverse. Only the degree
    # of the polynomial is required from the rank-one stabilization.
    model = midpoint_winding(centers, arcs=0)
    cs = proposals(data, counts)
    error = stationary_transfer(center, density, rate, drift, floor)[
        "stationary_pencil_profile_error_upper"
    ]
    z = arb(boundary_residual(cs, centers, radii, tail, box(error)[1]))
    numerator = arb(boundary_coupling(data, chart, eb, er, target, cs))
    eta = arb(mesh["interpolation_error_upper"])
    report = {
        "disk_center": "0.365",
        "disk_radius": "0.05",
        "physical_space": "weighted odd symmetry quotient, sigma=11/20",
        "midpoint_winding": model["midpoint_polynomial"]["disk_winding"],
        "midpoint_coefficients_sha256": model["midpoint_coefficients_sha256"],
        "laurent_proposal_sha256": {k: proposal_digest(c) for k, c in cs.items()},
        "retained_dimension": len(tail),
        "source_refinement": refinement,
        "taylor_degree": degree,
        "stationary_profile_transfer_upper": error,
        "retained_boundary_defect_upper": z,
        "signed_boundary_numerator_upper": numerator,
        "discarded_norm_upper": eta,
        "continuum_disk_count": None,
    }
    if not z < 1:
        return report
    homotopy = (eta + numerator / (1 - z)).upper()
    report["continuum_boundary_homotopy_upper"] = homotopy
    if not homotopy < 1:
        return report
    report["continuum_disk_count"] = report["midpoint_winding"]
    if mode is not None and report["continuum_disk_count"] == 1:
        from ccf_integrated_mode_defect import certify, conditional_observed_radius
        from ccf_velocity_resolvent import continuum_inverse_upper, full_signed_numerator
        from flint import ctx

        unrestricted = arb(full_signed_numerator(data, chart, eb, er, target, cs))
        inverse = continuum_inverse_upper(unrestricted, z, numerator, eta)
        old_cap = ctx.cap
        try:
            ctx.cap = 28  # Integrated mode certificate uses degree 26.
            forcing = certify(data, mode, density, rate, log_radius=log_radius)
        finally:
            ctx.cap = old_cap
        radius = arb(conditional_observed_radius(forcing, inverse))
        growth = arb(forcing["growth_of_explicit_mode"])
        report.update(
            unrestricted_numerator_upper=unrestricted,
            continuum_velocity_inverse_upper=inverse,
            explicit_mode_velocity_error_upper=forcing["forced_transport_on_disk"][
                "explicit_residual_to_velocity_sup_upper"
            ],
            mu_lower=(growth - radius).lower(),
            mu_upper=(growth + radius).upper(),
        )
    return report
