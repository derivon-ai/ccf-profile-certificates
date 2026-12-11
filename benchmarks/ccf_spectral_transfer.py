# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose profile and spectral-parameter perturbations of the integrated odd CCF operator.

In the velocity formulation m -> V_f/y the transport solve for fixed m contains
no profile derivative or pointwise Hilbert transform. Use one weighted scalar
comparison for the transport solution and another for its variation.
"""

import argparse
import json

from ccf_picard_inverse import ROOT, disk_fields, normalized_inverse_center
from ccf_spectral_matching import SUBPANELS, forcing_setup
from flint import arb, ctx, fmpq

DISK_CENTER = fmpq(365, 1000)
DISK_RADIUS = fmpq(1, 20)


def stationary_transfer(
    center,
    density_error,
    rate_error,
    drift_error,
    floor,
    disk_center=DISK_CENTER,
    radius=DISK_RADIUS,
    degree=12,
    contour_samples=16,
):
    """Uniform bounds for K(m)=V[Ω(I+(λ−μ)R_μ)(m/d)]/y, d j'+μj=u.

    The same algebra defines a computable reference on the approximate profile.
    It equals the integrated physical pencil at the exact stationary profile.
    Both backgrounds must have one-signed density and drift at least floor.
    """
    center_mu = arb(disk_center)
    re_lo, mu_hi = center_mu - radius, center_mu + radius
    if not (
        re_lo > 0
        and floor > 0
        and degree >= 0
        and contour_samples >= 2
        and radius > 0
        and all(x >= 0 for x in (density_error, rate_error, drift_error))
    ):
        raise ValueError("positive drift and a circle in the open right half-plane are required")
    width = abs(center - center_mu) + radius
    # The sign of Ω gives the exact norm majorant sup |V_Ω|/y.
    velocity = 1 + center + rate_error - floor
    if not velocity > 0:
        raise ArithmeticError("the positive velocity majorant is unresolved")
    log_difference = drift_error / floor**2 * (
        1 + (width + rate_error) * (2 + mu_hi / re_lo) / re_lo
    ) + rate_error / (re_lo * floor)
    perturbation = velocity * log_difference + (
        8 / arb.pi() * density_error / floor * (1 + width / re_lo)
    )
    derivative = velocity / floor * (1 / re_lo + (width + rate_error) / re_lo**2)
    # R_(μ+h) = R_μ sum_{k>=0} (-h R_μ)^k on the common q coordinate.
    ratio = arb(radius) / center_mu
    remainder = (
        velocity
        / floor
        * (1 + (abs(center - center_mu) + rate_error) / center_mu)
        * ratio ** (degree + 1)
        / (1 - ratio)
    )
    # Analytic Fourier interpolation at equally spaced points on the circle.
    # Each coefficient of order >=N aliases to its residue modulo N. Their
    # two contributions to the difference each cost at most its norm.
    dirichlet_error = (
        2
        * velocity
        / floor
        * (1 + (abs(center - center_mu) + rate_error) / center_mu)
        * ratio**contour_samples
        / (1 - ratio)
    )
    return {
        "stationary_pencil_profile_error_upper": perturbation.upper(),
        "stationary_pencil_mu_derivative_upper": derivative.upper(),
        "disk_taylor_degree": degree,
        "disk_taylor_remainder_upper": remainder.upper(),
        "contour_samples": contour_samples,
        "exact_sample_interpolation_error_upper": dirichlet_error.upper(),
        "sample_error_amplification_upper": arb(contour_samples).sqrt().upper(),
    }


def compare(
    setup, near, far, density_error, rate_error, drift_error=None, log_radius=None, left=-10
):
    """Inputs and outputs of the velocity operator carry the uniform norm."""
    ell, _, _, _, _, _, _, interior = setup
    # ||V_f/y||∞ <= (2/pi)(||f||_{L1(d log y)} + ||f||∞).
    velocity = 8 / arb.pi()
    if drift_error is None:
        drift_error = rate_error + velocity * density_error
    zero = arb(0)

    def forcing(inv_d, omega_d, v, relative=None):
        # omega_d bounds |Ω|/(b d). The two entries control (a) the
        # difference between profiles and (b) the derivative in complex μ.
        change_ell = (rate_error + ell * inv_d * drift_error) * inv_d
        density_part = (density_error * inv_d).upper()
        if relative is not None:
            density_part = min(density_part, (omega_d * relative).upper())
        change_source = density_part + omega_d * drift_error * inv_d
        return [(change_ell * v + change_source).upper(), (inv_d * v).upper()]

    def output(inv_d, source, dv):
        return [(s + ell * inv_d * w).upper() for s, w in zip(source, dv, strict=True)]

    def wing(coeffs, v_start, dv_start, relative=None):
        inv_d, omega_d, damping = coeffs
        if not damping > 0:
            raise ArithmeticError("unresolved endpoint transport gap")
        v = max(v_start, (omega_d / damping).upper())
        src = forcing(inv_d, omega_d, v, relative)
        dv = [max(x, (f / damping).upper()) for x, f in zip(dv_start, src, strict=True)]
        return v, dv, output(inv_d, src, dv)

    def relative_change(q):
        if log_radius is None:
            return None
        return (log_radius * (1 + (2 * q).exp().log1p() / 2)).expm1().upper()

    v, dv, maxima = wing(near, zero, [zero, zero], relative_change(arb(left)))
    for j, slab in enumerate(interior, start=left):
        for i, (accel, drive_integral, ell_d, omega_d) in enumerate(slab):
            inv_d = ell_d / ell
            v_after = (accel * v + drive_integral).upper()
            v_peak = max(v, v_after)
            src = forcing(inv_d, omega_d, v_peak, relative_change(arb(j) + fmpq(i + 1, SUBPANELS)))
            # Duhamel integral of the common real comparison exponent.
            area = max(arb(1), accel) / SUBPANELS
            after = [(accel * w + area * f).upper() for w, f in zip(dv, src, strict=True)]
            peak = [max(w, t) for w, t in zip(dv, after, strict=True)]
            maxima = [max(x, y) for x, y in zip(maxima, output(inv_d, src, peak), strict=True)]
            v, dv = v_after, after
    _, _, outer = wing(far, v, dv)
    difference, derivative = (velocity * max(x, y) for x, y in zip(maxima, outer, strict=True))
    return {
        "velocity_operator_profile_error_upper": difference.upper(),
        "velocity_operator_mu_derivative_upper": derivative.upper(),
    }


def certify(
    data,
    density_error,
    rate_error,
    radius=DISK_RADIUS,
    left=-10,
    right=20,
    *,
    log_radius=None,
    drift_error=None,
):
    if not (density_error >= 0 and rate_error >= 0 and radius > 0):
        raise ValueError("nonnegative profile errors and a positive disk radius are required")
    if any(v is not None and not v >= 0 for v in (log_radius, drift_error)):
        raise ValueError("log and drift perturbations must be nonnegative")
    setup = forcing_setup(data, left, right, arb(radius), density_error, rate_error)
    blocks, _, moment = normalized_inverse_center(data)
    _, _, slope = disk_fields(blocks, arb(0), arb(0))
    delta_d = rate_error + 8 / arb.pi() * density_error
    lo = moment - 1 - slope * arb(left).exp() / 2 - delta_d
    ell_real = 2 * moment - 2 - arb(fmpq(365, 1000)) + arb(radius) + rate_error
    _, hi, tail, *_ = setup
    if not min(lo, hi) > 0:
        raise ArithmeticError("the endpoint drifts must be strictly positive")
    near = 1 / lo, (slope + density_error) / lo, 2 - ell_real / lo
    far = 1 / hi, tail / hi, arb(1) / 2 - ell_real / hi
    return compare(setup, near, far, density_error, rate_error, drift_error, log_radius, left)


def lifted_degree(retained, discarded):
    """Compute the degree of I-K by the invertible real homotopy from I-PEK."""
    if (
        not retained["proposal_sha256"]
        or retained["proposal_sha256"] != discarded["dyadic_proposal_sha256"]
        or retained["dimension"] != discarded["retained_dimension"]
    ):
        raise ArithmeticError("the retained inverse and signed coupling must use the same matrix")
    z = arb(retained["preconditioned_interval_error"])
    eta = arb(discarded["additional_constant_outside_retained_inverse"])
    num = arb(discarded["continuum_signed_numerator_upper"])
    result = {
        "retained_sign": retained["certified_sign"],
        "retained_defect_upper": z,
        "discarded_norm_upper": eta,
        "signed_coupling_upper": num,
        "continuum_degree": None,
    }
    if not z < 1 or retained["certified_sign"] not in (1, -1):
        return result
    test = (eta + num / (1 - z)).upper()
    return {
        **result,
        "homotopy_norm_upper": test,
        "continuum_degree": retained["certified_sign"] if test < 1 else None,
    }


def real_endpoint_test(data, density, rate, drift, center, floor, refinement, target="0.025"):
    from ccf_output_roundoff import box
    from ccf_real_reference import coefficients, dyadic_proposal, endpoint, verify_orientation
    from ccf_spectral_matching import signed_velocity_numerator, stationary_velocity_chart

    # The interpolation chart is chosen on a slightly larger neighborhood.
    # For any enclosure it must still contain the actual coefficient errors.
    chart_density = max(density.upper(), arb("1.119e-6").upper())
    chart_rate = max(rate.upper(), arb("3.610e-7").upper())
    chart = stationary_velocity_chart(data, -10, 20, arb(DISK_RADIUS), chart_density, chart_rate)
    counts = chart["velocity_projectors"][target]["panels_per_unit_log_slab"]
    reference = coefficients(data, counts, refinement)
    error = stationary_transfer(center, density, rate, drift, floor)[
        "stationary_pencil_profile_error_upper"
    ]
    signs = {}
    for mu in ("0.315", "0.415"):
        proposal = dyadic_proposal(data, counts, mu)
        retained = verify_orientation(*endpoint(reference, mu), box(error)[1], proposal)
        coupling = signed_velocity_numerator(
            data, -10, 20, arb(mu), chart_density, chart_rate, chart, target, proposal=proposal
        )
        signs[mu] = lifted_degree(retained, coupling)
    degrees = [s["continuum_degree"] for s in signs.values()]
    return {
        "real_endpoint_degrees": signs,
        "physical_real_eigenvalue_in_interval": None
        if None in degrees
        else degrees[0] != degrees[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density-error", required=True)
    parser.add_argument("--rate-error", required=True)
    args = parser.parse_args()
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    with ctx.workprec(160):
        report = certify(data, arb(args.density_error), arb(args.rate_error))
        for key, value in report.items():
            print(f"{key} = {value}")


if __name__ == "__main__":
    main()
