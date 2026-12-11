# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
"""Conditional whole-line CCF2 spectral cutoffs for the normalized density tube."""

import hashlib
import json

from ccf2_interval_proof import FIXTURE
from ccf_contour_flux import contraction_constants
from ccf_flux_matching import kernel_constants
from flint import arb, ctx


def coefficient_bounds():
    """Read the certified fixture, then check every rounded input to the exterior bound."""
    data = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_bytes())
    fingerprint = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    if data["fixture_sha256"] != fingerprint:
        raise ValueError("the profile does not match the checked flux record")
    tube = arb("1e-10")
    rate = arb(data["normalized_trial_rate"]) + arb(0, arb(data["conditional_rate_error_upper"]))
    drift = arb(1) / 64 - arb(data["conditional_drift_error_upper"])
    slope = arb(data["normalized_slope"]) + arb(0, tube)
    density = arb(data["raw_density_norm_upper"]) * arb(data["normalization_scale"]) + tube
    near, far = kernel_constants()
    if not (
        arb("0.47") < rate < arb("0.48")
        and drift > arb(1) / 65
        and arb("0.17") < slope < arb("0.19")
        and density < 19
        and near < 4
        and far < 3
    ):
        raise ArithmeticError("the profile tube does not verify the coefficient hypotheses")
    return fingerprint


def density_comparison():
    """Bound rho/min(y,y^-alpha) on the origin, middle and exterior intervals."""
    a, end = arb(2) ** -13, arb(2) ** 16
    drift_floor = arb(1) / 65
    slope_lower = arb("0.17")
    # |log(rho/(A0*y))| <= 3*65*76*y by the inner integrated flux.
    near_ratio = slope_lower * (-3 * 65 * 76 * a).exp()
    # F(y)=y*d(y)*rho(y)/lambda is increasing. For y>=a this gives
    # rho(y)>=a^2*near_ratio/(130*y). For y in [1,end], alpha>1/2.
    middle_ratio = a**2 * near_ratio * drift_floor / (2 * end.sqrt())
    # Compare F(y)/y^(lambda/b) with F(end)/end^(lambda/b). Here d>=b-57/sqrt(end)>1.
    # Bound the integrated log correction by 2*lambda*57/(b*d_min*sqrt(end)).
    b_lower = arb("1.47")
    exterior_floor = b_lower - 57 / end.sqrt()
    exponent = 2 * arb("0.48") * 57 / (b_lower * exterior_floor * end.sqrt())
    factor = arb("1.48") / exterior_floor * exponent.exp()
    lower = middle_ratio / factor
    # rho<=19 min(y,y^-1/2) on [0,end], and alpha<1.
    upper = 19 * end.sqrt() * factor
    constant = arb(48).exp()
    if not (exterior_floor > 1 and lower > 1 / constant and upper < constant and constant > 10**18):
        raise ArithmeticError("density comparison failed")
    return lower.lower(), upper.upper()


def exterior_power_budget():
    """Check every monomial in the annular, moment and symmetric-kernel bounds."""
    inner, outer, diagonal, frequency = 88, 6400, -70600, 240000
    # All exponents are integral for these choices.
    velocity = [
        4 + inner // 2 - outer // 20,
        3 + outer + diagonal // 4,
        35 + 4 * outer - 2 * diagonal - frequency,
    ]
    phase = [35 - inner // 2, 35 + 4 * inner - frequency, *(35 + inner + v for v in velocity)]
    energy = [
        12 - inner // 2,
        6 + 5 * inner // 2 - outer // 20,
        *(6 + 3 * inner + v for v in velocity),
        *(8 + c for c in phase),
        21 + 11 * outer + diagonal,
        50 + 15 * outer - 2 * diagonal - frequency,
    ]
    damping = (1 / arb("1.48") - arb("0.55")) / 65
    rhs = 2 * sum((arb(48) * power).exp() for power in energy)
    if not rhs < damping:
        raise ArithmeticError("the annular energy inequality does not close")
    return dict(
        log_radius=48 * frequency,
        log_constant=48,
        cutoff_powers=[inner, outer, diagonal],
        energy_powers=energy,
        energy_upper=rhs.upper(),
        damping_lower=damping.lower(),
    )


def fixed_data_half_disk(cap_power, nodes_power):
    """Uniform half-disk fixed-data bounds using an implicit uniform logarithmic mesh."""
    growth_cap = arb(2) ** cap_power
    end_power = cap_power + 20
    near_error, far_error = 4 * arb(2) ** -end_power, 3 * arb(2) ** -end_power
    estimates = contraction_constants(
        arb(19),
        arb("0.48"),
        growth_cap,
        arb("0.47") / 2 - 19 * near_error,
        arb(1) / 65,
        arb("1.47") - 19 * far_error,
        near_error,
        far_error,
        arb(2) ** nodes_power,
    )
    return dict(
        radius_power_of_two=cap_power,
        panels_per_octave_power_of_two=nodes_power,
        log2_spatial_cutoffs=[-end_power, 2 * end_power],
        **estimates,
    )


def main():
    ctx.prec = 256
    fingerprint = coefficient_bounds()
    density = density_comparison()
    exterior = exterior_power_budget()
    caps = [(10, 21), (40, 33), (17_000_000, 8_500_026)]
    if not arb(caps[-1][0]) * arb(2).log() > exterior["log_radius"]:
        raise ArithmeticError("the largest half-disk misses part of the counting region")
    result = dict(
        fixture_sha256=fingerprint,
        exact_profile_assumed=True,
        density_comparison_lower=density[0],
        density_comparison_upper=density[1],
        conditional_exterior=exterior,
        fixed_data_half_disks=[fixed_data_half_disk(power, nodes) for power, nodes in caps],
        physical_eigenvalues_enclosed=False,
        physical_count_verified=False,
    )
    print(json.dumps(result, indent=2, default=lambda v: v.str(18)))


if __name__ == "__main__":
    main()
