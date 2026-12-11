# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Check that the CCF2 stationary tube and conditional physical spectral proofs compose."""

import hashlib
import json
from fractions import Fraction

from ccf2_branch_inclusion import assemble
from ccf2_interval_proof import FIXTURE
from ccf2_local_metric_bounds import estimate
from flint import arb, arb_mat, ctx


def verify(*, include_stationary=True):
    def read(name):
        return json.loads(FIXTURE.with_name(name).read_bytes())

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    profile = digest(FIXTURE)
    metric = digest(FIXTURE.with_name("ccf2_displacement_metric.json"))
    trials = digest(FIXTURE.with_name("ccf2_local_trials.json"))
    local_path = FIXTURE.with_name("ccf2_local_metric_bounds.json")
    local = json.loads(local_path.read_bytes())
    inertia = read("ccf2_displacement_inertia.json")
    plane = read("ccf2_displacement_plane.json")
    energy = read("ccf2_displacement_energy.json")
    flux = read("ccf2_flux_reduction.json")
    rate = read("ccf2_flux_rate.json")
    lift = read("ccf2_continuum_lift.json")
    variation = read("ccf2_continuum_bounds.json")["whole_line_curvature_and_velocity_projection"]
    if not (
        local["profile_sha256"] == profile
        and plane["fixture_sha256"] == profile
        and len(energy["cached_chart_sha256"]) == 3
        and local["cached_chart_sha256"] == energy["cached_chart_sha256"]
        and energy["profile_sha256"]
        == inertia["fixture_sha256"]
        == rate["fixture_sha256"]
        == profile
        and variation["fixture_sha256"]
        == lift["fixture_sha256"]
        == flux["fixture_sha256"]
        == profile
        and energy["proposal_sha256"]
        == inertia["witness_sha256"]
        == local["metric_sha256"]
        == metric
        and local["trial_sha256"] == trials
        and plane["metric_sha256"] == metric
        and plane["trial_sha256"] == trials
    ):
        raise ValueError("incompatible stationary, energy, and local spectral records")
    tube = arb(rate["density_radius"])
    radius = arb(lift["admissible_defects"]["spectral_tube"]["radius"])
    if not (
        arb(energy["conditional_density_radius"]).contains(tube)
        and arb(inertia["density_tube_assumed"]).contains(tube)
        and Fraction(local["conditional_density_radius"]) >= Fraction(rate["density_radius"])
        and radius < arb(variation["radius"])
        and radius * arb(variation["density_first_variation_upper"]) < tube
        and energy["true_energy_strictly_negative"]
        and arb(energy["dominance_lower"]) > 0
        and arb(energy["transport_damping_lower"]) > 0
        and inertia["negative_index"] == 2
        and arb(inertia["positive_gap_lower"]) > 0
        and local["exact_profile_in_tube_assumed"]
        and local["global_metric_dissipation_assumed"]
    ):
        raise ArithmeticError("the profile tube, strict dissipation, or inertia conditions failed")
    gram = arb_mat([[arb(a) for a in row] for row in local["signed_gram"]])
    if not (
        plane["conditional_density_radius"] == rate["density_radius"]
        and plane["negative_plane_dimension"] == 2
        and arb(plane["determinant_lower"]) > 0
        and all(
            arb(plane["signed_trial_gram"][i][j]).overlaps(gram[i, j])
            for i in range(2)
            for j in range(2)
        )
    ):
        raise ArithmeticError(
            "the independent half-line trial Gram disagrees with spatial integration"
        )
    disks = estimate(gram, ("0.0028", "0.0022"))["disks"]
    if not (len(disks) == 2 and all(d["separated"] and arb(d["margin_lower"]) > 0 for d in disks)):
        raise ArithmeticError("the physical disks failed the independent rounded-Gram check")
    intervals = []
    for d in disks:
        center, width = arb(d["center"]), arb(d["radius"])
        intervals.append(((center - width).lower(), (center + width).upper()))
    if not (0 < intervals[0][0] and intervals[0][1] < intervals[1][0]):
        raise ArithmeticError("physical disks must be disjoint in the positive half-plane")
    # Analytic elimination preserves partial multiplicities. With imaginary-axis
    # invertibility from strict dissipation, the argument principle applies on
    # the entire half-disk, including its diameter.
    if not (
        flux["spectral_right_half_disk_radius"] == 64
        and arb(flux["density_tube_hypothesis"]).contains(tube)
        and 0 <= arb(flux["spectral_fixed_data_contraction_upper"]) < 1
        and intervals[-1][-1] < 64
    ):
        raise ArithmeticError("retained half-disk determinant transfer failed")
    result = dict(
        fixture_sha256=profile,
        metric_sha256=metric,
        trials_sha256=trials,
        stationary_existence_verified=False,
        physical_realization="odd weighted phase quotient, both symmetry directions removed",
        assumes_smooth_stationary_profile_in_density_tube=rate["density_radius"],
        conditional_similarity_rate_interval=rate["conditional_rate_open_interval"],
        conditional_physical_unstable_algebraic_count=inertia["negative_index"],
        conditional_counterclockwise_retained_winding_radius_64=len(disks),
        conditional_real_simple_growth_intervals=intervals,
        rounded_gram_disk_margins_lower=[arb(d["margin_lower"]).lower() for d in disks],
        if_stationary_log_radius_at_most=str(lift["admissible_defects"]["spectral_tube"]["radius"]),
        corresponding_similarity_rate_error_upper=(
            radius * arb(variation["rate_first_variation_upper"])
        ).upper(),
        stationary_inverse_defect_verified=lift["continuum_inverse_defect_verified"],
    )
    inclusion_path = FIXTURE.with_name("ccf2_branch_inclusion.json")
    if include_stationary and inclusion_path.is_file():
        receipt = json.loads(inclusion_path.read_bytes())
        paths = [FIXTURE.with_name(p["file"]) for p in receipt["signed_replays"]]
        with ctx.workprec(256):
            rebuilt = assemble(paths[0], paths[1:])
            printed = json.loads(json.dumps(rebuilt, default=lambda x: x.str(22)))
        if printed != receipt:
            raise ValueError("stationary inclusion disagrees with its signed-row replays")
        if rebuilt["stationary_inclusion_verified"]:
            if not (
                rebuilt["fixture_sha256"] == profile
                and rebuilt["sharper_density_error_upper"] < tube
                and all(
                    arb(rate["conditional_rate_open_interval"][0]) < x
                    and x < arb(rate["conditional_rate_open_interval"][1])
                    for x in rebuilt["similarity_rate_interval"]
                )
            ):
                raise ValueError("the established profile lies outside the spectral hypotheses")
            result.update(
                stationary_existence_verified=True,
                stationary_inverse_defect_verified=True,
                stationary_inclusion_sha256=digest(inclusion_path),
                similarity_rate_interval=rebuilt["similarity_rate_interval"],
                physical_unstable_algebraic_count=len(disks),
                real_simple_growth_intervals=intervals,
            )
    return result


if __name__ == "__main__":
    with ctx.workprec(384):
        print(json.dumps(verify(), indent=2, default=lambda x: x.str(22)))
