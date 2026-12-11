# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Assemble a CCF2 whole-line Newton inclusion from a complete signed-row replay."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

from ccf2_interval_proof import FIXTURE
from flint import arb, ctx


def upper(x):
    a = arb(x)
    if not a.is_finite() or not a >= 0:
        raise ValueError("invalid magnitude bound")
    return a.upper()


def row_magnitude(value):
    """Proof streams serialize these fields as exact binary64 JSON numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid signed-row magnitude")
    return value


def row_batches(records, mesh, lift, *, full):
    if len(records) < 3:
        raise ValueError("missing signed rows")
    head, *batches, tail = records
    count = mesh["finite_output_intervals"] + 3
    if not (
        head.get("nearest_target_diagnostic", False) is False
        and head.get("state_sha256") == lift["correction_sha256"]
        and head.get("coarse_nodes_sha256") == lift["coarse_nodes_sha256"]
        and head.get("fixture_sha256") == mesh["fixture_sha256"] == lift["fixture_sha256"]
        and head.get("output_sha256") == mesh["mesh_binary64_sha256"]
    ):
        raise ValueError("incompatible signed rows, limits, mesh, or preconditioner")
    for key in ("source_cells", "integration_cells", "q_refinement", "source_refinement"):
        if type(head.get(key)) is not int or not head[key] > 0:
            raise ValueError("invalid signed quadrature geometry")
    if not head["source_cells"] >= head["integration_cells"] >= count - 3:
        raise ValueError("quadrature does not cover the output mesh")
    if full:
        ranges = [[0, count]]
        if not (
            head.get("first_output", 0) == 0
            and head.get("stop_output", count) == count
            and "selected_ranges" not in head
            and tail.get("finite_output_nodes") == count - 2
            and tail.get("tested_outputs") == count
            and tail.get("limiting_output_rows") == ["-Infinity", "+Infinity"]
            and tail.get("source_and_output_ray_transfer_included") is False
        ):
            raise ValueError("missing full-run footer with both limiting rows")
        footer_max = row_magnitude(tail.get("all_finite_source_rows_upper"))
    else:
        if "first_output" not in head or "stop_output" not in head:
            raise ValueError("missing indexed-replay header")
        ranges = head.get("selected_ranges", [[head["first_output"], head["stop_output"]]])
        # The original contiguous indexed format carries just the two indices
        # and maximum in its footer. Multi-range replays also bind the selection
        # and both operator fingerprints in the footer.
        if not (
            isinstance(ranges, list)
            and ranges
            and all(isinstance(pair, tuple | list) and len(pair) == 2 for pair in ranges)
            and head["first_output"] == tail.get("first_output") == ranges[0][0]
            and head["stop_output"] == tail.get("stop_output") == ranges[-1][1]
            and tail.get("selected_ranges") == head.get("selected_ranges")
            and tail.get("output_sha256", head["output_sha256"]) == head["output_sha256"]
            and tail.get("state_sha256", head["state_sha256"]) == head["state_sha256"]
            and (
                "selected_ranges" not in head
                or all(k in tail for k in ("tested_outputs", "output_sha256", "state_sha256"))
            )
        ):
            raise ValueError("missing or incompatible indexed-replay footer")
        footer_max = row_magnitude(tail.get("partial_source_rows_upper"))
    expected = []
    for left, right in ranges:
        if not (
            type(left) is int
            and type(right) is int
            and 0 <= left < right <= count
            and (not expected or expected[-1] < left)
        ):
            raise ValueError("invalid row selection")
        expected.extend(range(left, right))
    if head.get("tested_outputs") != len(expected) or tail.get(
        "tested_outputs", len(expected)
    ) != len(expected):
        raise ValueError("incorrect number of ordered output rows")
    seen = []
    result = {}
    maximum = 0
    for batch in batches:
        left, size = batch.get("batch_start"), batch.get("batch_size")
        if type(size) is not int or type(left) is not int or not (0 <= left < left + size <= count):
            raise ValueError("invalid batch index")
        ix = range(left, left + size)
        seen.extend(ix)
        bound = row_magnitude(batch.get("source_L1_upper"))
        terms = batch.get("terms")
        if not isinstance(terms, list) or len(terms) != 6:
            raise ValueError("incomplete signed-row error decomposition")
        # The producer inflates its seven nonnegative additions by 1e-14,
        # larger than gamma_7. Their exact dyadic sum must fit in its printed
        # upper bound even before counting the separate state-rounding margin.
        total = sum(Fraction(row_magnitude(x)) for x in [*terms, batch.get("coefficient_error")])
        maximum = max(maximum, bound)
        if total > Fraction(bound) or row_magnitude(batch.get("running_max")) != maximum:
            raise ValueError("inconsistent signed-row error or running maximum")
        target = float(batch["worst_target"])
        if (
            math.isnan(target)
            or (target == -math.inf and 0 not in ix)
            or (target == math.inf and count - 1 not in ix)
            or (size == 1 and left == 0 and target != -math.inf)
            or (size == 1 and left == count - 1 and target != math.inf)
        ):
            raise ValueError("limiting output target disagrees with its batch")
        for i in ix:
            result[i] = upper(bound)
    if seen != expected or maximum != footer_max:
        raise ValueError("incomplete, overlapping, or inconsistent signed-row replay")
    return result


def complete_rows(records, mesh, lift):
    return max(row_batches(records, mesh, lift, full=True).values())


def assemble(path, refinements=()):
    def read(name):
        return json.loads(FIXTURE.with_name(name).read_bytes())

    lift = read("ccf2_stationary_hat.json")
    mesh = read("ccf2_stationary_interpolation.json")
    curvature = read("ccf2_continuum_bounds.json")["whole_line_curvature_and_velocity_projection"]
    profile = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    if (
        profile != lift["fixture_sha256"]
        or curvature["fixture_sha256"] != profile
        or lift["normalized_hats"] != mesh["coarse_log_nodes"]
    ):
        raise ValueError("different CCF2 coefficient archives")
    proofs = []
    bounds = {}
    for idx, input_path in enumerate([path, *refinements]):
        data = input_path.read_bytes()
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        verified = row_batches(rows, mesh, lift, full=(idx == 0))
        for i, value in verified.items():
            bounds[i] = bounds[i].min(value) if i in bounds else value
        proofs.append(dict(file=input_path.name, sha256=hashlib.sha256(data).hexdigest()))
    worst = max(bounds.values()).upper()
    norm = upper(lift["norm_upper"])
    residual = upper(lift["center_image_upper"])
    # The signed integration includes both limiting rows. For each omitted
    # input ray the cell averages vanish, hence Z(1-chi)=P K(1-chi).
    # The mesh verifier bounds truncation at its actual dyadic endpoint cuts.
    source = norm * upper(mesh["derivative_input_and_anchor_truncation_upper"])
    output = max(
        upper(mesh[k])
        for k in (
            "finite_interpolation_upper",
            "origin_interpolation_upper",
            "infinity_interpolation_upper",
        )
    )
    defect = worst + source + output
    radius = arb("2.23e-12")
    if not (arb(lift["log_density_radius"]).contains(radius) and radius < arb(curvature["radius"])):
        raise ValueError("nonlinear radius is outside the verified neighborhood")
    hessian = upper(curvature["second_derivative_norm_upper"])
    lipschitz = defect + norm * hessian * radius
    image = residual + (defect + norm * hessian * radius / 2) * radius
    density = radius * upper(curvature["density_first_variation_upper"])
    included = bool(defect < 1 and lipschitz < 1 and image < radius and density < arb("1e-10"))
    result = dict(
        fixture_sha256=profile,
        signed_replays=proofs,
        correction_sha256=lift["correction_sha256"],
        mesh_sha256=mesh["mesh_binary64_sha256"],
        checked_rows=mesh["finite_output_intervals"] + 3,
        finite_source_row_upper=worst,
        source_error_upper=source.upper(),
        output_interpolation_upper=output.upper(),
        whole_line_inverse_defect_upper=defect.upper(),
        preconditioner_norm_upper=norm,
        preconditioned_center_upper=residual,
        radius="2.23e-12",
        image_radius_upper=image.upper(),
        lipschitz_upper=lipschitz.upper(),
        density_error_upper=density.upper(),
        stationary_inclusion_verified=included,
    )
    if included:
        b = norm * hessian
        gap = 1 - defect
        discriminant = gap**2 - 2 * b * residual
        if not discriminant > 0:
            raise ArithmeticError("no strict inclusion radius")
        # The rationalized smaller root avoids subtracting nearly equal numbers.
        small = (2 * residual / (gap + discriminant.sqrt()) * arb("1.001")).upper().min(radius)
        if not (residual + (defect + b * small / 2) * small < small and defect + b * small < 1):
            raise ArithmeticError("sharper radius failed its whole-line test")
        rate0 = arb(curvature["exact_center_rate"])
        rate_error = small * upper(curvature["rate_first_variation_upper"])
        result.update(
            sharper_profile_log_radius_upper=small.upper(),
            sharper_density_error_upper=(
                small * upper(curvature["density_first_variation_upper"])
            ).upper(),
            similarity_rate_interval=[(rate0 - rate_error).lower(), (rate0 + rate_error).upper()],
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("complete_row_replay", type=Path)
    cli.add_argument("--refinement", type=Path, action="append", default=[])
    args = cli.parse_args()
    with ctx.workprec(256):
        result = assemble(args.complete_row_replay, args.refinement)
        print(json.dumps(result, indent=2, default=lambda x: x.str(22)))
