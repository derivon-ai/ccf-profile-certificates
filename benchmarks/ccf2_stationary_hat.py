# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line norm and Newton center bounds for a fixed, dyadic normalized-hat lift."""

import hashlib
import json

import numpy as np
from ccf2_interval_proof import FIXTURE
from ccf2_stationary_interpolation import coarse_mesh
from flint import arb, ctx


def maximum_row_sum(h):
    if h.ndim != 2 or not h.shape[1] or not np.isfinite(h).all():
        raise ValueError("finite nonempty correction required")
    # Each entry is an exact dyadic. The positive sum is monotone; this
    # gamma envelope includes gradual underflow and every scalar addition.
    n = h.shape[1]
    v = np.abs(h).sum(axis=1).max()
    if not np.isfinite(v) or n > 2**22:
        raise ValueError("unsupported size of row accumulation")
    return ((arb(float(v)) + arb(2) ** -1022 * n) / (1 - 2 * n * arb(2) ** -53)).upper()


def check(nodes, h):
    base = coarse_mesh()
    if not (
        np.array_equal(nodes, base)
        and h.shape == (len(base), len(base))
        and np.all(np.diff(base) > 0)
    ):
        raise ValueError("hat mesh or correction dimensions differ")

    def record(name):
        data = json.loads(FIXTURE.with_name(name).read_bytes())
        if data["fixture_sha256"] != hashlib.sha256(FIXTURE.read_bytes()).hexdigest():
            raise ValueError("CCF2 center fixture differs")
        return data

    center = record("ccf2_center_whole_line.json")
    exterior = record("ccf2_center_outer_response_17.json")
    variation = json.loads(FIXTURE.with_name("ccf2_continuum_bounds.json").read_bytes())[
        "whole_line_curvature_and_velocity_projection"
    ]
    if variation["fixture_sha256"] != center["fixture_sha256"] or not (
        center["pieces"][1]["right"] == str(2**17) and exterior["source_anchor"] == "2^17"
    ):
        raise ValueError("incompatible split of the center residual")

    def hi(x):
        v = arb(x)
        if not (v.is_finite() and v >= 0):
            raise ValueError("invalid nonnegative bound")
        return v.upper()

    # L_j averages against the nonnegative hat centered on q_j divided by
    # its integral. S is convex interpolation, including interpolation to
    # zero on the inner ray and constant continuation beyond the last node.
    norm = 1 + maximum_row_sum(h)
    threshold = 17 * arb(2).log()
    first = next(i for i in range(len(nodes) - 1) if not arb(float(nodes[i + 1])) <= threshold)
    gain = maximum_row_sum(h[:, first:])
    Y = norm * hi(center["core_constant_extension_norm_upper"]) + (1 + gain) * hi(
        exterior["source_norm_upper"]
    )
    curvature = hi(variation["second_derivative_norm_upper"])
    radius = arb("2.23e-12")
    if not radius < arb(variation["radius"]):
        raise ValueError("contraction test outside curvature neighborhood")
    acceptable = min(
        (1 - Y / radius - norm * curvature * radius / 2).lower(),
        (1 - norm * curvature * radius).lower(),
    )
    return dict(
        fixture_sha256=center["fixture_sha256"],
        coarse_nodes_sha256=hashlib.sha256(nodes.astype("<f8").tobytes()).hexdigest(),
        correction_sha256=hashlib.sha256(h.astype("<f8").tobytes()).hexdigest(),
        normalized_hats=len(nodes),
        norm_upper=norm.upper(),
        outer_correction_gain_upper=gain,
        center_image_upper=Y.upper(),
        log_density_radius=radius,
        admissible_defect_strict_lower=acceptable,
        full_inverse_defect_verified=False,
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proposal", type=Path)
    args = p.parse_args()
    with ctx.workprec(192), np.load(args.proposal, allow_pickle=False) as w:
        print(json.dumps(check(w["x"], w["H"]), indent=2, default=lambda z: z.str(21)))
