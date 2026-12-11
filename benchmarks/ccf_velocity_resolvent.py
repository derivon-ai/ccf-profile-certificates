# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Bound the action of the Laurent preconditioner on unrestricted input velocities."""

import argparse
import json

from ccf_output_inverse import proposal_digest
from ccf_proof_bounds import ROOT
from ccf_spectral_matching import DISK_RADIUS, stationary_velocity_chart
from ccf_velocity_homotopy import boundary_coupling, proposals
from flint import arb, ctx


def full_signed_numerator(data, chart, density, rate, target, proposal):
    # The same signed-kernel calculation applies to a unit ball of velocities
    # when every incoming envelope, including each infinite wing, equals one.
    mesh = chart["velocity_projectors"][target]
    caps = mesh["interpolation_error_per_proof_slab_upper"]
    unit = {
        **chart,
        "left_extension_error_upper": 1,
        "right_extension_error_upper": 1,
        "velocity_projectors": {
            target: {**mesh, "interpolation_error_per_proof_slab_upper": [1] * len(caps)}
        },
    }
    return boundary_coupling(data, unit, density, rate, target, proposal)


def continuum_inverse_upper(unrestricted, retained_defect, discarded_numerator, interpolation):
    """Combine compatible uniform bounds for the same Laurent proposal and chart."""
    if any(
        not bound >= 0
        for bound in (unrestricted, retained_defect, discarded_numerator, interpolation)
    ):
        raise ValueError("all four norm estimates must be nonnegative")
    if not retained_defect < 1:
        raise ArithmeticError("the retained inverse defect must be below one")
    p = 1 / (arb(1) - retained_defect)
    homotopy = interpolation + p * discarded_numerator
    if not homotopy < 1:
        raise ArithmeticError("the discarded-operator contraction must be below one")
    return ((1 + unrestricted * p) / (1 - homotopy)).upper()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=128)
    args = parser.parse_args()
    ctx.prec = args.bits
    data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
    density, rate = arb("1.119e-6"), arb("3.610e-7")
    chart = stationary_velocity_chart(data, -10, 20, arb(DISK_RADIUS), density, rate)
    target = "0.025"
    counts = chart["velocity_projectors"][target]["panels_per_unit_log_slab"]
    matrices = proposals(data, counts)
    signed = full_signed_numerator(data, chart, density, rate, target, matrices)
    print(
        json.dumps(
            {
                "retained_dimension": sum(counts) + 2,
                "proposal_digests": {k: proposal_digest(m) for k, m in matrices.items()},
                "full_signed_boundary_numerator_upper": signed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
