# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Uniform exterior exclusion using the rational displacement energy and exact-profile Gram bounds."""

import argparse
import json

import numpy as np
from ccf_displacement_moments import moment_boxes
from ccf_far_proposal import DEFAULT_FIXTURE, verify_psd
from ccf_outer_gram import Row, base_rows, combine, exact_errors, gram, pole_rows, prepare
from ccf_picard_inverse import normalized_inverse_center
from ccf_rational_measurements import complex_coefficients, finite_combinations
from ccf_schur_profile import FIXTURE
from flint import arb, ctx


def vector_norm_bound(table, rows):
    """Use the smaller of trace and maximum absolute row sum for the PSD Gram."""
    matrix, finite, left, right = gram(table, rows)
    trace = sum(arb(float(x)) for x in matrix.hi.diagonal())
    row_sum = max(sum(arb(float(x)) for x in row) for row in matrix.mag)
    return min(trace.upper(), row_sum.upper()).sqrt().upper(), {
        name: float(np.nextafter(max(values.diagonal()), np.inf))
        for name, values in (("finite", finite.hi), ("origin", left), ("infinity", right))
    }


def exclusion(error_norm, adjoint_norm, radius):
    if not (error_norm >= 0 and adjoint_norm >= 0 and radius > 0):
        raise ValueError("require nonnegative errors and positive frequency")
    gain = (error_norm + adjoint_norm / radius).upper()
    return gain, bool(gain < 1)


def check(data, proposal, table, epsilon):
    minors = verify_psd(proposal)
    scale = np.array(proposal["field_scale"])
    coeff = np.array(proposal["X"])
    observation = np.array(proposal["T"])
    if observation.shape != (len(coeff), len(proposal["observation_order"])):
        raise ValueError("inconsistent rational test coefficients")
    if not np.isfinite(observation).all():
        raise ValueError("nonfinite rational test")
    blocks = normalized_inverse_center(data)[0]
    base = base_rows(table)
    poles = [complex(*v) for v in proposal["poles"]]
    moments = [moment_boxes(blocks, pole, epsilon) for pole in poles]
    cache = [pole_rows(table, pole, moments=m) for pole, m in zip(poles, moments, strict=True)]
    obs, adj = [], []
    for i, side in proposal["observation_order"]:
        if side not in ("real", "imag"):
            raise ValueError("unknown rational test component")
        component = int(side == "imag")
        obs.append(cache[i][0][component])
        adj.append(cache[i][1][component])
    errors, derivatives = [], []
    for x, t, a, b in zip(
        coeff, observation, proposal["e_origin"], proposal["b_origin"], strict=True
    ):
        xfields = [arb(float(v)) * arb(float(s)) for v, s in zip(x, scale, strict=True)]
        field = combine(base[:-1], xfields)
        err = combine([field, *obs, base[-1]], [1, *(-t), -a])
        deriv = combine([*adj, base[-1]], [*t, -b])
        coeffs = complex_coefficients(t, proposal["observation_order"], len(poles))
        e, k = finite_combinations(table, poles, coeffs, moments, xfields, arb(a), arb(b))
        errors.append(Row(e, err.near, err.far))
        derivatives.append(Row(k, deriv.near, deriv.far))
    en, eparts = vector_norm_bound(table, errors)
    bn, bparts = vector_norm_bound(table, derivatives)
    gain, passed = exclusion(en, bn, arb(64))
    cutoff = (bn / (1 - en)).upper() if en < 1 else None
    return dict(
        frequency_lower=64,
        sufficient_radius_strict_upper=(
            float(np.nextafter(float(cutoff), np.inf)) if cutoff is not None else None
        ),
        error_norm_upper=float(np.nextafter(float(en), np.inf)),
        adjoint_norm_upper=float(np.nextafter(float(bn), np.inf)),
        gain_upper=float(np.nextafter(float(gain), np.inf)),
        exterior_excluded=passed,
        error_diagonal=eparts,
        adjoint_diagonal=bparts,
        positive_minors=len(minors),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells-per-unit", type=int, default=512)
    parser.add_argument("--right", type=int, default=62, help="right cutoff in log y")
    args = parser.parse_args()
    ctx.prec = 160
    data = json.loads(FIXTURE.read_text())
    errors = exact_errors(data)
    table = prepare(data, errors, args.cells_per_unit, left=-26, right=args.right)
    result = check(data, json.loads(DEFAULT_FIXTURE.read_text()), table, errors["density"])
    print(json.dumps(result, indent=2))
    if not result["exterior_excluded"]:
        raise SystemExit("exterior energy inequality did not close")


if __name__ == "__main__":
    main()
