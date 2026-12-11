# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Construct and check a three-square upper bound for CCF displacement energy.

Every proposal coefficient is the exact binary64 number encoded in the JSON.
The small positive-definiteness test uses the analytic residues of the exact
rational weight. Continuum errors of the two fitted observation combinations
are separate inputs to a frequency exclusion.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ccf_phase_metric import ccf_data, prepared_fields
from ccf_schur_profile import FIXTURE
from flint import acb, arb, arb_mat, ctx
from scipy.linalg import eigh, lstsq, svd

PARAMETERS = (150, 3, 5, 150, 2)
DEFAULT_FIXTURE = FIXTURE.with_name("ccf_far_proposal.json")


def energy_matrix():
    """Exact coefficient matrix in the c,p*u_W,Re/Im l1,Re/Im l2 order."""
    a, p, b, c, order = PARAMETERS
    z = acb(p, b)
    dz = z - z.conjugate()
    r2 = (z + c) * (z + a) ** (2 * order) / (z**2 * dz**order)
    r1 = r2 * (1 / (z + c) + 2 * order / (z + a) - 2 / z - order / dz)
    s = arb_mat(6, 6)
    s[0, 1] = s[1, 0] = arb(-1) / 2
    for j, value in enumerate((r1, r2), start=1):
        for m in range(1, j + 1):
            start, stop = 2 * m, 2 * (j + 1 - m)
            real, imag = 2 * value.real / arb.pi(), 2 * value.imag / arb.pi()
            for i, row in enumerate(((real, -imag), (-imag, -real))):
                for k, entry in enumerate(row):
                    s[start + i, stop + k] += entry
    return s


def verify_psd(proposal, bits=160):
    """Check all Sylvester minors of XᵀX−diag(scale)⁻¹ S diag(scale)⁻¹."""
    scale, rows = np.array(proposal["field_scale"], float), np.array(proposal["X"], float)
    if (
        tuple(proposal["weight_parameters"]) != PARAMETERS
        or scale.shape != (6,)
        or rows.ndim != 2
        or rows.shape[1] != 6
        or not np.isfinite(rows).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
        or np.any(np.frexp(scale)[0] != 0.5)
    ):
        raise ValueError("incompatible weight, field scales or square rows")
    with ctx.workprec(bits):
        x = arb_mat([[arb(float(v)) for v in row] for row in rows])
        gram = x.transpose() * x
        s = energy_matrix()
        for i, a in enumerate(scale):
            for j, b in enumerate(scale):
                gram[i, j] -= s[i, j] / (arb(float(a)) * arb(float(b)))
        lower = []
        for k in range(1, 7):
            minor = arb_mat([[gram[i, j] for j in range(k)] for i in range(k)]).det()
            if not minor > 0:
                raise ArithmeticError(f"Sylvester minor {k} lacks a positive lower bound: {minor}")
            lower.append(float(np.nextafter(float(minor.lower()), -np.inf)))
        return lower


def generate(data, nodes=4096):
    poles = [
        *np.geomspace(0.4, 300, 5),
        *[complex(-a, b) for a, b in ((3, 5), (10, 4), (16, 4), (22, 5), (30, 11))],
        2000.0,
        20000.0,
        2000000.0,
    ]
    profile = ccf_data(data, nodes)
    p, decay, measure, l0, h, s, obs, adj = prepared_fields(profile, PARAMETERS, poles)
    weight = np.sqrt(measure / (p * decay))
    moment = l0 * weight
    moment2 = moment @ moment

    def project(v):
        v = v * weight
        return v - ((v @ moment) / moment2)[:, None] * moment

    h0, obs0, adj0 = map(project, (h, obs, adj))
    scale = np.exp2(np.rint(-np.log2(np.linalg.norm(h0, axis=1))))
    h0 = scale[:, None] * h0
    scaled_s = s / np.outer(scale, scale)
    norm = np.linalg.norm(obs0, axis=1)
    # Penalize errors in fitting the field and the differentiated observation,
    # with the reciprocal growth radius 1/64 and relative penalty 1/4.
    design = np.column_stack((obs0, adj0 / 128)) / norm[:, None]
    rhs = np.pad(h0, ((0, 0), (0, h0.shape[1])))
    fit = lstsq(design.T, rhs.T, cond=1e-8)[0].T / norm
    a, b = h0 - fit @ obs0, (fit @ adj0) / 64
    u, singular, _ = svd(np.column_stack((a, b)), full_matrices=False)
    d = u * singular
    eigenvalues, v = eigh(d.T @ scaled_s @ d)
    if np.count_nonzero(eigenvalues > 0) != 3:
        raise ArithmeticError("expected three positive squares in the sampled congruence")
    pos = eigenvalues > 0
    x = (np.sqrt(eigenvalues[pos])[:, None] * v[:, pos].T / singular) @ u.T
    # Make the majorant strictly positive even on the fitted positive eigenspace.
    x *= 1 + 2.0**-16
    t = x @ fit
    e_weighted = (x @ (scale[:, None] * h) - t @ obs) * weight
    b_weighted = (t @ adj) * weight
    origin_e = e_weighted @ moment / moment2
    origin_b = b_weighted @ moment / moment2
    e_norm = np.linalg.norm(e_weighted - origin_e[:, None] * moment, ord=2)
    b_norm = np.linalg.norm(b_weighted - origin_b[:, None] * moment, ord=2)
    order = [
        [j, component]
        for j, pole in enumerate(poles)
        for component in (("real", "imag") if np.iscomplexobj(pole) else ("real",))
    ]
    proposal = {
        "weight_parameters": list(PARAMETERS),
        "frequency_lower": 64,
        "poles": [[float(np.real(v)), float(np.imag(v))] for v in poles],
        "observation_order": order,
        "field_scale": scale.tolist(),
        "X": x.tolist(),
        "T": t.tolist(),
        "e_origin": origin_e.tolist(),
        "b_origin": origin_b.tolist(),
        "epsilon": 0,
        "sample_nodes": nodes,
        "sample_e_norm": float(e_norm),
        "sample_b_norm": float(b_norm),
        "sample_e_plus_b_over_64": float(e_norm + b_norm / 64),
    }
    proposal["sylvester_minors_lower"] = verify_psd(proposal)
    return proposal


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--nodes", type=int, default=4096)
    cli.add_argument("--check", type=Path)
    args = cli.parse_args()
    if args.check:
        result = {"sylvester_minors_lower": verify_psd(json.loads(args.check.read_text()))}
    else:
        result = generate(json.loads(FIXTURE.read_text()), args.nodes)
    blob = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(blob)
    else:
        print(blob, end="")


if __name__ == "__main__":
    main()
