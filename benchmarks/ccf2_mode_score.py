# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Rescore the refined CCF2 profile and its two odd eigenfunctions on the held-out grids."""

import argparse
import json
from pathlib import Path

import numpy as np
from ccf2_patch_score import analytic_correction, fields, validation_grids
from ccf_discovery import linearized_residual, tail_powers
from ccf_orientation import raw_residual

FIXTURE = Path(__file__).resolve().parents[1] / "docs/benchmarks/ccf2_polished_modes.json"


def symmetry_basis(y, omega, slope, rate):
    """Odd dilation and blow-up-time generators. Translation is even."""
    generators = np.column_stack((y * slope, omega + (1 + rate) * y * slope))
    return np.linalg.qr(np.asarray(generators, dtype=float), mode="reduced")[0]


def trial_fields(y, rate, degree):
    """Construct an odd trial space without using either recovered eigenfunction."""
    core, tails = tail_powers(rate, 0.53)
    for scale in (2.8, 25):
        for power in (core, *tails):
            yield analytic_correction(y, {"powers": [(scale, power, 1)], "poles": []})
    for center, scale, fraction in (
        (0, 2.8, 1.35),
        (4.293, 0.034, 1),
        (4.29, 0.14, 0.76),
        (4.26, 0.56, 0.62),
        (0, 15, 0.62),
        (0, 110, 0.47),
        (0, 1200, 0.40),
    ):
        for k in range(1, int(fraction * degree) + 1):
            unit = np.zeros(k)
            unit[-1] = 1
            for re, im in [(unit, 0 * unit), (0 * unit, unit)] if center else [(unit, [])]:
                pole = dict(center=center, scale=scale, real=re, imag=im)
                yield analytic_correction(y, {"powers": [], "poles": [pole]})


def projected_action(profile, degree):
    """Build the sampled linear action and its orthonormal symmetry-quotient basis."""
    level = 1 if degree < 27 else 2
    y = np.unique(
        np.r_[
            0,
            np.geomspace(1e-6, 0.15, 45 * level),
            np.linspace(0.00017, 8.03, 390 * level),
            np.linspace(3.71, 4.86, 360 * level),
            np.linspace(4.16, 4.439, 270 * level),
            np.geomspace(8.021, 4e12, 310 * level),
            *[
                4.29 + s * np.tan(np.linspace(-1.43, 1.43, 43 * level) + 0.00071)
                for s in (0.017, 0.045, 0.11, 0.3)
            ],
        ]
    )
    rate = float(profile["rate"])
    base = fields(profile, y, 149)
    q = symmetry_basis(y, base[0], base[1], rate)
    trial = [
        np.asarray(block, dtype=float).T
        for block in zip(*trial_fields(y, rate, degree), strict=True)
    ]
    # Scale directions by their joint field norm before compressing the quotient.
    measure = np.vstack(
        [trial[0], 0.015 * trial[1], 0.1 * trial[2], 0.08 * trial[3] / (1 + y[:, None])]
    )
    scale = np.linalg.norm(measure, axis=0)
    _, s, vt = np.linalg.svd(measure / scale, full_matrices=False)
    keep = s > s[0] * 3e-13
    t = (vt[keep].T / scale[:, None]) / s[keep]
    values = trial[0] @ t
    u, s, vt = np.linalg.svd(values - q @ (q.T @ values), full_matrices=False)
    keep = s > s[0] * 2e-8
    op = linearized_residual(y[:, None], tuple(f[:, None] for f in base), trial, rate, 0)
    action = np.asarray(op, dtype=float) @ (t @ vt[keep].T / s[keep])
    action -= q @ (q.T @ action)
    return u[:, keep], action


def search(profile, degree):
    """Find real positive Ritz values of the linearization on the symmetry quotient."""
    basis, action = projected_action(profile, degree)
    eigenvalues, vectors = np.linalg.eig(basis.T @ action)
    results = []
    for mu, v in zip(eigenvalues, vectors.T, strict=True):
        if 0.0005 < mu.real < 1.85 and abs(mu.imag) < 1e-6:
            defect = np.linalg.norm(action @ v - mu * (basis @ v)) / np.linalg.norm(v)
            results.append(dict(growth=float(mu.real), projected_defect=float(defect)))
    return sorted(results, key=lambda result: result["growth"])


def score(bundle, y, order):
    profile = bundle["profile"]
    rate = np.longdouble(profile["rate"])
    base = fields(profile, y, order)
    shape_error = abs(raw_residual(y, rate, *base))
    peak = np.argmax(shape_error)
    q = symmetry_basis(y, base[0], base[1], rate)
    modes, directions = [], []
    for trial in bundle["modes"]:
        growth = trial["growth"]
        f = fields(trial, y, order)
        defect = abs(linearized_residual(y, base, f, rate, growth)) / max(abs(f[0]))
        idx = np.argmax(defect)
        values = np.asarray(f[0], dtype=float)
        projected = values - q @ (q.T @ values)
        norm = np.linalg.norm(projected)
        directions.append(projected / norm)
        modes.append(
            dict(
                growth=growth,
                relative_to_peak=float(defect[idx]),
                peak_y=float(y[idx]),
                fraction_outside_symmetries=float(norm / np.linalg.norm(values)),
            )
        )
    return dict(
        points=len(y),
        quadrature_order=order,
        profile_max_abs=float(shape_error[peak]),
        worst_y=float(y[peak]),
        modes=modes,
        abs_cosine_after_symmetry_projection=float(abs(directions[0] @ directions[1])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=FIXTURE)
    parser.add_argument(
        "--search", action="store_true", help="repeat the independent projected eigenvalue search"
    )
    args = parser.parse_args()
    data = json.loads(args.bundle.read_text())
    print(
        json.dumps(
            {degree: search(data["profile"], degree) for degree in (22, 34)}
            if args.search
            else [score(data, y, q) for y, q in zip(validation_grids(), (164, 193), strict=True)],
            indent=2,
        )
    )
