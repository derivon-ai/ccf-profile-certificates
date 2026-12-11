# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line energy test for a fixed finite-rank displacement metric."""

import numpy as np
from ccf_outer_gram import gram
from ccf_phase_care import PARAMS
from ccf_phase_metric import on_slice, square_rows
from ccf_phase_witness import RationalCells, squares
from flint import arb, arb_mat
from scipy.linalg import eigh, solve


def proposal(profile, sample):
    poles = [z if z.imag else float(z.real) for z in sample["poles"]]
    co, x = sample["co"], sample["X"]
    pos, neg, l0, obs, adj, weight, scales = square_rows(profile, PARAMS, poles)
    left = co @ obs
    right = (x @ co) @ adj

    def norm(m):
        return np.linalg.norm(on_slice(m, weight**2, l0), axis=1)

    dyadic = np.exp2(np.rint(np.log2(norm(right) / norm(left)) / 2))
    u = left * dyadic[:, None]
    v = right / dyadic[:, None]
    az = np.vstack((pos, (u + v) / 2))
    bz = np.vstack((neg, (u - v) / 2))
    square = square_completion(az, bz, l0, weight)
    return dict(poles=poles, co=co, X=x, scales=scales, dyadic=dyadic, **square)


def square_completion(az, bz, l0, weight):
    """Propose rows P,Q,v; the later outward Gram test certifies their action."""
    a, b = (on_slice(f, weight**2, l0) for f in (az, bz))
    c = solve(np.eye(len(b)) + b @ b.T, b @ a.T, assume_a="pos").T
    D = np.eye(len(c)) - c @ c.T
    d, V = eigh(D)
    if d[0] <= 0:
        raise ValueError("square completion failed at the proposal")
    P = V.T / np.sqrt(d[:, None])
    R = P @ (a - c @ b)
    ev, U = eigh(R @ R.T)
    if ev[-1] >= 1:
        raise ValueError("sampled energy inequality failed")
    P = (U.T @ P) / np.sqrt(1 - ev[:, None])
    Q = P @ c
    raw = P @ az - Q @ bz
    ph = l0 * weight
    phase = (raw * weight) @ ph / (ph @ ph)
    return dict(
        P=P,
        Q=Q,
        phase=phase,
        sampled_energy_gap=1 - ev[-1],
        sampled_graph_gap=d[0],
    )


def matrix(v):
    return arb_mat([[arb(float(c)) for c in row] for row in v])


def exact_rows(sample, t, *, grouped=False, verbose=False, profile_jets=None, log_radius=None):
    """D−Gram(R)>0 implies F+*F+−F-*F-<I by a three-term Cauchy inequality."""
    P, Q = matrix(sample["P"]), matrix(sample["Q"])
    co, x = matrix(sample["co"]), matrix(sample["X"])
    plus, minus = squares(sample["scales"])
    plus = arb_mat(plus)
    minus = arb_mat(minus)
    nq = Q.nrows()
    n = co.nrows()
    if nq != n + 3:
        raise ValueError("incompatible square count")
    if any(x[i, j] != x[j, i] for i in range(n) for j in range(i)):
        raise ValueError("the metric correction must be symmetric as exact binary64 inputs")
    D = P * P.transpose() - Q * Q.transpose()
    s = sample["dyadic"]
    left = (
        arb_mat(
            [
                [(P[i, 3 + j] - Q[i, 3 + j]) * arb(float(s[j])) / 2 for j in range(n)]
                for i in range(nq)
            ]
        )
        * co
    )
    right = (
        arb_mat(
            [
                [(P[i, 3 + j] + Q[i, 3 + j]) / (2 * arb(float(s[j]))) for j in range(n)]
                for i in range(nq)
            ]
        )
        * x
        * co
    )
    raw = (
        arb_mat([[P[i, j] for j in range(3)] for i in range(nq)]) * plus
        - arb_mat([[Q[i, j] for j in range(3)] for i in range(nq)]) * minus
    )
    cells = RationalCells(
        t, sample["poles"], grouped=grouped, profile_jets=profile_jets, log_radius=log_radius
    )
    rows = []
    for i in range(nq):
        raw[i, 6] -= arb(float(sample["phase"][i]))
        row = cells.combined(
            [raw[i, j] for j in range(7)],
            [left[i, j] for j in range(co.ncols())],
            [right[i, j] for j in range(co.ncols())],
        )
        rows.append(row)
        if verbose and (i + 1) % 8 == 0:
            print("enclosed rows", i + 1, flush=True)
    return D, rows


def verify(profile, t, candidate, *, grouped=False, verbose=False):
    fit = proposal(profile, candidate)
    D, rows = exact_rows(fit, t, grouped=grouped, verbose=verbose)
    gg, core, near, far = gram(t, rows)
    n = len(rows)
    lo = np.array([[float(D[i, j].lower()) for j in range(n)] for i in range(n)])
    hi = np.array([[float(D[i, j].upper()) for j in range(n)] for i in range(n)])
    # Strict diagonal dominance is an outward positivity test in the sampled
    # square normalization. Midpoint eigenspectra below are diagnostics.
    dlo = np.nextafter(lo, -np.inf)
    dhi = np.nextafter(hi, np.inf)
    ml = np.nextafter(dlo - gg.hi, -np.inf)
    mh = np.nextafter(dhi - gg.lo, np.inf)
    bounds = np.maximum(abs(ml), abs(mh))
    np.fill_diagonal(bounds, 0)
    total = bounds.sum(axis=1) * (1 + 8 * n * np.finfo(float).eps) + n * np.finfo(float).tiny
    lower = float(np.nextafter(np.min(np.diag(ml) - total), -np.inf))
    return dict(
        sampled_graph_gap=float(fit["sampled_graph_gap"]),
        sampled_energy_gap=float(fit["sampled_energy_gap"]),
        dominance_lower=lower,
        true_energy_strictly_negative=lower > 0,
        smallest_midpoint=float(np.linalg.eigvalsh((mh + ml) / 2)[0]),
        core_gram_radius_inf=float(np.max(np.sum((core.hi - core.lo) / 2, axis=1))),
        near_gram_inf=float(np.max(near.sum(axis=1))),
        far_gram_inf=float(np.max(far.sum(axis=1))),
    )
