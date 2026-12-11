# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Numerical displacement Lyapunov metric using exact finite-rank identities.

On the moment-zero slice, a rational positive p=r(y²)/y gives the
symmetric part -V(y) (multiplication) plus a finite matrix. A correction
L* X L to the metric, L_i=integral rho*u/(y²+a_i), adds sym(L* X L B).
The proposal uses sampled continuous Gram integrals. Its numerical margins
require outward enclosures of those same Gram integrals to prove an index.
"""

import argparse
import json

import numpy as np
from ccf_schur_profile import FIXTURE, normalized_model
from scipy.linalg import eigvalsh, qr, svd


def ccf_data(data, n):
    q = np.linspace(-16, 40, n + 1)
    dq = q[1] - q[0]
    y = np.exp((q[1:] + q[:-1]) / 2)
    evaluate, rate, _ = normalized_model(data)
    omega, _, h, v = map(lambda t: np.asarray(t, float), evaluate(y))
    rate = float(rate)
    rho = -omega
    d = 1 + rate - v / y
    d_q = v / y - h
    return y, rho, d, d_q, 1 + rate - h, rate, rho * y * dq


def weight_and_poles(y, d, dp, lam, params):
    A, P, B, C, j = params
    x = y * y
    z = complex(P, B)
    r = (x + C) / x**2 * ((x + A) ** 2 / ((x - P) ** 2 + B**2)) ** j
    slope = x / (x + C) - 2 + j * (2 * x / (x + A) - 2 * x * (x - P) / ((x - P) ** 2 + B**2))
    p = r / y
    decay = -lam / 2 - dp + d / 2 - d * slope
    top = (z + C) * (z + A) ** (2 * j) / (z**2 * (z - z.conjugate()) ** j)
    first = 1 / (z + C) + 2 * j / (z + A) - 2 / z - j / (z - z.conjugate())
    second = -1 / (z + C) ** 2 - 2 * j / (z + A) ** 2 + 2 / z**2 + j / (z - z.conjugate()) ** 2
    residues = [top, top * first, top * (first**2 + second) / 2][:j][::-1]
    return p, decay, z, residues


def prepared_fields(profile, params, poles):
    y, rho, d, d_q, dp, lam, measure = profile
    x = y * y
    p, decay, z, residues = weight_and_poles(y, d, dp, lam, params)
    if np.min(decay) <= 0:
        raise ValueError("the diagonal transport damping is not positive on this grid")
    w = y * (2 * d / lam - 1)
    l0 = 1 / x
    c = 4 / (np.pi * (1 + lam / 2)) * d_q / x
    # For each observation evaluate its exact adjoint on the phase slice.
    obs = []
    adj = []
    for a in poles:
        measurement = 1 / (x + a)
        h = 2 / np.pi * (measure @ (y * measurement))
        k = (
            measurement * (2 * d_q + h - 1 + 2 * d * a / (x + a))
            - (measure @ (measurement * w)) * c
        )
        obs.append(measurement.real)
        adj.append(k.real)
        if np.iscomplexobj(a):
            obs.append(measurement.imag)
            adj.append(k.imag)
    singular = [(1 / (x - z)) ** j for j in range(1, len(residues) + 1)]
    func = np.array(
        [c, p * w, *(v for measurement in singular for v in (measurement.real, measurement.imag))]
    )
    sym = np.zeros((len(func), len(func)))
    sym[0, 1] = sym[1, 0] = -0.5
    # The two zero-pole coefficients cancel against L0=0. Remaining conjugate
    # poles give 2 Re[R_k L_m L_(k+1-m)]/pi on real displacements.
    for k, r in enumerate(residues, start=1):
        for m in range(1, k + 1):
            a, b = 2 * m, 2 * (k + 1 - m)
            sym[a : a + 2, b : b + 2] += (
                2 / np.pi * np.array([[r.real, -r.imag], [-r.imag, -r.real]])
            )
    return p, decay, measure, l0, func, sym, np.asarray(obs), np.asarray(adj)


def on_slice(fields, measure, l0):
    vectors = np.atleast_2d(fields) * np.sqrt(measure)
    normal = l0 * np.sqrt(measure)
    normal /= np.linalg.norm(normal)
    return vectors - (vectors @ normal)[:, None] * normal


def constrained_pencil(profile, params, poles, cutoff=1e-7, real_floor=0):
    """Reduce the necessary energy inequality for eigenvectors to a small sampled Gram."""
    p, dec, measure, l0, func, sym, obs, adj = prepared_fields(profile, params, poles)
    if real_floor < 0:
        raise ValueError("the real-part lower bound must be nonnegative")
    weight = measure / (p * (dec + real_floor))
    measurement, k, h = (on_slice(f, weight, l0) for f in (obs, adj, func))
    scale = np.linalg.norm(measurement, axis=1)
    u, s, _ = svd(np.column_stack((measurement, k)) / scale[:, None], full_matrices=False)
    selected = s > s[0] * cutoff
    co = (u[:, selected] / scale[:, None] / s[selected]).T
    measurement, k = co @ measurement, co @ k
    all_rows = np.vstack((h, measurement, k))
    _, s, vectors = svd(all_rows / np.linalg.norm(all_rows, axis=1)[:, None], full_matrices=False)
    subspace = vectors[s > s[0] * 2e-13].T
    h, measurement, k = (f @ subspace for f in (h, measurement, k))
    energy = h.T @ sym @ h

    def top(mu):
        rows = measurement if mu is None else k - mu * measurement
        q, _, _ = qr(rows.conj().T, mode="full", pivoting=True)
        complement = q[:, len(rows) :]
        return float(max(0, eigvalsh(complement.conj().T @ energy @ complement)[-1]))

    return top, h.shape[1], len(measurement)


def square_rows(profile, params, poles, real_floor=0):
    """Three positive and three negative squares, with exact dyadic balancing."""
    p, dec, measure, l0, raw, _, obs, adj = prepared_fields(profile, params, poles)
    if len(raw) != 6:
        raise ValueError("the three-square factorization requires one double conjugate pole")
    _, _, _, residues = weight_and_poles(profile[0], profile[2], profile[4], profile[5], params)
    l1 = raw[2] + 1j * raw[3]
    l2 = raw[4] + 1j * raw[5]
    linear = (2 * residues[0] * l1 + 4 * residues[1] * l2) / np.pi
    a = np.array([raw[0], raw[2], raw[3]])
    b = np.array([-raw[1], linear.real, -linear.imag])
    weight = np.sqrt(measure / (p * (dec + real_floor)))
    ratio = np.linalg.norm(b * weight, axis=1) / np.linalg.norm(a * weight, axis=1)
    scales = np.exp2(np.rint(np.log2(ratio) / 2))
    pos = (a * scales[:, None] + b / scales[:, None]) / 2
    neg = (a * scales[:, None] - b / scales[:, None]) / 2
    return (pos, neg, l0, obs, adj, weight, scales)


def constraint_witness(prepared, mu, *, reciprocal=False, cutoff=1e-9):
    """Fit three integral residuals. Only these combinations need enclosure.

    On a true mode G=K-mu L and L0 vanish. For positive and negative energy
    features F+, F-, write F+ = R+B F-+C G+D L0. Then
    ||R R* + B B*|| < 1 excludes the mode, with R R* using rho/(p*(dec+floor)).
    Across a parameter disk of radius r add r||C L|| to the square root
    of this estimate. In the reciprocal chart G=L-(1/mu)K instead.
    """
    pos, neg, l0, obs, adj, weight, dyadic = prepared
    g = (obs - mu * adj) if reciprocal else (adj - mu * obs)
    target = np.column_stack((pos * weight, np.zeros((3, 3))))
    tests = np.vstack(
        (
            np.column_stack((g * weight, np.zeros((len(g), 3)))),
            np.r_[l0 * weight, [0, 0, 0]],
            np.column_stack((neg * weight, np.eye(3))),
        )
    )
    scale = np.linalg.norm(tests, axis=1)
    u, s, v = svd(tests / scale[:, None], full_matrices=False)
    select = s > cutoff * s[0]
    coefficients = (target @ v[select].conj().T / s[select]) @ (
        u[:, select].conj().T / scale[None, :]
    )
    residual = target - coefficients @ tests
    gram = residual @ residual.conj().T
    variation = (coefficients[:, : len(g)] @ (adj if reciprocal else obs)) * weight
    vmax = float(np.linalg.norm(variation, ord=2))
    bound = float(eigvalsh(gram)[-1] ** 0.5)
    return {
        "coefficients": coefficients,
        "scales": dyadic,
        "sqrt_energy": bound,
        "source_change": vmax,
        "parameter_radius": (1 - bound) / vmax,
    }


def parameter_witness(prepared, center, radius, degree=4, *, reciprocal=False, cutoff=1e-8):
    """Polynomial moment multipliers on a complex parameter disk, including both wings.

    The residual is a polynomial exactly because the test rows depend affinely
    on the parameter. A center least-squares fit at every Taylor order selects
    coefficient matrices; each signed residual Gram can be integrated directly.
    """
    pos, neg, phase, obs, adj, weight, scales = prepared
    g = obs - center * adj if reciprocal else adj - center * obs
    change = -adj if reciprocal else -obs
    n = len(obs)
    target = np.column_stack((pos * weight, np.zeros((3, 3))))
    tests = np.vstack(
        (
            np.column_stack((g * weight, np.zeros((n, 3)))),
            np.r_[phase * weight, [0, 0, 0]],
            np.column_stack((neg * weight, np.eye(3))),
        )
    )
    test_scale = np.linalg.norm(tests, axis=1)
    u, s, v = svd(tests / test_scale[:, None], full_matrices=False)
    keep = s > s[0] * cutoff
    right = u[:, keep].conj().T / test_scale[None, :]
    inverse = v[keep].conj().T / s[keep]
    coeffs = []
    residuals = []
    for _ in range(degree + 1):
        coeff = (target @ inverse) @ right
        coeffs.append(coeff)
        residual = target - coeff @ tests
        residuals.append(float(np.linalg.norm(residual, ord=2)))
        target = np.column_stack((-radius * ((coeff[:, :n] @ change) * weight), np.zeros((3, 3))))
    # At the final degree remove the known phase exactly; unlike an extra
    # moment residual, this introduces no further parameter coefficient.
    row = tests[n]
    last = target @ row.conj() / (row @ row.conj())
    residuals.append(float(np.linalg.norm(target - last[:, None] * row, ord=2)))
    return {
        "coefficients": coeffs,
        "last_phase": last,
        "scales": scales,
        "residual_norms": residuals,
        "sqrt_energy": sum(residuals),
    }


def fit(profile, params, poles, cutoff=1e-7, margin=0.10):
    import cvxpy as cp

    p, dec, measure, l0, func, sym, obs, adj = prepared_fields(profile, params, poles)
    weight = measure / (p * dec)
    measurement = on_slice(obs, weight, l0)
    scale = np.linalg.norm(measurement, axis=1)
    u, s, v = svd(measurement / scale[:, None], full_matrices=False)
    ok = s > s[0] * cutoff
    co = (u[:, ok] / scale[:, None] / s[ok]).T
    measurement = co @ measurement
    k = co @ on_slice(adj, weight, l0)
    h = on_slice(func, weight, l0)
    combined = np.vstack((h, measurement, k))
    _, sing, v = svd(combined / np.linalg.norm(combined, axis=1)[:, None], full_matrices=False)
    v = v[sing > sing[0] * 1e-12].T
    h, measurement, k = (i @ v for i in (h, measurement, k))
    dim = v.shape[1]
    base = -np.eye(dim) + h.T @ sym @ h
    count = len(measurement)
    x = cp.Variable((count, count), symmetric=True)
    lin = measurement.T @ x @ k
    # The reduced inequality is convex; the metric inertia is then measured independently.
    problem = cp.Problem(
        cp.Minimize(cp.norm(x, "fro")), [base + (lin + lin.T) / 2 << -margin * np.eye(dim)]
    )
    try:
        problem.solve(solver="CLARABEL", max_iter=180)
    except cp.SolverError:
        pass
    if x.value is None:
        return {
            "status": problem.status,
            "features": count,
            "base_top": eigvalsh(base)[-4:].tolist(),
            "min_damping": float(min(dec)),
        }
    correction = co.T @ x.value @ co
    # check in the better-conditioned coordinates actually used for fitting
    met = co @ on_slice(obs, measure / p, l0)
    gram = met @ met.T
    factor = np.linalg.cholesky(gram)
    metric = eigvalsh(np.eye(count) + factor.T @ x.value @ factor)
    lin = measurement.T @ x.value @ k
    herm = eigvalsh(base + (lin + lin.T) / 2)
    return {
        "status": problem.status,
        "features": count,
        "min_damping": float(np.min(dec)),
        "base_top": eigvalsh(base)[-4:].tolist(),
        "energy_top": herm[-4:].tolist(),
        "metric_bottom": metric[:4].tolist(),
        "metric_top": metric[-1],
        "max_coefficient": float(np.max(np.abs(correction))),
        "correction": correction.tolist(),
        "observation_map": co.tolist(),
        "whitened_correction": x.value.tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nodes", type=int, default=2048)
    ap.add_argument("--poles", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--cutoff", type=float, default=1e-7)
    ap.add_argument("--output")
    a = ap.parse_args()
    params = (150.0, 3.0, 5.0, 150.0, 2)
    poles = [
        *np.geomspace(0.2, 256, a.poles),
        *[complex(-v, b) for v, b in [(5, 4), (10, 3), (16, 3), (21, 5), (30, 10)]],
    ]
    out = fit(ccf_data(json.loads(FIXTURE.read_text()), a.nodes), params, poles, a.cutoff, a.margin)
    out["params"] = params
    out["poles"] = [[float(np.real(z)), float(np.imag(z))] for z in poles]
    if a.output:
        with open(a.output, "w") as f:
            json.dump(out, f)
    print(
        json.dumps(
            {
                k: v
                for k, v in out.items()
                if k not in ("correction", "observation_map", "whitened_correction", "poles")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
