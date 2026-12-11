# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Displacement metric proposal from a finite Schur complement and Riccati equation.

In the space with multiplication damping normalized to -I, let L be
orthonormal moment rows and K their generator derivatives. In coordinates
that split the range of L* from its complement, the target is
H + sym(L* X K) < 0. Negative complement D gives the Schur complement
Q + sym(X T) + X R (-D)^(-1) R* X /4 < 0. A continuous Riccati solution
with strictly shifted H proposes a symmetric dyadic matrix X for replay.
The quadrature leading to the proposal does not certify the inequality.
"""

import argparse
import json

import numpy as np
from ccf_phase_metric import ccf_data, on_slice, prepared_fields
from ccf_schur_profile import FIXTURE
from scipy.linalg import eigvalsh, qr, solve_continuous_are, svd
from scipy.optimize import minimize

PARAMS = (150.0, 3.0, 5.0, 150.0, 2)


def poles_for(count):
    return [0.25, 2.0, 32.0, 256.0, 2e3, 2e4, 2e6, *(-np.geomspace(1, 80, count) * (1 - 0.35j))]


def sampled_coordinates(profile, count, cutoff):
    poles = poles_for(count)
    p, dec, ms, phase, fields, sym, obs, adj = prepared_fields(profile, PARAMS, poles)
    measure = ms / (p * dec)
    moments = on_slice(obs, measure, phase)
    weights = np.linalg.norm(moments, axis=1)
    left, s, _ = svd(moments / weights[:, None], full_matrices=False)
    use = s > cutoff * s[0]
    co = (left[:, use] / weights[:, None] / s[use]).T
    moments = co @ moments
    gen = co @ on_slice(adj, measure, phase)
    fields = on_slice(fields, measure, phase)
    sub = qr(np.vstack((moments, gen, fields)).T, mode="economic")[0]
    on_metric = co @ on_slice(obs, ms / p, phase)
    metric_factor = np.linalg.cholesky(on_metric @ on_metric.T)
    return poles, co, moments @ sub, gen @ sub, fields @ sub, sym, metric_factor


def candidate(profile, count=14, margin=0.30, cutoff=1e-7, branch=1):
    poles, co, moments, gen, fields, sym, factor = sampled_coordinates(profile, count, cutoff)
    n = len(co)
    # The QR completion supplies the discarded coordinates; the first rows
    # themselves are already orthonormal and determine the signed coefficients X.
    rot = qr(moments.T, mode="full")[0]
    rot[:, :n] = moments.T
    fields, gen = (a @ rot for a in (fields, gen))
    base = fields.T @ sym @ fields - np.eye(len(rot))
    H = base + margin * np.eye(len(rot))
    h11, h12, h22 = H[:n, :n], H[:n, n:], H[n:, n:]
    if eigvalsh(h22)[-1] >= 0:
        raise ValueError("the sampled complement has no damping")
    V = -np.linalg.inv(h22)
    sensor = gen[:, n:]
    T = gen[:, :n] + sensor @ V @ h12.T
    Q = h11 + h12 @ V @ h12.T

    # Solving the reflected Riccati equation gives the other extremal solution.
    def solve(b):
        return b * solve_continuous_are(b * T / 2, sensor, Q, 4 * h22, balanced=True)

    X = solve(1) if branch == 1 else solve(-1) if branch == -1 else (solve(1) + solve(-1)) / 2
    X = (X + X.T) / 2
    linear = np.pad(X @ gen, ((0, len(rot) - n), (0, 0)))
    energy = eigvalsh(base + (linear + linear.T) / 2)
    metric = eigvalsh(np.eye(n) + factor.T @ X @ factor)
    return dict(
        poles=np.array(poles),
        co=co,
        X=X,
        margin=np.asarray(margin),
        sampled_metric=metric,
        sampled_energy=energy,
    )


def hinge_candidate(profile, count=14, margin=0.22, cutoff=1e-7):
    """Find a small symmetric correction by penalizing the positive energy eigenvalues.

    Only proposal generation uses this optimization. The fixed dyadic witness is
    replayed by ccf_global_count without relying on a numerical optimizer.
    """
    poles, co, moments, gen, fields, sym, factor = sampled_coordinates(profile, count, cutoff)
    base = fields.T @ sym @ fields - np.eye(fields.shape[1])
    x, energy = solve_hinge(base, moments, gen, margin)
    return dict(
        poles=np.asarray(poles),
        co=co,
        X=x,
        margin=np.asarray(margin),
        sampled_energy=energy,
        sampled_metric=eigvalsh(np.eye(len(co)) + factor.T @ x @ factor),
    )


def solve_hinge(base, moments, gen, margin, *, iterations=3500, ftol=2e-13, gtol=2e-8):
    """Minimize the correction norm and the positive part of the shifted energy."""
    n = len(gen)

    # On a chart whose first coordinates are the observations, their matrix
    # is [I 0]. Apply this embedding by literal padding and restriction.
    def correction(x):
        if moments is None:
            return np.pad(x @ gen, ((0, len(base) - n), (0, 0)))
        return moments.T @ x @ gen

    shifted = margin * np.eye(len(base))
    lower = np.tril_indices(n)
    scale = np.where(lower[0] == lower[1], 1.0, np.sqrt(2))

    def unpack(v):
        x = np.zeros((n, n))
        x[lower] = v / scale
        return x + np.tril(x, -1).T

    def objective(v, penalty):
        update = correction(unpack(v))
        ev, rotation = np.linalg.eigh(base + (update + update.T) / 2 + shifted)
        active = np.maximum(ev, 0)
        projection = (rotation * active) @ rotation.T
        if moments is None:
            gradient = projection[:n] @ gen.T
            derivative = v + penalty * ((gradient + gradient.T) / 2)[lower] * scale
        else:
            gradient = moments @ projection @ gen.T
            packed = ((gradient + gradient.T) / 2)[lower] * scale
            derivative = v + penalty * packed
        return (v @ v + penalty * (active @ active)) / 2, derivative

    v = np.zeros(len(scale))
    for penalty in (1, 30, 1000, 30000, 3e5, 3e6):
        solution = minimize(
            objective,
            v,
            args=(penalty,),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=iterations, ftol=ftol, gtol=gtol, maxcor=20),
        )
        v = solution.x
        x = unpack(v)
        update = correction(x)
        energy = eigvalsh(base + (update + update.T) / 2)
        if energy[-1] < -0.98 * margin:
            break
    return x, energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=14)
    parser.add_argument("--method", choices=("riccati", "hinge"), default="riccati")
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--margin", type=float)
    parser.add_argument("--branch", type=int, choices=[-1, 0, 1], default=1)
    parser.add_argument("--output")
    args = parser.parse_args()
    hinge = args.method == "hinge"
    nodes = args.nodes if args.nodes is not None else (3072 if hinge else 4096)
    margin = args.margin if args.margin is not None else (0.22 if hinge else 0.30)
    p = ccf_data(json.loads(FIXTURE.read_text()), nodes)
    if hinge:
        sol = hinge_candidate(p, args.count, margin)
    else:
        sol = candidate(p, args.count, margin, branch=args.branch)
    if args.output:
        np.savez(args.output, **sol)
    print(
        json.dumps(
            dict(
                dimension=len(sol["X"]),
                min_metric=sol["sampled_metric"][:4].tolist(),
                energy=sol["sampled_energy"][-1],
                max_X=np.max(np.abs(sol["X"])),
                max_co=np.max(np.abs(sol["co"])),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
