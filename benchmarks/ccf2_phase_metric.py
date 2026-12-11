# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Propose a finite-rank metric for the second odd CCF profile.

The quadrature is a proposal. A profile enclosure, a signed energy Gram
bound and a metric-index test are required to turn it into a global count.
"""

import argparse
import json

import numpy as np
from ccf2_mode_score import FIXTURE
from ccf2_patch_score import fields
from ccf_phase_care import solve_hinge
from ccf_phase_metric import on_slice
from scipy.linalg import eigvalsh, qr, solve_continuous_are, svd


def profile_samples(model, refinement=1):
    """Resolve the thin layer around y=4.30 as well as the two logarithmic tails."""
    q = np.unique(
        np.r_[
            np.linspace(-15, 40, 2350 * refinement + 1),
            np.linspace(-2, 6, 1400 * refinement + 1),
            np.log(np.linspace(3.3, 5.6, 1024 * refinement + 1)),
            np.log(np.linspace(4.15, 4.43, 500 * refinement + 1)),
        ]
    )
    y = np.exp((q[:-1] + q[1:]) / 2)
    omega, _, h, v = fields(model, np.r_[0, y], 165)
    rate = float(model["rate"])
    normal = (1 + rate / 2) / h[0]
    rho = np.asarray(-normal * omega[1:], float)
    m = np.asarray(normal * v[1:] / y, float)
    d = 1 + rate - m
    dq = m - np.asarray(normal * h[1:], float)
    return dict(y=y, rho=rho, d=d, dq=dq, rate=rate, measure=rho * y * np.diff(q))


WEIGHT_POLES = np.array([-2, -7, -14, (16691 + 3686j) / 1024, (19014 + 264j) / 1024])
WEIGHT_ZEROS = np.array([-640, -1120, -1490, (27044 + 8438j) / 1024, (19675 + 1343j) / 1024])


def conjugates(values):
    values = np.asarray(values, dtype=complex)
    if (
        not np.all(np.isfinite(values))
        or np.any((values.imag == 0) & (values.real >= 0))
        or np.any(values.imag < 0)
    ):
        raise ValueError(
            "rational weight roots must be negative real or represent upper-half-plane pairs"
        )
    return np.asarray([v for z in values for v in ([z, np.conj(z)] if complex(z).imag else [z])])


def weight_roots(zeros, poles):
    """Validate simple factors used by the divided-difference and inverse-weight proofs."""
    z, s = conjugates(zeros), conjugates(poles)
    if (
        len(z) != len(s)
        or len(np.unique(s)) != len(s)
        or len(np.unique(np.r_[-20, z])) != len(z) + 1
    ):
        raise ValueError("the weight requires equal total degree and simple finite roots")
    if np.intersect1d(s, np.r_[-20, z]).size:
        raise ValueError("cancel common factors before supplying the weight")
    return z, s


def weight_values(data, zeros, poles):
    """Simple-pole weight r=(x+20) prod(x−z)/[x² prod(x−s)]."""
    y, d, dq = (data[k] for k in ("y", "d", "dq"))
    x = y * y
    z, s = weight_roots(zeros, poles)
    # Divide individual factors before multiplying so the tails avoid overflow.
    rational = (x + 20) / x**2
    slope = x / (x + 20) - 2
    for pole, zero in zip(s, z, strict=True):
        rational *= abs((x - zero) / (x - pole))
        slope += (x / (x - zero) - x / (x - pole)).real
    decay = -float(data["rate"]) / 2 - dq - d / 2 - d * slope
    return rational / y, decay


def weight_squares(data, zeros, poles):
    """Use exact divided differences on phase L0=0; only proposal coefficients are sampled."""
    y, d, dq, rate = (data[k] for k in ("y", "d", "dq", "rate"))
    x = y * y
    p, dec = weight_values(data, zeros, poles)
    if dec.min() <= 0:
        raise ValueError(f"unresolved transport sign: {dec.min()}")
    measure = data["measure"] / (p * dec)
    c = 4 / (np.pi * (1 + rate / 2)) * dq / x
    pw = p * y * (2 * d / rate - 1)
    bal = 2.0 ** np.rint(
        np.log2(np.linalg.norm(pw * np.sqrt(measure)) / np.linalg.norm(c * np.sqrt(measure))) / 2
    )
    positive = [(bal * c - pw / bal) / 2]
    negative = [(bal * c + pw / bal) / 2]
    all_poles, all_zeros = conjugates(poles), conjugates(zeros)
    for s in poles:
        residue = (
            (s + 20) * np.prod(s - all_zeros) / (s * s * np.prod(s - all_poles[all_poles != s]))
        )
        sensor = 1 / (x - s)
        if complex(s).imag:
            row = np.sqrt(2 * residue / np.pi) * sensor
            positive.append(row.real)
            negative.append(row.imag)
        else:
            rows = positive if residue.real > 0 else negative
            rows.append(np.sqrt(abs(residue.real) / np.pi) * sensor.real)
    return np.asarray(positive), np.asarray(negative), p, dec


def observation_poles(count):
    broad = np.geomspace(1, 130, count) * (-1 + 0.42j)
    near = []
    for scale in (0.15, 0.35, 0.85, 2.0, 5.0, 10.0):
        for offset in (-1, 0, 1):
            near.append(-18.54 + scale * (offset + 0.85j))
    return np.r_[[0.25, 2.0, 32.0, 256.0, 2e3, 2e4, 2e6], broad, near]


def measurements(data, poles):
    y, d, dq, measure, rate = (data[k] for k in ("y", "d", "dq", "measure", "rate"))
    x = y * y
    w = y * (2 * d / rate - 1)
    c = 4 / (np.pi * (1 + rate / 2)) * dq / x
    left, right = [], []
    for a in poles:
        sensor = 1 / (x + a)
        h = 2 / np.pi * (measure @ (y * sensor))
        k = sensor * (2 * dq + h - 1 + 2 * d * a * sensor) - (measure @ (sensor * w)) * c
        left.append(sensor.real)
        right.append(k.real)
        if a.imag:
            left.append(sensor.imag)
            right.append(k.imag)
    return np.asarray(left), np.asarray(right)


def reduction(data, zeros, poles, sensors, cutoff):
    pos, neg, p, dec = weight_squares(data, zeros, poles)
    full = data["measure"] / p
    measure = full / dec
    phase = 1 / data["y"] ** 2
    raw, k = measurements(data, sensors)
    obs = on_slice(raw, measure, phase)
    scale = np.linalg.norm(obs, axis=1)
    u, s, _ = svd(obs / scale[:, None], full_matrices=False)
    used = s > cutoff * s[0]
    co = (u[:, used] / scale[:, None] / s[used]).T
    obs, adj = co @ obs, co @ on_slice(k, measure, phase)
    h = np.vstack([on_slice(pos, measure, phase), on_slice(neg, measure, phase)])
    S = np.r_[np.ones(len(pos)), -np.ones(len(neg))]
    sub = qr(np.vstack([obs, adj, h]).T, mode="economic")[0]
    obs, adj, h = (f @ sub for f in (obs, adj, h))
    rot = qr(obs.T, mode="full")[0]
    rot[:, : len(obs)] = obs.T
    h, adj = h @ rot, adj @ rot
    base = h.T @ (h * S[:, None]) - np.eye(len(rot))
    actual = co @ on_slice(raw, full, phase)
    metric = np.linalg.cholesky(actual @ actual.T)
    return co, base, adj, metric, dec


def riccati(co, base, adj, metric, margin, branch):
    n = len(co)
    H = base + margin * np.eye(len(base))
    h11, h12, h22 = H[:n, :n], H[:n, n:], H[n:, n:]
    complement = eigvalsh(h22)[-1]
    if complement >= 0:
        raise ValueError(f"positive complement {complement}")
    V = -np.linalg.inv(h22)
    sensor = adj[:, n:]
    T = adj[:, :n] + sensor @ V @ h12.T
    Q = h11 + h12 @ V @ h12.T

    def sol(b):
        return b * solve_continuous_are(b * T / 2, sensor, Q, 4 * h22, balanced=True)

    X = sol(branch) if branch else (sol(1) + sol(-1)) / 2
    X = (X + X.T) / 2
    linear = np.pad(X @ adj, ((0, len(base) - n), (0, 0)))
    return X, eigvalsh(base + (linear + linear.T) / 2), eigvalsh(np.eye(n) + metric.T @ X @ metric)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", help="NPZ arrays poles and zeros; one per conjugate pair")
    parser.add_argument("--profile-cache")
    parser.add_argument("--save-profile")
    parser.add_argument("--output")
    parser.add_argument("--method", choices=("hinge", "riccati"), default="hinge")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--cutoff", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=0.18)
    args = parser.parse_args()
    model = json.loads(FIXTURE.read_text())["profile"]
    data = np.load(args.profile_cache) if args.profile_cache else profile_samples(model)
    if args.save_profile:
        np.savez(args.save_profile, **data)
    weight = np.load(args.weight) if args.weight else {"poles": WEIGHT_POLES, "zeros": WEIGHT_ZEROS}
    poles, zeros = (x[x.imag >= 0] for x in (weight["poles"], weight["zeros"]))
    sensors = observation_poles(args.count)
    co, base, adj, metric, dec = reduction(data, zeros, poles, sensors, args.cutoff)
    n = len(co)
    print(
        "transport, rows, complement, raw top",
        min(dec),
        n,
        eigvalsh(base[n:, n:])[-1],
        eigvalsh(base)[-1],
        flush=True,
    )
    if args.method == "hinge":
        x, energy = solve_hinge(
            base, None, adj, args.margin, iterations=2100, ftol=1e-12, gtol=1e-8
        )
        index = eigvalsh(np.eye(n) + metric.T @ x @ metric)
        print("energy, leading metric eigenvalues", energy[-1], index[:4])
        if args.output:
            np.savez(args.output, co=co, X=x, poles=sensors, weight_poles=poles, weight_zeros=zeros)
        return
    for branch in (1, -1, 0):
        try:
            X, energy, index = riccati(co, base, adj, metric, args.margin, branch)
        except (np.linalg.LinAlgError, ValueError) as e:
            print(branch, str(e), flush=True)
            continue
        print("branch,energy,metric", branch, energy[-1], index[:4], np.abs(X).max(), flush=True)
        if args.output and energy[-1] < 0 and index[1] < 0 < index[2]:
            np.savez(args.output, co=co, X=X, poles=sensors, weight_poles=poles, weight_zeros=zeros)
            break


if __name__ == "__main__":
    main()
