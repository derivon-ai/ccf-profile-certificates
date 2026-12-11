# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Transfer a specified coarse CCF2 preconditioner to a finer finite spline space."""

import argparse
import hashlib
import json
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

import numpy as np
from ccf2_inverse_schur import DATA, aligned_grid, assembly, chart_points, neumann_roundoff
from ccf2_origin_jet import origin_model
from flint import arb, ctx
from scipy.linalg import solve
from scipy.sparse import csr_matrix


def transfer(coarse, fine, cut=None, rule="voronoi"):
    """Integrate the fine hats against normalized coarse cell or hat functionals."""
    c, f = ([Fraction.from_float(float(x)) for x in a] for a in (coarse, fine))
    if c[0] != f[0] or c[-1] != f[-1]:
        raise ValueError("source endpoints differ")
    mids = [c[0], *((a + b) / 2 for a, b in zip(c[:-1], c[1:], strict=True)), c[-1]]
    if cut is not None:
        cut = Fraction.from_float(cut)
    sr, sc, sv = [], [], []
    for i, x in enumerate(f):
        j = min(bisect_right(c, x) - 1, len(c) - 2)
        t = (x - c[j]) / (c[j + 1] - c[j])
        sr.extend((i, i))
        sc.extend((j, j + 1))
        sv.extend((float(1 - t), float(t)))
    lr, lc, lv = [], [], []

    def integrate(i, a, b, denom, va, vb):
        end = b if cut is None else min(b, cut)
        j = bisect_right(f, a) - 1
        lo = a
        while lo < end:
            hi = min(f[j + 1], end)
            w0, w1 = (va + (vb - va) * (s - a) / (b - a) for s in (lo, hi))
            t0, t1 = ((s - f[j]) / (f[j + 1] - f[j]) for s in (lo, hi))
            mass = (hi - lo) / (6 * denom)
            right = (2 * w0 + w1) * t0 + (w0 + 2 * w1) * t1
            lr.extend((i, i))
            lc.extend((j, j + 1))
            lv.extend((float(mass * (3 * (w0 + w1) - right)), float(mass * right)))
            j += 1
            lo = hi

    if rule == "voronoi":
        for i, (a, b) in enumerate(zip(mids[:-1], mids[1:], strict=True)):
            integrate(i, a, b, b - a, 1, 1)
    elif rule == "hat":
        for i, node in enumerate(c):
            a, b = c[max(i - 1, 0)], c[min(i + 1, len(c) - 1)]
            denom = (b - a) / 2
            if a < node:
                integrate(i, a, node, denom, 0, 1)
            if node < b:
                integrate(i, node, b, denom, 1, 0)
    else:
        raise ValueError("unknown restriction rule")
    s = csr_matrix((sv, (sr, sc)), shape=(len(f), len(c)))
    lmat = csr_matrix((lv, (lr, lc)), shape=(len(c), len(f)))
    return s, lmat


def bounded_norm(a):
    n = max(a.shape)
    g = 16 * n * arb(2) ** -53
    return ((arb(float(np.linalg.norm(a, np.inf))) + arb("1e-280")) / (1 - g)).upper()


def make_coarse(rem, measurement, lift, iterated, candidate, power):
    n, rank = lift.shape
    g = 16 * max(rank, n) * arb(2) ** -53
    tau = arb("1e-280")
    r, e, u, c = map(bounded_norm, (rem, measurement, iterated, candidate))
    if not r < 1:
        raise ArithmeticError("finite Neumann tail does not contract")
    report = {
        "cells": n - 1,
        "input_coordinates": n,
        "rank": rank,
        "omitted_norm_observed": float(np.linalg.norm(rem, np.inf)),
        "lift_norm_observed": float(np.linalg.norm(lift, np.inf)),
        "extraction_norm_observed": float(np.linalg.norm(measurement, np.inf)),
    }
    ue = neumann_roundoff(report, power, iterate_only=True)
    uc = iterated @ candidate
    error = ue * c + g * u * c + tau
    base = uc @ measurement + np.eye(n)
    base_error = error * e + g * (1 + 2 * bounded_norm(uc) * e) + tau
    out, error = base, base_error
    steps = min(3, power)
    for _ in range(steps):
        error = (
            base_error + error * r + g * (1 + bounded_norm(base) + 2 * bounded_norm(out) * r) + tau
        )
        out = base + out @ rem
    error += (bounded_norm(base) + base_error) * r ** (steps + 1) / (1 - r) if steps < power else 0
    error += g * (1 + bounded_norm(out)) + tau
    out.flat[:: n + 1] -= 1
    return out, error.upper()


def check_fine(k, ke, coarse_x, fine_x, h, h_error, clipped, rule):
    # Treat the stored D,J,E as dyadics; their continuum quadrature error is separate.
    g = 16 * max(k.shape) * arb(2) ** -53
    tau = arb("1e-280")
    true_cut = 17 * arb(2).log()
    cut = float(true_cut.mid()) if clipped else None
    s, lmat = transfer(coarse_x, fine_x, cut, rule)
    # L and S have nonnegative rows of sum at most 1; protect rounding of
    # exact fractions and addition of two hat contributions at the same node.
    transfer_error = 16 * arb(2) ** -53
    lerror = transfer_error
    if clipped:
        spacing = min(
            arb(float(b)) - arb(float(a)) for a, b in zip(coarse_x[:-1], coarse_x[1:], strict=True)
        )
        lerror += 2 * abs(true_cut - cut) / spacing
    # R=L(I-K); the sum with L is retained before applying the large H.
    r = lmat.toarray() - lmat @ k
    kmax, hmax = bounded_norm(k), bounded_norm(h)
    re = lerror * (1 + kmax + ke) + ke + g * (2 + 3 * kmax) + tau
    rmax = bounded_norm(r)
    hr = h @ r
    he = h_error * (rmax + re) + hmax * re + g * hmax * rmax + tau
    hrmax = bounded_norm(hr)
    defect = k - s @ hr
    de = ke + he + transfer_error * (hrmax + he) + g * (1 + kmax + 3 * hrmax) + tau
    row_norms = np.abs(defect).sum(axis=1)
    critical = int(np.argmax(row_norms))
    value = arb(float(row_norms[critical]))
    flip = (-1.0) ** np.arange(len(fine_x))
    out = dict(
        clipped=clipped,
        restriction=rule,
        finite_defect_lower=(value * (1 - g) - de - tau).lower(),
        finite_defect_upper=(value / (1 - g) + de + tau).upper(),
        assembly_roundoff_norm_upper=de.upper(),
        alternating_input_gain_observed=float(max(abs(defect @ flip))),
        maximizing_fine_row=critical,
        maximizing_log_node=float(fine_x[critical]),
        crossings_in_sign_of_maximizing_row=int(
            np.count_nonzero(np.diff(np.signbit(defect[critical])))
        ),
    )
    if value > arb("0.8659"):
        zmax = bounded_norm(defect)
        square = arb(0)
        for start in range(0, len(defect), 128):
            square = square.max(bounded_norm(defect[start : start + 128] @ defect))
        square_error = (2 * zmax + de) * de + g * zmax**2 + tau
        out["finite_squared_defect_upper"] = (square + square_error).upper()
    return out


def row_norm(a):
    return bounded_norm(a.reshape(1, -1))


def boundary_checks(rem, measurement, lift, coarse_x, fine_x, h, h_error, coarse_moment, rate):
    # K_infinity is the moment functional after division by the log weight.
    g = 16 * len(fine_x) * arb(2) ** -53
    tau = arb("1e-280")
    c = 2 / (1 + arb(rate)) ** 2
    f = float(c.mid())
    if not abs(c - f) < g * c:
        raise ArithmeticError("inaccurate limit coefficient")
    km, last = f * measurement[0], rem[-1] + lift[-1] @ measurement
    j, e, d = map(bounded_norm, (lift, measurement, rem))
    kmax = d + j * e
    km_error = 3 * g * c * row_norm(measurement[0]) + tau
    last_error = g * (1 + 2 * row_norm(lift[-1]) * e + row_norm(rem[-1])) + tau
    gap = row_norm(km - last)
    gap_error = km_error + last_error + g * (1 + row_norm(km) + row_norm(last) + gap) + tau
    # h_infty = c E_coarse[0] P_h, with P_h = I+h.
    improved = f * (coarse_moment + coarse_moment @ h)
    hm = bounded_norm(h)
    improved_error = c * row_norm(coarse_moment) * (h_error + 5 * g * (1 + hm)) + tau
    first_tail = max(0, int(np.searchsorted(coarse_x, 17 * np.log(2), side="right")) - 2)
    result = dict(
        common_half_gap_lower=((gap * (1 - 2 * g) - gap_error - tau) / 2).lower(),
        common_half_gap_upper=((gap + gap_error) / 2).upper(),
        moment_continuation_row_norm_upper=(row_norm(improved) + improved_error).upper(),
        moment_continuation_tail_columns_norm_upper=(
            row_norm(improved[first_tail:]) + improved_error
        ).upper(),
        first_tail_input=first_tail,
        checks=[],
    )
    cut = 17 * arb(2).log()
    cutpoint = float(cut.mid())
    spacing = min(
        arb(float(b)) - arb(float(a)) for a, b in zip(coarse_x[:-1], coarse_x[1:], strict=True)
    )
    for rule in ("voronoi", "hat"):
        for clipped in (False, True):
            _, lmat = transfer(coarse_x, fine_x, cutpoint if clipped else None, rule)
            le = 16 * arb(2) ** -53 + (2 * abs(cut - cutpoint) / spacing if clipped else 0)
            entry = dict(restriction=rule, clipped=clipped)
            for name, row, err in (
                ("constant", h[-1], h_error),
                ("moment", improved, improved_error),
            ):
                b = row @ lmat
                be = err + row_norm(row) * (le + 2 * g) + tau
                bj = b @ lift
                bk = b @ rem + bj @ measurement
                # The b products use the actual signed vector. Enclose their
                # arithmetic error independently of the continuum consistency.
                bke = be * kmax + 4 * g * (1 + row_norm(b) * kmax + row_norm(bj) * e) + tau
                defect = km - b + bk
                loss = (
                    km_error
                    + be
                    + bke
                    + 4 * g * (1 + row_norm(km) + row_norm(b) + row_norm(bk))
                    + tau
                )
                dn = row_norm(defect)
                entry[name + "_infinity_defect_lower"] = (
                    (dn * (1 - 2 * g) - loss - tau).max(0).lower()
                )
                entry[name + "_infinity_defect_upper"] = (dn + loss).upper()
            result["checks"].append(entry)
    return result


def run(candidate_path, refinement, boundary_only=False):
    source = (DATA / "ccf2_polished_modes.json").read_bytes()
    model = json.loads(source)["profile"]
    rec = json.loads((DATA / "ccf2_flux_reduction.json").read_bytes())
    profiles = json.loads((DATA / "ccf2_inverse_projection.json").read_bytes())
    signed = json.loads((DATA / "ccf2_inverse_schur_signed.json").read_bytes())
    digest = hashlib.sha256(source).hexdigest()
    if any(item["fixture_sha256"] != digest for item in (rec, profiles, signed)):
        raise ValueError("CCF2 data refer to different fixtures")
    chosen = profiles["profiles"][0]
    slabs = rec["log_uniform_slabs"]
    counts = [
        max(v, h)
        for v, h in zip(
            chosen["velocity_intervals_per_slab"],
            chosen["primitive_intervals_per_slab"],
            strict=True,
        )
    ]
    xs = chart_points(slabs, chosen["velocity_intervals_per_slab"])
    knots = chart_points(slabs, chosen["primitive_intervals_per_slab"])
    origin = origin_model(model)
    coarse = aligned_grid(model, slabs, counts, 1, origin, True)
    factors = []
    matrix, _ = assembly(
        coarse, xs, knots, 12, True, factor_callback=lambda *x: factors.extend(x[:4])
    )
    candidate = np.load(candidate_path) if candidate_path else solve(matrix, np.eye(len(matrix)))
    chash = hashlib.sha256(candidate.astype("<f8", copy=False).tobytes()).hexdigest()
    if chash != signed["proposal_sha256"]:
        raise ValueError("Schur candidate hash mismatch")
    h, h_error = make_coarse(*factors, candidate, 12)
    coarse_moment = factors[1][0].copy()
    factors.clear()
    del matrix, candidate
    fine = aligned_grid(model, slabs, counts, refinement, origin, True)
    result = []

    def on_fine(rem, measurement, lift, it, grid):
        if boundary_only:
            result.append(
                boundary_checks(
                    rem,
                    measurement,
                    lift,
                    coarse.mid,
                    fine.mid,
                    h,
                    h_error,
                    coarse_moment,
                    model["rate"],
                )
            )
            return
        g = 16 * max(rem.shape) * arb(2) ** -53
        j, e, d = map(bounded_norm, (lift, measurement, rem))
        k = rem + lift @ measurement
        ke = g * (1 + d + 2 * j * e) + arb("1e-280")
        for rule in ("voronoi", "hat"):
            for clipped in (False, True):
                result.append(check_fine(k, ke, coarse.mid, fine.mid, h, h_error, clipped, rule))

    assembly(fine, xs, knots, 0, True, factor_callback=on_fine)
    return dict(
        fixture_sha256=digest,
        candidate_sha256=chash,
        coarse_nodes=len(coarse.mid),
        fine_nodes=len(fine.mid),
        checks=result,
        continuum_defect_verified=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--refinement", type=int, default=2)
    parser.add_argument("--boundary-only", action="store_true")
    args = parser.parse_args()
    with ctx.workprec(192):
        print(
            json.dumps(
                run(args.candidate, args.refinement, args.boundary_only),
                indent=2,
                default=lambda a: a.str(20),
            )
        )
