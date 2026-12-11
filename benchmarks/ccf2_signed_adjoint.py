# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Verify the L1 source-row norms for the unclipped, normalized hat adjoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ccf2_adjoint_kernel import Convolver
from ccf2_adjoint_variation import kernel_costs, source_density, subdivisions, up
from ccf2_center_lift_defect import make_coarse
from ccf2_interval_proof import FIXTURE
from ccf2_inverse_schur import aligned_grid, assembly, chart_points
from ccf2_origin_jet import origin_model
from flint import ctx
from omnibias.core.verified.interval_array import IntervalArray as IA
from scipy.linalg import solve

UNIT = 2.0**-53
C0 = 2 / np.pi
STATE_HASH = "bf4a620274f95a137b37f10ddd5490796c1d105a83a562481b022ed8f5093c8d"
COARSE_HASH = "6945f01046f94ce32001293f7cc8dc4146be538d96203d2ac8df36420055c0a2"


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def row_range(value):
    try:
        left, right = value.split(":")
        return int(left), int(right)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a half-open START:STOP interval") from error


def ordered_ranges(intervals, total):
    ordered = sorted(intervals)
    previous_stop = 0
    for start, stop in ordered:
        if not previous_stop <= start < stop <= total:
            raise ValueError("row ranges must be nonempty, disjoint and within the full output set")
        previous_stop = stop
    return ordered


def weights(coarse, proposal):
    def read(name):
        return json.loads(FIXTURE.with_name(name).read_bytes())

    model = json.loads(FIXTURE.read_bytes())["profile"]
    charts = read("ccf2_inverse_projection.json")
    reduction = read("ccf2_flux_reduction.json")
    signed = read("ccf2_inverse_schur_signed.json")
    sha = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    if (
        not sha
        == charts["fixture_sha256"]
        == reduction["fixture_sha256"]
        == signed["fixture_sha256"]
    ):
        raise ValueError("projection and frozen-center fingerprints differ")
    p = charts["profiles"][0]
    v, h = p["velocity_intervals_per_slab"], p["primitive_intervals_per_slab"]
    slabs = reduction["log_uniform_slabs"]
    g = aligned_grid(model, slabs, np.maximum(v, h), 1, origin_model(model), True)
    factors = []
    # C comes from the checked 12-power finite system. The correction used
    # here was proposed with three iterations of its lift. The final proof
    # uses the exact stored binary64 entries of H, independently of this fit.
    _a, _ = assembly(
        g,
        chart_points(slabs, v),
        chart_points(slabs, h),
        3,
        True,
        factor_callback=lambda *x: factors.extend(x[:4]),
    )
    if proposal:
        c = np.load(proposal)
    else:
        rem, measurement, lift, _ = factors
        proposed = lift.copy()
        for _ in range(12):
            proposed = lift + rem @ proposed
        a = np.eye(measurement.shape[0]) - measurement @ proposed
        c = solve(a, np.eye(len(a)))
    if digest(c) != signed["proposal_sha256"]:
        raise ValueError("source Schur proposal does not match the checked dyadics")
    H, _ = make_coarse(*factors, c, 12)
    # H itself defines the exact binary64 coefficients of the present lift.
    np.savez(
        coarse,
        x=g.mid,
        H=H,
        c_sha256=digest(c),
        h_sha256=digest(H),
    )
    return H, g.mid


def interpolation(nodes, points):
    ix = np.clip(np.searchsorted(nodes, points) - 1, 0, len(nodes) - 2)
    a = (points - nodes[ix]) / (nodes[ix + 1] - nodes[ix])
    return ix, a


def average_kernel(convolver, ts, qs):
    # Each mass is the exact integral divided by the true point spacing.
    p, perr = convolver.difference(ts[:, None], qs[None, :])
    step = IA.point(ts[1:]) - IA.point(ts[:-1])
    a = (IA.point(p[1:]) - IA.point(p[:-1]) + IA(-2 * perr, 2 * perr)) / IA(
        step.lo[:, None], step.hi[:, None]
    )
    return a


def signed_rows(ts, qs, coarse_x, hrows, target, beta, cp, atom, f, convolver, direct, integrated):
    """Whole finite-window L1 norm plus any separate quadrature costs supplied by the caller."""
    # hrows contain exact dyadic coarse values for each chosen output. Their
    # normalized, unclipped hat interpolation is affine on every source cell.
    wmass = np.r_[np.diff(coarse_x)[0], coarse_x[2:] - coarse_x[:-2], np.diff(coarse_x)[-1]] / 2
    i, theta = interpolation(coarse_x, ts)
    base = hrows / wmass
    h = (1 - theta[:, None]) * base[:, i].T + theta[:, None] * base[:, i + 1].T
    # Only nonnegative convex weights enter this summation; with rounding,
    # the integrated coefficient error is <= 32u times each coarse row norm.
    herror = 32 * UNIT * np.sum(np.abs(hrows), axis=1)
    g, ge = convolver.apply(beta)
    g += C0 * cp[None, :]
    ge = up(ge + 8 * UNIT * (np.max(abs(g), axis=0) + abs(cp)) + 1e-280)
    finite = np.isfinite(target)
    # At infinite targets the direct atom coefficient is identically zero.
    if np.any(atom[~finite] != 0):
        raise ValueError("a limiting row has a nonzero local atom")
    a = np.zeros((len(ts) - 1, len(target)))
    if np.any(finite):
        mean = average_kernel(convolver, ts, target[finite])
        am = IA(mean.lo, mean.hi) * IA.point(atom[finite])
        a[:, finite] = am.mid
        aerr = np.zeros_like(a)
        aerr[:, finite] = up(np.maximum(abs(am.lo - am.mid), abs(am.hi - am.mid)))
    else:
        aerr = np.zeros_like(a)
    idx = np.searchsorted(qs, target[finite])
    if not np.array_equal(qs[idx], target[finite]):
        raise ValueError("output atom must be a quadrature knot")
    atom_cost = np.zeros(len(target))
    atom_cost[finite] = up(abs(atom[finite]) * direct[idx])
    step = up(np.diff(ts))
    fc = f.mid
    fr = up(np.maximum(abs(f.lo - fc), abs(f.hi - fc)))
    weights = step * f.hi
    gl = g[:-1] + a
    gr = g[1:] + a
    al = np.abs(fc[:, None] * gl - h[:-1])
    ar = np.abs(fc[:, None] * gr - h[1:])
    piece = (al + ar) / 2
    center = step @ piece
    # For the smooth part g, linear interpolation P at t endpoints gives an
    # integrated error bounded by sum |jump(beta)| times the corresponding
    # source-weighted trapezoid costs. The additive regularizer is affine.
    jumps = np.r_[beta[:1], np.diff(beta, axis=0), -beta[-1:]]
    interp = integrated @ abs(jumps)
    density = up(step * fr) @ np.maximum(abs(gl), abs(gr))
    evaluation = weights @ aerr + np.sum(weights) * ge
    # Uniform elementary arithmetic error for stored midpoints, products
    # and the n-term sums in this function. Keep the absolute values of the
    # signed endpoint terms so cancellation in product subtraction is covered.
    sum_abs = step @ (
        np.maximum(abs(fc[:, None] * gl), abs(fc[:, None] * gr))
        + np.maximum(abs(h[:-1]), abs(h[1:]))
    )
    gamma = 4 * (len(ts) + len(qs) + 100) * UNIT
    arithmetic = up(
        herror + gamma * (1 + sum_abs + center + interp + density + evaluation + atom_cost) + 1e-270
    )
    return np.stack([center, interp, atom_cost, density, evaluation, arithmetic], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coarse", type=Path)
    p.add_argument("--build-coarse", action="store_true")
    p.add_argument("--proposal", type=Path)
    p.add_argument("--targets", type=Path)
    p.add_argument("--charts", nargs="+", type=Path)
    p.add_argument("--q-ref", type=int, default=16)
    p.add_argument("--t-ref", type=int, default=64)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--near", type=float, nargs="+")
    p.add_argument("--start", type=int, help="first row in the full ordered output set")
    p.add_argument("--stop", type=int, help="exclusive last row in the full ordered output set")
    p.add_argument(
        "--range",
        dest="ranges",
        action="append",
        type=row_range,
        metavar="START:STOP",
        help="repeat to replay disjoint half-open global row intervals in one pass",
    )
    p.add_argument(
        "--expect-output-sha256", help="require this digest of the full finite output mesh"
    )
    args = p.parse_args()
    ctx.prec = 192
    if args.build_coarse:
        if not args.coarse:
            p.error("--build-coarse requires a destination --coarse")
        H, nodes = weights(args.coarse, args.proposal)
        print(json.dumps({"state_sha256": digest(H), "nodes_sha256": digest(nodes)}), flush=True)
        return
    from ccf2_adjoint_quadrature import AdjointQuadrature

    data = np.load(
        args.coarse or FIXTURE.with_name("ccf2_stationary_hat_dyadics.npz"), allow_pickle=False
    )
    H, x = data["H"], data["x"]
    if not (H.shape == (len(x), len(x)) and digest(H) == STATE_HASH and digest(x) == COARSE_HASH):
        raise ValueError("signed-state weights failed verification")
    base = np.load(args.targets)
    if not (
        base.ndim == 1
        and np.all(np.isfinite(base))
        and np.all(np.diff(base) > 0)
        and base[0] == x[0]
        and base[-1] == x[-1]
        and np.all(np.isin(x, base))
    ):
        raise ValueError("output mesh is not nested")
    qs = np.unique(np.r_[subdivisions(x, args.q_ref), base, 0.0])
    ts = np.unique(np.r_[subdivisions(x, args.t_ref), qs])
    targets = np.r_[-np.inf, base, np.inf]
    if args.batch <= 0:
        p.error("--batch must be positive")
    output_sha = digest(base)
    if args.expect_output_sha256 is not None and args.expect_output_sha256 != output_sha:
        p.error("full output mesh SHA-256 differs from --expect-output-sha256")
    if args.ranges and (args.start is not None or args.stop is not None or args.near):
        p.error("--range cannot be combined with --start, --stop or --near")
    first = 0 if args.start is None else args.start
    stop = len(targets) if args.stop is None else args.stop
    try:
        ranges = ordered_ranges(args.ranges or [(first, stop)], len(targets))
    except ValueError as error:
        p.error(str(error))
    first, stop = ranges[0][0], ranges[-1][1]
    portion = bool(args.ranges) or first != 0 or stop != len(targets)
    selected = {"selected_ranges": ranges} if args.ranges else {}
    if args.near:
        if portion:
            p.error("--near and an indexed row interval cannot be combined")
        targets = np.unique([base[np.argmin(abs(base - y))] for y in args.near])
        ranges = [(0, len(targets))]
    tested = sum(right - left for left, right in ranges)
    f = source_density(ts, args.charts)
    direct, integrated = kernel_costs(ts, f.hi, qs)
    q = AdjointQuadrature(x, qs, args.charts)
    convolver = Convolver(qs, ts)
    print(
        json.dumps(
            {
                "source_cells": len(ts) - 1,
                "integration_cells": len(qs) - 1,
                "tested_outputs": tested,
                "state_sha256": digest(H),
                "output_sha256": output_sha,
                "fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                "coarse_nodes_sha256": digest(x),
                "q_refinement": args.q_ref,
                "source_refinement": args.t_ref,
                "first_output": first,
                "stop_output": stop,
                "nearest_target_diagnostic": bool(args.near),
                **selected,
            }
        ),
        flush=True,
    )
    maximum = 0
    batches = (
        (j, min(j + args.batch, right))
        for left, right in ranges
        for j in range(left, right, args.batch)
    )
    for start, end in batches:
        tt = targets[start:end]
        i, a = interpolation(x, np.clip(tt, x[0], x[-1]))
        hr = H[i] * (1 - a[:, None]) + H[i + 1] * a[:, None]
        # On the origin continuation the preconditioner correction vanishes.
        hr[np.isneginf(tt)] = 0
        beta, cp, error, atom, _ = q.rows(hr, tt)
        values = signed_rows(ts, qs, x, hr, tt, beta, cp, atom, f, convolver, direct, integrated)
        # Interpolation of the H rows only uses convex values. Its perturbation
        # has norm at most 16u*max|H|_1*(1+||K||). Use the published continuum
        # decomposition to bound ||K|| < .2+777*18.871 < 15000.
        rounding = up(16 * UNIT * np.max(np.sum(abs(H), axis=1)) * 15001 + 1e-270)
        costs = up((np.sum(values, axis=1) + error + rounding) * (1 + 1e-14) + 1e-270)
        if not np.all(np.isfinite(costs)):
            raise ArithmeticError("nonfinite signed row enclosure")
        j = np.argmax(costs)
        maximum = max(maximum, costs[j])
        print(
            json.dumps(
                {
                    "batch_start": start,
                    "batch_size": len(tt),
                    "worst_target": str(tt[j]),
                    "source_L1_upper": costs[j],
                    "terms": values[j].tolist(),
                    "coefficient_error": error[j],
                    "running_max": maximum,
                }
            ),
            flush=True,
        )
    if portion:
        print(
            json.dumps(
                {
                    "first_output": first,
                    "stop_output": stop,
                    "partial_source_rows_upper": maximum,
                    **(
                        {
                            **selected,
                            "tested_outputs": tested,
                            "output_sha256": output_sha,
                            "state_sha256": digest(H),
                        }
                        if args.ranges
                        else {}
                    ),
                }
            ),
            flush=True,
        )
    if not args.near and not portion:
        print(
            json.dumps(
                {
                    "all_finite_source_rows_upper": maximum,
                    "finite_output_nodes": len(base),
                    "limiting_output_rows": ["-Infinity", "+Infinity"],
                    "tested_outputs": len(targets),
                    "source_and_output_ray_transfer_included": False,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
