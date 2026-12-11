# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Numerical Schur inverse proposal for the adaptive stationary CCF flux matching equations.

The retained unknowns are λ, both log-end amplitudes, the log-left density
of each interior panel, and its left drift. The eliminated unknown is the
density on the panels and both exterior intervals. This diagnostic uses
log-midpoint quadrature for the density resolvent; the velocity kernel
is integrated analytically on each constant-density cell. Finite precision,
quadrature, trial-to-fixed-point and exterior truncation errors need their
own operator bounds before this proposal can enter an existence proof.
"""

import argparse
import json

import numpy as np
from ccf_normalized_defect import ROOT, gauge_bracket, normalized_state
from ccf_orientation import profile
from ccf_proof_bounds import potential_fields
from flint import arb, ctx, fmpq
from scipy.linalg import solve
from scipy.special import xlogy

PANELS = (4,) * 12 + (16, 256, 256, 16, 8, 8, 4, 4, 4, 4, 4, 4, 4) + (2,) * 11
FIXTURE = ROOT / "docs/benchmarks/ccf_recovered_cpu.json"


def normalized_model(data):
    """Numerical evaluation of the exact rate and gauge construction of certify()."""
    with ctx.workprec(192):
        rate, _, blocks = normalized_state(data)
        lo, hi = gauge_bracket(blocks)
        target = -arb(fmpq(1, 20))
        for _ in range(56):
            mid = (lo + hi) / 2
            value = potential_fields(blocks, mid / 2, arb(1), 1)[0][0]
            if value > target:
                lo = mid
            elif value < target:
                hi = mid
            else:
                raise ArithmeticError("gauge bisection exhausted working precision")
        scale = np.longdouble(((lo + hi) / 2).mid().str(30, radius=False))
        rate = np.longdouble(rate.mid().str(30, radius=False))
    raw = profile({**data, "lambda": rate}, np.array(data["coefficients"], dtype=np.longdouble))

    def evaluate(y):
        omega, slope, hilbert, velocity = raw(scale * np.asarray(y, dtype=np.longdouble))
        return omega, scale * slope, hilbert, velocity / scale

    return evaluate, rate, scale


def primitive(z):
    """Primitive of exp(z) log|(exp(z)+1)/(exp(z)-1)|/π."""
    result = np.empty_like(z)
    large = z > 6
    zz = z[large]
    v = np.exp(-2 * zz)
    result[large] = 2 * zz + 2 - v / 3 - v**2 / 10 - v**3 / 21
    small = z < -1
    x = np.exp(z[small])
    result[small] = x * (np.log1p(x) - np.log1p(-x)) + np.log1p(-(x**2))
    middle = ~(small | large)
    x = np.exp(z[middle])
    # xlogy handles x=1, where the primitive is continuous.
    result[middle] = (1 + x) * np.log1p(x) - xlogy(x - 1, np.abs(x - 1))
    return result / np.pi


def mesh(refinement):
    if refinement < 1:
        raise ValueError("positive refinement required")
    edges = np.r_[
        np.concatenate(
            [np.arange(n, dtype=float) / n + k for k, n in enumerate(PANELS, start=-12)]
        ),
        24.0,
    ] * np.log(2)
    bounds = np.r_[-48 * np.log(2), edges, 80 * np.log(2)]
    counts = [144 * refinement] + [refinement] * (len(edges) - 1) + [224 * refinement]
    fine = np.concatenate(
        [np.linspace(bounds[i], bounds[i + 1], n + 1)[:-1] for i, n in enumerate(counts)]
        + [bounds[-1:]]
    )
    cuts = np.r_[0, np.cumsum(counts)]
    return fine, cuts


def velocity_rows(query, edges, density):
    # For positive density φ=-Ω, U/y=∫ K(s-q) φ(s) ds on the log line.
    result = np.empty((len(query), len(density)))
    for i, q in enumerate(query):
        result[i] = np.diff(primitive(edges - q)) * density
    return result


def trial_increments(evaluate, edges, rate):
    """Integrate d(log(Tφ/φ))/dq from each face to the midpoint and next face."""
    half_grid = np.empty(2 * len(edges) - 1)
    half_grid[::2] = edges
    half_grid[1::2] = (edges[1:] + edges[:-1]) / 2
    half = np.diff(half_grid) / 2
    center = half_grid[:-1] + half
    x, weights = np.polynomial.legendre.leggauss(10)
    integral = np.zeros_like(center)
    for node, weight in zip(x, weights, strict=True):
        y = np.exp(center + half * node)
        omega, slope, hilbert, velocity = evaluate(y)
        drift = 1 + rate - velocity / y
        integral -= weight * ((1 - hilbert) / drift + y * slope / omega)
    return (half * integral).reshape(-1, 2)


def complement(evaluate, edges, cuts, rate, dm, de, km, ke, k0):
    """Solve the anchored nonlinear density by subtracting the analytic trial fields."""
    raw = trial_increments(evaluate, edges, rate)
    step = np.diff(edges)
    groups = len(cuts) - 1
    h = np.zeros(len(dm))
    traces = np.zeros(groups)
    anchors = np.zeros(groups)
    for iteration in range(40):
        relative = np.expm1(h)
        mids, ends, origin = km @ relative, ke @ relative, k0 @ relative
        new = np.empty_like(h)
        for g, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
            far = g == groups - 1
            anchor = 0 if far else (origin if g == 0 else ends[g])
            anchors[g] = anchor
            delta = mids[start:stop] - anchor
            d = dm[start:stop]
            # Exact subtraction of λ/(d-δ)-λ/d. Midpoint rule applies
            # only to the field correction; raw has an independent Gauss rule.
            corrected = rate * step[start:stop] * delta / (d * (d - delta))
            first = raw[start:stop, 0] + corrected / 2
            last = raw[start:stop, 1] + corrected / 2
            total = first + last
            if far:
                summed = -np.cumsum(total[::-1])[::-1]
                middle = summed + first
                end, full = start, summed[0]
            else:
                summed = np.cumsum(total)
                middle = summed - last
                end, full = stop, summed[-1]
            new[start:stop] = -np.log1p(-delta / d) + middle
            end_group = g if far else g + 1
            traces[g] = -np.log1p(-(ends[end_group] - anchor) / de[end]) + full
        defect = np.max(np.abs(new - h))
        if defect < 5e-18:
            return h, traces, mids, ends, origin, anchors, iteration + 1
        h = new
    raise ArithmeticError("the numerical conditional density iteration did not converge")


def schur(data, refinement):
    evaluate, rate, scale = normalized_model(data)
    alpha = 1 / (1 + rate)
    edges, cuts = mesh(refinement)
    mid = (edges[1:] + edges[:-1]) / 2
    step = np.diff(edges)
    ym, ye = np.exp(mid), np.exp(edges)
    omega, _, _, u = evaluate(ym)
    de = 1 + rate - evaluate(ye)[3] / ye
    dm = 1 + rate - u / ym
    density = np.asarray(-omega, dtype=float)
    dm, de = np.asarray(dm, dtype=float), np.asarray(de, dtype=float)
    d0, dinf = rate / 2, 1 + rate
    km, ke = velocity_rows(mid, edges, density), velocity_rows(edges[cuts], edges, density)
    k0 = (2 / np.pi) * step * density
    h, jump_values, mids, ends, origin, anchors, iters = complement(
        evaluate, edges, cuts, rate, dm, de, km, ke, k0
    )
    relative = np.exp(h)
    km *= relative
    ke *= relative
    k0 *= relative

    panels = len(cuts) - 3
    size, groups = 2 * panels + 3, panels + 2
    ia, ib = 3, 3 + panels
    local = np.zeros((len(mid), len(mid)))
    forcing = np.zeros((len(mid), size))
    trace_local = np.zeros((groups, len(mid)))
    trace_forcing = np.zeros((groups, size))
    for group in range(groups):
        first, stop = cuts[group : group + 2]
        near, far = group == 0, group == groups - 1
        if near:
            da, ka, amplitude, c = d0, k0, 1, 0.5
        elif far:
            da, ka, amplitude, c = dinf, np.zeros_like(k0), 2, 1.0
        else:
            da, ka, amplitude, c = de[first], ke[group], ia + group - 1, 0.0
        # d(q)=d_anchor-(m(q)-m_anchor), m=U/y. For the ends, d_anchor
        # varies by c δλ. The far leading log-density varies by α²q δλ.
        drift_col = None if near or far else ib + group - 1
        indices = range(stop - 1, first - 1, -1) if far else range(first, stop)
        sign = -1 if far else 1
        hsum = np.zeros_like(k0)
        lsum, bsum = 0.0, 0.0
        for j in indices:
            d = dm[j] - mids[j] + anchors[group]
            kdiff = km[j] - ka
            step_signed = sign * step[j]
            gain = rate * step_signed / d**2
            log_gain = step_signed * (1 / d - rate * c / d**2 - (alpha**2 if far else 0))
            local[j] = kdiff / d + hsum + gain * kdiff / 2
            forcing[j, 0] = c * (1 / da - 1 / d) + lsum + log_gain / 2
            if far:
                forcing[j, 0] += alpha**2 * mid[j]
            forcing[j, amplitude] = 1
            if drift_col is not None:
                forcing[j, drift_col] = 1 / da - 1 / d + bsum - gain / 2
            hsum += gain * kdiff
            lsum += log_gain
            bsum -= gain
        end = first if far else stop
        end_group = group if far else group + 1
        end_drift = de[end] - ends[end_group] + anchors[group]
        trace_local[group] = (ke[end_group] - ka) / end_drift + hsum
        trace_forcing[group, 0] = c * (1 / da - 1 / end_drift) + lsum
        if far:
            trace_forcing[group, 0] += alpha**2 * edges[end]
        trace_forcing[group, amplitude] = 1
        if drift_col is not None:
            trace_forcing[group, drift_col] = 1 / da - 1 / end_drift + bsum

    # Solve the derivative fixed point dF/dx=(I-T_F)^(-1)T_x before
    # imposing the moment, gauge, N+1 density jumps and N drift traces.
    del km
    local *= -1
    local.flat[:: len(mid) + 1] += 1
    response = solve(local, forcing, overwrite_a=True)
    traces = trace_forcing + trace_local @ response
    s = np.zeros((size, size))
    s[0] = -2 * (k0 @ response)
    s[0, 0] += 1
    node_index = cuts[1:-2]
    gauge = int(np.argmin(abs(edges[node_index] + np.log(2))))
    if abs(edges[node_index[gauge]] + np.log(2)) > 1e-14:
        raise ArithmeticError("the mesh does not contain the exact gauge node")
    s[1, ia + gauge] = 1
    jumping = s[2 : panels + 3]
    jumping[:panels] = -traces[:panels]
    jumping[np.arange(panels), ia + np.arange(panels)] += 1
    jumping[-1] = traces[-1] - traces[-2]
    drift_rows = s[panels + 3 :]
    drift_rows[:] = ke[1:-2] @ response
    drift_rows[:, 0] -= 1
    drift_rows[np.arange(panels), ib + np.arange(panels)] += 1
    err = np.r_[
        -2 * origin, 0.0, -jump_values[:panels], jump_values[-1] - jump_values[-2], ends[1:-2]
    ]
    # δλ and the two logarithmic end amplitudes are coordinates 0,1,2.
    newton = solve(s, -err)
    # Spatial dilation is a symmetry before enforcing the gauge. For the
    # exact profile its direction is zero in every other matching row.
    yn = ye[node_index]
    on, sn, hn, un = evaluate(yn)
    dilation_direction = np.asarray(np.r_[0, 1, -alpha, yn * sn / on, un / yn - hn], dtype=float)
    symmetry_residual = s @ dilation_direction
    gauge_response = symmetry_residual[1]
    symmetry_residual[1] = 0
    return (
        s,
        gauge,
        {
            "complement_iterations": iters,
            "normalized_lambda": str(rate),
            "gauge_dilation": str(scale),
            "gauge_slope": float(evaluate(0.5)[1]),
            "max_fixed_point_log_density_correction": float(np.max(np.abs(h))),
            "matching_residual_infinity_norm": float(np.max(np.abs(err))),
            "newton_parameter_correction_infinity_norm": float(np.max(np.abs(newton))),
            "newton_rate_correction": float(newton[0]),
            "spatial_dilation_gauge_response": float(gauge_response),
            "spatial_dilation_other_equations_max": float(np.max(np.abs(symmetry_residual))),
        },
    )


def cumulative_rows(s, gauge):
    """Accumulate consecutive log jumps from the gauge to each end."""
    out = s.copy()
    jumps = out[2 : (len(s) - 3) // 2 + 3]
    jumps[: gauge + 1] = np.cumsum(jumps[gauge::-1], axis=0)[::-1]
    jumps[gauge + 1 :] = np.cumsum(jumps[gauge + 1 :], axis=0)
    return out


def compare(matrices):
    eye = np.eye(len(matrices[0]))
    result = []
    last = None
    for matrix in matrices:
        inverse = solve(matrix, eye)
        result.append(
            {
                "inverse_infinity_norm": float(np.linalg.norm(inverse, np.inf)),
                "proposal_residual": float(np.linalg.norm(eye - inverse @ matrix, np.inf)),
                "previous_proposal_on_this_resolution": (
                    float(np.linalg.norm(eye - last @ matrix, np.inf)) if last is not None else None
                ),
                "previous_right_proposal_on_this_resolution": (
                    float(np.linalg.norm(eye - matrix @ last, np.inf)) if last is not None else None
                ),
                "largest_row": int(np.argmax(np.sum(np.abs(inverse), axis=1))),
            }
        )
        last = inverse
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinements", nargs="+", type=int, default=[1, 2])
    args = parser.parse_args()
    data = json.loads(FIXTURE.read_text())
    matrices, integrated, fixed_points = [], [], []
    for refinement in args.refinements:
        s, gauge, fixed_point = schur(data, refinement)
        matrices.append(s)
        integrated.append(cumulative_rows(s, gauge))
        fixed_points.append(fixed_point)
    print(
        json.dumps(
            {
                "panels": sum(PANELS),
                "retained_equations": len(s),
                "refinements": args.refinements,
                "centered_fixed_points": fixed_points,
                "log_jumps": compare(matrices),
                "cumulative_log_jumps": compare(integrated),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
