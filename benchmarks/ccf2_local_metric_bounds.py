# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line interval checks for rational approximate CCF2 root vectors.

The local-count implication additionally assumes the same metric satisfies
the dissipative form estimate and the negative-index test. Both are external
hypotheses of this calculation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ccf2_displacement_fields import DENSITY_RADIUS, prepare
from ccf2_displacement_moments import ProfileMoments
from ccf2_interval_proof import FIXTURE
from ccf2_origin_jet import CUT, origin_model
from ccf2_phase_energy import read_proposal, weight_factor
from ccf_outer_gram import IA, interval
from ccf_phase_energy import matrix
from ccf_phase_witness import RationalCells, absolute_bound, multiply_jets
from flint import acb, arb, arb_mat, ctx

CENTERS = (0.3412725381, 0.7232983859)


def unpack(poles, coefficients):
    terms = {}
    i = 0
    for p in map(complex, poles):
        c = acb(float(coefficients[i]), -float(coefficients[i + 1]) if p.imag else 0)
        if p in terms or not np.isfinite(p):
            raise ValueError("expected distinct finite poles")
        terms[p] = c
        i += 1 + int(bool(p.imag))
    if i != len(coefficients):
        raise ValueError("mismatched number of real rational coefficients")
    return terms


def enclosure(lo, hi):
    return arb(float(lo)).union(arb(float(hi)))


def hull(jet):
    co, rem = jet
    size = (sum((absolute_bound(v) for v in co[1:]), absolute_bound(rem))).hi
    return co[0] + IA(-size, size)


def padded(jet, n, zero):
    values, rem = jet
    return [*values, *([zero] * (n + 1 - len(values)))], rem


def add(x, y, sign=1):
    return [a + sign * b for a, b in zip(x[0], y[0], strict=True)], x[1] + y[1]


def scale(x, value):
    return [value * a for a in x[0]], absolute_bound(value) * x[1]


def mode(cells, jets, poles, coeffs, moments, target):
    t = cells.t
    c = unpack(poles, coeffs)
    if 1 in c:
        raise ValueError("reserve the reference pole for exact phase removal")
    c[1 + 0j] = acb(-sum((v * moments[a][0]).real for a, v in c.items()) / moments[1 + 0j][0].real)
    phase = (
        -sum(
            (v * (moments[a][0] ** 2 + 2 * t.rate / arb.pi() * moments[a][1])).real
            for a, v in c.items()
        )
        / t.h0
    )

    # Regular quotients of U=u/y, its free coefficient, and its coefficient of d.
    # All three are divided by x=y² before their Taylor series are computed.
    def row(fun, k):
        return cells.rational({(a, k): fun(a, v) for a, v in c.items()})

    g = row(lambda a, v: v, 1)
    free = row(lambda a, v: v * (1 + t.rate - arb(target) - moments[a][0]), 1)
    gd = row(lambda a, v: 2 * a * v, 2)
    n = cells.order
    zero = cells.zero
    with_d = multiply_jets(add(g.jet, gd.jet), jets.d, n)
    xjet = padded(([jets.center, jets.radius], zero), n, zero)
    u = multiply_jets(xjet, g.jet, n)
    residual = add(
        multiply_jets(xjet, add(free.jet, with_d, -1), n),
        scale(padded(jets.Wfactor, n, zero), interval(phase)),
        -1,
    )
    # |U|<=un*y² (near), uf (far). |residual/y factor|<=en*y (near), ef (far).
    near, far = t.near, t.far
    un = g.near / near.y**3
    uf = g.far
    en = near.y * ((free.near + (g.near + gd.near) * abs(near.d)) / near.y**3) + abs(phase) * near.w
    # Retain signed cancellation at infinity, bounding the nonconstant rational
    # and drift terms there. R_a=1-a/(x+a), a*x/(x+a)^2 tends to zero.
    xf = far.y**2
    m = sum(v.real for v in c.values())
    sig = sum((v * (1 + t.rate - arb(target) - moments[a][0])).real for a, v in c.items())
    dev = arb(0)
    for a, v in c.items():
        aa = abs(acb(a))
        k = aa / (xf - aa)
        dev += (
            abs(v)
            * k
            * (
                abs(1 + t.rate - arb(target) - moments[a][0])
                + abs(far.d) * (1 + 2 * xf / (xf - aa))
            )
        )
    ef = abs(sig - m * far.d - phase * (2 * far.d / t.rate - 1)) + dev
    return [u, residual], [(un, uf, 2), (en, ef, 1)], phase


def cell_integral(a, b, width, excess):
    """Enclose the signed integral against dx/2, including endpoint rounding."""
    zero = IA.point(0.0)
    ac, ar = a
    bc, br = b
    ap = sum((absolute_bound(v) for v in ac), zero)
    bp = sum((absolute_bound(v) for v in bc), zero)
    val = zero
    for i, u in enumerate(ac):
        m = sum((v / (1 + i + k) for k, v in enumerate(bc) if (i + k) % 2 == 0), zero)
        val = val + u * m
    err = width * (ar * bp + br * (ap + ar)) + excess * ap * bp / 2
    cell = width * val + IA(-err.hi, err.hi)
    eps = (16 * len(cell.hi) + 16) * np.finfo(float).eps
    size = (1 + eps) * eps * np.sum(cell.mag) + 1e-180
    return enclosure(
        np.nextafter(cell.lo.sum() - size, -np.inf), np.nextafter(cell.hi.sum() + size, np.inf)
    )


def signed_gram(t, jets, trial, metric, moments):
    cells = RationalCells(t, (), order=4)
    if not (
        np.array_equal(cells.center.lo, jets.center.lo)
        and np.array_equal(cells.radius.lo, jets.radius.lo)
    ):
        raise ValueError("profile and rational jets must share one Taylor coordinate")
    fields = []
    rays = []
    phases = []
    for coeffs, target in zip(trial["coefficients"], CENTERS, strict=True):
        f, r, phase = mode(cells, jets, trial["poles"], coeffs, moments, target)
        fields += f
        rays += r
        phases.append(phase)
    # Modes first, then their residuals.
    fields = [fields[i] for i in (0, 2, 1, 3)]
    rays = [rays[i] for i in (0, 2, 1, 3)]
    order = cells.order
    x, width = jets.center, jets.radius
    r0, deriv, _ = weight_factor(x, metric["weight_zeros"], metric["weight_poles"])
    _, g1, g2 = weight_factor(t.x, metric["weight_zeros"], metric["weight_poles"])
    rjet = (
        [r0, r0 * deriv * (width / x)],
        absolute_bound(t.r * (g1**2 + g2) * (width / t.x) ** 2) / 2,
    )
    density = jets.rho
    right_mass = [multiply_jets(density, f, order) for f in fields]
    left_mass = [multiply_jets(rjet, f, order) for f in right_mass]
    # Adjacent outward ranges bracket each shared *actual* physical endpoint.
    # This controls the difference between a signed integral on a genuine cell
    # and the analytic polynomial integral on its enlarged Taylor interval.
    near, far = t.near, t.far
    max_left = IA.point(np.r_[interval(near.y**2).hi, t.x.hi[:-1]])
    min_right = IA.point(np.r_[t.x.lo[1:], interval(far.y**2).lo])
    excess = IA.point(np.maximum(0, (max_left - (x - width) + (x + width) - min_right).hi))

    # Under dx/2, the two positive density factors are rho*r and rho.
    # Signed polynomials retain variation of all factors on the same cell.
    sensor_rows = []
    sensor_rays = []
    # Frozen real transforms are applied before interval evaluation of the
    # sensors. Rotate the subsequent possibly indefinite corrections in Arb.
    _, rot = np.linalg.eigh(metric["X"])
    rot_a = matrix(rot)
    trans = rot_a.transpose() * matrix(metric["co"])
    X1 = rot_a.inv() * matrix(metric["X"]) * rot_a.inv().transpose()
    for j in range(trans.nrows()):
        terms = {}
        i = 0
        for a in map(complex, metric["poles"]):
            terms[a, 1] = acb(trans[j, i], -trans[j, i + 1] if a.imag else 0)
            i += 1 + int(bool(a.imag))
        phi = cells.rational(terms)
        sensor_rows.append(phi.jet)
        sensor_rays.append((phi.near / t.near.y**3, phi.far))
    base = arb_mat(4, 4)
    obs = arb_mat(len(sensor_rays), 4)
    near, far = t.near, t.far
    tail_mass = far.density_log_mass
    for j, (uj, fj, vj) in enumerate(rays):
        for i, (ui, fi, vi) in enumerate(rays):
            loss = (
                near.rho * near.p * ui * uj * near.y ** (vi + vj - 1) / (vi + vj - 1)
                + tail_mass * far.p * fi * fj
            )
            base[i, j] = cell_integral(left_mass[i], fields[j], width, excess) + arb(
                0, loss.upper()
            )
        for i, (pn, pf) in enumerate(sensor_rays):
            loss = near.rho * pn * uj * near.y ** (3 + vj) / (3 + vj) + tail_mass * pf * fj
            obs[i, j] = cell_integral(right_mass[j], sensor_rows[i], width, excess) + arb(
                0, loss.upper()
            )
    return base + obs.transpose() * X1 * obs, base, phases


def estimate(form, radii):
    def block(i, j):
        return arb_mat([[form[i + r, j + s] for s in range(2)] for r in range(2)])

    N = -block(0, 0)
    first = N[0, 0].sqrt()
    off = N[0, 1] / first
    R = arb_mat([[first, off], [0, (N[1, 1] - off**2).sqrt()]])
    if not (R[0, 0] > 0 and R[1, 1] > 0):
        return dict(negative_plane_verified=False)
    J = R.inv()
    P = -J.transpose() * block(0, 2) * J
    G = J.transpose() * block(2, 2) * J + P.transpose() * P
    c = max(sum(abs(G[i, j]) for j in range(2)).upper() for i in range(2)).sqrt()

    def fro(m):
        return sum(m[i, j].abs_upper() ** 2 for i in range(2) for j in range(2)).sqrt().upper()

    p = fro(P)
    # R diag(mu) R^-1 is upper triangular. Its two spectral projections
    # both have norm sqrt(1+k²), and its off-diagonal entry is k*(mu2-mu1).
    k = abs(R[0, 1] / R[1, 1]).upper()
    projection = (1 + k**2).sqrt()
    a = arb(max(CENTERS)) + k * abs(arb(CENTERS[1]) - arb(CENTERS[0])) / 2 + p
    disks = []
    for i, (center, r) in enumerate(zip(CENTERS, radii, strict=True)):
        r = arb(r)
        s = arb(center) - r
        other = arb(CENTERS[1 - i])
        gap = abs(other - arb(center)) - r
        if not (s > 0 and gap > 0 and r > 0):
            raise ValueError("disks must isolate positive trial centers")
        singular = 1 / (projection * (1 / r + 1 / gap))
        loss = p + c**2 / s + c * (a / s).sqrt()
        disks.append(
            dict(
                center=center,
                radius=str(r),
                margin_lower=str((singular - loss).lower()),
                separated=bool(singular > loss),
            )
        )
    return dict(
        negative_plane_verified=True,
        metric_cross_residual_upper=str(c.upper()),
        compressed_error_upper=str(p),
        disks=disks,
    )


def sharpen_origin(table, model):
    # Every nonconstant term in the even origin drift is at least quadratic.
    # Its positive-coefficient excursion at CUT (including the geometric
    # Cauchy tail) bounds the excursion at y by the factor (y/CUT)^2.
    _, drift, _, report = origin_model(model)
    if not (table.near.y <= arb(CUT) and report["drift_lower"] > 0):
        raise ValueError("incompatible origin domain")
    excess = drift[0] - report["drift_lower"]
    bound = (2 / table.rate) * (excess * table.near.y / arb(CUT) ** 2 + table.slope_error)
    table.near.w = min(table.near.w.upper(), bound.upper())

    frozen = json.loads(FIXTURE.with_name("ccf2_interval_certificate.json").read_text())
    reduction = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_text())
    digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    if any(data["fixture_sha256"] != digest for data in (frozen, reduction)):
        raise ValueError("frozen tail or normalization record mismatches the profile")
    density = frozen["whole_line_frozen_density"]
    if not table.far.y >= arb(density["tail_start"]):
        raise ValueError("right cutoff has not reached the certified power tail")
    alpha = 1 / (1 + arb(reduction["normalized_trial_rate"]))
    cap = abs(arb(density["scaled_tail_range"])) * arb(reduction["normalization_scale"])
    table.far.density_log_mass = (
        cap * table.far.y ** (-alpha) / alpha + 2 * table.density_error / table.far.y.sqrt()
    ).upper()


def run(metric_path, trial_path, charts, cells_per_unit=256):
    if metric_path.suffix == ".json":
        metric = read_proposal(metric_path)
    else:
        with np.load(metric_path, allow_pickle=False) as file:
            metric = dict(file)
    if trial_path.suffix == ".json":
        data = json.loads(trial_path.read_bytes())
        trial = dict(
            poles=np.array([complex(*p) for p in data["poles"]]),
            coefficients=np.array(data["coefficients"], dtype=float),
        )
    else:
        with np.load(trial_path, allow_pickle=False) as file:
            trial = dict(file)
    if not np.array_equal(metric["X"], metric["X"].T):
        raise ValueError("metric must be exactly symmetric")
    t, j = prepare(
        {**metric, "poles": np.r_[metric["poles"], trial["poles"]]},
        cells_per_unit,
        charts=charts,
        require_damping=False,
    )
    model = json.loads(FIXTURE.read_text())["profile"]
    sharpen_origin(t, model)
    prof = ProfileMoments.from_model(model)
    moments = {
        complex(p): prof.boxes(acb(complex(p)), t.density_error) for p in [*trial["poles"], 1]
    }
    form, base, phase = signed_gram(t, j, trial, metric, moments)
    return dict(
        profile_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        cached_chart_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in charts]
        if charts is not None
        else None,
        metric_sha256=hashlib.sha256(metric_path.read_bytes()).hexdigest(),
        trial_sha256=hashlib.sha256(trial_path.read_bytes()).hexdigest(),
        cells=len(t.x.lo),
        phase=[str(z) for z in phase],
        base_residual_bounds=[str(base[k, k].abs_upper().sqrt()) for k in (2, 3)],
        signed_gram=[[str(form[i, j]) for j in range(4)] for i in range(4)],
        **estimate(form, ("0.0028", "0.0022")),
        global_metric_dissipation_assumed=True,
        exact_profile_in_tube_assumed=True,
        conditional_density_radius=DENSITY_RADIUS,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "metric", type=Path, nargs="?", default=FIXTURE.with_name("ccf2_displacement_metric.json")
    )
    cli.add_argument(
        "trials", type=Path, nargs="?", default=FIXTURE.with_name("ccf2_local_trials.json")
    )
    cli.add_argument("--charts", nargs="+", type=Path)
    cli.add_argument("--cells-per-unit", type=int, default=256)
    opts = cli.parse_args()
    with ctx.workprec(384):
        print(json.dumps(run(opts.metric, opts.trials, opts.charts, opts.cells_per_unit), indent=2))
