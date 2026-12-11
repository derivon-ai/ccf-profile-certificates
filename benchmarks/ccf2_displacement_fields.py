# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line CCF2 coefficient enclosures conditional on the stationary density tube."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
from ccf2_displacement_chart import Chart
from ccf2_interval_proof import FIXTURE, analytic_blocks, blended_panels
from ccf2_origin_jet import CUT, origin_model
from ccf2_phase_energy import damping_weight
from ccf2_phase_metric import conjugates
from ccf2_spectral_cutoff import coefficient_bounds
from ccf_outer_drift import dini_bound
from ccf_outer_gram import IA, box, sym
from flint import acb, acb_poly, arb, arb_poly, ctx, fmpq

DENSITY_RADIUS = "1e-10"


def errors(model):
    """Weighted Dini transfer using only a coarse Lipschitz constant of the trial."""
    coefficient_bounds()
    data = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_bytes())
    with ctx.workprec(max(ctx.prec, 1536)):
        panels, blocks = blended_panels(model), analytic_blocks(model)
    # sup y*rho'_c/min(y,y^(-1/2)). The compact pieces have disjoint interiors.
    trial = max(
        sum(abs(c) for c in p.derivative().coeffs())
        / arb(h)
        * max(arb(1), arb(m + h) ** arb("1.5"))
        for m, h, p in panels
    )
    for s, c, p, cs in blocks:
        q = acb_poly(cs)
        for j in range(2):
            q = (p - j) * q - acb_poly([1, 1]) * q.derivative()
        cutoff = max(arb(2), 2 * arb(c).abs_upper(), 2 * arb(s).upper())
        factor = max(cutoff ** arb("1.5"), (2 * s) ** (2 - p) * cutoff ** (p - arb(".5")))
        trial += factor * sum(abs(t) for t in q.coeffs()) / s
    scale = arb(data["normalization_scale"])
    density = arb(DENSITY_RADIUS).upper()
    rate = arb(data["normalized_trial_rate"])
    dr = arb(data["conditional_rate_error_upper"]).upper()
    dd = arb(data["conditional_drift_error_upper"]).upper()
    # On the true profile |m|<= 19*(3 log 3+8)/pi and rho_q=(H-1)rho/d.
    # Use the trial's H bound from ||H rho||_inf <= sqrt(||rho||2 ||rho'||2).
    frozen_h = scale * (arb(19) * 69).sqrt()
    slope = dini_bound(density, scale * trial + 19 * 65 * (1 + frozen_h + dr + dd), arb(19 * 65))[0]
    crude_slope = dini_bound(
        arb(19), arb(19 * 65) * (1 + 19 * (3 * arb(3).log() + 8) / arb.pi()), arb(19 * 65)
    )[0]
    # The frozen center has an explicit derivative bound independent of the
    # stationary equation. This separate ray bound is needed by its Newton map.
    frozen_slope = dini_bound(arb(19), scale * trial, arb(0))[0]
    return SimpleNamespace(
        rate=rate,
        dr=dr,
        dd=dd,
        density=density,
        slope=slope,
        crude=crude_slope,
        frozen_slope=frozen_slope,
    )


def chart_rows(paths, left, right):
    fingerprint = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    previous = fmpq(2) ** left
    for path in paths:
        with open(path) as fp:
            header = json.loads(next(fp))
            if header["sha"] != fingerprint or fmpq(2) ** header["left"] != previous:
                raise ValueError("profile chart provenance or left endpoint differs")
            for line in fp:
                a, b, fields = json.loads(line)
                a, b = fmpq(a), fmpq(b)
                if a != previous or b <= a or len(fields) != 3:
                    raise ValueError("invalid profile chart cover")
                previous = b
                fields = [(arb_poly([arb(t) for t in p]), arb(e)) for p, e in fields]
                if any(not e >= 0 or not all(c.is_finite() for c in p.coeffs()) for p, e in fields):
                    raise ValueError("invalid profile polynomial")
                yield a, b, fields
            if previous != fmpq(2) ** header["right"]:
                raise ValueError("incomplete profile chart")
    if previous != fmpq(2) ** right:
        raise ValueError("chart misses end of finite domain")


def subcell_jet(poly, xc, hx, c, h, ymin, ymax):
    """Polynomial in (y-c)/h pulled back to t=(y²-xc)/hx, with a quadratic Taylor model."""
    ym = xc.sqrt()
    recentered = poly(arb_poly([(ym - c) / h, 1]))
    dy = max((ymax - ym).abs_upper(), (ymin - ym).abs_upper()) / h
    rat = hx / xc
    scale = ym / h
    linear = scale * rat / 2
    quad = -scale * rat**2 / 8
    third = scale * rat**3 / (16 * (1 - rat) ** arb("2.5"))
    tail = arb(0)
    for v in reversed(recentered.coeffs()[3:]):
        tail = (tail * dy + abs(v)).upper()
    rem = (
        abs(recentered[1]) * third
        + abs(recentered[2]) * (abs(quad) + third) * (dy + abs(linear))
        + tail * dy**3
    )
    return [
        recentered[0],
        recentered[1] * linear,
        recentered[1] * quad + recentered[2] * linear**2,
    ], rem.upper()


def scaled_ray(y, near, zeros, poles):
    # Return y^4*r near zero or y²*r on the far ray and M=−1/2−x (log r)'.
    u = arb(0).union(y**2 if near else 1 / y**2)
    p = u + 20 if near else 1 + 20 * u
    M = arb("1.5") - (u / (u + 20) if near else 1 / (1 + 20 * u))
    for z, t in zip(conjugates(zeros), conjugates(poles), strict=True):
        for a, sign in [(z, 1), (t, -1)]:
            v = u - acb(complex(a)) if near else 1 - u * acb(complex(a))
            p = p * abs(v) if sign == 1 else p / abs(v)
            M -= sign * ((u if near else 1) / v).real
    return p, M


def origin_ray(model, y, err):
    """Even Taylor coefficients turn the model's drift excursion into an O(y²) bound."""
    if not (0 < y <= arb(CUT)):
        raise ValueError("inner ray must be inside the origin Taylor model")
    g, d, _, record = origin_model(model, degree=16)
    # drift_lower was obtained by subtracting the sum of absolute Taylor
    # terms and the analytic tail at CUT. Each term vanishes quadratically.
    excursion = (d[0] - record["drift_lower"]).upper()
    model_slope = y * excursion / arb(CUT) ** 2
    drift_per_y = (model_slope + err.slope).upper()
    # g=Omega_c/y, with a corresponding absolute-value excursion at CUT.
    density_per_y = (2 * abs(g[0]) - record["density_div_y_abs_lower"] + err.density).upper()
    return density_per_y, drift_per_y


def prepare(w, cells_per_unit=256, left=-30, right=55, *, charts=None, require_damping=True):
    """Build the CCF1 energy checker table, using CCF2 drift, density, metric and both rays."""
    if not (left <= -6 and right >= 18 and cells_per_unit >= 4):
        raise ValueError("finite mesh must include the spectral core")
    raw = FIXTURE.read_bytes()
    model = json.loads(raw)["profile"]
    err = errors(model)
    rate = err.rate + sym(err.dr)
    if charts is None:
        chart = Chart(model)

        def generate():
            for j in range(left, right):
                yield from chart.cover(j, j + 1, 64 if j < 1 else 32, arb("2e-10"))

        rows = generate()
    else:
        rows = chart_rows(charts, left, right)
    zeros, poles = w["weight_zeros"], w["weight_poles"]
    # Include both the narrowest drift peak and every observation pole in the size control.
    sensitive = np.r_[w["poles"], -zeros, -poles]
    geometry = []
    fields = []
    for a, b, chart in rows:
        c, h = arb((a + b) / 2), arb((b - a) / 2)
        # Prefer dyadic cells. The size heuristic only chooses a partition.
        if b <= fmpq(1, 32) or a >= 4096:
            local = max(12, cells_per_unit // 12)
        else:
            local = cells_per_unit
        edges = [(a, b)]
        while edges:
            al, ar = edges.pop()
            lo, hi = arb(al), arb(ar)
            center = float((lo + hi) / 2) ** 2
            ds = float(hi**2 - lo**2)
            if (
                float(hi / lo) > 1 + 1 / local
                or ds > (12 / cells_per_unit) * np.abs(center + sensitive).min()
            ):
                m = (al + ar) / 2
                edges.extend([(m, ar), (al, m)])
                continue
            yl, yr = box(lo)[0], box(hi)[1]
            yy = IA(np.array([yl]), np.array([yr]))
            xx = yy**2
            xc = float(xx.mid[0])
            hx = np.nextafter(max(xx.hi[0] - xc, xc - xx.lo[0]), np.inf)
            coeff = []
            det = []
            for poly, e in chart:
                v, rem = subcell_jet(poly, arb(xc), arb(float(hx)), c, h, lo, hi)
                coeff.append(v)
                det.append((rem + e).upper())
            rh, m, hil = coeff
            drift = [1 + err.rate - m[0], -m[1], -m[2]]
            dq = [x - y for x, y in zip(m, hil, strict=True)]
            # W=2*(h(0)-m)/lambda. Use center lambda for every Taylor coefficient.
            W = [
                2 * (1 + err.rate / 2 - m[0]) / err.rate,
                -2 * m[1] / err.rate,
                -2 * m[2] / err.rate,
            ]
            bw = min(hi.upper(), (1 / lo.sqrt()).upper())
            wd = sum(abs(v) for v in W) + 2 * det[1] / err.rate
            wa = min((hi * err.slope).upper(), (err.dd + err.dr / 2).upper())
            unc = [
                min(err.dd, (err.dr / 2 + hi * err.slope).upper()),
                err.slope * bw,
                (2 * wa + wd * err.dr) / rate,
                err.density * bw,
            ]
            deterministic = [det[1], det[1] + det[2], 2 * det[1] / err.rate, det[0]]
            fields.append(
                [
                    [box(v) for v in (*jet, abs(ed).upper(), abs(eu).upper())]
                    for jet, ed, eu in zip((drift, dq, W, rh), deterministic, unc, strict=True)
                ]
            )
            geometry.append([yl, yr, *box((hi / lo).log()), xc, hx])
    g = np.array(geometry)
    y = IA(g[:, 0], g[:, 1])
    x = y**2
    jets = SimpleNamespace(
        center=IA.point(g[:, 4]), radius=IA.point(g[:, 5]), deterministic={}, uncertainty={}
    )
    whole = {}
    arr = np.asarray(fields)
    for i, name in enumerate(("d", "dq", "Wfactor", "rho")):
        vals = [IA(arr[:, i, k, 0], arr[:, i, k, 1]) for k in range(5)]
        co = vals[:3]
        e = vals[3] + vals[4]
        setattr(jets, name, (co, e))
        jets.deterministic[name], jets.uncertainty[name] = vals[3:]
        # Interval hull using the absolute ranges of the linear, quadratic and remainder terms.
        band = np.nextafter(
            sum(np.maximum(abs(v.lo), abs(v.hi)) for v in [*co[1:], e]) * (1 + 1e-15) + 1e-200,
            np.inf,
        )
        whole[name] = co[0] + IA(-band, band)
    rho = whole["rho"]
    # Exact density is positive by the stationary flux and its positive origin slope.
    rho = IA(np.maximum(0.0, rho.lo), rho.hi)
    r, A = damping_weight(x, zeros, poles, jets, rate)
    positive = np.min(A.lo) > 0
    if require_damping and not positive:
        raise ArithmeticError(f"unresolved damping {np.min(A.lo)} at y={y.mid[np.argmin(A.lo)]}")
    YL, YR = arb(2) ** left, arb(2) ** right
    pn, Mn = scaled_ray(YL, True, zeros, poles)
    pf, Mf = scaled_ray(YR, False, zeros, poles)
    rho_near, drift_per_y = origin_ray(model, YL, err)
    dn = rate / 2 + sym(drift_per_y * YL)
    df = 1 + rate + sym(57 / YR.sqrt())
    near = SimpleNamespace(
        y=YL,
        p=pn,
        rho=rho_near,
        d=dn,
        A=dn * Mn - rate / 2 + sym(err.crude * YL),
        w=(2 * drift_per_y / rate).upper(),
        dq=err.crude,
    )
    far = SimpleNamespace(
        y=YR,
        p=pf,
        rho=arb(19),
        d=df,
        A=df * Mf - rate / 2 + sym(err.crude / YR.sqrt()),
        w=abs(2 * df / rate - 1).upper(),
        dq=(err.crude / YR.sqrt()).upper(),
    )
    if not (near.p > 0 and far.p > 0 and near.A > 0 and far.A > 0):
        raise ArithmeticError("unresolved damping or weight on the wings")
    mass = rho * y * IA(g[:, 2], g[:, 3])
    p = r / y
    return SimpleNamespace(
        y=y,
        x=x,
        rho=rho,
        d=whole["d"],
        dq=whole["dq"],
        Wfactor=whole["Wfactor"],
        r=r,
        p=p,
        A=A,
        mass=mass,
        measure=mass / (p * A) if positive else None,
        rate=rate,
        h0=1 + rate / 2,
        near=near,
        far=far,
        density_error=err.density,
        drift_error=err.dd,
        slope_error=err.slope,
        rate_error=err.dr,
        frozen_slope=err.frozen_slope,
    ), jets
