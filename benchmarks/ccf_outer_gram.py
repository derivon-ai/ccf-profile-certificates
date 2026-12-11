# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line interval integrals for the displacement metric at the exact smooth CCF profile.

Finite rows enclose feature values at every point of a log cell. At the two
infinite ends a row instead bounds |y^3 f| at the origin and |y^2 f| at
infinity. Complete Gram integrals use rho/(p*(A+real_floor)) dy. The two
wing contributions are also returned independently for error diagnosis.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from math import comb, perm
from types import SimpleNamespace

import numpy as np
from ccf_hat_quadrature import third_bound
from ccf_outer_drift import certify as slope_certificate
from ccf_outer_drift import dini_bound
from ccf_output_roundoff import box
from ccf_picard_inverse import (
    disk_fields,
    exterior_amplitude,
    normalized_inverse_center,
    tail_fields,
)
from ccf_schur_profile import FIXTURE
from flint import acb, arb, ctx, fmpq
from omnibias.core.verified.interval_array import IntervalArray as IA


def interval(z):
    return IA(*box(z))


def sym(r):
    return arb(0, r.upper())


def exact_errors(data):
    """Check the published profile and recompute the relative derivative enclosure."""
    check = json.loads(FIXTURE.with_name("ccf_whole_line_cpu.json").read_text())
    if hashlib.sha256(FIXTURE.read_bytes()).hexdigest() != check[
        "profile_fixture_sha256"
    ] or data != json.loads(FIXTURE.read_text()):
        raise ValueError("certified errors require the matching profile fixture")
    p = check["profile"]
    density, drift, rate = (
        arb(p[k]).upper()
        for k in ("density_weighted_error_upper", "drift_error_upper", "rate_error_upper")
    )
    out = slope_certificate(data, density, drift, rate)
    return dict(
        density=density,
        drift=drift,
        rate=rate,
        slope=out["weighted_drift_slope_error"],
        density_slope=out["weighted_density_slope_error"],
    )


def potential_jet(blocks, y, *, curvature=False):
    """Return iG', G and i times the spatial derivative of iG'."""
    h = acb(0)
    g = acb(0)
    slope = acb(0)
    second = acb(0)
    for scale, p, cs in blocks:
        t = acb(1, -y / scale)
        w = 2 / t - 1
        P = dp = d2 = d3 = acb(0)
        for v in reversed(cs):
            if curvature:
                d3 = d3 * w + 3 * d2
            d2, dp, P = d2 * w + 2 * dp, dp * w + P, P * w + v
        f = t ** (p - 1)
        g += scale * t * f * P
        h += f * (p * P - 2 * dp / t)
        slope += f / t / scale * (p * (p - 1) * P - 4 * (p - 1) * dp / t + 4 * d2 / t**2)
        if curvature:
            second -= (
                f
                / (scale * t) ** 2
                * (
                    p * (p - 1) * (p - 2) * P
                    - 6 * (p - 1) * (p - 2) * dp / t
                    + 12 * (p - 2) * d2 / t**2
                    - 8 * d3 / t**3
                )
            )
    if curvature:
        return h, g, slope, second
    return h, g, slope


def damping_factor(x):
    return 1.5 - 5 * x / (x + 150) + 4 * x * (x - 3) / ((x - 3) ** 2 + 25)


def prepare(data, errors, cells_per_unit=128, left=-20, right=40):
    """Midpoint jets enclose rho,d,d_q and Wfactor on finite cells and both rays.

    errors has Arb upper bounds 'density', 'drift', 'rate', and weighted log
    derivative 'slope'. Use exact_errors to derive these from the fixture.
    """
    if not (cells_per_unit >= 4 and left <= -2 and right >= 5):
        raise ValueError("require at least four subcells and cutoffs enclosing the core")
    if not all(errors[k] >= 0 for k in ("density", "drift", "rate", "slope")):
        raise ValueError("profile errors must be nonnegative")
    blocks, _, moment = normalized_inverse_center(data)
    b = 2 * moment - 1
    rate = 2 * (moment - 1) + sym(errors["rate"])
    h0 = 1 + rate / 2
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    counts = [
        cells_per_unit if -4 <= j < 7 else max(8, cells_per_unit // 8) for j in range(left, right)
    ]
    raw = np.empty((sum(counts), 7, 2))
    widths = np.empty((sum(counts), 2))
    offset = 0
    for j, count in zip(range(left, right), counts, strict=True):
        half = arb(fmpq(1, 2 * count))
        upper_scale, lower_scale, dy_scale = half.exp(), (-half).exp(), half.expm1()
        widths[offset : offset + count] = box(2 * half)
        lo, hi = arb(j).exp(), arb(j + 1).exp()
        sec = disk_fields(blocks, lo, arb(0))[2]
        third = third_bound(blocks, lo)
        vu, hu, *_ = tail_fields(blocks, lo, b, arb(1))
        wide = min((second * hi / 2).upper(), (2 * first).upper(), (vu + hu).upper())
        for i in range(count):
            q = arb(j) + fmpq(2 * i + 1, 2 * count)
            y = q.exp()
            upper = y * upper_scale
            lower = y * lower_scale
            all_y = lower.union(upper)
            f, g, sl = potential_jet(blocks, y)
            m = -g.imag / y
            dq = m - f.real
            dy = y * dy_scale
            drho = min((sec * dy).upper(), ((abs(sl.real) + third * dy / 2) * dy).upper())
            dh = min((sec * dy).upper(), ((abs(sl.imag) + third * dy / 2) * dy).upper())
            dqsize = min(wide, (abs(dq) + wide * half + dh).upper())
            delta_d = dqsize * half
            bw = min(upper.upper(), (1 / lower.sqrt()).upper())
            dq0 = dq + sym(delta_d + dh + errors["slope"] * bw)
            density = f.imag + sym(drho + errors["density"] * bw)
            if density.lower() < 0:
                density = arb(0).union(max(arb(0), density.upper()))
            # Delta d at zero is Delta lambda/2 and |Delta d_q|<=slope*b.
            drift_error = min(
                errors["drift"].upper(), (errors["rate"] / 2 + errors["slope"] * upper).upper()
            )
            drift = b - m + sym(delta_d + drift_error)
            # The additive drift error at the origin is exactly Delta lambda/2.
            # Integrate the weighted derivative difference from -infinity.
            werr = min(
                (errors["drift"] + errors["rate"] / 2).upper(), (errors["slope"] * upper).upper()
            )
            W = 2 * (moment - m + sym(delta_d + werr)) / rate
            x = all_y**2
            xc = y**2
            Q = (x - 3) ** 2 + 25
            Mq = 2 * x * (-750 / (x + 150) ** 2 + 4 * (-3 * (x - 3) ** 2 + 50 * x - 75) / Q**2)
            M = damping_factor(xc) + sym(abs(Mq) * half)
            rc = (xc + 150) ** 5 / (xc**2 * ((xc - 3) ** 2 + 25) ** 2)
            r = rc * sym(2 * abs(M + arb(".5")) * half).exp()
            raw[offset + i] = [box(e) for e in (all_y, density, drift, dq0, W, r, M)]
        offset += count
    y, rho, d, dq, W, r, M = (IA(raw[:, k, 0], raw[:, k, 1]) for k in range(7))
    x = y**2
    p = r / y
    A = d * M - interval(rate) / 2 - dq
    if not np.min(A.lo) > 0:
        raise ArithmeticError(
            f"displacement damping unresolved ({A.lo.min():.4g}); refine finite log cells"
        )
    mass = rho * y * IA(widths[:, 0], widths[:, 1])
    YL, YR = arb(left).exp(), arb(right).exp()
    # On the origin ray H Omega_c is even. Difference from its value at
    # zero is <=J*y^2/2; the averaged velocity costs only J*y^2/6.
    J = third_bound(blocks, arb(0))
    dd_near = (2 * J * YL / 3 + errors["slope"]).upper()
    w_near = (2 * (J * YL / 6 + errors["slope"]) / rate).upper()
    sn = arb(0).union(YL**2)
    pn = (sn + 150) ** 5 / ((sn - 3) ** 2 + 25) ** 2
    dn = rate / 2 + sym((J * YL / 6 + errors["slope"]) * YL)
    An = dn * damping_factor(sn) - rate / 2 + sym(dd_near * YL)
    near = SimpleNamespace(
        y=YL,
        rho=(abs(potential_jet(blocks, arb(0))[2].real) + J * YL + errors["density"]).upper(),
        p=pn,
        d=dn,
        A=An,
        w=w_near,
        dq=dd_near,
    )
    vr, hr, *_ = tail_fields(blocks, YR, b, arb(1))
    dr = b + sym(vr + errors["drift"])
    dqr = (vr + hr + errors["slope"] / YR.sqrt()).upper()
    u = arb(0).union(1 / YR**2)
    qr = (1 - 3 * u) ** 2 + 25 * u * u
    pr = (1 + 150 * u) ** 5 / qr**2
    Ar = dr * (arb(1.5) - 5 / (1 + 150 * u) + 4 * (1 - 3 * u) / qr) - rate / 2 + sym(dqr)
    far = SimpleNamespace(
        y=YR,
        rho=(exterior_amplitude(blocks, arb(1), YR) * YR.sqrt() + errors["density"]).upper(),
        p=pr,
        d=dr,
        A=Ar,
        w=abs(2 * dr / rate - 1).upper(),
        dq=dqr,
    )
    if not (near.A > 0 and far.A > 0 and near.p > 0 and far.p > 0):
        raise ArithmeticError("whole-ray damping or positive weight could not be verified")
    return SimpleNamespace(
        y=y,
        x=x,
        rho=rho,
        d=d,
        dq=dq,
        Wfactor=W,
        p=p,
        r=r,
        A=A,
        mass=mass,
        measure=mass / (p * A),
        rate=rate,
        h0=h0,
        near=near,
        far=far,
        blocks=blocks,
        density_error=errors["density"],
        drift_error=errors["drift"],
        rate_error=errors["rate"],
        slope_error=errors["slope"],
    )


def profile_jets(table, blocks=None, errors=None):
    """Quadratic exact-profile enclosures on the rational observation chart.

    For unit s=(x−center)/radius, each of d, dq, Wfactor and rho is enclosed
    by the polynomial fields[0][0:3] plus +/-fields[1]. The latter is the
    sum of the deterministic Taylor remainder and the profile perturbation,
    also returned separately as dictionaries keyed by the field name.
    """
    blocks = table.blocks if blocks is None else blocks
    if not blocks or any(not (scale > 0 and power < 1) for scale, power, _ in blocks):
        raise ValueError("positive scales and decaying Hardy derivatives required")
    if errors is None:
        errors = {k: getattr(table, k + "_error") for k in ("density", "slope", "rate", "drift")}
    if not all(v >= 0 for v in errors.values()) or not table.rate > 0:
        raise ValueError("positive rate and nonnegative profile radii required")
    names = ("d", "dq", "Wfactor", "rho")
    midpoint = table.x.mid
    radius = np.nextafter(np.maximum(table.x.hi - midpoint, midpoint - table.x.lo), np.inf)
    if np.any(table.x.lo <= 0) or not np.isfinite(radius).all():
        raise ValueError("finite positive squared-coordinate cells required")
    out = np.empty((4, 5, len(midpoint), 2))
    moment = potential_jet(blocks, arb(0))[0].real
    origin_third = third_bound(blocks, arb(0))
    _, global_h, _ = disk_fields(blocks, arb(0), arb(0))
    # Repeated differentiation of t^p P(2/t−1): the fourth derivative term
    # multiplying P^(k) is binom(4,k)(−2)^k (p−k)_(4−k) t^(p−4−k).
    fourth = []
    for scale, p, poly in blocks:
        coeff = []
        for k in range(5):
            factor = arb(comb(4, k) * 2**k)
            for j in range(k, 4):
                factor *= p - j
            coeff.append(
                abs(factor) * sum(perm(i, k) * abs(c) for i, c in enumerate(poly) if i >= k)
            )
        fourth.append((scale, p, coeff))
    by_octave = {}
    for i, (xc, hx, xlo, xhi) in enumerate(
        zip(midpoint, radius, table.x.lo, table.x.hi, strict=True)
    ):
        center, h, lo, hi = (arb(float(v)) for v in (xc, hx, xlo, xhi))
        y, ylo, yhi = center.sqrt(), lo.sqrt(), hi.sqrt()
        delta = max((yhi - y).upper(), (y - ylo).upper())
        octave = int(np.frexp(xlo)[1] - 1) // 2
        if octave not in by_octave:
            start = arb(2) ** octave
            j_bound = third_bound(blocks, start)
            k_bound = arb(0)
            for sc, p, c in fourth:
                t = (1 + (start / sc) ** 2).sqrt()
                k_bound += t ** (p - 4) / sc**3 * sum(v / t**k for k, v in enumerate(c))
            vu, hu, *_ = tail_fields(blocks, start, 2 * moment - 1, arb(1))
            by_octave[octave] = j_bound, k_bound, min((2 * global_h).upper(), (vu + hu).upper())
        second_bound, third_field_bound, qwide = by_octave[octave]
        field, potential, isl, curv = potential_jet(blocks, y, curvature=True)
        deriv = -acb(0, 1) * isl
        m = -potential.imag / y
        dq = m - field.real
        h1, h2 = deriv.real * y, curv.real * center
        # Account for the vanishing even H' at zero and average H−H(y).
        qabs = min(qwide, (2 * origin_third * hi / 3).upper())
        h1abs = yhi * min(
            (abs(deriv.real) + second_bound * delta).upper(), (origin_third * yhi).upper()
        )
        h2abs = hi * min((abs(curv.real) + third_field_bound * delta).upper(), second_bound.upper())
        h3abs = third_field_bound * hi * yhi
        rh1abs = yhi * (abs(deriv.imag) + second_bound * delta)
        rh2abs = hi * min(
            (abs(curv.imag) + third_field_bound * delta).upper(), second_bound.upper()
        )
        u = h / center
        # d_q=m−H, y*d_y=d_q. These identities retain the cancellation of
        # the exact origin moment when taking derivatives with respect to x.
        drift = (2 * moment - 1 - m, u * dq / 2, -(u**2) * (3 * dq + h1) / 8)
        slope = (dq, -u * (dq + h1) / 2, u**2 * (3 * dq + 2 * h1 - h2) / 8)
        weight = (
            2 * (moment - m) / table.rate,
            2 * drift[1] / table.rate,
            2 * drift[2] / table.rate,
        )
        density = (
            field.imag,
            u * y * deriv.imag / 2,
            u**2 * (center * curv.imag - y * deriv.imag) / 8,
        )
        factor = (h / lo) ** 3 / 48
        ed = factor * (15 * qabs + 6 * h1abs + h2abs)
        eq = factor * (15 * qabs + 9 * h1abs + 4 * h2abs + h3abs)
        er = factor * (3 * rh1abs + 3 * rh2abs + h3abs)
        b = min(yhi.upper(), (1 / ylo.sqrt()).upper())
        ew = min((errors["slope"] * yhi).upper(), (errors["drift"] + errors["rate"] / 2).upper())
        uncertainty = (
            min(errors["drift"].upper(), (errors["rate"] / 2 + errors["slope"] * yhi).upper()),
            errors["slope"] * b,
            2 * ew / table.rate,
            errors["density"] * b,
        )
        for j, (jet, rem, err) in enumerate(
            zip(
                (drift, slope, weight, density),
                (ed, eq, 2 * ed / table.rate, er),
                uncertainty,
                strict=True,
            )
        ):
            for k, z in enumerate((*jet, rem.upper(), err.upper())):
                out[j, k, i, :] = box(z)
    result = SimpleNamespace(
        center=IA.point(midpoint), radius=IA.point(radius), deterministic={}, uncertainty={}
    )
    for j, name in enumerate(names):
        *coeff, rem, err = (IA(v[:, 0], v[:, 1]) for v in out[j])
        setattr(result, name, (coeff, rem + err))
        result.deterministic[name] = rem
        result.uncertainty[name] = err
    return result


def log_density_errors(table, blocks, log_radius, density_slope):
    """Sharpen the weighted density and drift-slope errors from a validated log ball.

    density_slope bounds |(rho-rho_trial)_q|/min(y,y^-1/2) globally. The
    table covers the complete finite interval and encloses the exact density.
    Both rho and rho_trial individually suffice as the factor of expm1(r W).
    """
    r = arb(log_radius)
    alpha = min((1 - power).lower() for _, power, _ in blocks)
    if not (r > 0 and density_slope > 0 and alpha > arb(".5") + r):
        raise ValueError("the log ball must preserve faster than square-root decay")
    left, right = table.near.y, table.far.y
    if not (
        left < 1 < right
        and np.all(table.y.lo[1:] <= table.y.hi[:-1])
        and arb(float(table.y.lo[0])) <= left
        and right <= arb(float(table.y.hi[-1]))
    ):
        raise ValueError("the finite cells must cover the gap between the rays")
    weighted = table.near.rho * (r * (1 + (left**2).log1p() / 2)).expm1()
    caps = np.empty(table.y.shape)
    for i, (al, ar, rho) in enumerate(zip(table.y.lo, table.y.hi, table.rho.hi, strict=True)):
        a, b = arb(float(al)), arb(float(ar))
        weight = min(a, (1 / b.sqrt()).lower())
        if not weight > 0:
            raise ArithmeticError("positive density comparison weight required")
        cap = arb(float(rho)) * (r * (1 + (b**2).log1p() / 2)).expm1()
        weighted = max(weighted.upper(), (cap / weight).upper())
        caps[i] = box(cap)[1]
    # W(R e^s) <= W(R)+s, and expm1(t)<=t exp(t) for t>=0. The
    # product of the power tail and the ball factor leaves decay k.
    w = 1 + (right**2).log1p() / 2
    k = alpha - arb(".5") - r
    max_factor = w if k * w >= 1 else w + 1 / (arb(1).exp() * k)
    far = exterior_amplitude(blocks, arb(1), right) * right.sqrt() * r * (r * w).exp() * max_factor
    weighted = max(weighted.upper(), far.upper())
    slope, _ = dini_bound(weighted, arb(density_slope), arb(0))
    return SimpleNamespace(density=weighted, slope=slope, cell_density=IA.point(caps))


@dataclass
class Row:
    finite: IA
    near: arb
    far: arb


def combine(rows, coeffs):
    if not len(rows) == len(coeffs) or not rows:
        raise ValueError("provide one real coefficient for each row")
    arr = IA.point(np.zeros(rows[0].finite.shape))
    near = far = arb(0)
    for row, coef in zip(rows, coeffs, strict=True):
        if isinstance(coef, np.integer):
            coef = int(coef)
        elif isinstance(coef, np.floating):
            coef = float(coef)
        v = arb(coef)
        if v.is_zero():
            continue
        arr = arr + interval(v) * row.finite
        near += abs(v) * row.near
        far += abs(v) * row.far
    return Row(arr, near.upper(), far.upper())


def _pole(t, a):
    a = complex(a)
    re, im = arb(a.real), arb(a.imag)
    mag = abs(acb(re, im))
    if not (mag > t.near.y**2 and mag < t.far.y**2):
        raise ValueError("pole is outside the interval covered by the two ray majorants")
    if a.imag == 0 and a.real <= 0:
        raise ValueError("a real observation pole must be positive")
    u = t.x + float(a.real)
    den = u**2 + interval(im**2)
    return (
        (u / den, -float(a.imag) / den),
        (1 / (mag - t.near.y**2)).upper(),
        (1 / (1 - mag / t.far.y**2)).upper(),
    )


def base_rows(t):
    """Ordered [c,pW,Re L1,Im L1,Re L2,Im L2,l0], L1=1/(x-3-5i)."""
    n, f = t.near, t.far
    cn = 4 / (arb.pi() * t.h0)
    c = Row(interval(cn) * t.dq / t.x, (cn * n.dq * n.y**2).upper(), (cn * f.dq).upper())
    pw = Row(t.r * t.Wfactor, (n.p * n.w).abs_upper(), (f.p * f.w).abs_upper())
    (lr, li), ln, lf = _pole(t, complex(-3, -5))
    second = (lr**2 - li**2, 2 * lr * li)
    return [
        c,
        pw,
        *(Row(v, (n.y**3 * ln).upper(), lf) for v in (lr, li)),
        *(Row(v, (n.y**3 * ln**2).upper(), (lf**2 / f.y**2).upper()) for v in second),
        Row(1 / t.x, n.y.upper(), arb(1)),
    ]


def pole_rows(t, a, *, moments=None):
    """Return ([Re l,Im l],[Re k,Im k],[(Re h,Im h),(Re w,Im w)])."""
    (lr, li), ln, lf = _pole(t, a)
    n, f = t.near, t.far
    c = base_rows(t)[0]
    a = complex(a)
    ar, ai = a.real, a.imag
    if moments is None:
        from ccf_displacement_moments import moment_boxes

        moments = moment_boxes(t.blocks, acb(arb(ar), arb(ai)), t.density_error)
    hs = [moments[0].real, moments[0].imag]
    ws = [moments[1].real, moments[1].imag]
    rr = 2 * t.dq + interval(hs[0]) - 1 + 2 * t.d * (ar * lr - ai * li)
    ii = interval(hs[1]) + 2 * t.d * (ar * li + ai * lr)
    kr = lr * rr - li * ii - interval(ws[0]) * c.finite
    ki = lr * ii + li * rr - interval(ws[1]) * c.finite
    hmax = abs(hs[0]) + abs(hs[1])
    wmax = abs(ws[0]) + abs(ws[1])
    am = abs(acb(arb(ar), arb(ai)))
    kn = (
        n.y**3 * ln * (2 * n.dq * n.y + 1 + hmax + 2 * abs(n.d) * am * ln) + wmax * c.near
    ).upper()
    kf = (lf * (2 * f.dq + 1 + hmax + 2 * abs(f.d) * am * lf / f.y**2) + wmax * c.far).upper()
    if ai == 0:
        z = Row(IA.point(np.zeros(t.y.shape)), arb(0), arb(0))
        return [Row(lr, (n.y**3 * ln).upper(), lf), z], [Row(kr, kn, kf), z], (hs, ws)
    return (
        [Row(v, (n.y**3 * ln).upper(), lf) for v in (lr, li)],
        [Row(v, kn, kf) for v in (kr, ki)],
        (hs, ws),
    )


def gram(t, rows, real_floor=0):
    """Return (full interval matrix, finite interval matrix, near abs cap, far abs cap)."""
    floor = arb(real_floor)
    if not (floor >= 0 and len(rows) > 0 and all(r.near >= 0 and r.far >= 0 for r in rows)):
        raise ValueError("require nonnegative spectral floor and some rows")
    mass = t.mass / (t.p * (t.A + interval(floor)))
    v = (
        IA(np.stack([r.finite.lo for r in rows]), np.stack([r.finite.hi for r in rows]))
        * mass.sqrt()
    )
    mid = v.mid
    rad = np.nextafter(np.maximum(mid - v.lo, v.hi - mid), np.inf)
    am = np.abs(mid)
    gr = mid @ mid.T
    cross = am @ rad.T
    rr = rad @ rad.T
    gamma = (16 * v.shape[1] + 128) * 2.0**-52
    err = (cross + cross.T + rr + gamma * ((am + rad) @ (am + rad).T + np.abs(gr))) * (
        1 + gamma
    ) + 1e-160
    finite = IA(np.nextafter(gr - err, -np.inf), np.nextafter(gr + err, np.inf))
    n, f = t.near, t.far
    sn = n.rho * n.y / (n.p.lower() * (n.A.lower() + floor))
    sf = 2 * f.rho / (f.y.sqrt() * f.p.lower() * (f.A.lower() + floor))

    def wing(a, k):
        v = np.array([box(getattr(r, a))[1] for r in rows])
        return np.nextafter(np.outer(v, v) * box(k)[1] * (1 + 8 * 2.0**-52) + 1e-160, np.inf)

    left, right = wing("near", sn), wing("far", sf)
    total = finite + IA(-left, left) + IA(-right, right)
    if not (np.isfinite(total.lo).all() and np.isfinite(total.hi).all()):
        raise ArithmeticError("unresolved or nonfinite whole-line Gram bound")
    return total, finite, left, right


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cells-per-unit", type=int, default=128)
    args = cli.parse_args()
    ctx.prec = 160
    data = json.loads(FIXTURE.read_text())
    errors = exact_errors(data)
    t = prepare(data, errors, args.cells_per_unit)
    profile = json.loads(FIXTURE.with_name("ccf_whole_line_cpu.json").read_text())["profile"]
    refined = log_density_errors(
        t, t.blocks, arb(profile["newton_image_radius_upper"]).upper(), errors["density_slope"]
    )
    rows = base_rows(t)
    G, _, le, ri = gram(t, rows)
    print(
        "cells",
        t.y.size,
        "damping floor",
        min(t.near.A.lower(), t.far.A.lower(), arb(float(t.A.lo.min()))),
        "diagonal upper",
        G.hi.diagonal(),
        "wing maxima",
        le.max(),
        ri.max(),
        "refined weighted density and drift derivative errors",
        refined.density,
        refined.slope,
    )


if __name__ == "__main__":
    main()
