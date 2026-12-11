# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose profile variations of one signed rational CCF displacement observation.

The rational function is real on the physical line and supplied as a sum of
real parts c/(s+a)^k. Group equal terms before evaluating any magnitudes. In
the compact variable z=1/(1+s), bound divided differences by either the
grouped derivative on the connecting interval or the two grouped endpoint
ranges. Each source slab then contributes just its positive density mass.
"""

from dataclasses import dataclass
from math import frexp

import numpy as np
from ccf_outer_gram import interval
from ccf_output_roundoff import box
from ccf_rational_measurements import product, real_product
from flint import acb, arb
from omnibias.core.verified.interval_array import IntervalArray as IA


@dataclass
class Uncertainty:
    h: np.ndarray
    w: arb
    h_near: arb
    h_far_scaled: arb


def _group(terms):
    sums = {}
    for pole, coeff, k in terms:
        a = complex(pole)
        if not np.isfinite(a) or k < 1 or int(k) != k:
            raise ValueError("finite poles and positive integral powers are required")
        source = acb(pole)
        if not (source.real.is_exact() and source.imag.is_exact() and source == acb(a)):
            raise ValueError("pole parameters must be exact binary64 numbers")
        c = acb(coeff)
        if a.imag < 0:
            a, c = a.conjugate(), c.conjugate()
        key = (a, int(k))
        sums[key] = sums.get(key, acb(0)) + c
    out = []
    for (a, k), c in sums.items():
        if a.imag == 0:
            c = acb(c.real)
        if not c.is_zero():
            if a.imag == 0 and a.real <= 0:
                raise ValueError("a nonremovable pole lies on the physical half-line")
            out.append((a, c, k))
    return out


def _compact_jet(z, terms):
    """Enclose G=(s+1)g and J=−(s+1)^2 g' on entire compact-variable cells."""
    c = IA.point(z.mid)
    zero, one = IA.point(np.zeros(z.shape)), IA.point(np.ones(z.shape))
    delta = z - c
    value, slope, rem = [zero, zero], [zero, zero], [zero, zero]
    for a, coeff, k in terms:
        # 1+(a−1)z = (1−z)+az. Keep the exact dyadic subtraction in Arb.
        b = acb(a) - 1
        br, bi = interval(b.real), interval(b.imag)
        rp, ip = 1 + br * c, bi * c
        den = rp**2 + ip**2
        pole = rp / den, -ip / den
        lower = ((1 + br * z) ** 2 + (bi * z) ** 2).sqrt()
        if np.any(lower.lo <= 0):
            raise ArithmeticError("unresolved rational pole on a compactified subcell; refine")
        powers = [(one, zero)]
        for _ in range(k + 3):
            powers.append(product(powers[-1], pole))
        m = k - 1
        # z^m (1+b z)^(-n), with n=k for G, n=k+1 for J.
        for side, (n, coef) in enumerate(((k, coeff), (k + 1, k * coeff))):
            poly = c**m if m else one
            value[side] += real_product(coef, powers[n]) * poly
            if m:
                slope[side] += m * real_product(coef, powers[n]) * (c ** (m - 1) if m > 1 else one)
            slope[side] -= n * real_product(coef * b, powers[n + 1]) * poly
            # Use |z|<=1, but keep the small powers on the infinity wing.
            zm = z**m if m else one
            r = interval(abs(coef * b * b)) * (n * (n + 1) / 2) * zm / lower ** (n + 2)
            if m:
                r += (
                    interval(abs(coef * b))
                    * (m * n)
                    * (z ** (m - 1) if m > 1 else one)
                    / lower ** (n + 1)
                )
            if m > 1:
                r += (
                    interval(abs(coef))
                    * (m * (m - 1) / 2)
                    * (z ** (m - 2) if m > 2 else one)
                    / lower**n
                )
            rem[side] += r
    ans = []
    for v, d, r in zip(value, slope, rem, strict=True):
        pad = (r * delta**2).mag
        ans.append(v + d * delta + IA(-pad, pad))
    return ans


def _bins(terms, divisions):
    if divisions < 1 or divisions & (divisions - 1):
        raise ValueError("bin divisions must be a power of two")
    exps = [frexp(abs(a))[1] for a, _, _ in terms]
    first, last = min(-12, min(exps) - 8), max(12, max(exps) + 8)
    if not -450 <= first < last <= 450:
        raise ValueError("pole scale exceeds the dyadic bin range")
    return np.array(
        [
            0.0,
            *(np.ldexp(1 + j / divisions, e) for e in range(first, last) for j in range(divisions)),
            np.ldexp(1.0, last),
            np.inf,
        ]
    )


def _mass(left, right):
    """∫t b(t)/(1+t²) dt, b=min(t,t^-1/2), and the phase counterpart."""
    # Edges at t=1 separate the two elementary estimates.
    low = arb(float(left)).sqrt()
    if left < 1:
        r = arb(float(right)).sqrt()
        v = (r**3 - low**3) / 3
        return v, 2 * v
    v = 2 / low.sqrt()
    if np.isfinite(right):
        v -= 2 / arb(float(right)).sqrt().sqrt()
    return v, 5 * v


def _phase_from_primitive(edges, G, g, density_caps):
    """Integrate |2∫_t^∞g(y²)dy−t g(t²)| b(t) using a signed primitive."""
    # G=(1+y²)g(y²); arctan is the exact positive primitive of 1/(1+y²).
    left = arb(float(edges[-2])).sqrt()
    last = arb(float(min(G.lo[-1]))).union(arb(float(max(G.hi[-1]))))
    primitive = last * (1 / left).atan()
    # For t>=left, |∫_t^∞g|<=sup|G|/t and |t*g(t²)|<=sup|G|/t.
    total = density_caps[-1] * 6 * abs(last) / left.sqrt()
    for i in reversed(range(len(edges) - 2)):
        low, high = arb(float(edges[i])).sqrt(), arb(float(edges[i + 1])).sqrt()
        if edges[i] < 1:
            area = high.atan() - low.atan()
            density = (high**2 - low**2) / 2
        else:
            area = (1 / low).atan() - (1 / high).atan()
            density = 2 * (high.sqrt() - low.sqrt())
        val = arb(float(min(G.lo[i]))).union(arb(float(max(G.hi[i]))))
        raw = arb(float(min(g.lo[i]))).union(arb(float(max(g.hi[i]))))
        partial = primitive + val * arb(0).union(area)
        total += density_caps[i] * density * abs(2 * partial - low.union(high) * raw)
        primitive += val * area
    return total.upper()


def _density_caps(table, edges, eps, log_radius):
    """Use the certified exact density only on fully covered finite bins."""
    caps = [eps] * (len(edges) - 1)
    if log_radius is None:
        return caps
    r = arb(log_radius)
    x = table.x
    if not r.is_finite() or not r >= 0 or np.any(x.hi[:-1] < x.lo[1:]) or np.any(np.diff(x.hi) < 0):
        raise ValueError("a nonnegative log radius and a contiguous density table are required")
    outer = IA.point(np.maximum(1, x.hi)).sqrt().sqrt()
    b_min = np.minimum(x.sqrt().lo, (1 / outer).lo)
    rho_max = IA.point(table.rho.mag)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if a < x.lo[0] or b > x.hi[-1] or not np.isfinite(b):
            continue
        j = np.searchsorted(x.hi, a, side="left")
        k = np.searchsorted(x.lo, b, side="right")
        if not k > j:
            raise ArithmeticError("uncovered density source bin")
        if np.min(b_min[j:k]) <= 0:
            continue
        upper = float(np.max((IA.point(rho_max.hi[j:k]) / IA.point(b_min[j:k])).hi))
        w = 1 + arb(float(b)).log1p() / 2
        caps[i] = min(eps.upper(), (arb(upper) * (r * w).expm1()).upper())
    return caps


def grouped_uncertainty(
    table, terms, epsilon, *, scales=(1, 16, 256, 4096), divisions=4, subcells=16, log_radius=None
):
    """Bound |δH(s)|, |δw|, sup_left |δH|, and sup_right s|δH|.

    The wing endpoints are inferred from the first and last certified source
    cells. All comparisons assume |δρ(y)| <= epsilon*min(y,y**(-1/2)).
    A log_radius also assumes |log(ρ/ρ_trial)| <= log_radius*(1+log1p(y²)/2)
    and table.rho encloses the exact density on the supplied cells.
    """
    eps = arb(epsilon)
    if not eps.is_finite() or not eps >= 0 or subcells < 1 or not scales or min(scales) <= 0:
        raise ValueError("invalid density radius, subdivisions or positive scales")
    x = table.x
    if x.ndim != 1 or not x.size or np.any(x.lo < 0) or np.any(np.diff(x.lo) < 0):
        raise ValueError("ordered nonnegative source intervals are required")
    terms = _group(terms)
    if not terms or eps.is_zero():
        return Uncertainty(np.zeros(x.shape), arb(0), arb(0), arb(0))
    edges = _bins(terms, divisions)
    if log_radius is not None and np.isfinite(x.hi[-1]) and x.hi[-1] > edges[-2]:
        # Keep the measured relative envelope on the outer wing of the grid
        # even when every pole lies much closer to the origin.
        extra = [edges[-2]]
        while extra[-1] < x.hi[-1] / 16:
            extra.append(extra[-1] * 16)
        edges = np.r_[edges[:-2], extra, x.hi[-1], np.inf]
    end = [1 / (1 + arb(float(e))) if np.isfinite(e) else arb(0) for e in edges]
    zb = IA(
        np.array([max(0, box(v)[0]) for v in end[1:]]),
        np.array([min(1, box(v)[1]) for v in end[:-1]]),
    )
    sub = np.linspace(zb.lo, zb.hi, subcells + 1, axis=1)
    # linspace interiors are only choices of represented subdivision points.
    sub[:, 0], sub[:, -1] = zb.lo, zb.hi
    zz = IA(sub[:, :-1], sub[:, 1:])
    G, J = _compact_jet(zz, terms)
    g = G * zz
    gl, gh = np.min(g.lo, axis=1), np.max(g.hi, axis=1)
    gm, jm = np.max(G.mag, axis=1), np.max(J.mag, axis=1)
    mass, wm = zip(
        *(_mass(low, high) for low, high in zip(edges[:-1], edges[1:], strict=True)), strict=True
    )
    density_caps = _density_caps(table, edges, eps, log_radius)
    mass = IA.point([box(v * e)[1] for v, e in zip(mass, density_caps, strict=True)])
    rough_phase = sum(arb(float(v)) * m for v, m in zip(gm, wm, strict=True))
    phase = min((eps * rough_phase).upper(), _phase_from_primitive(edges, G, g, density_caps))
    # Let z=1/(1+s), w=1/(1+t²). The physical divided difference
    # equals zw times the secant slope in z. Use the connecting derivative
    # majorant or a separated endpoint bound, whichever is smaller.
    n = len(zb.lo)
    running = np.maximum.accumulate
    lip = np.empty((n, n))
    for i in range(n):
        lip[i, : i + 1] = running(jm[: i + 1][::-1])[::-1]
        lip[i, i:] = running(jm[i:])
    gap = IA.point(zb.lo[:, None]) - IA.point(zb.hi[None, :])
    sep = np.maximum(gap.lo, gap.lo.T)
    numer = (IA(gl[:, None], gh[:, None]) - IA(gl[None, :], gh[None, :])).mag
    apart = sep > 0
    sec = np.full_like(lip, np.inf)
    sec[apart] = (IA.point(numer[apart]) / IA.point(sep[apart])).hi
    kernel = IA.point(np.minimum(lip, sec))
    # Sum the nonnegative terms as intervals; one row per target bin.
    cols = (kernel * mass).hi
    weighted = IA.point(cols.sum(axis=1)) * (1 + interval(4 * n * arb(2) ** -52)) + interval(
        n * arb(float(np.finfo(float).tiny))
    )
    caps = (weighted * interval(2 / arb.pi())).hi
    # Independently take the whole-line universal estimates at several
    # shifted scales A. (s+A)/(s+1)=1+(A−1)z.
    universal = []
    for scale in scales:
        A = arb(scale)
        factor = 1 + interval(A - 1) * zz
        gp = arb(float(np.max((factor * G).mag)))
        jp = arb(float(np.max((factor**2 * J).mag)))
        integral = arb.pi() / (arb(2).sqrt() * A.sqrt().sqrt())
        universal.append((A, 2 * eps * jp * min(arb(3), integral.upper()) / arb.pi()))
        phase = min(phase.upper(), (5 * eps * gp * integral).upper())
    # Current x intervals can straddle macro edges. Take every possibly
    # intersecting cap. Near and far envelopes also cover the last cells
    # of each adjacent continuum wing; those endpoints can be rounded.
    start = np.maximum(0, np.searchsorted(edges, x.lo, side="left") - 1)
    stop = np.minimum(n - 1, np.searchsorted(edges, x.hi, side="right") - 1)
    row = caps[start].copy()
    for width in range(1, int(max(stop - start)) + 1):
        row = np.maximum(row, caps[np.minimum(stop, start + width)])
    hv = (IA.point(row) / (1 + x)).hi
    near = arb(float(np.max(caps[: stop[0] + 1])))
    far = arb(float(np.max(caps[start[-1] :])))
    for A, raw in universal:
        hv = np.minimum(hv, (interval(raw) / (x + interval(A))).hi)
        near = min(near.upper(), (raw / A).upper())
        far = min(far.upper(), raw.upper())
    return Uncertainty(hv, phase.upper(), near.upper(), far.upper())
