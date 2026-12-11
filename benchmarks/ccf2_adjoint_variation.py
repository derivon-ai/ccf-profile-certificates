# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-source L1 oscillation and interpolation costs for the frozen CCF2 adjoint."""

import json

import numpy as np
from ccf2_displacement_fields import chart_rows
from ccf2_interval_proof import FIXTURE
from ccf_output_roundoff import box
from flint import arb, ctx, fmpq
from omnibias.core.verified.interval_array import IntervalArray as IA


def up(a):
    return np.nextafter(a, np.inf)


def down(a):
    return np.nextafter(a, -np.inf)


def subdivisions(nodes, count):
    if count <= 0:
        raise ValueError("positive number of subdivisions required")
    return np.unique(
        np.r_[np.linspace(nodes[:-1], nodes[1:], count, endpoint=False).T.ravel(), nodes[-1]]
    )


def source_density(nodes, paths):
    """Range of the normalized rho(t)W(t) on each whole log cell."""
    meta = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_bytes())
    wcap = arb(meta["normalization_scale"]) * arb(meta["raw_density_norm_upper"])
    out_lo = np.full(len(nodes) - 1, np.inf)
    out_hi = np.full(len(out_lo), -np.inf)
    # Arb interprets each stored binary64 coordinate exactly.
    yl, yr = np.array([box(arb(float(t)).exp()) for t in nodes]).T
    a0, a1 = 2.0**-30, 2.0**55
    for a, b, fields in chart_rows(paths, -30, 55):
        af, bf = box(arb(a))[0], box(arb(b))[1]
        lo = max(0, np.searchsorted(yr[1:], af, side="left"))
        hi = min(len(out_lo), np.searchsorted(yl[:-1], bf, side="right"))
        if lo >= hi:
            continue
        j = slice(lo, hi)
        y = IA(np.maximum(yl[:-1][j], af), np.minimum(yr[1:][j], bf))
        p, error = fields[0]
        c = IA(*box(arb((b + a) / 2)))
        h = IA(*box(arb((b - a) / 2)))
        local = (y - c) / h
        # On the portion actually intersecting this chart, |local| <= 1.
        local = IA(np.clip(local.lo, -1, 1), np.clip(local.hi, -1, 1))
        v = IA.point(np.zeros(hi - lo))
        for k in reversed(p.coeffs()):
            v = v * local + IA(*box(k))
        eps = box(error)[1]
        out_lo[j] = np.minimum(out_lo[j], down(v.lo - eps))
        out_hi[j] = np.maximum(out_hi[j], up(v.hi + eps))

    # For a cell meeting either noncompact continuation, the global density
    # estimate suffices. Retain both enclosures for a cell crossing a chart end.
    near, far = yl[:-1] <= a0, yr[1:] >= a1
    bound = box(wcap)[1]
    out_lo[near | far] = np.minimum(out_lo[near | far], 0)
    out_hi[near] = np.maximum(out_hi[near], up(bound * yr[1:][near]))
    out_hi[far] = np.maximum(out_hi[far], up(bound / down(np.sqrt(yl[:-1][far]))))
    if np.any(~np.isfinite(out_lo + out_hi)) or np.any(out_hi < out_lo):
        raise ArithmeticError("source density cover is incomplete")
    density = IA(np.maximum(0, out_lo), out_hi)
    return density * (IA(np.maximum(0, nodes[:-1]), np.maximum(0, nodes[1:])) + 1)


class RangeMaximum:
    def __init__(self, a):
        self.tables = [np.asarray(a)]
        half = 1
        while 2 * half <= len(a):
            old = self.tables[-1]
            self.tables.append(np.maximum(old[:-half], old[half:]))
            half *= 2

    def __call__(self, left, right):
        # Query two overlapping intervals whose union is [left,right).
        out = np.zeros(len(left))
        powers = np.frexp(np.maximum(1, right - left).astype(float))[1] - 1
        for k in np.unique(powers):
            js = (powers == k) & (right > left)
            if np.any(js):
                table = self.tables[k]
                out[js] = np.maximum(table[left[js]], table[right[js] - (1 << int(k))])
        return out


class KernelRange:
    """Monotone enclosures of k(±s), s>0, by a dyadic Arb table."""

    def __init__(self, positive):
        self.bits = 7
        self.low = -60
        self.high = 8
        n = 1 << self.bits
        vals = []
        with ctx.workprec(192):
            for j in range(self.low, self.high):
                for i in range(n):
                    a = arb(fmpq((1 << self.bits) + i, n)) * arb(2) ** j
                    t = (-a).exp()
                    current = 2 * t.atanh() / arb.pi()
                    vals.append(box(current / t if positive else current * t))
            a = arb(2) ** self.high
            t = (-a).exp()
            current = 2 * t.atanh() / arb.pi()
            vals.append(box(current / t if positive else current * t))
        self.values = np.array(vals)

    def __call__(self, distance, upper):
        # distance is already rounded in the direction needed for subtraction.
        if np.any(distance <= 0):
            raise ArithmeticError("kernel enclosure reached the pole")
        mantissa, exponent = np.frexp(distance)
        if np.any((exponent - 1 < self.low) | (exponent - 1 >= self.high)):
            raise ArithmeticError("kernel offset outside the Arb table")
        n = 1 << self.bits
        index = (exponent - 1 - self.low) * n + ((2 * mantissa - 1) * n).astype(int)
        return self.values[index, 1] if upper else self.values[index + 1, 0]


def kernel_costs(edges, fmax, targets):
    """Integral errors for kernel cell means and primitive linear interpolation.

    Each target must be a source edge. Each entire source cell is used once
    on each applicable side. The dyadic grouping is only a speed optimization.
    """
    ts = np.asarray(targets)
    if not (
        np.all(np.isfinite(edges))
        and np.all(np.diff(edges) > 0)
        and np.all(fmax >= 0)
        and np.all(np.isfinite(fmax))
    ):
        raise ValueError("invalid source mesh or density majorant")
    indices = np.searchsorted(edges, ts)
    if np.any(indices >= len(edges)) or not np.array_equal(edges[indices], ts):
        raise ValueError("source mesh must include every requested target")
    direct, integrated = np.zeros(len(ts)), np.zeros(len(ts))
    for positive in (True, False):
        t, q, mag = (edges, ts, fmax) if positive else (-edges[::-1], -ts, fmax[::-1])
        je = np.searchsorted(t, q)
        h = up(np.diff(t))
        if max(h) > 1:
            raise ArithmeticError("the singular estimate needs log-cell width at most one")
        mw1 = RangeMaximum(up(h * mag / 2))
        mw2 = RangeMaximum(up(up(h * h) * mag / 8))
        val = KernelRange(positive)
        pole = je < len(h)
        # On 0<s<h<=1, s|k'(±s)| <= e(log 3+1)/pi < 2.
        # Hence integral_0^h |k(s)-k(h)| ds <= 2h. Replacing k by
        # its mean costs at most twice that. The trapezoid error for P
        # is bounded by h/2 times the first integral (subtract k(h)).
        jj = je[pole]
        direct[pole] += up(4 * mag[jj] * h[jj])
        integrated[pole] += up(mag[jj] * up(h[jj] * h[jj]))
        low = np.minimum(je + 1, len(h))
        # For monotone k on an ordinary cell, mean-absolute deviation is at
        # most half its range. For P'=k-2/pi, trapezoid error is at most
        # h²/8 times the same range, using its fixed-sign curvature.
        for power in range(-50, 9):
            high = np.maximum(low, np.minimum(len(h), np.searchsorted(t, q + 2.0**power)))
            use = high > low
            if np.any(use):
                k = np.flatnonzero(use)
                dl = down(t[low[k]] - q[k])
                dr = up(t[high[k]] - q[k])
                variation = up(val(dl, True) - val(dr, False))
                direct[k] += up(mw1(low[k], high[k]) * variation)
                integrated[k] += up(mw2(low[k], high[k]) * variation)
            low = high
        if not np.all(low == len(h)):
            raise ArithmeticError("grouping missed exterior source cells")
    # Each scalar sum has fewer than 128 positive binary64 terms. Include
    # its rounding, the positive entry operations and possible underflow.
    return up(direct * (1 + 1e-13) + 1e-290), up(integrated * (1 + 1e-13) + 1e-290)
