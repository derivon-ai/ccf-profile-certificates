# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Outward residual Grams for rational displacement test multipliers.

Rational functions are combined coefficientwise in Taylor expansions on
each physical cell before multiplication by the uncertain profile fields.
"""

import argparse
import json
from math import comb

import numpy as np
from ccf_displacement_moments import moment_boxes
from ccf_outer_gram import IA, Row, base_rows, exact_errors, gram, interval, prepare
from ccf_phase_metric import ccf_data, parameter_witness, square_rows
from ccf_schur_profile import FIXTURE
from flint import acb, arb, ctx


def prod(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def absolute_bound(value):
    return IA.point(value.mag)


def polynomial_radius(coefficients):
    total = absolute_bound(coefficients[0])
    for c in coefficients[1:]:
        total = total + absolute_bound(c)
    return total


def multiply_jets(a, b, order):
    ac, ar = a
    bc, br = b
    values = [ac[0] * bc[0]]
    zero = IA.point(np.zeros(values[0].shape))
    values.extend(zero for _ in range(order))
    tail = ar * polynomial_radius(bc) + br * (polynomial_radius(ac) + ar)
    for i, x in enumerate(ac):
        for j, y in enumerate(bc):
            if i + j == 0:
                continue
            term = x * y
            if i + j <= order:
                values[i + j] = values[i + j] + term
            else:
                tail = tail + absolute_bound(term)
    return values, tail


class RationalCells:
    def __init__(self, table, poles, order=4, grouped=False, profile_jets=None, log_radius=None):
        self.t = table
        self.poles = poles
        self.order = order
        self.grouped = grouped
        self.moments = [
            moment_boxes(table.blocks, acb(complex(a)), arb(0) if grouped else table.density_error)
            for a in poles
        ]
        self.cache = {}
        self.center = IA.point(table.x.mid)
        self.radius = IA.point(
            np.nextafter(np.maximum(table.x.hi - table.x.mid, table.x.mid - table.x.lo), np.inf)
        )
        self.zero = IA.point(np.zeros(table.x.shape))
        self.profile_jets = profile_jets
        self.log_radius = log_radius
        if profile_jets is not None:

            def derivatives(x):
                d = x - 3
                den = d**2 + 25
                a = self.radius / (x + 150)
                b = self.radius / x
                c = (self.radius / den) * d
                e = (5 * self.radius) / den
                return 5 * a - 2 * b - 4 * c, -5 * a**2 + 2 * b**2 + 4 * (c**2 - e**2)

            xc = self.center
            r0 = ((xc + 150) / ((xc - 3) ** 2 + 25).sqrt()) ** 4 * ((xc + 150) / xc**2)
            first = derivatives(xc)[0]
            dg, ddg = derivatives(table.x)
            self.phase_factor = multiply_jets(
                ([r0, r0 * first], absolute_bound(table.r * (dg**2 + ddg)) / 2),
                profile_jets.Wfactor,
                order,
            )

    def expansion(self, a, k):
        if (a, k) not in self.cache:
            delta = self.center + a.real
            denom = delta**2 + a.imag**2 if a.imag == 0 else delta**2 + interval(arb(a.imag) ** 2)
            inv = delta / denom, -a.imag / denom
            modulus = 1 / denom.sqrt()
            ratio = self.radius * modulus
            if np.max(ratio.hi) >= 1:
                raise ValueError("rational expansion radius reaches a pole")
            inc = (-self.radius * inv[0], -self.radius * inv[1])
            power = inv if k == 1 else prod(inv, inv)
            series = []
            for j in range(self.order + 1):
                b = comb(k + j - 1, j)
                series.append((b * power[0], b * power[1]))
                power = prod(power, inc)
            rem = modulus**k * ratio ** (self.order + 1) / (1 - ratio)
            if k == 2:
                rem = rem * (self.order + 2) / (1 - ratio)
            self.cache[a, k] = (series, rem)
        return self.cache[a, k]

    def rational(self, terms):
        total = [self.zero for _ in range(self.order + 1)]
        rem = self.zero
        nl, fr = self.t.near.y, self.t.far.y
        n0, y2n, far0, farerr = arb(0), arb(0), arb(0), arb(0)
        for (a, k), c in terms.items():
            if c.is_zero():
                continue
            series, bound = self.expansion(a, k)
            cr, ci = interval(c.real), interval(c.imag)
            for j, pair in enumerate(series):
                total[j] = total[j] + cr * pair[0] - ci * pair[1]
            rem = rem + interval(abs(c)) * bound
            ma = abs(acb(a))
            if ma.is_zero():
                if k != 1:
                    raise ValueError("unsupported zero-pole order")
                y2n += abs(c)
            else:
                if not ma > nl**2:
                    raise ValueError("near cutoff reaches a rational pole scale")
                n0 += abs(c) / (ma - nl**2) ** k
            ratio = ma / fr**2
            if not ratio < 1:
                raise ValueError("far cutoff below pole scale")
            if k == 1:
                far0 += c.real
                farerr += abs(c) * ratio / (1 - ratio)
            else:
                farerr += abs(c) / (fr**2 * (1 - ratio) ** 2)
        rad = rem
        for term in total[1:]:
            rad = rad + IA.point(term.mag)
        row = Row(
            total[0] + IA(-rad.hi, rad.hi),
            (n0 * nl**3 + y2n * nl).upper(),
            (abs(far0) + farerr).upper(),
        )
        row.jet = total, rem
        return row

    def combined(self, raw, obs, adj):
        # raw = c, pW, Re/Im 1/(x-z), Re/Im 1/(x-z)^2, 1/x
        z = complex(-3, -5)

        free = {(0j, 1): acb(raw[-1])}
        for k in (1, 2):
            free[z, k] = acb(raw[2 * k], -raw[2 * k + 1])
        return self.combined_terms(free, raw[0], raw[1], obs, adj)

    def combined_terms(self, free, cc, weight_coefficient, obs, adj):
        """Enclose the rational row plus phase, displacement and sensor adjoints."""

        def add(t, a, k, v):
            t[a, k] = t.get((a, k), acb(0)) + v

        drift = {}
        slope = {}
        uncertain = []
        i = 0
        for a, (ha, wa) in zip(self.poles, self.moments, strict=True):
            complex_test = complex(a).imag != 0
            co = acb(obs[i], -obs[i + 1] if complex_test else 0)
            ca = acb(adj[i], -adj[i + 1] if complex_test else 0)
            if not ca.is_zero():
                uncertain.append((complex(a), ca, 1))
            add(free, complex(a), 1, co + ca * (ha - 1))
            add(drift, complex(a), 2, 2 * ca * acb(complex(a)))
            add(slope, complex(a), 1, 2 * ca)
            cc -= (ca * wa).real
            i += 1 + int(complex_test)
        add(slope, 0j, 1, acb(cc * 4 / (arb.pi() * self.t.h0)))
        free, d, q = (self.rational(tt) for tt in (free, drift, slope))
        c, w = base_rows(self.t)[:2]
        n, f = self.t.near, self.t.far
        finite = (
            free.finite
            + d.finite * self.t.d
            + q.finite * self.t.dq
            + interval(weight_coefficient) * w.finite
        )
        near = (
            free.near + d.near * abs(n.d) + q.near * n.dq * n.y + abs(weight_coefficient) * w.near
        )
        far = free.far + d.far * abs(f.d) + q.far * f.dq + abs(weight_coefficient) * w.far
        episode = self.zero
        if self.grouped and uncertain:
            from ccf_displacement_uncertainty import grouped_uncertainty

            delta = grouped_uncertainty(
                self.t, uncertain, self.t.density_error, log_radius=self.log_radius
            )
            finite = finite + IA(-delta.h, delta.h) + interval(arb(0, delta.w.upper())) * c.finite
            near += delta.h_near * n.y**3 + delta.w * c.near
            far += delta.h_far_scaled + delta.w * c.far
            episode = IA.point(delta.h) + interval(delta.w) * absolute_bound(c.finite)
        out = Row(finite, near.upper(), far.upper())
        if self.profile_jets is not None:
            ac, ar = free.jet
            dc, dr = multiply_jets(d.jet, self.profile_jets.d, self.order)
            qc, qr = multiply_jets(q.jet, self.profile_jets.dq, self.order)
            wc, wr = self.phase_factor
            ww = interval(weight_coefficient)
            co = [a + b + c + ww * w for a, b, c, w in zip(ac, dc, qc, wc, strict=True)]
            rem = ar + dr + qr + absolute_bound(ww) * wr + episode
            rad = polynomial_radius(co[1:]) + rem
            out.jet = co, rem
            joint = co[0] + IA(-rad.hi, rad.hi)
            out.finite = IA(
                np.maximum(out.finite.lo, joint.lo), np.minimum(out.finite.hi, joint.hi)
            )
        return out


def squares(scales):
    # Exact rational weight residues at 3+5i, including the 1/pi factors.
    z = acb(3, 5)
    r2 = (z + 150) ** 5 / (z**2 * (z - z.conjugate()) ** 2)
    r1 = r2 * (5 / (z + 150) - 2 / z - 2 / (z - z.conjugate()))
    c, d = 2 * r1 / arb.pi(), 4 * r2 / arb.pi()
    a = np.zeros((3, 7), int)
    a[0, 0] = a[1, 2] = a[2, 3] = 1
    b = [
        [0, -1, 0, 0, 0, 0, 0],
        [0, 0, c.real, -c.imag, d.real, -d.imag, 0],
        [0, 0, -c.imag, -c.real, -d.imag, -d.real, 0],
    ]
    pm = []
    for sign in (1, -1):
        pm.append(
            [
                [
                    (
                        arb(int(a[i, j])) * arb(float(scales[i]))
                        + sign * arb(b[i][j]) / arb(float(scales[i]))
                    )
                    / 2
                    for j in range(7)
                ]
                for i in range(3)
            ]
        )
    return pm


def norm_rows(t, re, im, block, real_floor):
    gr = gram(t, re + im, real_floor)[0]

    def entry(i, j):
        return arb(float(gr.lo[i, j])).union(arb(float(gr.hi[i, j])))

    matrix = []
    for i in range(3):
        line = []
        for j in range(3):
            value = acb(
                entry(i, j) + entry(i + 3, j + 3),
                entry(i + 3, j) - entry(i, j + 3),
            )
            for a, b in zip(block[i], block[j], strict=True):
                value += a * b.conjugate()
            line.append(value)
        matrix.append(line)

    def positive(scale):
        a = [
            [(acb(scale**2) if i == j else acb(0)) - matrix[i][j] for j in range(3)]
            for i in range(3)
        ]
        for k in range(3):
            d = a[k][k].real
            if not d > 0:
                return False
            for i in range(k + 1, 3):
                for j in range(k + 1, 3):
                    a[i][j] -= a[i][k] * a[j][k].conjugate() / d
        return True

    lo = arb(0)
    hi = arb(1)
    while not positive(hi):
        hi *= 2
        if hi > 1e30:
            raise ArithmeticError("unresolved Hermitian enclosure")
    for _ in range(32):
        m = (lo + hi) / 2
        if positive(m):
            hi = m
        else:
            lo = m
    return hi


def certified_patch(data, t, proposal, cells, center, radius, real_floor, *, reciprocal=False):
    pos, neg = squares(proposal["scales"])
    cs = [[[acb(complex(i)) for i in row] for row in m] for m in proposal["coefficients"]]
    n = len(cs[0][0]) - 4
    last = [[acb(0) for _ in range(n + 4)] for _ in range(3)]
    for i, phase in enumerate(proposal["last_phase"]):
        last[i][n] = acb(complex(phase))
    cs.append(last)
    center = acb(complex(center))
    radius = arb(float(radius))
    components = []
    for j, c in enumerate(cs):
        component = [[], []]
        block = []
        for i, row in enumerate(c):
            raw = [acb(x) if j == 0 else acb(0) for x in pos[i]]
            for k in range(3):
                raw = [v - row[n + 1 + k] * b for v, b in zip(raw, neg[k], strict=True)]
            raw[-1] -= row[n]
            obs = [
                center * v + (radius * cs[j - 1][i][k] if j else acb(0))
                for k, v in enumerate(row[:n])
            ]
            adj = [-v for v in row[:n]]
            if reciprocal:
                obs, adj = adj, obs
            for idx, part in enumerate(("real", "imag")):
                component[idx].append(
                    cells.combined(*([getattr(v, part) for v in z] for z in (raw, obs, adj)))
                )
            block.append(row[-3:])
        components.append(norm_rows(t, *component, block, real_floor))
    return components


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--center", type=complex, default=0.315)
    ap.add_argument("--radius", type=float, default=0.0125)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--poles", type=int, default=24)
    ap.add_argument("--cells", type=int, default=128)
    ap.add_argument("--right", type=int, default=72)
    ap.add_argument("--left", type=int, default=-24)
    ap.add_argument("--reciprocal", action="store_true")
    arg = ap.parse_args()
    ctx.prec = 160
    data = json.loads(FIXTURE.read_text())
    p = ccf_data(data, 4096)
    floor = 0.0 if arg.reciprocal else max(0.0, np.nextafter(arg.center.real - arg.radius, -np.inf))
    poles = [0.25, 2, 32, 256, 2000, 20000, 2e6, *(-np.geomspace(1, 80, arg.poles) * (1 - 0.35j))]
    sq = square_rows(p, (150.0, 3.0, 5.0, 150.0, 2), poles, floor)
    prop = parameter_witness(
        sq, arg.center, arg.radius, arg.degree, reciprocal=arg.reciprocal, cutoff=1e-7
    )
    print("sampled norms", prop["residual_norms"], flush=True)
    t = prepare(data, exact_errors(data), arg.cells, left=arg.left, right=arg.right)
    vals = certified_patch(
        data,
        t,
        prop,
        RationalCells(t, poles),
        arg.center,
        arg.radius,
        floor,
        reciprocal=arg.reciprocal,
    )
    print("verified norms", [str(v) for v in vals], "total", sum(vals), flush=True)


if __name__ == "__main__":
    main()
