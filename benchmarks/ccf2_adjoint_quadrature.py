# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Validated midpoint coefficients for the normalized-hat stationary adjoint.

With h the combined signed hat row and W=1+q_+, let alpha=h/W and
P(q)=int_q^infty alpha plus the step for a finite evaluation functional.
Then beta=alpha/d+P*lambda/d^2 multiplies the regularized velocity,
and S=alpha*(2/lambda-1/d)+P*(2/d-lambda/d^2) multiplies the origin moment.
"""

from types import SimpleNamespace

import numpy as np
from ccf2_displacement_fields import FIXTURE, prepare
from ccf2_phase_energy import read_proposal
from ccf_flux_matching import kernel_constants, kernel_modulus
from ccf_outer_gram import IA, box, interval
from flint import arb, ctx


def take(v, indices):
    return IA(v.lo[indices], v.hi[indices])


def col(v):
    return IA(v.lo[:, None], v.hi[:, None])


def sym(radius):
    return IA(-radius, radius)


def suffix(v):
    """Enclose all reverse sums, including accumulation and subnormal errors."""
    n = len(v.lo)
    if n >= 2**27:
        raise ValueError("sum exceeds binary64 roundoff budget")
    # gamma_n bounds the error in sequential summation. The factor 8 also
    # covers rounding of the absolute sum used to evaluate the error bound.
    mag = np.cumsum(v.mag[::-1], axis=0)[::-1]
    pad = mag * (8 * n * np.finfo(float).eps) + n * 1e-300
    return IA(
        np.nextafter(np.cumsum(v.lo[::-1], axis=0)[::-1] - pad, -np.inf),
        np.nextafter(np.cumsum(v.hi[::-1], axis=0)[::-1] + pad, np.inf),
    )


def upper_sum(values):
    n = len(values)
    if n >= 2**27:
        raise ValueError("sum exceeds binary64 roundoff budget")
    return np.nextafter(
        np.sum(values, axis=0) * (1 + 8 * n * np.finfo(float).eps) + n * 1e-300,
        np.inf,
    )


def field_boxes(table, jets, y, names):
    """Intersect every supplied y box with the certified Taylor cells and rays."""
    x, n = y**2, len(y.lo)
    first = np.searchsorted(table.x.hi, x.lo, side="left")
    end = np.searchsorted(table.x.lo, x.hi, side="right")
    count = end - first
    owner = np.repeat(np.arange(n), count)
    cells = np.repeat(first - (np.cumsum(count) - count), count) + np.arange(len(owner))
    xx = take(x, owner)
    z = (xx - take(jets.center, cells)) / take(jets.radius, cells)
    z = IA(np.maximum(-1, np.minimum(1, z.lo)), np.minimum(1, np.maximum(-1, z.hi)))
    out = {}
    rate = interval(arb(table.rate))
    near, far = table.near, table.far
    for name in names:
        coeff, rem = getattr(jets, name)
        val = take(coeff[0], cells) + z * (take(coeff[1], cells) + z * take(coeff[2], cells))
        val = val + sym(rem.hi[cells])
        lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(lo, owner, val.lo)
        np.maximum.at(hi, owner, val.hi)
        left = y.lo <= box(arb(near.y))[1]
        right = y.hi >= box(arb(far.y))[0]
        for mask, origin in ((left, True), (right, False)):
            if not np.any(mask):
                continue
            if origin:
                ymax = IA.point(y.hi[mask])
                if name == "d":
                    wing = rate / 2 + sym((rate * interval(arb(near.w)) * ymax / 2).hi)
                elif name == "dq":
                    wing = sym((interval(arb(near.dq)) * ymax).hi)
                else:
                    wing = IA(0, (interval(arb(near.rho)) * ymax).hi)
            else:
                invroot = IA.point(1) / IA.point(y.lo[mask]).sqrt()
                if name == "d":
                    wing = 1 + rate + sym((57 * invroot).hi)
                elif name == "dq":
                    wing = sym(interval(arb(far.dq)).hi)
                else:
                    wing = IA(0, (19 * invroot).hi)
            lo[mask] = np.minimum(lo[mask], wing.lo)
            hi[mask] = np.maximum(hi[mask], wing.hi)
        out[name] = IA(lo, hi)
    return out


def hat_primitives(gamma, terms=12):
    """Mean of t/(1+γt) on [-1,1] and integral on [0,1]."""
    cap = float(np.max(gamma.mag))
    if not cap < 0.5:
        raise ValueError("subdivide the hat quadrature grid")
    full, half = IA.point(0), IA.point(0)
    for j in reversed(range(terms)):
        full = full * (-gamma) + (IA.point(1) / (j + 2) if j % 2 else 0)
        half = half * (-gamma) + IA.point(1) / (j + 2)
    # The geometric remainder is also valid for the subset of odd powers.
    tail = (IA.point(cap) ** terms / (1 - IA.point(cap))).hi
    return full + sym(tail), half + sym(tail)


class AdjointQuadrature:
    def __init__(self, coarse_nodes, q_edges, charts=None, *, fields=None, cells_per_unit=256):
        self.x, self.q = (np.asarray(g, dtype=float) for g in (coarse_nodes, q_edges))
        x, q = self.x, self.q
        if not (
            np.isfinite(x).all()
            and np.isfinite(q).all()
            and np.all(np.diff(q) > 0)
            and np.all(np.diff(x) > 0)
            and x[0] == q[0]
            and x[-1] == q[-1]
            and np.all(np.isin(x, q))
            and 0 in q
        ):
            raise ValueError(
                "strict nested finite grids with shared endpoints and a zero edge required"
            )
        with ctx.workprec(max(ctx.prec, 160)):
            if fields is None:
                fit = read_proposal(FIXTURE.with_name("ccf2_displacement_metric.json"))
                fields = prepare(fit, cells_per_unit, charts=charts, require_damping=False)
            table, jets = fields
            # The two energy-ray radii can also be used for the nonstationary
            # frozen trial, by its independent derivative/Dini certificate.
            frozen = arb(table.frozen_slope)
            if not (
                frozen < arb(table.near.dq) and frozen / arb(table.far.y).sqrt() < arb(table.far.dq)
            ):
                raise ArithmeticError("energy rays do not enclose the frozen drift slope")
            self.rate = interval(arb(table.rate))
            self._geometry(table, jets)
            self.near_kernel = interval(kernel_constants()[0])
            self._source_bounds()

    def _geometry(self, table, jets):
        x, q = self.x, self.q
        qa, qb = IA.point(q[:-1]), IA.point(q[1:])
        self.h = qb - qa
        self.r = self.h / 2
        self.m = (qa + qb) / 2
        self.j = np.searchsorted(x, q[:-1], side="right") - 1
        self.dx = IA.point(x[1:]) - IA.point(x[:-1])
        self.hat_mass = (IA.point(np.r_[x[1:], x[-1]]) - IA.point(np.r_[x[0], x[:-1]])) / 2
        self.coordinate = (self.m - IA.point(x[self.j])) / take(self.dx, self.j)
        self.w = 1 + IA(np.maximum(0, self.m.lo), np.maximum(0, self.m.hi))
        self.wp = IA.point(q[:-1] >= 0)
        self.gamma = self.r * self.wp / self.w
        self.full, self.half = hat_primitives(self.gamma)
        self.derivative_gain = 1 / (1 + sym(self.gamma.mag)) ** 2

        y = [arb(float(a)).exp() for a in q]
        yu = np.array([box(v) for v in y])
        ym = np.array(
            [
                box(((arb(float(a)) + arb(float(b))) / 2).exp())
                for a, b in zip(q[:-1], q[1:], strict=True)
            ]
        )
        self.ye = IA(yu[:, 0], yu[:, 1])
        d = field_boxes(table, jets, self.ye, ["d"])["d"]
        self.binvedge = 1 / d
        dm = field_boxes(table, jets, IA(ym[:, 0], ym[:, 1]), ["d"])["d"]
        self.bm = 1 / dm
        self.cm = self.rate * self.bm**2
        self.em, self.fm = 2 / self.rate - self.bm, 2 * self.bm - self.cm
        boxq = field_boxes(table, jets, IA(yu[:-1, 0], yu[1:, 1]), ["d", "dq", "rho"])
        if np.min(boxq["d"].lo) <= 0:
            raise ArithmeticError("the finite drift must have a positive lower bound")
        b = 1 / boxq["d"]
        bp = -boxq["dq"] * b**2
        c = self.rate * b**2
        cp = 2 * self.rate * b * bp
        e, f = 2 / self.rate - b, 2 * b - c
        self.beta_derivatives = [b, bp - c, cp]
        self.scalar_derivatives = [e, -bp - f, 2 * bp - cp]
        self.rho = boxq["rho"]

    def _source_bounds(self):
        q = self.q
        qend = IA.point(q[-1])
        if np.any(self.rho.hi < -self.rho.lo):
            raise ArithmeticError("the density upper bounds must also enclose its magnitude")
        rho_w = self.rho * (1 + IA.point(np.maximum(0, q[1:])))
        c0 = interval(2 / arb.pi())
        tail_root = IA.point(1) / take(self.ye, -1).sqrt()
        # ∫_R^∞(1+q)e^-q/2 dq = 2(R+3)e^-R/2. Require R>1 for monotonicity.
        if not q[0] < 0 < 1 < q[-1]:
            raise ValueError("quadrature requires both asymptotic ends")
        peak = max(
            float(rho_w.hi.max()),
            float((19 * (1 + qend) * tail_root).hi),
            float((19 * take(self.ye, 0)).hi),
        )
        mass = c0 * (
            19 * take(self.ye, 0) + upper_sum((self.h * rho_w).hi) + 38 * (qend + 3) * tail_root
        )
        self.mass = float(mass.hi)
        self.peak = peak
        # k=(2/pi)1_{s>0}+ell, with ell nonnegative of mass 2/pi.
        # Subtracting the origin moment leaves a negative prefix and ell.
        # The weighted global density bound also implies |rho W|<=19 y
        # since (1+q)exp(-3q/2)<=1 on the positive log half-line.
        self.U = np.minimum(
            (mass + c0 * peak).hi, (19 * self.near_kernel * take(self.ye, slice(1, None))).hi
        )
        hs, ii = np.unique(self.r.hi, return_inverse=True)
        major = np.array([box(kernel_modulus(arb(float(v))))[1] for v in hs])[ii]
        self.modulus = np.minimum((2 * IA.point(self.U)).hi, (IA.point(peak) * major).hi)

    def rows(self, Hout, targets):
        Hout = np.asarray(Hout, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1)
        if (
            Hout.shape != (len(targets), len(self.x))
            or not np.isfinite(Hout).all()
            or np.isnan(targets).any()
        ):
            raise ValueError("expected one exact finite hat coefficient row per target")
        finite = np.isfinite(targets)
        indices = np.where(finite, np.searchsorted(self.q, targets), 0)
        if np.any(indices >= len(self.q)) or np.any(self.q[indices[finite]] != targets[finite]):
            raise ValueError("each finite evaluation target must be a quadrature edge")
        local = np.where(finite, targets, 0)
        invw = IA.point(finite.astype(float)) / (1 + IA.point(np.maximum(0, local)))
        atom = take(self.binvedge, indices) * invw
        scalar_atom = (2 / self.rate - take(self.binvedge, indices)) * invw
        scalar_atom = (
            scalar_atom + IA.point(np.isposinf(targets).astype(float)) * 2 / (1 + self.rate) ** 2
        )
        amp = IA.point(Hout.T) / col(self.hat_mass)
        gl = take(amp, self.j)
        dg = take(amp, self.j + 1) - gl
        gm = gl + dg * col(self.coordinate)
        slope = dg / col(take(self.dx, self.j))
        alpha0 = gm / col(self.w)
        v = (slope - col(self.wp) * alpha0) / col(self.w)
        alpha1 = v * col(self.r)
        integ = (alpha0 + alpha1 * col(self.full)) * col(self.h)
        half = (alpha0 + alpha1 * col(self.half)) * col(self.r)
        P = suffix(integ)
        total = take(P, 0) + invw
        end = IA(
            np.vstack([P.lo[1:], np.zeros((1, len(targets)))]),
            np.vstack([P.hi[1:], np.zeros((1, len(targets)))]),
        )
        Pmid = end + half + invw * (self.q[1:, None] <= targets[None, :])
        ap = v * col(self.derivative_gain)
        af = alpha0 + sym((IA.point(ap.mag) * col(self.r)).hi)
        pf = Pmid + sym((IA.point(af.mag) * col(self.r)).hi)
        beta = alpha0 * col(self.bm) + Pmid * col(self.cm)
        integrand = alpha0 * col(self.em) + Pmid * col(self.fm)
        # Pair the two sides at distance t from a cell midpoint: the mean
        # error is bounded by h*osc(F')/8. Centering beta at its true
        # cell mean costs at most h²*sup|beta'|/3 by double integration.
        b0, b1, b2 = self.beta_derivatives
        s0, s1, s2 = self.scalar_derivatives
        db = ap * col(b0) + af * col(b1) + pf * col(b2)
        ds = ap * col(s0) + af * col(s1) + pf * col(s2)
        h = col(self.h)
        bv = h * (IA.point(db.hi) - IA.point(db.lo)) / 8 + beta.rad
        sv = h * (IA.point(ds.hi) - IA.point(ds.lo)) / 8
        modulation = h**2 * db.mag * col(IA.point(self.modulus)) / 3
        velocity_mean = h * bv * col(IA.point(self.U))
        scalar_mean = h * sv * self.mass
        cp = take(suffix(h * integrand), 0) + scalar_atom
        # On q<q_0 the step is constant and alpha vanishes. The frozen
        # coefficient |d-lambda/2|<=76y and the integrable velocity bound
        # |m-p|<=19 C_near y control both contributions.
        y0 = take(self.ye, 0)
        floor = self.rate / 2 - 76 * y0
        if np.any(floor.lo <= 0):
            raise ArithmeticError("the origin drift lower bound must be positive")
        origin = (
            IA.point(total.mag)
            * y0
            / (floor**2)
            * (self.rate * 19 * self.near_kernel + 152 * self.mass)
        )
        ua = np.where(
            finite,
            np.minimum(
                (IA.point(self.mass) + interval(2 / arb.pi()) * self.peak).hi,
                (19 * self.near_kernel * take(self.ye, indices)).hi,
            ),
            0,
        )
        costs = SimpleNamespace(
            modulation=upper_sum(modulation.hi),
            velocity_mean=upper_sum(velocity_mean.hi),
            scalar_mean=upper_sum(scalar_mean.hi),
            roundoff=(IA.point(cp.rad) * self.mass + IA.point(atom.rad) * ua).hi,
            origin=origin.hi,
        )
        self.last_costs = costs
        error = sum((IA.point(a) for a in vars(costs).values()), IA.point(0)).hi
        return beta.mid, cp.mid, error, atom.mid, atom.rad
