# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Bound unresolved output variation of the normalized stationary derivative on a nested mesh."""

import argparse
import bisect
import hashlib
import json
from pathlib import Path

import numpy as np
from ccf2_displacement_fields import chart_rows
from ccf2_interval_proof import FIXTURE, rational
from ccf2_inverse_schur import chart_points
from ccf_flux_matching import kernel_modulus
from ccf_picard_inverse import interpolation_kernel_error
from flint import arb, ctx


def coarse_mesh():
    data = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_bytes())
    proj = json.loads(FIXTURE.with_name("ccf2_inverse_projection.json").read_bytes())
    sha = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    if any(d["fixture_sha256"] != sha for d in (data, proj)):
        raise ValueError("stationary mesh fixture mismatch")
    p = proj["profiles"][0]
    count = np.maximum(p["velocity_intervals_per_slab"], p["primitive_intervals_per_slab"])
    centers = chart_points(data["log_uniform_slabs"], count)
    wing = 24 * np.log(2)
    return np.r_[
        np.linspace(centers[0] - wing, centers[0], 193)[:-1],
        centers,
        np.linspace(centers[-1], centers[-1] + wing, 193)[1:],
    ]


def hull(z):
    return z.upper() - z.lower()


class Bounds:
    def __init__(self, paths):
        self.rows = list(chart_rows(paths, -30, 55))
        self.ends = [float(b) for _, b, _ in self.rows]
        self.rate = arb(rational(json.loads(FIXTURE.read_bytes())["profile"]["rate"]))
        self.b = 1 + self.rate
        # Certified exterior envelopes for the normalized center.
        frozen = json.loads(FIXTURE.with_name("ccf2_interval_certificate.json").read_bytes())
        flux = json.loads(FIXTURE.with_name("ccf2_flux_reduction.json").read_bytes())
        if any(
            r["fixture_sha256"] != hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
            for r in (frozen, flux)
        ):
            raise ValueError("density envelope provenance differs")
        d = frozen["whole_line_frozen_density"]
        scale = arb(flux["normalization_scale"])
        floor = arb(rational(frozen["whole_line_frozen_drift"]["strict_floor"]))
        # Scaling the density scales its entire velocity. Hence
        # d_normalized = scale*d_raw + (1-scale)*(1+lambda).
        frozen_drift = frozen["whole_line_frozen_drift"]
        if not (
            scale > 0
            and scale * floor + (1 - scale) * self.b > arb(1) / 65
            and scale**2
            * arb(frozen_drift["density_l2_upper"])
            * arb(frozen_drift["derivative_l2_upper"])
            < 37**2
        ):
            raise ArithmeticError("the normalized drift floor or Hilbert field bound failed")
        cap = abs(arb(d["scaled_tail_range"])) * arb(flux["normalization_scale"])
        L, R = arb(2) ** -30, arb(2) ** 55
        alpha = 1 / self.b
        if not (R >= arb(d["tail_start"]) and alpha - 1 / (1 + R.log()) > arb(".5")):
            raise ArithmeticError("invalid far decay")
        raw = arb(flux["raw_density_norm_upper"]) * arb(flux["normalization_scale"])
        self.ray_peak = max((raw * L).upper(), (cap * R**-alpha * (1 + R.log())).upper())
        self.cell_peaks = []
        peak = self.ray_peak
        slope = max(raw.upper(), (cap * R ** (-1 - alpha) * (1 + R.log())).upper())
        far = max(
            (raw * L ** arb("1.5")).upper(),
            (cap * R ** (arb(".5") - alpha) * (1 + R.log())).upper(),
        )
        mass = raw * L + cap * R**-alpha * ((1 + R.log()) / alpha + 1 / alpha**2)
        for a, b, fields in self.rows:
            a, b = arb(a), arb(b)
            pp, err = fields[0]
            y = arb(0, 1)
            rho = min(
                (abs(pp(y)) + err).upper(), (raw * min(b.upper(), (1 / a.sqrt()).upper())).upper()
            )
            top = rho * (1 + max(arb(0), b.log().upper()))
            self.cell_peaks.append(np.nextafter(float(top.upper()), np.inf))
            peak = max(peak.upper(), top.upper())
            slope = max(slope.upper(), (top / a).upper())
            far = max(far.upper(), (top * b.sqrt()).upper())
            mass += top * (b / a).log()
        self.p = (2 * mass / arb.pi()).upper()
        self.peak = peak
        self.inner = 4 * slope
        self.exterior = 3 * far
        self.ucap = self.p + 2 * peak / arb.pi()
        self.raw = raw
        self.tail_cap = cap
        self.alpha = alpha
        self.transitions = []
        for t in (".03", ".12", ".4", "1"):
            delta = arb(t)
            logc = -(delta / 2).tanh().log()
            derivative_mass = 2 * delta.cosh() * logc / arb.pi()
            curvature_mass = 2 * delta.cosh() * (logc + 1 / delta.sinh()) / arb.pi()
            self.transitions.append((delta.exp(), derivative_mass.upper(), curvature_mass.upper()))
        self.cell_peaks = np.array(self.cell_peaks)
        self.starts = np.array([np.nextafter(float(a), -np.inf) for a, _, _ in self.rows])
        self.stops = np.array([np.nextafter(float(b), np.inf) for _, b, _ in self.rows])

    def range(self, lo, hi):
        # Floating search only proposes indices. Verify enclosure of the complete query.
        left = max(0, bisect.bisect_left(self.ends, float(lo)) - 1)
        right = min(len(self.rows), bisect.bisect_right(self.ends, float(hi)) + 2)
        if not (arb(self.rows[left][0]) <= lo and hi <= arb(self.rows[right - 1][1])):
            raise ValueError("incomplete query coverage")
        z = None
        for aa, bb, fields in self.rows[left:right]:
            a, b = arb(aa), arb(bb)
            if b < lo or a > hi:
                continue
            y = a.max(lo).union(b.min(hi))
            t = (2 * y - a - b) / (b - a)
            m, h = (p(t) + arb(0, e.upper()) for p, e in fields[1:])
            row = [self.b - m, m - h]
            z = row if z is None else [v.union(w) for v, w in zip(z, row, strict=True)]
        return z

    def cell(self, x0, x1, J):
        h = x1 - x0
        y0, y1 = x0.exp(), x1.exp()
        lam, b, p = self.rate, self.b, self.p
        W0 = 1 + x0.max(0)
        W1 = 1 + x1.max(0)
        # The bulk mesh includes q=0. W has a continuous corner there.
        if x0 < 0 < x1 or not h > 0:
            raise ValueError("split the logarithmic weight at q=0")
        L, R = arb(2) ** -30, arb(2) ** 55
        if y1 <= L:
            low = lam / 2 - 4 * self.raw * y1
            Jfactor = (lam * self.inner + 8 * self.raw * p) / low**2
            direct = (self.inner + 8 * self.raw * p / lam) / low
            return (2 * y1 * (direct + Jfactor)).upper(), (Jfactor * (y1 - y0)).upper()
        ylo = y0.max(L)
        yhi = y1.min(R)
        if ylo <= yhi:
            d, dq = self.range(ylo, yhi)
        else:
            d, dq = b, arb(0)
        if y0 < L:
            d = d.union(lam / 2 + arb(0, (4 * self.raw * y1).upper()))
            # ||H rho||_inf < 37 by Sobolev and the stored H1 bounds.
            dq = dq.union(arb(0, arb(37) + self.ucap))
        if y1 > R:
            d = d.union(b + arb(0, (3 * self.raw / y0.sqrt()).upper()))
            dq = dq.union(arb(0, arb(37) + self.ucap))
        if not d > 0:
            raise ArithmeticError("refine the target interval to resolve its drift")
        W = W0.union(W1)
        wq = 1 if x0 >= 0 else 0
        u = min(
            self.ucap.upper(), (self.inner * y1).upper(), (p + self.exterior / y0.sqrt()).upper()
        )
        dv = min(
            (2 * u).upper(),
            (self.peak * kernel_modulus(h)).upper(),
            (2 * self.exterior / y0.sqrt()).upper(),
        )
        eu = min(
            (2 * u).upper(),
            (self.peak * interpolation_kernel_error(h)).upper(),
            (2 * self.exterior / y0.sqrt()).upper(),
        )
        # On |s-q|>=delta the absolute integrals of k' and k'' are bounded
        # by the endpoint values of k and |k'|. The two tails are monotone
        # for k, and single-signed for k'', by their exponential series.
        translation = kernel_modulus(h)
        interpolation = interpolation_kernel_error(h)
        for exp_delta, der1, der2 in self.transitions:
            lo = np.nextafter(float((y0 / exp_delta).lower()), -np.inf)
            hi = np.nextafter(float((y1 * exp_delta).upper()), np.inf)
            j = np.searchsorted(self.stops, lo)
            k = np.searchsorted(self.starts, hi, side="right")
            local = self.ray_peak
            if k > j:
                local = max(local, arb(float(self.cell_peaks[j:k].max())))
            dv = min(dv, (local * translation + self.peak * h * der1).upper())
            eu = min(eu, (local * interpolation + self.peak * h**2 * der2 / 8).upper())
        ca = 1 / (W * d)
        cp = -(wq / W + dq / d) * ca
        ea = h * hull(cp) / 4
        einvweight = h**2 * wq / (4 * W0**3)
        # |(int J') - its interpolant| <= h osc(J')/4,
        # after subtracting the midpoint of the range of J'.
        c1 = lam / d**2
        c2 = (2 * d - lam) / d**2
        jprime = (abs(c1) * u + abs(c2) * p).upper()
        ej = h * (abs(c1) * dv + hull(c1) * u + hull(c2) * p) / 4
        # Product interpolation identity: I(fg)-If Ig=t(1-t)ΔfΔg.
        part_u = abs(ca) * eu + ea * u + min(hull(ca).upper(), (h * abs(cp)).upper()) * dv / 4
        part_p = p * (ea + 2 * einvweight / lam)
        part_j = ej / W0 + einvweight * (J + h * jprime) + h**2 * wq * jprime / (4 * W0**2)
        return (part_u + part_p + part_j).upper(), (h * jprime).upper()

    def omitted_source(self, mesh):
        """L1 row loss for the source cut and inner primitive anchor, before applying P."""
        L, R = (arb(float(mesh[i])).exp() for i in (0, -1))
        alpha, rate = self.alpha, self.rate
        left_peak = self.raw * L
        right_peak = self.tail_cap * R**-alpha * (1 + R.log())
        if not (alpha * (1 + R.log()) > 1 and R >= arb(2) ** 18):
            raise ArithmeticError("source tail must be decreasing")
        mass = (
            2
            / arb.pi()
            * (left_peak + self.tail_cap * R**-alpha * ((1 + R.log()) / alpha + 1 / alpha**2))
        )
        velocity = mass + 2 / arb.pi() * max(left_peak.upper(), right_peak.upper())
        # d>1/65 for the normalized center from the frozen positive drift.
        low0 = rate / 2 - 4 * self.raw * L
        if not low0 > 0:
            raise ArithmeticError("positive left drift required")
        # For the retained part and the omitted part taken together use
        # the full inner bound on J(q_L), then truncate the source in every
        # remaining term. The linear numerator and primitive allow signed inputs.
        inner = (rate * self.inner + 8 * self.raw * self.p) * L / low0**2
        direct = 65 * velocity + (2 / rate + 65) * mass
        primitive = (rate * 65**2 * velocity + (130 + rate * 65**2) * mass) * max(
            arb(1), (-L.log()).upper()
        )
        return max((inner + direct + primitive).upper(), (2 * mass / self.b**2).upper())

    def rays(self, mesh):
        lam, p = self.rate, self.p
        left_y = arb(float(mesh[0])).exp()
        R = arb(float(mesh[-1])).exp()
        low = lam / 2 - 4 * self.raw * left_y
        near = (
            2
            * left_y
            * (
                (self.inner + 8 * self.raw * p / lam) / low
                + (lam * self.inner + 8 * self.raw * p) / low**2
            )
        )
        b = self.b
        low = b - 3 * self.raw / R.sqrt()
        if not low > 1:
            raise ArithmeticError("exterior drift unresolved")
        # B(q)=N(q)/W(q) plus a primitive with limiting derivative 2p/b².
        # Interpolate using 1/W between the boundary and its limit. The
        # primitive error is bounded by its total variation after subtracting that slope.
        drift = 3 * self.raw
        free = self.exterior / low + 2 * p * drift / (b * low)
        integ = lam * self.exterior / low**2 + p * drift * (2 / low**2 + 4 * lam / low**3)
        far = (2 * free + 2 * integ) / (R.sqrt() * (1 + R.log()))
        carry = (
            left_y * (lam * self.inner + 8 * self.raw * p) / (lam / 2 - 4 * self.raw * left_y) ** 2
        )
        return near.upper(), far.upper(), carry.upper()


def verify(paths, tolerance):
    base = coarse_mesh()
    cap = arb(tolerance)
    bs = Bounds(paths)
    near, far, carry = bs.rays(base)
    bounds = []
    mesh = [float(base[0])]
    for a, b in zip(base[:-1], base[1:], strict=True):
        stack = [(float(a), float(b))]
        while stack:
            lo, hi = stack.pop()
            v, increment = (
                bs.cell(arb(lo), arb(hi), carry)
                if arb(hi) - arb(lo) <= arb(".5")
                else (cap + 1, arb(0))
            )
            if not v <= cap:
                mid = (lo + hi) / 2
                if not lo < mid < hi:
                    raise ArithmeticError("target refinement exhausted binary64 mesh")
                stack.extend([(mid, hi), (lo, mid)])
                continue
            mesh.append(hi)
            bounds.append(v)
            carry = (carry + increment).upper()
    return mesh, dict(
        fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        coarse_log_nodes=len(base),
        finite_output_intervals=len(bounds),
        finite_interpolation_upper=max(bounds),
        origin_interpolation_upper=near,
        infinity_interpolation_upper=far,
        weighted_moment_upper=bs.p,
        derivative_input_and_anchor_truncation_upper=bs.omitted_source(base),
        continuum_inverse_defect_verified=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--charts", nargs="+", type=Path, required=True)
    cli.add_argument("--tolerance", default=".04")
    cli.add_argument("--mesh", type=Path)
    args = cli.parse_args()
    with ctx.workprec(192):
        mesh, report = verify(args.charts, args.tolerance)
        if args.mesh:
            with args.mesh.open("wb") as fp:
                np.save(fp, np.asarray(mesh, dtype="<f8"))
        report["mesh_binary64_sha256"] = hashlib.sha256(
            np.asarray(mesh, dtype="<f8").tobytes()
        ).hexdigest()
        print(json.dumps(report, indent=2, default=lambda v: v.str(20)))
