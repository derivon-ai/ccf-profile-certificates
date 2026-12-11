# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line drift, sign and finite spectral checks for the frozen CCF2 witnesses."""

import argparse
import hashlib
import json
from fractions import Fraction
from functools import cache
from pathlib import Path

from flint import acb, acb_poly, acb_series, arb, arb_mat, arb_poly, ctx, fmpq

FIXTURE = Path(__file__).resolve().parents[1] / "docs/benchmarks/ccf2_polished_modes.json"
TARGETS = ("1.73", "3.91", "4.25", "6.21", "12.13")


def rational(value):
    """Strings are exact decimals, JSON floats are exact binary64 inputs."""
    if isinstance(value, fmpq):
        return value
    r = Fraction(value)
    return fmpq(r.numerator, r.denominator)


def blended_panels(model):
    """Expand each active Chebyshev piece in the panel coordinate z in [-1,1]."""
    joins = [(rational(a), rational(b)) for a, b in model["joins"]]
    edges = sorted({fmpq(0), *(x for pair in joins for x in pair)})
    offset = 4 + model["base"]
    patches = []
    if (
        not joins
        or any(not 0 < a < b for a, b in joins)
        or any(not (a < c and b < d) for (a, b), (c, d) in zip(joins, joins[1:], strict=False))
    ):
        raise ValueError("expected ordered, positive patch transitions")
    if len(joins) != len(model["n"]) or any(n < 1 for n in model["n"]):
        raise ValueError("expected one transition per patch")
    for j, count in enumerate(model["n"]):
        c = [arb(rational(x)) for x in model["c"][offset : offset + count]]
        if j == 0:
            c = [v for ck in c for v in (arb(0), ck)]
        patches.append(c)
        offset += count
    if offset != len(model["c"]):
        raise ValueError("incorrect coefficient count")
    switch = arb_poly([0, 0, 0, 0, 0, 126, -420, 540, -315, 70])
    panels = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mid, half = (a + b) / 2, (b - a) / 2
        x = arb_poly([arb(mid), arb(half)])
        piece = arb_poly([])
        previous = arb_poly([1])
        for j, (start, end) in enumerate(joins):
            if b <= start:
                current = arb_poly([])
            elif a >= end:
                current = arb_poly([1])
            else:
                current = switch((x - arb(start)) * arb(1 / (end - start)))
            left = joins[j - 1][0] if j else fmpq(0)
            if a >= left and b <= end:
                arg = (2 * x - arb(end + left)) * arb(1 / (end - left)) if j else x * arb(1 / end)
                # Clenshaw for a Chebyshev series with full constant coefficient.
                v1 = v2 = arb_poly([])
                for ck in patches[j][:0:-1]:
                    v1, v2 = ck + 2 * arg * v1 - v2, v1
                piece += (previous - current) * (patches[j][0] + arg * v1 - v2)
            previous = current
        panels.append((mid, half, piece))
    return panels


def analytic_blocks(model):
    """Each term is s*(1-i*(y-c)/s)^p times a polynomial in 2/t-1."""
    rate = arb(rational(model["rate"]))
    alpha = 1 / (1 + rate)
    c = [arb(rational(x)) for x in model["c"][: model["base"] + 4]]
    blocks = [(arb(2.8), 0, 1 - alpha, c[4:])]
    blocks.extend((arb(10), 0, 1 - (2 + k) * alpha, [ck]) for k, ck in enumerate(c[:4]))
    correction = model["analytic_correction"]
    for scale, power, coeff in correction["powers"]:
        blocks.append((arb(rational(scale)), 0, arb(rational(power)), [arb(rational(coeff))]))
    for pole in correction["poles"]:
        center, scale = (arb(rational(pole[k])) for k in ("center", "scale"))
        re = [arb(rational(v)) for v in pole["real"]]
        im = [arb(rational(v)) for v in pole["imag"]] if center != 0 else [0] * len(re)
        for sign in (1, -1) if center != 0 else (1,):
            ck = [acb(r, sign * i) / k for k, (r, i) in enumerate(zip(re, im, strict=True), 1)]
            blocks.append((scale, sign * center, 0, [0, *ck]))
    return blocks


def potential_jet(blocks, y, *, step=1, terms=3):
    if ctx.cap < terms:
        raise ValueError("Taylor context is shorter than the requested potential jet")
    result = acb_series([], prec=terms)
    for scale, center, power, coefficients in blocks:
        t = acb_series([acb(1, -(y - center) / scale), acb(0, -step / scale)], prec=terms)
        w = 2 / t - 1
        poly = acb_series([], prec=terms)
        for coeff in reversed(coefficients):
            poly = w * poly + coeff
        result += scale * (t**power) * poly
    return result


def panel_kernels(q, half, coeff):
    """Cauchy principal value and log integral in z, with physical-distance logs."""
    # At common endpoints discard the same log(epsilon) in physical coordinates.
    # Continuity cancels these finite-part corrections, including the odd origin.
    left = abs((q + 1) * half)
    right = abs((q - 1) * half)
    log_l = arb(left).log() if left else arb(0)
    log_r = arb(right).log() if right else arb(0)
    moment = log_l - log_r
    pv = log_integral = arb(0)
    for k, ck in enumerate(coeff):
        pv += ck * moment
        n = k + 1
        moment = arb(q) * moment - (arb(2) / n if k % 2 == 0 else 0)
        log_integral += ck * (log_r - (-1) ** n * log_l + moment) / n
    return pv, arb(half) * log_integral


def frozen_fields(panels, blocks, at_zero, target):
    """Density, derivative, Hilbert transform, velocity, integrated density."""
    y = rational(target)
    if y < 0:
        raise ValueError("use odd reflection for negative targets")
    jet = potential_jet(blocks, arb(y))
    omega, slope = -jet[1].real, -2 * jet[2].real
    hilbert, velocity = -jet[1].imag, -jet[0].imag
    area = at_zero - jet[0].real
    pv = log_int = arb(0)
    for mid, half, poly in panels:
        a, b = mid - half, mid + half
        if a <= y < b:
            z = arb((y - mid) / half)
            omega += poly(z)
            slope += poly.derivative()(z) / arb(half)
        if a < y:
            upper = arb((min(b, y) - mid) / half)
            primitive = poly.integral()
            area += arb(half) * (primitive(upper) - primitive(-1))
        coeff = poly.coeffs()
        for sign in (1, -1):
            h, u = panel_kernels((sign * y - mid) / half, half, coeff)
            pv += h
            log_int += sign * u
    return omega, slope, hilbert + pv / arb.pi(), velocity + log_int / arb.pi(), area


def sobolev_norms(panels, blocks):
    """Whole-line L² upper bounds for the real density and its derivative."""
    totals = []
    for order in (0, 1):
        square = arb(0)
        for _, half, poly in panels:
            v = poly.derivative() if order else poly
            primitive = (v * v).integral()
            square += 2 * (primitive(1) - primitive(-1)) * arb(half) ** (1 - 2 * order)
        totals.append(square.sqrt())
    w1 = acb_poly([1, 1])
    for scale, _, power, coefficients in blocks:
        poly = acb_poly(coefficients)
        a = power * poly - w1 * poly.derivative()
        b = (power - 1) * a - w1 * a.derivative()
        if not power < arb("0.5"):
            raise ValueError("need an L² algebraic tail")
        totals[1] += (arb.pi() / scale * sum(abs(v) ** 2 for v in b.coeffs())).sqrt()
        if power <= 0:
            totals[0] += (arb.pi() * scale * sum(abs(v) ** 2 for v in a.coeffs())).sqrt()
        else:
            # A=A(-1)+(1+w)C. The second term cancels the singular weight at w=-1.
            quot, v = [], acb(0)
            for ak in a.coeffs()[:0:-1]:
                v = ak - v
                quot.append(v)
            totals[0] += abs(a(-1)) * (scale * (2 + 2 / (1 - 2 * power))).sqrt()
            totals[0] += 2 * (arb.pi() * scale * sum(abs(v) ** 2 for v in quot)).sqrt()
    return [v.upper() for v in totals]


def certify_density(panels, blocks, *, regions=None):
    """Sign on finite panels and an algebraic two-sided envelope beyond them."""
    with ctx.workprec(256):
        alpha = 1 - blocks[0][2]
        w1 = acb_poly([1, 1])
        rows = []
        for scale, center, power, coefficients in blocks:
            p = acb_poly(coefficients)
            a = power * p - w1 * p.derivative()
            b = (power - 1) * a - w1 * a.derivative()
            curvature = (power - 2) * b - w1 * b.derivative()
            rows.append((scale, center, power, a, b, sum(abs(v) for v in curvature.coeffs())))
        start = fmpq(2**18)
        inv = arb(0).union(arb(1 / start))
        tail = arb(0)
        for j, (scale, center, power, a, _, _) in enumerate(rows):
            # t=(-iy/s)*(1+(is-c)/y). The first block has 1-p=alpha identically.
            if not abs(center) < start or not scale > 0:
                raise ValueError("exterior must lie past all pole centers")
            exponent = 1 - power - alpha
            if j and not exponent > 0:
                raise ArithmeticError("unresolved leading exponent")
            weight = arb(0).union(arb(1 / start) ** exponent) if j else arb(1)
            scaled = 1 + acb(-center, scale) * inv
            w = -1 + acb(0, 2 * scale) * inv / scaled
            phase = acb(0, arb.pi() * (1 - power) / 2).exp()
            tail -= weight * scale ** (1 - power) * (phase * scaled ** (power - 1) * a(w)).imag
        if not -2 < tail < -arb("0.5"):
            raise ArithmeticError(f"unresolved far density sign: {tail}")

        def analytic_range(y, radius, at_origin):
            value = slope = curvature = arb(0)
            for scale, center, power, a, b, bound in rows:
                t = acb(1, -(y - center) / scale)
                w = 2 / t - 1
                factor = t ** (power - 1)
                value -= (factor * a(w)).imag
                slope += (factor * b(w) / t).real / scale
                distance = max(arb(0), (abs(y - center) - radius).lower())
                curvature += bound / scale**2 * (1 + (distance / scale) ** 2) ** ((power - 3) / 2)
            if at_origin:
                return slope + arb(0, curvature * radius)
            return value + arb(0, radius * (abs(slope) + curvature * radius / 2))

        end = panels[-1][0] + panels[-1][1]
        if end > start:
            raise ValueError("exterior overlaps compact support")
        all_panels = [*panels, ((end + start) / 2, (start - end) / 2, arb_poly([]))]
        accepted = 0
        for mid, half, density in all_panels:
            stack = [(mid - half, mid + half)]
            while stack:
                a, b = stack.pop()
                center, radius = (a + b) / 2, (b - a) / 2
                local = arb_poly([arb((center - mid) / half), arb(radius / half)])
                poly = density.derivative() * arb(1 / half) if not a else density
                coefficients = poly(local)
                patch = coefficients[0] + arb(0, sum(abs(c) for c in coefficients.coeffs()[1:]))
                value = patch + analytic_range(arb(center), arb(radius), not a)
                if value < 0:
                    accepted += 1
                    if regions is not None:
                        # The origin cell encloses the slope, all other cells the density.
                        normalized = (
                            abs(value) * max(arb(1), arb(b) ** arb("1.5"))
                            if not a
                            else abs(value) / min(arb(a), 1 / arb(b).sqrt())
                        )
                        regions.append((a, b, normalized.upper()))
                elif radius < fmpq(1, 2**40):
                    raise ArithmeticError(f"unresolved density sign at {center}")
                else:
                    stack.extend(((a, center), (center, b)))
        if regions is not None:
            regions.append((start, None, (abs(tail) * arb(start) ** (arb("0.5") - alpha)).upper()))
        return dict(
            negative_on_positive_half_line=True,
            finite_cells=accepted,
            tail_start=str(start),
            scaled_tail_range=tail,
        )


def certify_drift(panels, blocks, h0, rate, *, regions=None):
    """Prove D(y)/y>floor on (0,infinity) using the H¹ isometry of H."""
    floor = fmpq(1, 64)
    norm, slope_norm = sobolev_norms(panels, blocks)
    left, right = fmpq(1), fmpq(1)
    threshold = 1 + rate - arb(floor)
    if not (threshold > 0 and h0 < threshold and norm.is_finite() and slope_norm.is_finite()):
        raise ArithmeticError("insufficient drift margin at an end")
    while not h0 + slope_norm * arb(left).sqrt() < threshold:
        left /= 2
    while not norm / arb(right).sqrt() < threshold:
        right *= 2
    if regions is not None:
        regions.append((fmpq(0), left, (1 + rate - h0 - slope_norm * arb(left).sqrt()).lower()))
        regions.append((right, None, (1 + rate - norm / arb(right).sqrt()).lower()))

    @cache
    def margin(y):
        fields = frozen_fields(panels, blocks, arb(0), y)
        return (threshold * arb(y) - fields[3]).lower()

    stack = []
    a = left
    while a < right:
        stack.append((a, 2 * a))
        a *= 2
    accepted = 0
    while stack:
        a, b = stack.pop()
        m = min(margin(a), margin(b))
        if not m > 0:
            raise ArithmeticError(
                "requested drift floor fails or the point precision is insufficient"
            )
        error = slope_norm * arb(b - a) ** arb("1.5") / (4 * arb(3).sqrt())
        accurate_floor = arb(floor) + min(margin(a) / arb(a), margin(b) / arb(b))
        piece_lower = max(
            (accurate_floor - error / arb(a)).lower(), (arb(floor) + (m - error) / arb(b)).lower()
        )
        if m > error and (regions is None or piece_lower > accurate_floor / 2):
            accepted += 1
            if regions is not None:
                regions.append((a, b, piece_lower))
        else:
            mid = (a + b) / 2
            stack.extend(((a, mid), (mid, b)))
    return dict(
        strict_floor=str(floor),
        density_l2_upper=norm,
        derivative_l2_upper=slope_norm,
        origin_cut=str(left),
        infinity_cut=str(right),
        interpolation_cells=accepted,
    )


def certificate(bundle, bits):
    with ctx.workprec(bits):
        models = [bundle["profile"], *bundle["modes"]]
        if len(models) != 3:
            raise ValueError("expected two mode witnesses")
        values = []
        drift_certificate = density_certificate = None
        for model in models:
            panels, blocks = blended_panels(model), analytic_blocks(model)
            origin = potential_jet(blocks, arb(0))[0].real
            values.append([frozen_fields(panels, blocks, origin, y) for y in ("0", *TARGETS)])
            if len(values) == 1:
                density_certificate = certify_density(panels, blocks)
                drift_certificate = certify_drift(
                    panels, blocks, values[0][0][2], arb(rational(model["rate"]))
                )
        rate = arb(rational(models[0]["rate"]))
        growth = [arb(rational(m["growth"])) for m in models[1:]]
        h0 = values[0][0][2]
        origin_rate = 2 * h0 - 2
        sigma = arb(fmpq(11, 20))
        transport_limits = [h0 - 1 - 2 * (1 + rate - h0), -1 + sigma * (1 + rate)]
        if not all(v < -arb("0.18") for v in transport_limits):
            raise ArithmeticError("unresolved decay of the weighted transport at an end")
        rows, actions, flux = [], [], []
        for idx, target in enumerate(TARGETS, 1):
            y = arb(rational(target))
            omega, slope, h, velocity, area = values[0][idx]
            inferred = (velocity - y) * omega / (y * omega - area)
            drift = (1 + rate) * y - velocity
            inferred_drift = (1 + inferred) * y - velocity
            mode_rates, defects, row = [], [], [y * slope, omega + (1 + rate) * y * slope]
            for fields, mu in zip(values[1:], growth, strict=True):
                f, df, hf, v, integral = fields[idx]
                mode_rates.append(inferred + (omega * v - inferred_drift * f) / integral)
                defects.append((h - 1 - mu) * f - drift * df + omega * hf + slope * v)
                row.append(f)
            rows.append(row)
            actions.append([e + mu * f for e, mu, f in zip(defects, growth, row[2:], strict=True)])
            flux.append(
                dict(
                    y=target,
                    lambda_flux=inferred,
                    mu_flux=mode_rates,
                    drift_over_y=drift / y,
                    profile_defect=(1 - h) * omega + drift * slope,
                    mode_defects=defects,
                )
            )
        evaluation = arb_mat(rows[:4])
        det = evaluation.det()
        if det.contains(0):
            raise ArithmeticError("unresolved independence modulo the symmetry directions")
        coordinates = evaluation.solve(arb_mat(actions[:4]))
        a, b = coordinates[2, 0], coordinates[2, 1]
        c, d = coordinates[3, 0], coordinates[3, 1]
        discriminant = (a - d) ** 2 + 4 * b * c
        if not discriminant > 0:
            raise ArithmeticError("could not isolate two real collocation eigenvalues")
        roots = [(a + d + sign * discriminant.sqrt()) / 2 for sign in (-1, 1)]
        if not 0 < roots[0] < roots[1]:
            raise ArithmeticError("could not separate positive collocation eigenvalues")
        # A componentwise perturbation < 1/(4||E^-1||_infty) preserves rank.
        inv = evaluation.inv()
        rank_radius = 1 / (4 * max(sum(abs(inv[i, j]) for j in range(4)) for i in range(4)))

        # These rational bounds are independently checked at every replay.
        def require(ok, label):
            if not ok:
                raise ArithmeticError(f"inconclusive enclosure: {label}")

        require(abs(origin_rate - rate) < arb("1e-13"), "origin rate")
        require(abs(values[0][0][1]) > arb("0.01"), "nonzero slope")
        require(0 < flux[2]["drift_over_y"] < arb("0.1"), "CCF2 drift at 4.25")
        require(rank_radius > arb("0.0029"), "rank perturbation margin")
        require(
            not flux[0]["lambda_flux"].overlaps(flux[3]["lambda_flux"]),
            "resolved frozen flux discrepancy",
        )
        for point in flux:
            require(abs(point["lambda_flux"] - rate) < arb("1e-12"), "profile flux")
            require(abs(point["profile_defect"]) < arb("1e-13"), "frozen profile defect")
            for val, mu in zip(point["mu_flux"], growth, strict=True):
                require(abs(val - mu) < arb("1e-11"), "mode flux")
            for val in point["mode_defects"]:
                require(abs(val) < arb("1e-11"), "frozen mode defect")
        return dict(
            scope="Frozen profile, whole-line sign and drift, pointwise flux, and a two-dimensional collocation spectrum. Continuum rates and count open.",
            bits=bits,
            whole_line_frozen_drift=drift_certificate,
            whole_line_frozen_density=density_certificate,
            frozen_transport_end_limits=transport_limits,
            origin_lambda=origin_rate,
            origin_slope=values[0][0][1],
            determinant_first_four_targets=det,
            rank_perturbation_radius_lower=rank_radius.lower(),
            collocation_eigenvalues=roots,
            points=flux,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=1536)
    args = parser.parse_args()
    raw = FIXTURE.read_bytes()
    record = certificate(json.loads(raw), args.bits)
    record["fixture_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(record, default=lambda ball: ball.str(22), indent=2))


if __name__ == "__main__":
    main()
