# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Origin-regular interval Taylor model for the normalized CCF2 log flux defect."""

from ccf2_interval_proof import analytic_blocks, blended_panels, potential_jet, rational
from ccf_proof_bounds import disk_fields
from flint import acb, arb, arb_poly, ctx, fmpq

RADIUS = fmpq(1, 32)
CUT = fmpq(1, 256)


def origin_model(model, degree=32, *, radius=None, cut=None, cells=1):
    """Use z=y/radius. Bound every 0<y<=cut with the entire Hilbert integral."""
    radius = RADIUS if radius is None else radius
    cut = CUT if cut is None else cut
    if degree < 2 or cells < 1:
        raise ValueError("expected at least the quadratic term and one integration cell")
    with ctx.workprec(640):
        panels = blended_panels(model)
        blocks = analytic_blocks(model)
        old_cap = ctx.cap
        try:
            ctx.cap = degree + 3
            jet = potential_jet(blocks, arb(0), step=arb(radius), terms=ctx.cap)
        finally:
            ctx.cap = old_cap
        m, half, piece = panels[0]
        end = m + half
        if not m == half or not 0 < cut < radius < end:
            raise ValueError("the origin disk must lie in the first polynomial panel")
        # p(t) = p_origin(t/end) on the symmetric real segment [-end,end].
        p_origin = piece(arb_poly([-1, 2]))
        ratio = arb(radius / end)
        powers = [ratio**j for j in range(degree + 2)]
        local = p_origin(arb_poly([0, ratio]))
        log = arb_poly([2 * powers[j] / j if j % 2 else 0 for j in range(degree + 1)])
        poly_part = local * log
        hilbert = [poly_part[n] for n in range(degree + 1)]
        for j, coeff in enumerate(p_origin.coeffs()):
            for n in range(min(j, degree + 1)):
                if (j - n) % 2:
                    hilbert[n] -= 2 * coeff * powers[n] / (j - n)
        max_local = sum(abs(c) for c in local.coeffs())
        max_slope = sum(j * abs(c) for j, c in enumerate(local.coeffs())) / arb(radius)
        max_h = max_local * 2 * ratio.atanh() + 2 * sum(
            j * abs(c) for j, c in enumerate(p_origin.coeffs())
        )
        for mid, half, piece in panels[1:]:
            a, b = arb((mid - half) / mid), arb((mid + half) / mid)
            log_width = (b / a).log()
            coeffs = piece(arb_poly([arb(-mid / half), arb(mid / half)])).coeffs()
            moments = {
                j: ((b**j - a**j) / j if j else log_width) for j in range(-degree, len(coeffs))
            }
            for n in range(0, degree + 1, 2):
                hilbert[n] -= (
                    2
                    * arb(radius / mid) ** n
                    * sum(c * moments[j - n] for j, c in enumerate(coeffs))
                )
            max_h += 2 * sum(abs(c) for c in piece.coeffs()) * log_width / (1 - ratio**2)
        max_h /= arb.pi()
        omega = arb_poly(
            [local[n] - (n + 1) * jet[n + 1].real / arb(radius) for n in range(degree + 2)]
        )
        h = arb_poly(
            [
                hilbert[n] / arb.pi() - (n + 1) * jet[n + 1].imag / arb(radius)
                for n in range(degree + 1)
            ]
        )
        ra = arb(rational(model["rate"]))
        scale = (1 + ra / 2) / h[0]
        g = arb_poly(
            [scale * omega[n + 1] / arb(radius) if n % 2 == 0 else 0 for n in range(degree + 1)]
        )
        h = arb_poly([scale * h[n] if n % 2 == 0 else 0 for n in range(degree + 1)])
        d = arb_poly([ra / 2, *[-h[n] / (n + 1) for n in range(1, degree + 1)]])
        op = arb_poly([(n + 1) * g[n] for n in range(degree + 1)])
        product = (1 - h) * g + d * op
        num = arb_poly([product[n] if n >= 2 and n % 2 == 0 else 0 for n in range(degree + 1)])
        for s, center, p, coeffs in blocks:
            _, first, second = disk_fields(
                [(s, p, [acb(c) for c in coeffs])], abs(arb(center)), arb(radius)
            )
            max_local += first
            max_h += first
            max_slope += second
        mg = scale * max_local / arb(radius)
        md = 1 + ra + scale * max_h
        mn = (1 + scale * max_h) * mg + md * scale * max_slope
        ratio = arb(cut / radius)

        def excursion(poly, majorant):
            return sum(
                abs(poly[n]) * ratio**n for n in range(1, degree + 1)
            ) + majorant * ratio ** (degree + 1) / (1 - ratio)

        gl = abs(g[0]) - excursion(g, mg)
        dl = d[0] - excursion(d, md)
        if not (gl > 0 and dl > 0):
            raise ArithmeticError("origin flux denominator enclosure failed")
        if cells == 1:
            polynomial_integral = sum(abs(num[n]) * ratio**n / n for n in range(2, degree + 1))
        else:
            # Factor out the exact quadratic zero, recenter at each cell, and
            # integrate the bound on |num/z^2| against z dz. This preserves
            # cancellation between powers on larger origin intervals.
            factored = arb_poly(num.coeffs()[2:])
            half = ratio / (2 * cells)
            polynomial_integral = arb(0)
            for j in range(cells):
                center = (2 * j + 1) * half
                local = factored(arb_poly([center, half]))
                polynomial_integral += sum(abs(c) for c in local.coeffs()) * (2 * center * half)
        remainder = mn * ratio ** (degree + 1) / ((degree + 1) * (1 - ratio))
        integral = (polynomial_integral + remainder) / (gl * dl)
        return (
            g,
            d,
            num,
            dict(
                degree=degree,
                radius=str(radius),
                cut=str(cut),
                integration_cells=cells,
                density_div_y_abs_lower=gl.lower(),
                drift_lower=dl.lower(),
                log_flux_defect_L1_upper=integral.upper(),
                normalization_scale=scale,
            ),
        )
