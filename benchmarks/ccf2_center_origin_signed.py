# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Recover a signed origin primitive from the existing CCF2 interval Taylor model."""

import hashlib
import json

from ccf2_interval_proof import FIXTURE
from ccf2_origin_jet import origin_model
from flint import arb, arb_poly, ctx, fmpq


def signed_origin(model):
    # Reuse the existing proof of the denominator floors and combined
    # polynomial L1 plus Cauchy remainder. Each polynomial ends at degree N.
    radius, cut, degree, cells = fmpq(13, 64), fmpq(1, 8), 160, 128
    g, d, num, report = origin_model(model, degree=degree, radius=radius, cut=cut, cells=cells)
    with ctx.workprec(640):
        upper = report["log_flux_defect_L1_upper"]
        gl, dl = report["density_div_y_abs_lower"], report["drift_lower"]
        if not (g[0] < 0 and d[0] > 0 and gl > 0 and dl > 0):
            raise ArithmeticError("missing denominator sign")
        # The original origin-model proof bounds the L1 numerator by I+R:
        # I is its coefficient majorant after recentering on each cell; R is
        # its analytic Cauchy tail. Its published quotient upper is at least
        # (I+R)/(|g(0)|*d(0)), since its actual two floors are at most those.
        ratio = arb(cut / radius)
        half = ratio / (2 * cells)
        factored = arb_poly(num.coeffs()[2:])
        polynomial_bound = arb(0)
        for j in range(cells):
            center = (2 * j + 1) * half
            local = factored(arb_poly([center, half]))
            polynomial_bound += sum(abs(c) for c in local.coeffs()) * (2 * center * half)
        amplitude = -g[0] * d[0]
        remainder = (upper * amplitude - polynomial_bound).upper()
        if not remainder >= 0:
            raise ArithmeticError("inconsistent origin residual bounds")
        # Both g and d stay within their center-minus-floor excursion on the
        # real interval, by the definition of gl and dl in origin_model.
        abs_g = gl.union(-2 * g[0] - gl)
        all_d = dl.union(2 * d[0] - dl)
        reciprocal_delta = abs(1 / (abs_g * all_d) - 1 / amplitude).upper()
        signed_poly = sum(num[n] * ratio**n / n for n in range(2, degree + 1))
        error = (remainder / amplitude + upper * amplitude * reciprocal_delta).upper()
        value = -signed_poly / amplitude + arb(0, error)
        return dict(
            cut=str(cut),
            signed_endpoint_lower=value.lower().str(22),
            signed_endpoint_upper=value.upper().str(22),
            remainder_upper=remainder.str(22),
            total_signed_error_upper=error.str(22),
            weighted_primitive_upper=upper.str(22),
        )


if __name__ == "__main__":
    raw = FIXTURE.read_bytes()
    out = signed_origin(json.loads(raw)["profile"])
    out["fixture_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(out, indent=2))
