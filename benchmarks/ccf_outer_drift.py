# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
r"""Enclose the log derivative of the exact CCF drift relative to the rational trial.

With q=log(y), b=min(y,1/sqrt(y)), E=Omega-Omega_c and V=U/y, the smooth
log kernel for V and singular kernel for H have the same nondecaying step.
Their difference d_q=V-H Omega therefore obeys the weighted Dini estimate
below. Use the exact stationary equation to eliminate its unknown Lipschitz
constant, with a verified weighted stationary residual for the trial.

Specifically, write psi(z)=exp(z)*log(coth(abs(z)/2))-2*1_{z>0}.
The drift difference times pi equals minus convolution with the nonnegative
psi plus the integral of 2*(E(q+t)-E(q-t))/expm1(2*t) for t>0. The
weighted psi masses on z>0 and z<0 are 1 and pi-2*log(2), respectively.
For the first, expand log(coth(t/2))=2*sum exp(-(2n+1)t)/(2n+1),
giving a telescoping series. On the negative side the resulting sum equals
the integral of 8u/((1+u)*(1+u^2)) on [0,1]. Finiteness of the unknown
weighted derivative bound follows first from the bounded exact Hilbert
transform (docs/ccf-high-frequency.md), stationarity, positive drift and
bounded rational derivatives. The Dini estimate then closes a scalar
linear inequality without using the size of that preliminary bound.
"""

import argparse
import hashlib
import json

from ccf_normalized_defect import (
    DEGREE,
    _aligned_tail_constants,
    cell_fields,
    series_majorant,
    series_range,
)
from ccf_picard_inverse import (
    disk_fields,
    exterior_amplitude,
    normalized_inverse_center,
    tail_fields,
    whole_line_bounds,
)
from ccf_schur_profile import FIXTURE
from flint import arb, ctx


def trial_bounds(data, panels=16):
    """Normalized and spatially gauged center, including both infinite ends."""
    if panels < 4:
        raise ValueError("require at least four cells per dyadic octave")
    blocks, alpha, moment = normalized_inverse_center(data)
    dilation = 2 * moment - 1
    first_y, last_y = arb(2) ** -6, arb(2) ** 32
    old_cap = ctx.cap
    try:
        ctx.cap = max(ctx.cap, DEGREE + 2)
        jets, caps = cell_fields(blocks, dilation, arb(0), first_y)
        # Omega and the flux residual vanish at zero by oddness.
        density = series_majorant(jets[0], caps[0], 1) / first_y
        residual = series_majorant(jets[4], caps[4], 1) / first_y
        hilbert = abs(series_range(jets[2], caps[2]) - 1)
        for j in range(-6, 32):
            start = arb(2) ** j
            half = start / (2 * panels)
            for k in range(panels):
                center = start + (2 * k + 1) * half
                weight = min((center - half).lower(), (1 / (center + half).sqrt()).lower())
                jets, caps = cell_fields(blocks, dilation, center, half)
                density = max(
                    density.upper(), (series_majorant(jets[0], caps[0], 0) / weight).upper()
                )
                residual = max(
                    residual.upper(), (series_majorant(jets[4], caps[4], 0) / weight).upper()
                )
                hilbert = max(hilbert.upper(), abs(series_range(jets[2], caps[2]) - 1).upper())
        # In this exact family the leading exponent is alpha=1/(1+lambda)
        # and all secondary powers decay at rate at least 2 alpha.
        if not alpha > arb(".5"):
            raise ValueError("weighted residual requires alpha>1/2")
        _, _, tail_residual = _aligned_tail_constants(blocks, last_y, dilation, alpha)
        residual = max(residual.upper(), (tail_residual * last_y.sqrt()).upper())
        density = max(
            density.upper(), (exterior_amplitude(blocks, arb(1), last_y) * last_y.sqrt()).upper()
        )
        hilbert = max(
            hilbert.upper(), (1 + tail_fields(blocks, last_y, dilation, arb(1))[1]).upper()
        )
    finally:
        ctx.cap = old_cap
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    floor = whole_line_bounds(blocks, arb(1), moment, alpha, first, second)[0]
    return {
        "weighted_residual": residual,
        "weighted_density": density,
        "hilbert_minus_one": hilbert,
        "drift_lower": floor.lower(),
    }


def dini_bound(epsilon, source_slope, feedback):
    r"""If ||E_q/b||<=source_slope+feedback*D, return D=||(V_E-HE)/b|| upper.

    For positive shifts t, b(q+t)/b(q)<=exp(t), b(q-t)/b(q)<=exp(t/2).
    The absolute regular kernel has weighted mass 1+pi-2 log 2. On the
    singular part k(t)=2/(exp(2t)-1) use the derivative for t<a, and the
    amplitude for t>=a: their respective costs before division by pi
    are <=2*(source_slope+feedback*D)*expm1(a) and <=2*eps*log(coth(a/2)).
    """
    if not (epsilon > 0 and source_slope > 0 and feedback >= 0):
        raise ValueError("require positive density tolerance and slope, and nonnegative feedback")
    # Limit the split to ensure a positive denominator for the feedback.
    a = min(
        arb(".5"), (epsilon / source_slope).upper(), (arb(1) / (1 + 2 * feedback)).log1p().lower()
    )
    delta = a.expm1()
    denominator = arb.pi() - 2 * feedback * delta
    if not denominator > 0:
        raise ArithmeticError("singular-kernel feedback unresolved")
    regular = 1 + arb.pi() - 2 * arb(2).log()
    answer = (
        regular * epsilon + 2 * source_slope * delta - 2 * epsilon * (a / 2).tanh().log()
    ) / denominator
    return answer.upper(), a


def certify(data, epsilon, drift_error, rate_error, panels=16):
    """Use the certified errors in Omega/b, d and lambda at the stationary profile."""
    if not (epsilon > 0 and drift_error >= 0 and rate_error >= 0):
        raise ValueError("invalid profile error enclosure")
    ref = trial_bounds(data, panels)
    dc = ref["drift_lower"]
    d = (dc - drift_error).lower()
    if not d > 0:
        raise ArithmeticError("drift sign is unresolved")
    density = ref["weighted_density"] + epsilon
    h = ref["hilbert_minus_one"]
    # From Omega_q=Omega*(H Omega-1)/d and the corresponding identity
    # with residual for the trial, using |H E|<=|V_E|+D*b and |V_E|<=ed+el.
    source = (
        epsilon * h
        + density * (drift_error + rate_error)
        + ref["weighted_density"] * h * drift_error / dc
    ) / d + ref["weighted_residual"] / dc
    feedback = density / d
    bound, split = dini_bound(epsilon, source, feedback)
    return {
        **ref,
        "exact_drift_lower": d,
        "split_log_width": split,
        "weighted_drift_slope_error": bound,
        "weighted_density_slope_error": (source + feedback * bound).upper(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, default=16)
    args = parser.parse_args()
    ctx.prec = 160
    raw = FIXTURE.read_bytes()
    document = json.loads(FIXTURE.with_name("ccf_whole_line_cpu.json").read_text())
    if hashlib.sha256(raw).hexdigest() != document["profile_fixture_sha256"]:
        raise ValueError("profile fixture does not match the stationary enclosure")
    errors = document["profile"]
    result = certify(
        json.loads(raw),
        *(
            arb(errors[k]).upper()
            for k in ("density_weighted_error_upper", "drift_error_upper", "rate_error_upper")
        ),
        args.panels,
    )
    for k, v in result.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
