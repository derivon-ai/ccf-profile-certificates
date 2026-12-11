# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Score or refit the fixed-rate, whole-line CCF vorticity candidate on CPU.

Run with --quadrature to check the nonlocal terms at a far-field point, or
--refit to repeat the nested fits. For reproducible fits set OPENBLAS_NUM_THREADS=1.
"""

import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np
from numpy.polynomial.polynomial import polyder, polyval

FIXTURE = Path(__file__).resolve().parents[1] / "docs/benchmarks/ccf_orientation_cpu.json"
MODE_COUNTS = (12, 22, 40, 64, 88, 112, 144, 180)


def drift(y, rate, velocity):
    """Keep cancellation in (1 + rate) y - U at wider intermediate precision."""
    y = np.asarray(y, dtype=np.longdouble)
    rate = np.longdouble(rate)
    return (y - np.asarray(velocity, dtype=np.longdouble)) + rate * y


def raw_residual(y, rate, omega, slope, hilbert, velocity):
    return (1 - np.asarray(hilbert, dtype=np.longdouble)) * omega + drift(y, rate, velocity) * slope


def basis(y, modes, power, scale):
    """Columns of Ω, Ω′, HΩ and U from the analytic complex potential."""
    t = 1 - 1j * y[:, None] / scale
    w = 2 / t - 1
    k = np.asarray(modes)[None, :]
    wk = w**k
    dt = -1j / scale
    dw = 2j / (scale * t**2)
    ddw = -4 / (scale**2 * t**3)
    potential = scale * t**power * wk
    first = scale * (power * t ** (power - 1) * dt * wk + t**power * k * wk / w * dw)
    second = scale * (
        power * (power - 1) * t ** (power - 2) * dt**2 * wk
        + 2 * power * t ** (power - 1) * dt * k * wk / w * dw
        + t**power * (k * (k - 1) * wk / w**2 * dw**2 + k * wk / w * ddw)
    )
    return -first.real, -second.real, -first.imag, -potential.imag


def design(y, count, fixture):
    alpha = 1 / (1 + fixture["lambda"])
    tails = [basis(y, [0], 1 - j * alpha, fixture["tail_scale"]) for j in fixture["tail_orders"]]
    core = basis(y, np.arange(count), 1 - alpha, fixture["core_scale"])
    return tuple(np.hstack(parts) for parts in zip(*tails, core, strict=True))


def profile(fixture, coefficients):
    alpha = 1 / (1 + fixture["lambda"])
    return potential_profile(
        coefficients,
        1 - alpha,
        1 - alpha * np.asarray(fixture["tail_orders"]),
        fixture["core_scale"],
        fixture["tail_scale"],
    )


def potential_profile(coefficients, p, powers, s, a):
    """Evaluate a complex potential and its first two derivatives by Horner's rule."""
    tails, core = np.split(coefficients, [len(powers)])
    dc, ddc = polyder(core), polyder(core, 2)

    def evaluate(y):
        t = 1 - 1j * y / s
        w = 2 / t - 1
        v, dv, ddv = polyval(w, core), polyval(w, dc), polyval(w, ddc)
        potential = s * t**p * v
        first = -1j * t ** (p - 1) * (p * v - 2 / t * dv)
        second = -(t ** (p - 2)) / s * (p * (p - 1) * v - 4 * (p - 1) / t * dv + 4 / t**2 * ddv)
        z = 1 - 1j * y / a
        for c, q in zip(tails, powers, strict=True):
            potential += a * c * z**q
            first -= 1j * c * q * z ** (q - 1)
            second -= c * q * (q - 1) / a * z ** (q - 2)
        return -first.real, -second.real, -first.imag, -potential.imag

    return evaluate


def score(fixture, coefficients):
    evaluate = profile(fixture, coefficients)
    # A shifted core grid and logarithmic wings extend beyond the fitting range.
    core = 0.00019 + (np.arange(36001) + 0.299) * 40 / 36002
    y = np.unique(
        np.r_[core, np.geomspace(1e-12, 0.005, 622), np.geomspace(39.99, 1e12 + 1.011, 22438)]
    )
    omega, slope, hilbert, velocity = evaluate(y)
    residual = raw_residual(y, fixture["lambda"], omega, slope, hilbert, velocity)
    report = {
        "core_modes": len(coefficients) - len(fixture["tail_orders"]),
        "validation_points": len(y),
        "omega_at_gauge": float(evaluate(fixture["gauge_y"])[0]),
        "hilbert_at_origin": float(evaluate(0.0)[2]),
    }
    for label, mask in (("core", y <= 40), ("far", y > 40)):
        absolute = np.abs(residual[mask])
        worst = np.argmax(absolute)
        report[f"{label}_max_abs"] = float(absolute[worst])
        report[f"{label}_y"] = float(y[mask][worst])
    return report


def fit_size(y, count, fixture, previous):
    from scipy.linalg import null_space
    from scipy.optimize import least_squares

    lam = fixture["lambda"]
    alpha = 1 / (1 + lam)
    omega, slope, hilbert, velocity = design(y, count, fixture)
    gauge = design(np.array([fixture["gauge_y"]]), count, fixture)[0][0]
    constraints = np.vstack([gauge, hilbert[0]])
    offset = np.linalg.lstsq(constraints, [fixture["gauge_value"], 1 + lam / 2], rcond=None)[0]
    free = null_space(constraints)
    if previous is None:
        z = y / 3
        shape = z / (1 + z**2) ** ((alpha + 1) / 2)
        target = -shape * (1 + lam / 2) * np.pi / 2 / np.trapezoid(shape[1:] / y[1:], y[1:])
        initial = np.linalg.lstsq(omega @ free, target - omega @ offset, rcond=None)[0]
    else:
        initial = free.T @ (np.pad(previous, (0, len(offset) - len(previous))) - offset)

    def residual(weights):
        c = offset + free @ weights
        return np.asarray(
            raw_residual(y, lam, omega @ c, slope @ c, hilbert @ c, velocity @ c), dtype=float
        )

    def jacobian(weights):
        c = offset + free @ weights
        return (
            (1 - hilbert @ c)[:, None] * omega
            - (omega @ c)[:, None] * hilbert
            - (slope @ c)[:, None] * velocity
            + np.asarray(drift(y, lam, velocity @ c), dtype=float)[:, None] * slope
        ) @ free

    fit = least_squares(
        residual, initial, jac=jacobian, max_nfev=400, ftol=1e-14, xtol=1e-14, gtol=1e-13
    )
    return offset + free @ fit.x


def refit(fixture):
    y = np.unique(np.r_[np.linspace(0, 16, 701), np.geomspace(16, 3e5, 250)])
    coefficients = None
    for count in MODE_COUNTS:
        coefficients = fit_size(y, count, fixture, coefficients)
        print(json.dumps(score(fixture, coefficients)), flush=True)


def quadrature(fixture, coefficients):
    """Check the odd whole-line principal-value and integrated logarithmic kernels."""
    import mpmath as mp

    x = 225.9973438569879
    evaluate = profile(fixture, coefficients)
    alpha = 1 / (1 + fixture["lambda"])
    s, a = fixture["core_scale"], fixture["tail_scale"]
    orders = fixture["tail_orders"]
    tails, core = np.split(coefficients, [len(orders)])

    def potential(y):
        t = 1 - 1j * y / s
        total = s * t ** (1 - alpha) * mp.polyval(core[::-1].tolist(), 2 / t - 1)
        for c, j in zip(tails, orders, strict=True):
            total += a * float(c) * (1 - 1j * y / a) ** (1 - j * alpha)
        return total

    with mp.workdps(55):
        omega, slope = (-float(mp.re(mp.diff(potential, mp.mpf(x), n))) for n in (1, 2))

    h, u = integrate_nonlocal(x, evaluate, omega, slope)
    expected = evaluate(x)
    return {
        "quadrature_y": x,
        "hilbert_difference": float(h - expected[2]),
        "velocity_difference": float(u - expected[3]),
        "quadrature_residual": float(raw_residual(x, fixture["lambda"], omega, slope, h, u)),
    }


def integrate_nonlocal(x, evaluate, omega, slope, *, breakpoints=()):
    """Compute HΩ and U for an odd profile, splitting at supplied joins and peaks."""
    from scipy.integrate import quad

    def integrate(integrand, knots):
        values = []
        for lo, hi in zip(knots[:-1], knots[1:], strict=True):
            result = quad(integrand, lo, hi, epsabs=2e-14, epsrel=2e-13, limit=200, full_output=1)
            if len(result) != 3:
                raise ArithmeticError(
                    f"CCF quadrature on [{lo}, {hi}] did not converge: {result[3]}"
                )
            values.append(result[0])
        return fsum(values)

    # The default knots include the known sharp second-branch region. Callers
    # with patches supply their joins and any additional narrow features.
    points = np.asarray([1.0, 3.8, 4.2, 10.0, 30.0, *breakpoints], dtype=float)
    if np.any(~np.isfinite(points) | (points <= 0)):
        raise ValueError("CCF quadrature breakpoints must be positive and finite")

    def knots_at(scale):
        locations = np.log(points) - np.log(scale)
        return np.unique(
            np.r_[-60, -8, -1, 0, 1, 8, 80, locations[(locations > -60) & (locations < 80)]]
        )

    if not np.isfinite(x):
        raise ValueError("CCF quadrature requires a finite evaluation point")
    if x == 0:
        # t = exp(q) in -2/π ∫₀∞ Ω(t)/t dt. Oddness fixes U(0) exactly.
        value = integrate(lambda q: float(evaluate(np.exp(q))[0]), knots_at(1))
        return -2 * value / np.pi, 0.0

    sign = 1 if x > 0 else -1
    x = abs(x)
    wide_x = np.longdouble(x)

    def hilbert_integrand(q):
        if q < 1e-10:
            return -(sign * omega + wide_x * slope)
        q = np.longdouble(q)
        # Pair t=x exp(±q) before dividing out the principal-value pole.
        v = np.exp(-q)
        left = v**2 * evaluate(wide_x * v)[0]
        right = evaluate(wide_x / v)[0]
        return (left - right) / -np.expm1(-2 * q)

    def velocity_integrand(q):
        t = wide_x * np.exp(np.longdouble(q))
        distance = abs(q)
        w = np.exp(-distance)
        if distance < 1:
            kernel = np.log(-np.expm1(-distance)) - np.log1p(w)
        else:
            kernel = np.log1p(-2 * w / (1 + w))
        return t * evaluate(t)[0] * kernel

    knots = knots_at(x)
    h = 2 * integrate(hilbert_integrand, np.unique(np.abs(knots))) / np.pi
    u = sign * integrate(velocity_integrand, knots) / np.pi
    return h, u


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit", action="store_true", help="repeat all eight fits and print their scores"
    )
    parser.add_argument(
        "--quadrature", action="store_true", help="independently check the saved candidate"
    )
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text())
    coefficients = np.asarray(fixture["coefficients"])
    print(json.dumps(score(fixture, coefficients)), flush=True)
    if args.quadrature:
        print(json.dumps(quadrature(fixture, coefficients)), flush=True)
    if args.refit:
        refit(fixture)


if __name__ == "__main__":
    main()
