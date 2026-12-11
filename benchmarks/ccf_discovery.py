# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Fit the CCF rate from a generic seed and compute its odd linearized modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ccf_orientation import (
    MODE_COUNTS,
    basis,
    design,
    drift,
    integrate_nonlocal,
    potential_profile,
    profile,
    raw_residual,
    score,
)
from scipy.optimize import least_squares, minimize_scalar


def collocation_grid():
    return np.unique(np.r_[np.linspace(0, 16, 701), np.geomspace(16, 3e5, 250)])


def fit_profile(initial_rate):
    """Follow the negative-gauge branch without reading the published rate or profile."""
    settings = {
        "core_scale": 3.0,
        "tail_scale": 12.0,
        "tail_orders": [2, 3, 4, 5],
        "gauge_y": 0.5,
        "gauge_value": -0.05,
    }
    y = collocation_grid()
    samples = np.r_[y, settings["gauge_y"]]
    fit = None

    for count in MODE_COUNTS:

        def operators(rate, count=count):
            return design(samples, count, {**settings, "lambda": rate})

        def residual(coefficients, rate, matrices):
            omega, slope, hilbert, velocity = (matrix @ coefficients for matrix in matrices)
            return np.r_[
                np.asarray(
                    raw_residual(y, rate, omega[:-1], slope[:-1], hilbert[:-1], velocity[:-1]),
                    dtype=float,
                ),
                10 * (omega[-1] - settings["gauge_value"]),
                10 * (hilbert[0] - 1 - rate / 2),
            ]

        def objective(parameters):
            rate = parameters[-1]
            return residual(parameters[:-1], rate, operators(rate))

        def jacobian(parameters):
            coefficients, rate = parameters[:-1], parameters[-1]
            omega, slope, hilbert, velocity = operators(rate)
            o, b, h, u = (matrix @ coefficients for matrix in (omega, slope, hilbert, velocity))
            transport = np.asarray(drift(y, rate, u[:-1]), dtype=float)
            matrix = (
                (1 - h[:-1, None]) * omega[:-1]
                - o[:-1, None] * hilbert[:-1]
                - b[:-1, None] * velocity[:-1]
                + transport[:, None] * slope[:-1]
            )
            # The rate also changes the decay powers. Only this column uses a
            # centered derivative; the residual and coefficient columns are analytic.
            upper, lower = rate + 2e-6, rate - 2e-6
            dr = (
                residual(coefficients, upper, operators(upper))
                - residual(coefficients, lower, operators(lower))
            ) / (upper - lower)
            return np.column_stack((np.vstack((matrix, 10 * omega[-1], 10 * hilbert[0])), dr))

        columns = count + len(settings["tail_orders"])
        if fit is None:
            z = y / settings["core_scale"]
            decay = 1 / (1 + initial_rate)
            seed = z / (1 + z**2) ** ((1 + decay) / 2)
            h0 = 1 + initial_rate / 2
            seed *= -np.pi / 2 * h0 / np.trapezoid(seed[1:] / y[1:], y[1:])
            omega, _, hilbert, _ = operators(initial_rate)
            seed_matrix = np.vstack((omega[:-1], 10 * omega[-1], 10 * hilbert[0]))
            target = np.r_[seed, 10 * settings["gauge_value"], 10 * h0]
            coefficients = np.linalg.lstsq(seed_matrix, target, rcond=None)[0]
            initial = np.r_[coefficients, initial_rate]
        else:
            initial = np.r_[np.pad(fit[:-1], (0, columns - len(fit) + 1)), fit[-1]]
        result = least_squares(
            objective,
            initial,
            jac=jacobian,
            x_scale="jac",
            bounds=(np.r_[np.full(columns, -np.inf), 0.3], np.r_[np.full(columns, np.inf), 0.95]),
            max_nfev=150,
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-12,
        )
        fit = result.x
        fitted = {**settings, "lambda": float(fit[-1])}
        print(
            json.dumps(
                {
                    "initial_lambda": initial_rate,
                    "lambda": fitted["lambda"],
                    **score(fitted, fit[:-1]),
                }
            ),
            flush=True,
        )
    return fitted, fit[:-1]


def tail_powers(rate, growth):
    alpha = 1 / (1 + rate)
    decay = (1 + growth) * alpha
    # The homogeneous decay scatters against the background tail. A constant
    # part of the perturbation velocity also drives a tail proportional to Ω′.
    return 1 - decay, 1 - np.r_[decay + np.arange(1, 5) * alpha, 1 + np.arange(1, 5) * alpha]


def linearized_residual(y, base, perturbation, rate, growth):
    omega, slope, hilbert, velocity = base
    f, f_y, hf, vf = perturbation
    return (
        (np.asarray(hilbert, dtype=np.longdouble) - 1 - growth) * f
        - drift(y, rate, velocity) * f_y
        + np.asarray(omega, dtype=np.longdouble) * hf
        + np.asarray(slope, dtype=np.longdouble) * vf
    )


def _fit_normalized_mode(values, residual):
    """Minimize residual RMS at unit sampled eigenfunction RMS."""
    _, singular, vectors = np.linalg.svd(values, full_matrices=False)
    keep = singular > 5e-14 * singular[0]
    if not np.any(keep):
        raise ValueError("the mode basis vanishes on the fitting grid")
    normalize = vectors[keep].T / singular[keep]
    _, _, vectors = np.linalg.svd(residual @ normalize, full_matrices=False)
    coefficients = normalize @ vectors[-1]
    samples = values @ coefficients
    peak = samples[np.argmax(np.abs(samples))]
    coefficients *= np.copysign(np.sqrt(len(samples)), peak)
    return np.linalg.norm(residual @ coefficients) / np.sqrt(len(samples)), coefficients


def _mode_minima(fit_at, interval, scan_points):
    lo, hi = interval
    if not lo < hi or (scan_points != 0 and scan_points < 3):
        raise ValueError("the rate interval must increase and a scan needs at least three points")
    if scan_points:
        candidates = np.linspace(lo, hi, scan_points)
        losses = np.array([fit_at(growth)[0] for growth in candidates])
        minima = (
            np.flatnonzero(
                (losses[1:-1] <= losses[:-2])
                & (losses[1:-1] <= losses[2:])
                & ((losses[1:-1] < losses[:-2]) | (losses[1:-1] < losses[2:]))
            )
            + 1
        )
        intervals = [(candidates[i - 1], candidates[i + 1]) for i in minima]
    else:
        intervals = [interval]

    trials = []
    for lower, upper in intervals:
        center = lower + (upper - lower) / 2
        # SciPy's stopping threshold depends on the magnitude of the argument.
        # Center it within the bracket to preserve digits in the growth rate.
        trial = minimize_scalar(
            lambda offset, center=center: fit_at(center + offset)[0],
            bounds=(lower - center, upper - center),
            method="bounded",
            options={"xatol": 1e-13},
        )
        if not trial.success:
            raise RuntimeError(f"the mode search failed: {trial.message}")
        trial.x += center
        if trials and abs(trials[-1].x - trial.x) < 1e-11 * max(1, abs(trial.x)):
            trials[-1] = min(trials[-1], trial, key=lambda candidate: candidate.fun)
        else:
            trials.append(trial)
    return [float(trial.x) for trial in trials]


def find_modes(fitted, coefficients, count, scale, interval=(0.08, 0.92), *, scan_points=85):
    """Return every resolved real residual minimum in the requested interval."""
    rate = fitted["lambda"]
    tail_scale = fitted["tail_scale"]
    evaluate = profile(fitted, coefficients)
    grid = collocation_grid()
    base = tuple(field[:, None] for field in evaluate(grid))

    def fit_at(growth):
        core_power, powers = tail_powers(rate, growth)
        tails = [basis(grid, [0], p, tail_scale) for p in powers]
        core = basis(grid, np.arange(count), core_power, scale)
        fields = tuple(np.hstack(blocks) for blocks in zip(*tails, core, strict=True))
        matrix = linearized_residual(grid[:, None], base, fields, rate, growth)
        return _fit_normalized_mode(fields[0], np.asarray(matrix, dtype=float))

    validation_grids = (
        np.r_[np.linspace(0.000723, 44.93, 7_907), np.geomspace(44.98, 5e9, 1_609)],
        np.r_[np.linspace(0.000331, 45, 20_223), np.geomspace(45.01, 1e11, 3_000)],
    )
    results = []
    for growth in _mode_minima(fit_at, interval, scan_points):
        rms, modes = fit_at(growth)
        core_power, powers = tail_powers(rate, growth)
        mode = potential_profile(modes, core_power, powers, scale, tail_scale)
        refined_grids = []
        for grid_y in validation_grids:
            residual = linearized_residual(grid_y, evaluate(grid_y), mode(grid_y), rate, growth)
            index = np.argmax(np.abs(residual))
            refined_grids.append(
                {
                    "points": len(grid_y),
                    "sampled_max_abs": float(abs(residual[index])),
                    "worst_y": float(grid_y[index]),
                }
            )
        worst = max(refined_grids, key=lambda check: check["sampled_max_abs"])
        report = {
            "mode_count": count,
            "core_scale": scale,
            "growth": growth,
            "fitted_rms": float(rms),
            "sampled_max_abs": worst["sampled_max_abs"],
            "worst_y": worst["worst_y"],
            "mode_at_4": float(mode(4.0)[0]),
            "refined_grids": refined_grids,
        }
        results.append((report, mode))
    return results


def find_mode(fitted, coefficients, count, scale, interval=None):
    """Return the best candidate, or polish within a caller-supplied bracket."""
    args = () if interval is None else (interval,)
    candidates = find_modes(
        fitted, coefficients, count, scale, *args, scan_points=85 if interval is None else 0
    )
    if not candidates:
        raise RuntimeError("the scan did not isolate an interior minimum")
    return min(candidates, key=lambda candidate: candidate[0]["fitted_rms"])


def check_mode(fitted, coefficients, report, mode):
    x = report["worst_y"]
    omega, slope, _, _ = profile(fitted, coefficients)(x)
    base = profile(fitted, coefficients)
    f, f_y, _, _ = mode(x)
    h, u = integrate_nonlocal(x, base, omega, slope)
    hf, vf = integrate_nonlocal(x, mode, f, f_y)
    return float(
        linearized_residual(
            x, (omega, slope, h, u), (f, f_y, hf, vf), fitted["lambda"], report["growth"]
        )
    )


def spectrum(fitted, coefficients):
    for count, scale in ((144, 4.0), (180, 3.0)):
        for report, mode in find_modes(fitted, coefficients, count, scale):
            report["direct_quadrature_residual_at_worst_y"] = check_mode(
                fitted, coefficients, report, mode
            )
            print(json.dumps(report), flush=True)
    for interval in ((-0.04, 0.04), (0.95, 1.05)):
        report, _ = find_mode(fitted, coefficients, 180, 3.0, interval)
        print(json.dumps({"symmetry_mode": True, **report}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-lambda", type=float, default=0.55)
    parser.add_argument("--output", type=Path, help="save the recovered profile to a new file")
    parser.add_argument(
        "--profile", type=Path, help="compute modes of an already recovered profile"
    )
    args = parser.parse_args()
    if not 0.3 < args.initial_lambda < 0.95:
        parser.error("the initial lambda must lie in (0.3, 0.95)")
    if args.profile:
        fitted = json.loads(args.profile.read_text())
        coefficients = np.asarray(fitted.pop("coefficients"))
    else:
        fitted, coefficients = fit_profile(args.initial_lambda)
    if args.output:
        with args.output.open("x") as output:
            json.dump({**fitted, "coefficients": coefficients.tolist()}, output, indent=2)
            output.write("\n")
    spectrum(fitted, coefficients)


if __name__ == "__main__":
    main()
