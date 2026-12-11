# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Bound within-cell signed-kernel variation for the adaptive CCF inverse proposal."""

import argparse
import json
from functools import cache

import numpy as np
from ccf_output_inverse import SPAN, SUBDIVISIONS, nodes
from ccf_picard_inverse import ROOT, kernel_primitive, log_slab_bounds, normalized_inverse_center
from ccf_proof_bounds import disk_fields
from flint import arb, ctx


def tick_mesh(refinement):
    if refinement < 1 or refinement & (refinement - 1):
        raise ValueError("refinement must be a positive power of two")
    subdivisions = np.asarray(SUBDIVISIONS) * refinement
    grid = nodes(subdivisions)
    half = np.empty(2 * len(grid) - 1)
    half[::2] = grid
    half[1::2] = (grid[:-1] + grid[1:]) / 2
    scale = int(2 * max(subdivisions))
    return np.rint(scale * half).astype(np.int64), scale


def slab_variation(a, b, step, kernel, primitive):
    """L¹ mean oscillation, in log coordinates; endpoints and step are exact ticks.

    The pole is at tick zero. For monotone cells, the range times half
    the mass bounds the mean absolute deviation for any positive weight.
    Removing the cells touching zero makes these ranges telescope. At a
    pole use twice the integral from k to its finite upper bound.
    """
    width = primitive("width", step)
    if b < 0 or a > 0:
        return width * abs(kernel(a) - kernel(b)) / 2
    if a == b:
        return arb(0)
    start = a + ((-a) // step) * step
    left = max(a, start - step if not start else start)
    right = min(b, start + step)
    value = arb(0)
    if a < left:
        value += width * abs(kernel(a) - kernel(left)) / 2
    if right < b:
        value += width * abs(kernel(right) - kernel(b)) / 2
    for u in range(left, right, step):
        v = u + step
        peak = max(kernel(z).upper() for z in (u, v) if z != 0)
        value += 2 * (width * peak - (primitive("value", v) - primitive("value", u)))
    return value


def source_oscillations(data, refinement, *, include_midpoint=False):
    """One weighted mean oscillation bound per output Simpson node in [-32,32]."""
    queries, scale = tick_mesh(refinement)
    blocks, _, moment = normalized_inverse_center(data)
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    slab_counts = [4] * (48 - SPAN) + list(SUBDIVISIONS) + [4] * (64 - SPAN)

    # These functions are cached only within the current Arb precision context.
    @cache
    def kernel(i):
        x = arb(i) / scale
        z = (-abs(x)).exp().atanh()
        return (2 - 2 * x.exp() * z) / arb.pi()

    @cache
    def primitive(kind, i):
        x = arb(i) / scale
        return x if kind == "width" else kernel_primitive(x)

    result = [arb(0) for _ in queries]
    relative_mean_errors = []
    for j, n in enumerate(slab_counts, start=-48):
        amp = log_slab_bounds(blocks, moment, first, second, j)[0]
        a, b, h = j * scale, (j + 1) * scale, scale // (n * refinement)
        if include_midpoint:
            from ccf_hat_quadrature import omega_slope, third_bound
            from ccf_picard_inverse import cauchy_value, log_weight

            width = arb(h) / scale
            start, stop = arb(j).exp() / 2, arb(j + 1).exp() / 2
            third = third_bound(blocks, start)
            spatial_first = arb(0)
            for t in range(64):
                y = start * ((arb(t) + arb(1) / 2) / 64).exp()
                end = y * (arb(1) / 128).exp()
                spatial_first = max(
                    spatial_first, (end * (abs(omega_slope(blocks, y)) + third * (end - y))).upper()
                )
            spatial_second = spatial_first + stop**2 * third
            w = log_weight(stop)
            wp = stop**2 / (1 + stop**2)
            wpp = min((2 * wp).upper(), (2 / start**2).upper(), arb(1) / 2)
            rho = amp / log_weight(start)
            first_weight = spatial_first * w + rho * wp
            second_weight = spatial_second * w + 2 * spatial_first * wp + rho * wpp
            amp += width * first_weight / 2
            for t in range(n * refinement):
                y = start * ((arb(t) + arb(1) / 2) * width).exp()
                weight_mid = (abs(cauchy_value(blocks, y).imag) * log_weight(y)).lower()
                if not weight_mid > 0:
                    raise ArithmeticError("midpoint source amplitude is unresolved")
                relative_mean_errors.append((width**2 * second_weight / (24 * weight_mid)).upper())
        for i, query in enumerate(queries):
            q = int(query)
            result[i] += amp * slab_variation(a - q, b - q, h, kernel, primitive)
    if not all(x.is_finite() for x in result):
        raise ArithmeticError("kernel variation bound is unresolved")
    upper = [x.upper() for x in result]
    return (upper, relative_mean_errors) if include_midpoint else upper


def simpson_log_error(width, subdivisions=128):
    """L¹ error kernel for one Simpson panel of width h, over all source positions."""
    from ccf_picard_inverse import regularized_kernel

    h = width
    step = h / subdivisions
    c = 2 / arb.pi()
    if subdivisions < 4 or subdivisions % 2 or not 0 < h <= 1:
        raise ValueError("use a positive dyadic mesh resolving the three singular points")

    @cache
    def prim(tick):
        return kernel_primitive(step * tick)

    @cache
    def k(tick):
        return regularized_kernel(step * tick)

    offsets = (-subdivisions // 2, 0, subdivisions // 2)
    extent = 4 * subdivisions
    total = arb(0)
    for j in range(-extent, extent):
        positions = [j + offset for offset in offsets]
        if any(i in (-1, 0) for i in positions):
            # k ≤ c, so |k| ≤ 2c-k. For the integral part, on the
            # entire panel use the covering interval and retain its log integral.
            left, right = positions[0], positions[-1] + 1
            exact_abs = 2 * c * (h + step) - (prim(right) - prim(left))
            sampled_abs = sum(
                weight * (2 * c * step - prim(i + 1) + prim(i))
                for weight, i in zip((1, 4, 1), positions, strict=True)
            )
            total += step * exact_abs + h * sampled_abs / 6
        else:
            ranges = [k(i).union(k(i + 1)) for i in positions]
            exact = prim(positions[-1]) - prim(positions[0])
            exact += arb(0).union(step) * (ranges[-1] - ranges[0])
            sample = h * (ranges[0] + 4 * ranges[1] + ranges[2]) / 6
            total += step * abs(exact - sample)
    # Integrate the monotone one-sided fourth derivative bounds outside
    # |s|≤4h, yielding third derivatives evaluated at 7h/2.
    decay = (-7 * h).exp()
    tail = 16 * c * decay * (1 + decay) / (1 - decay) ** 3 * h**5 / 2880
    return (total + tail).upper()


def simpson_costs(data, refinement):
    """Error in each full output panel for arbitrary bounded truncated sources."""
    from ccf_hat_quadrature import translation

    blocks, _, moment = normalized_inverse_center(data)
    _, first, second = disk_fields(blocks, arb(0), arb(0))
    slabs = {i: log_slab_bounds(blocks, moment, first, second, i) for i in range(-48, 64)}
    source_mass = sum(item[0] for item in slabs.values())
    source_sup = max(item[0] for item in slabs.values())
    c = 2 / arb.pi()
    mass, r = c * source_mass, c * (source_mass + source_sup)
    gamma = 2 * moment - 2
    bounds = {}
    kernel_error = {}
    for i, n in enumerate(SUBDIVISIONS, start=-SPAN):
        h = arb(1) / (n * refinement)
        if n not in kernel_error:
            kernel_error[n] = simpson_log_error(h)
        _, a, a1, a2, *_ = slabs[i]
        near = max(slabs[j][0] for j in (i - 1, i, i + 1))
        far1, far4 = arb(0), arb(0)
        for j, (amp, *_) in slabs.items():
            dist = abs(j - i)
            if dist < 2:
                continue
            e = arb(-2 * (dist - 1)).exp()
            far1 += amp * 2 * c * e / (1 - e) ** 2
            far4 += amp * 16 * c * e * (1 + 4 * e + e**2) / (1 - e) ** 4
        dr = near * translation(h / 2) + h / 2 * far1
        kernel = near * kernel_error[n] + h**5 * far4 / 2880
        a2sq = 2 * (a1**2 + a * a2)
        # Separate the midpoint constants in P*r and use the two Taylor
        # remainders for the smooth terms. Simpson integrates affine terms exactly.
        bounds[i] = (
            gamma * a**2 * kernel
            + (5 * h**2 / 12) * (2 * gamma * a * a1) * dr
            + h**3 / 12 * (gamma * a2sq * r + 2 * ((moment - 1) * a2sq + a2) * mass)
        ).upper()
    return [
        bounds[i] for i, n in enumerate(SUBDIVISIONS, start=-SPAN) for _ in range(n * refinement)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=int, default=2)
    parser.add_argument("--bits", type=int, default=128)
    parser.add_argument("--simpson", action="store_true")
    args = parser.parse_args()
    with ctx.workprec(args.bits):
        data = json.loads((ROOT / "docs/benchmarks/ccf_recovered_cpu.json").read_text())
        if args.simpson:
            costs = simpson_costs(data, args.refinement)
            print(f"sum_output_panel_quadrature_error_upper = {sum(costs)}")
        bound = source_oscillations(data, args.refinement)
        print(f"simpson_nodes = {len(bound)}")
        print(f"maximum_weighted_kernel_mean_oscillation_upper = {max(bound)}")


if __name__ == "__main__":
    main()
