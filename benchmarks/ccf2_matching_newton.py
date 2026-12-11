# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Numerical Schur inverse proposal on the 6,850 CCF2 flux matching variables."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from ccf2_origin_jet import CUT, RADIUS, origin_model
from ccf2_patch_score import WIDE, fields
from ccf_flux_matching import kernel_constants
from ccf_orientation import raw_residual
from ccf_schur_profile import primitive
from flint import arb, ctx, fmpq
from numpy.polynomial.chebyshev import chebvander
from scipy.sparse.linalg import LinearOperator, gmres

DATA = Path(__file__).resolve().parents[1] / "docs/benchmarks"


def continuum_end_bounds(record, wings):
    """Bounds on the exact frozen derivative at both ends, for any unit weighted input."""
    with ctx.workprec(160):
        left = arb(fmpq(record["log_uniform_slabs"][0][0])) / 2**wings
        right = arb(fmpq(record["log_uniform_slabs"][-1][1])) * 2**wings
        x = right.log()
        h = arb(record["raw_density_norm_upper"]) * arb(record["normalization_scale"])
        rate = arb(record["normalized_trial_rate"])
        near, _ = kernel_constants()
        # Mellin moments of the positive velocity kernel against u^(-1/2)
        # and the same weight times |log u|. Bound the j>=1 sums by integrals.
        k0 = (2 / arb.pi()) * (2 + arb(2) / 3 + 1)
        klog = (2 / arb.pi()) * (4 + arb(4) / 9 + arb(3) / 8)
        ell = 28 * h / arb.pi()
        low = rate / 2 - near * h * left
        if not (low > 0 and 1 + rate - k0 * h / right.sqrt() >= 1 and x >= 2):
            raise ArithmeticError("tail cuts do not provide the required drift gaps")
        left_error = left * near * h * (ell / (rate * low) + 1 / low + (ell + rate) / low**2)
        velocity = k0 * (1 + x) + klog
        right_error = (
            h
            / (right.sqrt() * (1 + x))
            * (
                2 * (ell * k0 + velocity)
                + 2 * ell * (1 + 2 * rate) * k0
                + rate * (2 * velocity + 4 * k0)
            )
        )
        return dict(
            left_zero_continuation_error_upper=left_error.upper().str(22),
            left_continuous_linear_y_error_upper=(2 * left_error).upper().str(22),
            right_exact_slope_continuation_error_upper=right_error.upper().str(22),
            input_sampling_operator_error_lower=((2 + rate) / (1 + rate) ** 2).lower().str(22),
        )


def matching_mesh(record, refinement, wings):
    if refinement < 1 or wings < 1:
        raise ValueError("positive quadrature refinement and wing length required")
    slabs = record["log_uniform_slabs"]
    retained = np.concatenate(
        [
            np.linspace(np.log(float(Fraction(a))), np.log(float(Fraction(b))), n + 1)[:-1]
            for a, b, n in slabs
        ]
        + [[np.log(float(Fraction(slabs[-1][1])))]]
    )
    # Resolve the two infinite-ray integrals separately from the matching panels.
    log2 = np.log(2)
    left = np.linspace(retained[0] - wings * log2, retained[0], 8 * wings * refinement + 1)[:-1]
    right = np.linspace(retained[-1], retained[-1] + wings * log2, 8 * wings * refinement + 1)[1:]
    cuts = len(left) + np.arange(len(retained)) * refinement
    edges = np.r_[
        left,
        np.concatenate(
            [
                a + (b - a) * np.arange(refinement) / refinement
                for a, b in zip(retained[:-1], retained[1:], strict=True)
            ]
        ),
        retained[-1],
        right,
    ]
    return edges, cuts


class Velocity:
    """Cell-integrated log kernel, with near blocks dense and separated blocks interpolated."""

    def __init__(self, edges, targets, order=14):
        self.order = np.argsort(targets)
        x = targets[self.order]
        self.size = len(x)
        self.blocks = []
        k = np.arange(order)
        roots = np.cos(np.pi * (k + 0.5) / order)
        transform = chebvander(roots, order - 1).T * (2 / order)
        transform[0] /= 2

        def rows(points, source, regularized):
            z = source[None, :] - points[:, None]
            p = primitive(z)
            if regularized:
                p -= 2 * z / np.pi
                far = z > 6
                v = np.exp(-2 * z[far])
                p[far] = (2 - v / 3 - v**2 / 10 - v**3 / 21) / np.pi
            return np.diff(p, axis=1)

        def build(i, j, a, b, regularized):
            if i == j:
                return
            q, s = x[i:j], edges[a : b + 1]
            width = q[-1] - q[0]
            gap = max(q[0] - s[-1], s[0] - q[-1])
            if j - i <= 28 or b - a <= 20:
                self.blocks.append((slice(i, j), slice(a, b), None, rows(q, s, regularized)))
            elif width > 0 and gap >= width:
                mid, half = (q[0] + q[-1]) / 2, width / 2
                interp = chebvander((q - mid) / half, order - 1) @ transform
                self.blocks.append(
                    (slice(i, j), slice(a, b), interp, rows(mid + half * roots, s, regularized))
                )
            elif width > s[-1] - s[0] or j - i > 2 * (b - a):
                m = (i + j) // 2
                build(i, m, a, b, regularized)
                build(m, j, a, b, regularized)
            else:
                m = (a + b) // 2
                build(i, j, a, m, regularized)
                build(i, j, m, b, regularized)

        split = np.searchsorted(x, 0, side="right")
        build(0, split, 0, len(edges) - 1, True)
        build(split, len(x), 0, len(edges) - 1, False)

    def __call__(self, density):
        values = np.zeros(self.size)
        for q, s, interp, weights in self.blocks:
            part = weights @ density[s]
            values[q] += part if interp is None else interp @ part
        output = np.empty_like(values)
        output[self.order] = values
        return output


class Matching:
    def __init__(self, model, record, refinement, wings):
        self.edges, self.cuts = matching_mesh(record, refinement, wings)
        self.step = np.diff(self.edges)
        self.mid = (self.edges[1:] + self.edges[:-1]) / 2
        self.nodes = self.edges[self.cuts]
        self.lo, self.hi = self.cuts[[0, -1]]
        self.groups = np.repeat(np.arange(len(self.nodes) - 1), refinement)
        self.frac = np.tile((np.arange(refinement) + 0.5) / refinement, len(self.nodes) - 1)
        self.core = slice(self.lo, self.hi)
        self.query = np.r_[self.mid, self.nodes]
        self.velocity = Velocity(self.edges, self.query)
        self.rate = float(model["rate"])
        rate = WIDE(model["rate"])
        g, d, numerator, self.origin = origin_model(model)
        with ctx.workprec(160):
            scale = WIDE(self.origin["normalization_scale"].mid().str(30, radius=False))
            polynomials = [
                [WIDE(c.mid().str(30, radius=False)) for c in p.coeffs()] for p in (g, d, numerator)
            ]
        pieces = []
        for chunk in np.array_split(self.query, max(1, (len(self.query) + 499) // 500)):
            y = np.exp(np.asarray(chunk, dtype=WIDE))
            omega, dy, h, u = (scale * v for v in fields(model, y, 173))
            d = 1 + rate - u / y
            residual = raw_residual(y, rate, omega, dy, h, u) / (omega * d)
            origin = y <= float(CUT)
            if np.any(origin):
                z = y[origin] / float(RADIUS)
                gy, di, numerator = (np.polynomial.polynomial.polyval(z, p) for p in polynomials)
                omega[origin] = gy * y[origin]
                d[origin] = di
                residual[origin] = numerator / (gy * di)
            pieces.append(np.array([-omega, d, residual], dtype=float))
        rho, drift, residual = np.hstack(pieces)
        m = len(self.mid)
        self.rho = rho[:m]
        self.d = drift[:m]
        self.dn = drift[m:]
        self.raw = residual[:m]

    def moments(self, density):
        moment = 2 / np.pi * np.dot(self.step, density)
        mixed = self.velocity(density)
        subtracted = mixed - np.where(self.query > 0, moment, 0.0)
        absolute = mixed + np.where(self.query <= 0, moment, 0.0)
        return (
            moment,
            subtracted[: len(self.mid)],
            absolute[: len(self.mid)],
            absolute[len(self.mid) :],
        )

    def panel_integrals(self, values):
        return np.add.reduceat(values[self.core], self.cuts[:-1] - self.lo)

    def antiderivative(self, values):
        integral = np.r_[0.0, np.cumsum(values)]
        return integral[:-1] + values / 2, integral

    def conditional(self):
        h = np.zeros_like(self.mid)
        for iteration in range(1, 41):
            moment, sub, m, nodes = self.moments(self.rho * np.expm1(h))
            dd = -m
            dd[: self.lo] = -sub[: self.lo]
            dd[self.core] += np.interp(self.mid[self.core], self.nodes, nodes)
            drift = self.d + dd
            e = -self.rate * dd / (self.d * drift)
            integrated = (e - self.raw) * self.step
            j, edges = self.antiderivative(integrated)
            residual_panel = self.panel_integrals(integrated)
            inner = edges[self.lo]
            outer = -sum(e[self.hi :] * self.step[self.hi :])
            # J-PJ is local. Subtract each starting value before interpolating.
            j[self.core] -= (
                edges[self.cuts[:-1]][self.groups] + self.frac * residual_panel[self.groups]
            )
            j[self.hi :] += outer - edges[self.hi]
            out = j - np.log1p(dd / self.d)
            if np.max(abs(out - h)) < 5e-24:
                return (
                    out,
                    drift,
                    np.r_[-2 * moment, nodes, -residual_panel, -inner, outer],
                    iteration,
                )
            h = out
        raise ArithmeticError("quadrature density reconstruction did not settle")

    def forcing(self, rhs, drift):
        """Lift nodal, moment, flux and boundary right-hand sides to the midpoint equation."""
        n = len(self.nodes)
        if np.shape(rhs) != (2 * n + 2,):
            raise ValueError("one right-hand side required for every matching equation")
        beta = rhs[0]
        forced = rhs[1 : 1 + n]
        flux = rhs[1 + n : -2]
        inner, outer = rhs[-2:]
        source = np.zeros_like(self.mid)
        source[self.core] = np.interp(self.mid[self.core], self.nodes, forced)
        source[self.lo :] += beta / 2
        jump = np.zeros_like(self.mid)
        jnodes = inner + np.r_[0.0, np.cumsum(flux)]
        jump[self.core] = jnodes[:-1][self.groups] + self.frac * flux[self.groups]
        jump[self.hi :] = jnodes[-1] + outer
        rate = self.rate
        drift_term = beta * (drift - rate / 2)
        prim, edges = self.antiderivative((drift_term - rate * source) / drift**2 * self.step)
        lift = (drift_term / rate - source) / drift + prim + jump
        return lift, edges, jnodes

    def inverse(self, rhs, h, drift):
        """Apply the inverse proposal, including the feedback of every trace and panel."""
        lift, forced_edges, jnodes = self.forcing(rhs, drift)
        rho = self.rho * np.exp(h)
        rate = self.rate

        def integrate(v):
            p, sub, _, node_velocity = self.moments(rho * v)
            ell = 2 * p
            # Stable origin formulas eliminate ell/lambda - (ell/2)/d
            # before quadrature or subtraction of the large two terms.
            add = (ell * (drift - rate / 2) + rate * sub) / drift**2
            prim, edges = self.antiderivative(add * self.step)
            value = ell * (drift - rate / 2) / (rate * drift) + sub / drift + prim
            return value, edges, ell, node_velocity

        weight = 1 + np.maximum(self.mid, 0)

        def action(x):
            return x - integrate(x * weight)[0] / weight

        b = lift / weight
        magnitude = np.max(abs(b))
        if magnitude == 0:
            return np.zeros_like(rhs), 0, 0.0
        history = []
        operator = LinearOperator((len(b), len(b)), matvec=action, dtype=float)
        v, status = gmres(
            operator,
            b / magnitude,
            rtol=3e-12,
            atol=0,
            restart=80,
            maxiter=10,
            callback=history.append,
            callback_type="pr_norm",
        )
        if status:
            raise ArithmeticError(f"linearized matching solve stalled ({status})")
        v *= magnitude
        recovered, edges, ell, m = integrate(v * weight)
        recovered += lift
        edges += forced_edges
        ell += rhs[0]
        v_node = ell - m + rhs[1 : len(self.nodes) + 1]
        u_node = ell / rate + edges[self.cuts] + jnodes - v_node / self.dn
        amp = (
            ell / rate
            + edges[-1]
            + jnodes[-1]
            + rhs[-1]
            - ell / (1 + rate)
            - ell * self.edges[-1] / (1 + rate) ** 2
        )
        return (
            np.r_[ell, v_node, u_node, amp],
            len(history),
            float(np.max(abs(recovered - v * weight))),
        )


def run(refinements, wings):
    raw = (DATA / "ccf2_polished_modes.json").read_bytes()
    model = json.loads(raw)["profile"]
    record = json.loads((DATA / "ccf2_flux_reduction.json").read_bytes())
    if record["fixture_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("matching mesh and profile differ")
    runs = []
    for refinement in refinements:
        grid = Matching(model, record, refinement, wings)
        h, d, residual, iters = grid.conditional()
        step, iterations, error = grid.inverse(-residual, h, d)
        runs.append(
            dict(
                refinement=refinement,
                cells=len(grid.mid),
                coordinates=len(step),
                stationary_residual_max=float(max(abs(residual))),
                fixed_data_iterations=iters,
                conditional_log_change_max=float(max(abs(h))),
                newton_coordinate_change_max=float(max(abs(step))),
                rate_correction=float(step[0]),
                krylov_iterations=iterations,
                linear_equation_residual_max=error,
            )
        )
    return dict(
        fixture_sha256=hashlib.sha256(raw).hexdigest(),
        frozen_derivative_ends=continuum_end_bounds(record, wings),
        origin_interval={
            k: v.str(22) if hasattr(v, "abs_upper") else v for k, v in grid.origin.items()
        },
        wing_octaves=wings,
        runs=runs,
        exact_matching_zero_verified=False,
        continuum_winding_verified=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinements", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--wings", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(run(args.refinements, args.wings), indent=2))
