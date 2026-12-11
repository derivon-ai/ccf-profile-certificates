# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Whole-line signed square completion for a simple-pole CCF2 displacement weight."""

import numpy as np
from ccf2_phase_metric import conjugates, measurements, weight_roots, weight_squares
from ccf_outer_gram import IA, interval
from ccf_phase_energy import matrix, square_completion
from ccf_phase_metric import on_slice
from ccf_phase_witness import RationalCells, absolute_bound, multiply_jets, prod
from flint import acb, arb, arb_mat


def proposal(data, metric):
    poles, zeros = metric["weight_poles"], metric["weight_zeros"]
    pos, neg, p, damping = weight_squares(data, zeros, poles)
    sensors, co, x = metric["poles"], metric["co"], metric["X"]
    observations, derivatives = measurements(data, sensors)
    phi = 1 / data["y"] ** 2
    measure = data["measure"] / (p * damping)

    def norm(a):
        return np.linalg.norm(on_slice(a, measure, phi), axis=1)

    a, b = co @ observations, (x @ co) @ derivatives
    scale = np.exp2(np.rint(np.log2(norm(b) / norm(a)) / 2))
    a, b = scale[:, None] * a, b / scale[:, None]
    az = np.vstack([pos, (a + b) / 2])
    bz = np.vstack([neg, (a - b) / 2])
    result = square_completion(az, bz, phi, np.sqrt(measure))
    y, d, dq, rate = (data[k] for k in ("y", "d", "dq", "rate"))
    c = 4 / (np.pi * (1 + rate / 2)) * dq / y**2
    pw = p * y * (2 * d / rate - 1)
    phase_scale = 2.0 ** np.rint(
        np.log2(np.linalg.norm(pw * np.sqrt(measure)) / np.linalg.norm(c * np.sqrt(measure))) / 2
    )
    return dict(
        **result,
        poles=sensors,
        co=co,
        X=x,
        dyadic=scale,
        phase_scale=phase_scale,
        weight_zeros=zeros,
        weight_poles=poles,
    )


def weight_factor(x, zeros, poles):
    """The simple-pole weight and its first two logarithmic derivatives w.r.t. x."""
    r = (x + 20) / x**2
    # The logarithmic derivatives are multiplied by x and x² before taking
    # magnitudes, keeping regular scales on both tails.
    first = x / (x + 20) - 2
    second = 2 - (x / (x + 20)) ** 2
    for pole, zero in zip(conjugates(poles), conjugates(zeros), strict=True):

        def factor(v):
            delta = x - float(v.real)
            imag = interval(arb(float(v.imag)) ** 2)
            den = delta**2 + imag
            return den.sqrt(), (x / den) * delta, (x / den) ** 2 * (delta**2 - imag)

        nm, fz, sz = factor(zero)
        dm, fp, sp = factor(pole)
        r *= nm / dm
        first += fz - fp
        second += sp - sz
    return r, first, second


def damping_weight(x, zeros, poles, jets, rate):
    """Group the signed Taylor coefficients of d*(-1/2−x*r'/r)−d_q−rate/2."""
    center, h = jets.center, jets.radius
    r0, f0, _ = weight_factor(center, zeros, poles)
    plain, _, _ = weight_factor(x, zeros, poles)
    zero = IA.point(np.zeros_like(center.mid))
    c1, c2, rem = zero, zero, zero
    # x/(x-s)=1+s/(x-s). A geometric expansion gives all nonconstant
    # Taylor coefficients and a uniform remainder on this physical cell.
    roots = [(-20.0, 1), *((z, 1) for z in zeros), *((s, -1) for s in poles)]
    for s, sign in roots:
        re, im = float(s.real), float(s.imag)
        delta = center - re
        den = delta**2 + interval(arb(im) ** 2)
        inv = delta / den, im / den
        inc = -h * inv[0], -h * inv[1]
        amp = prod((re, im), inv)
        first = prod(amp, inc)
        second = prod(first, inc)
        mult = 1 if im == 0 else 2
        c1 = c1 + sign * mult * first[0]
        c2 = c2 + sign * mult * second[0]
        ratio = h / den.sqrt()
        if np.any(ratio.hi >= 1):
            raise ArithmeticError("weight Taylor disk intersects a root")
        rem = rem + mult * interval(abs(acb(complex(s)))) / den.sqrt() * ratio**3 / (1 - ratio)
    dc, dr = multiply_jets(jets.d, ([-0.5 - f0, -c1, -c2], rem), 2)
    qc, qr = jets.dq
    a0 = dc[0] - qc[0] - interval(rate) / 2
    ar = absolute_bound(dc[1] - qc[1]) + absolute_bound(dc[2] - qc[2]) + dr + qr
    damping = a0 + IA(-ar.hi, ar.hi)
    # |log(r/r0)| <= sup |x r'/r| h/(center-h). When this is below 1,
    # 1-delta <= r/r0 <= 1/(1-delta), so exponentials are unnecessary.
    size = absolute_bound(f0) + absolute_bound(c1) + absolute_bound(c2) + rem
    bound = (size * h / (center - h)).hi
    use = bound < 0.9
    delta = IA.point(np.where(use, bound, 0.0))
    lower = r0 * (1 - delta)
    upper = r0 / (1 - delta)
    r = IA(
        np.where(use, np.maximum(plain.lo, lower.lo), plain.lo),
        np.where(use, np.minimum(plain.hi, upper.hi), plain.hi),
    )
    return r, damping


class Cells(RationalCells):
    def __init__(self, table, proposal, moments, jets, grouped):
        self.t = table
        self.poles = proposal["poles"]
        self.order = 4
        self.grouped = grouped
        self.moments = [
            moments.boxes(acb(complex(a)), arb(0) if grouped else table.density_error)
            for a in self.poles
        ]
        self.profile_jets = jets
        self.log_radius = None
        self.cache = {}
        self.center = IA.point(table.x.mid)
        self.radius = IA.point(
            np.nextafter(np.maximum(table.x.hi - table.x.mid, table.x.mid - table.x.lo), np.inf)
        )
        self.zero = IA.point(np.zeros(table.x.shape))
        if jets is not None:
            zeros, poles = proposal["weight_zeros"], proposal["weight_poles"]
            r, f, _ = weight_factor(self.center, zeros, poles)
            _, fc, sc = weight_factor(table.x, zeros, poles)
            u = self.radius / table.x
            rem = absolute_bound(table.r * (fc**2 + sc) * u**2) / 2
            self.phase_factor = multiply_jets(
                ([r, r * f * (self.radius / self.center)], rem), jets.Wfactor, self.order
            )


def raw_squares(zeros, poles, phase_scale):
    """Factor each real/complex residue exactly with outward Arb coefficients."""
    from math import prod

    all_zeros, den = weight_roots(zeros, poles)
    count = 2 + len(den)
    positive, negative = [], []

    def blank():
        return [arb(0) for _ in range(count)]

    for rows, sign in ((positive, -1), (negative, 1)):
        row = blank()
        row[:2] = [arb(float(phase_scale)) / 2, sign / (2 * arb(float(phase_scale)))]
        rows.append(row)
    nz = [acb(complex(a)) for a in all_zeros]
    offset = 2
    for s in poles:
        z = acb(complex(s))
        residue = (
            (z + 20)
            * prod(z - b for b in nz)
            / (z * z * prod(z - acb(complex(b)) for b in den if b != s))
        )
        if complex(s).imag:
            root = (2 * residue / arb.pi()).sqrt()
            row = blank()
            row[offset : offset + 2] = [root.real, -root.imag]
            positive.append(row)
            row = blank()
            row[offset : offset + 2] = [root.imag, root.real]
            negative.append(row)
            offset += 2
        else:
            if not residue.imag.contains(0) or residue.real.contains(0):
                raise ArithmeticError("cannot resolve a real simple residue")
            row = blank()
            row[offset] = (abs(residue.real) / arb.pi()).sqrt()
            (positive if residue.real > 0 else negative).append(row)
            offset += 1
    return arb_mat(positive), arb_mat(negative)


def exact_rows(fit, table, moments, jets=None, *, grouped=True, verbose=False):
    """Return D and the full-line rows R of the sufficient D−RR* positivity test."""
    pp, pq = matrix(fit["P"]), matrix(fit["Q"])
    co, metric = matrix(fit["co"]), matrix(fit["X"])
    if not all(metric[i, j] == metric[j, i] for i in range(metric.nrows()) for j in range(i)):
        raise ValueError("the finite metric correction must be symmetric")
    poles, zeros = fit["weight_poles"], fit["weight_zeros"]
    positive, negative = raw_squares(zeros, poles, fit["phase_scale"])
    n = len(fit["dyadic"])
    h = pp.nrows()
    a, b = positive.nrows(), negative.nrows()
    if not (pp.ncols() == a + n and pq.ncols() == b + n and pq.nrows() == h):
        raise ValueError("incompatible signs or number of energy squares")
    raw = (
        arb_mat([[pp[i, j] for j in range(a)] for i in range(h)]) * positive
        - arb_mat([[pq[i, j] for j in range(b)] for i in range(h)]) * negative
    )
    dy = [arb(float(s)) for s in fit["dyadic"]]
    obs = (
        arb_mat([[(pp[i, a + j] - pq[i, b + j]) * dy[j] / 2 for j in range(n)] for i in range(h)])
        * co
    )
    adj = (
        arb_mat([[(pp[i, a + j] + pq[i, b + j]) / (2 * dy[j]) for j in range(n)] for i in range(h)])
        * metric
        * co
    )
    cells = Cells(table, fit, moments, jets, grouped)
    D = pp * pp.transpose() - pq * pq.transpose()
    rows = []
    for i in range(h):
        free = {(0j, 1): acb(-arb(float(fit["phase"][i])))}
        offset = 2
        for s in poles:
            is_complex = complex(s).imag != 0
            free[-complex(s), 1] = acb(raw[i, offset], -raw[i, offset + 1] if is_complex else 0)
            offset += 1 + int(is_complex)
        rows.append(
            cells.combined_terms(
                free,
                raw[i, 0],
                raw[i, 1],
                [obs[i, j] for j in range(co.ncols())],
                [adj[i, j] for j in range(co.ncols())],
            )
        )
        if verbose and (i + 1) % 8 == 0:
            print("enclosed rows", i + 1, flush=True)
    return D, rows


def save_proposal(path, fit):
    import json

    obj = {}
    for key in ("poles", "weight_poles", "weight_zeros"):
        obj[key] = [[complex(z).real, complex(z).imag] for z in fit[key]]
    for key in ("P", "Q", "phase", "X", "co", "dyadic", "phase_scale"):
        obj[key] = np.asarray(fit[key]).tolist()
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


def read_proposal(path):
    import json

    record = json.loads(path.read_bytes())
    fit = {
        key: np.array([complex(re, im) for re, im in record[key]])
        for key in ("poles", "weight_poles", "weight_zeros")
    }
    fit.update(
        {
            key: np.asarray(record[key], dtype=float)
            for key in ("P", "Q", "X", "co", "phase", "dyadic", "phase_scale")
        }
    )
    n, m = fit["co"].shape
    positives, negatives = raw_squares(fit["weight_zeros"], fit["weight_poles"], fit["phase_scale"])
    h = positives.nrows() + n
    if not (
        fit["X"].shape == (n, n)
        and np.array_equal(fit["X"], fit["X"].T)
        and m == sum(1 + int(a.imag != 0) for a in fit["poles"])
        and fit["P"].shape == (h, h)
        and fit["Q"].shape == (h, negatives.nrows() + n)
        and fit["phase"].shape == (h,)
        and fit["dyadic"].shape == (n,)
        and np.all(fit["dyadic"] > 0)
        and fit["phase_scale"].ndim == 0
        and fit["phase_scale"] > 0
        and all(np.all(np.isfinite(v)) for v in fit.values())
    ):
        raise ValueError("inconsistent fixed energy witness")
    return fit


def verify(path, cells_per_unit, charts=None, *, grouped=False, verbose=False):
    import hashlib
    import json
    from pathlib import Path

    from ccf2_displacement_fields import prepare
    from ccf2_displacement_moments import ProfileMoments
    from ccf2_interval_proof import FIXTURE
    from ccf_displacement_jet_gram import verify as verify_gram
    from flint import ctx

    raw = FIXTURE.read_bytes()
    model = json.loads(raw)["profile"]
    with ctx.workprec(256):
        fit = read_proposal(path)
        table, jets = prepare(fit, cells_per_unit, charts=charts)
        if verbose:
            print("enclosed coefficient cells", len(table.x.lo), flush=True)
        moments = ProfileMoments.from_model(model)
        D, rows = exact_rows(fit, table, moments, jets, grouped=grouped, verbose=verbose)
        result = verify_gram(table, rows, D)
    return dict(
        profile_sha256=hashlib.sha256(raw).hexdigest(),
        proposal_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        cached_chart_sha256=[
            hashlib.sha256(Path(chart).read_bytes()).hexdigest() for chart in charts
        ]
        if charts
        else [],
        grouped_moment_errors=grouped,
        cells_per_unit=cells_per_unit,
        finite_cells=len(table.x.lo),
        conditional_density_radius=str(table.density_error),
        transport_damping_lower=float(np.nextafter(table.A.lo.min(), -np.inf)),
        **result,
    )


def main():
    import argparse
    import json
    from pathlib import Path

    from ccf2_interval_proof import FIXTURE

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--proposal", type=Path, default=FIXTURE.with_name("ccf2_displacement_metric.json")
    )
    ap.add_argument("--cells-per-unit", type=int, default=512)
    ap.add_argument("--charts", nargs="+", type=Path)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--grouped-moments", action="store_true")
    args = ap.parse_args()
    record = verify(
        args.proposal,
        args.cells_per_unit,
        args.charts,
        grouped=args.grouped_moments,
        verbose=args.verbose,
    )
    print(json.dumps(record, indent=2))
    if not record["true_energy_strictly_negative"]:
        raise SystemExit("unresolved dissipation on the CCF2 profile tube")


if __name__ == "__main__":
    main()
