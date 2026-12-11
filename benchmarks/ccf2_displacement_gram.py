# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Exact half-line sensor products for a CCF2 rational displacement weight."""

from collections import Counter
from math import prod

from ccf_outer_metric import metric_inertia, projected_gram
from flint import acb, acb_mat, acb_series, arb, ctx


class DisplacementGram:
    """S=1/r is monic, grows like x, and has a double zero at x=0 (x=y²).

    Both arguments list roots, with multiplicity and all conjugates, of S's
    numerator and denominator. Integrating phase sensors requires the double origin
    zero. The nonreal fixed poles of S may be anywhere
    off the physical ray. Sensors use the offset convention g_a=1/(x+a).
    """

    def __init__(self, moments, zeros, poles):
        self.moments = moments
        zeros, poles = tuple(map(complex, zeros)), tuple(map(complex, poles))
        if (
            len(zeros) != len(poles) + 1
            or len(set(poles)) != len(poles)
            or set(zeros).intersection(poles)
            or any(z.real >= 0 and not z.imag for z in (*poles, *(z for z in zeros if z)))
            or Counter(zeros) != Counter(z.conjugate() for z in zeros)
            or Counter(poles) != Counter(z.conjugate() for z in poles)
        ):
            raise ValueError("need a real positive weight with simple fixed poles")
        self.jets = {}
        self.zeros = zeros
        self.offsets = [-p for p in poles]
        self.constant = sum(map(acb, poles)) - sum(map(acb, zeros))
        self.residues = {
            -p: prod(acb(p) - z for z in zeros) / prod(acb(p) - q for q in poles if q != p)
            for p in poles
        }

    def profile_jet(self, a, order, precision):
        if ctx.cap < order or ctx.prec != precision:
            raise ValueError("insufficient Taylor order or mismatched working precision")
        t = acb_series([acb(a), 1], prec=order)
        key = (a, order, precision)
        if key not in self.jets:
            if a.imag < 0:
                conjugate = self.profile_jet(a.conjugate(), order, precision)
                self.jets[key] = acb_series(
                    [conjugate[i].conjugate() for i in range(order)], prec=order
                )
            else:
                self.jets[key] = self.moments.moments(t, phase=False)
        return self.jets[key]

    def gram(self, nodes, signed_epsilon):
        """Bilinear integral of y(ρ*+4ε Im(1−iy)^(-1/2)) S g_a g_b over y>0."""
        nodes = list(map(complex, nodes))
        if len(set(nodes)) != len(nodes) or any(a.real <= 0 and not a.imag and a for a in nodes):
            raise ValueError("require distinct sensor offsets off the cut (or the phase at zero)")
        if 0 in nodes and self.zeros.count(0) < 2:
            raise ValueError("phase Gram requires a double origin zero")
        if ctx.cap < 3:
            raise ValueError("three Taylor coefficients are required at a coincident fixed pole")

        def h(a, n):
            t = acb_series([acb(a), 1], prec=n)
            return self.profile_jet(a, n, ctx.prec) + 4 * signed_epsilon / (1 + t.sqrt()).sqrt()

        fixed = {a: h(a, 1)[0] for a in self.offsets}
        values = []
        for a in nodes:
            t = acb_series([acb(a), 1], prec=2)
            # Partial fractions of S(x)/(x+a)-1. At a coincident pole,
            # first take out R/(x+a_fixed) from S and use a confluent difference.
            poles = [b for b in self.offsets if b != a]
            v = sum((self.residues[b] * fixed[b] / (t - b) for b in poles), acb_series([], prec=2))
            if a in self.residues:
                ha = h(a, 3)
                regular = self.constant - t + sum(self.residues[b] / (b - t) for b in poles)
                v += regular * ha - self.residues[a] * acb_series([ha[1], ha[2]], prec=2)
            elif a:
                v += h(a, 2) * prod(-t - z for z in self.zeros) / prod(b - t for b in poles)
            # At zero S(-t)=O(t²) and h(t) is bounded along the positive ray.
            values.append((v[0], v[1]))
        return acb_mat(
            [
                [
                    arb.pi()
                    / 2
                    * (-values[i][1] if i == j else (values[i][0] - values[j][0]) / (acb(b) - a))
                    for j, b in enumerate(nodes)
                ]
                for i, a in enumerate(nodes)
            ]
        )

    def check_metric(self, poles, co, correction, epsilon, gap):
        if not epsilon >= 0:
            raise ValueError("density radius must be nonnegative")
        lower, upper = (
            projected_gram(poles, co, lambda a, sign=sign: self.gram(a, sign * epsilon))
            for sign in (-1, 1)
        )
        return metric_inertia(lower, upper, correction, 2, gap)


def metric_certificate(witness, epsilon, gap):
    import hashlib
    import json

    from ccf2_displacement_moments import ProfileMoments
    from ccf2_interval_proof import FIXTURE
    from ccf2_phase_energy import read_proposal
    from ccf2_phase_metric import conjugates

    raw = FIXTURE.read_bytes()
    model = ProfileMoments.from_model(json.loads(raw)["profile"])
    w = read_proposal(witness)
    g = DisplacementGram(
        model, [0, 0, *conjugates(w["weight_poles"])], [-20, *conjugates(w["weight_zeros"])]
    )
    result = g.check_metric(w["poles"], w["co"], w["X"], epsilon, gap)
    result.update(
        fixture_sha256=hashlib.sha256(raw).hexdigest(),
        witness_sha256=hashlib.sha256(witness.read_bytes()).hexdigest(),
        density_tube_assumed=str(epsilon),
        unstable_spectral_count_verified=False,
    )
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from ccf2_interval_proof import FIXTURE

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "witness", type=Path, nargs="?", default=FIXTURE.with_name("ccf2_displacement_metric.json")
    )
    cli.add_argument("--bits", type=int, default=384)
    cli.add_argument("--gap", type=float, default=0.4)
    args = cli.parse_args()
    with ctx.workprec(args.bits):
        print(
            json.dumps(metric_certificate(args.witness, arb("1e-10").upper(), args.gap), indent=2)
        )
