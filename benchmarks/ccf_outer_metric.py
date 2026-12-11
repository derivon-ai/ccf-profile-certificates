# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Certify the inertia of a rational moment correction in the CCF displacement metric.

For x=y², write S(x)=x²((x−3)²+25)²/(x+150)^5, so dy/p=y*S(x)dy.
A Hardy density with an explicitly known transform majorizes the whole
weighted profile error. Partial fractions integrate all the resulting
rational sensor Grams continuously, including the projected phase row.
"""

import argparse
import hashlib
import json

import numpy as np
from ccf_picard_check import potential_values
from ccf_picard_inverse import normalized_inverse_center
from ccf_schur_profile import FIXTURE
from flint import acb, acb_mat, acb_series, arb, arb_mat, ctx


def hardy_transform(blocks, epsilon, root):
    """At positive real sqrt(a), (2/π)∫yρ(y)/(y²+a)dy; also valid as a local jet."""
    # On the real axis the auxiliary density Im(1−iy)^(-1/2) is
    # y / [sqrt(1+y²)*sqrt(2(sqrt(1+y²)+1))]. On either side of y=1
    # its ratio to min(y,y^(-1/2)) is >=1/(2 sqrt(sqrt(2)+1))>1/4.
    return potential_values(blocks, acb(0, 1) * root)[0] + 4 * epsilon / (1 + root).sqrt()


def numerator(x):
    return x**2 * ((x - 3) ** 2 + 25) ** 2


def divided_gram(blocks, epsilon, poles):
    """Bilinear products of analytic 1/(x+a), including the phase row a=0.

    The scalar divided difference of ∫yρ(S/(x+a)−1) resolves each product.
    Its derivative supplies the confluent diagonal without numerical differences.
    """
    fixed = 150
    if ctx.cap < 5:
        raise ValueError("five Taylor coefficients are required at the metric pole")
    if len(set(poles)) != len(poles) or fixed in poles:
        raise ValueError("sensors need distinct denominators different from x+150")
    jet = acb_series([fixed, 1], prec=5)
    hc = hardy_transform(blocks, epsilon, jet.sqrt())
    fixed_moments = [(-1) ** j * hc[j] for j in range(5)]
    numer = numerator(acb_series([-fixed, 1], prec=5))
    values = []
    for a in poles:
        aa = acb_series([acb(a), 1], prec=2)
        if a == 0:
            # S(-a) has a double zero, while h(a) is continuous at zero.
            moment = acb_series([0], prec=2)
        else:
            if not acb(a).sqrt().real > 0:
                raise ValueError("a sensor pole lies on the physical half-line")
            moment = (
                numerator(-aa) / (fixed - aa) ** 5 * hardy_transform(blocks, epsilon, aa.sqrt())
            )
        for k in range(1, 6):
            order = 5 - k
            residue = sum(
                numer[j] * (-1) ** (order - j) / (aa - fixed) ** (order - j + 1)
                for j in range(order + 1)
            )
            moment += fixed_moments[k - 1] * residue
        values.append((moment[0], moment[1]))
    return acb_mat(
        [
            [
                arb.pi()
                / 2
                * (-values[i][1] if i == j else (values[i][0] - values[j][0]) / (acb(b) - acb(a)))
                for j, b in enumerate(poles)
            ]
            for i, a in enumerate(poles)
        ]
    )


def phase_metric(blocks, epsilon, poles, co):
    """Signed projected Gram. Schur minimization preserves density ordering."""
    return projected_gram(poles, co, lambda nodes: divided_gram(blocks, epsilon, nodes))


def projected_gram(poles, co, gram):
    """Convert a bilinear Stieltjes Gram to real sensors and minimize over the phase."""
    nodes, weights = [0j], [[acb(1)] + [acb(0)] * len(co)]
    j = 0
    for a in poles:
        a = complex(a)
        if a == 0:
            raise ValueError("phase is already included separately")
        nodes.append(a)
        if a.imag:
            nodeweights = [
                acb(0),
                *(
                    acb(float(r), -float(i)) / 2
                    for r, i in zip(co[:, j], co[:, j + 1], strict=True)
                ),
            ]
            weights.extend([nodeweights, [z.conjugate() for z in nodeweights]])
            nodes.append(a.conjugate())
            j += 2
        else:
            weights.append([acb(0), *(acb(float(r)) for r in co[:, j])])
            j += 1
    if j != co.shape[1]:
        raise ValueError("sensor count mismatch")
    basis = acb_mat(weights)
    joint = basis.transpose() * gram(nodes) * basis
    if not joint[0, 0].real > 0:
        raise ArithmeticError("unresolved phase norm")
    return arb_mat(
        [
            [
                (joint[i + 1, j + 1] - joint[i + 1, 0] * joint[0, j + 1] / joint[0, 0]).real
                for j in range(len(co))
            ]
            for i in range(len(co))
        ]
    )


def real_matrix(proposal):
    return arb_mat([[arb(float(entry)) for entry in row] for row in proposal])


def mid_array(a):
    return np.array([[float(a[i, j].mid()) for j in range(a.ncols())] for i in range(a.nrows())])


def positive_margin(a):
    return min(
        (a[i, i] - sum(abs(a[i, j]) for j in range(a.ncols()) if i != j)).lower()
        for i in range(a.nrows())
    )


def positive_certificate(a):
    chol = np.linalg.cholesky(mid_array(a))
    c = real_matrix(np.linalg.inv(chol.T))
    return positive_margin(c.transpose() * a * c)


def check(blocks, epsilon, poles, co, x, gap=0.001):
    """Index one and no other metric spectrum below gap on the exact phase slice."""
    if not (
        epsilon >= 0
        and 0 <= gap < 1
        and np.array_equal(x, x.T)
        and np.isfinite(co).all()
        and np.isfinite(x).all()
    ):
        raise ValueError("require a symmetric finite witness and positive precision bounds")
    upper = phase_metric(blocks, epsilon, poles, co)
    lower = phase_metric(blocks, -epsilon, poles, co)
    return metric_inertia(lower, upper, x, 1, gap)


def metric_inertia(lower, upper, x, index, gap):
    """Check a negative subspace and a complementary positive subspace by congruences."""
    if not (
        0 < index < len(x) and 0 <= gap < 1 and np.isfinite(x).all() and np.array_equal(x, x.T)
    ):
        raise ValueError("invalid inertia, gap or symmetric correction")
    low_pos, up_pos = positive_certificate(lower), positive_certificate(upper)
    if not (low_pos > 0 and up_pos > 0):
        raise ArithmeticError("reference sensor Gram positivity unresolved")
    sym = real_matrix(x)
    chol = np.linalg.cholesky(mid_array(upper))
    values, directions = np.linalg.eigh(np.eye(len(x)) + chol.T @ x @ chol)
    v = real_matrix(chol @ directions[:, index:])
    n = real_matrix(chol @ directions[:, :index])
    s = arb(float(gap))
    # Ordered Schur complements G− ≤ G ≤ G+ imply (G+)^-1 ≤ G^-1 ≤ (G−)^-1.
    # The congruence G^-1/2 (I+G^1/2 X G^1/2−s I) G^-1/2 equals (1−s)G^-1+X.
    pos = positive_margin(v.transpose() * ((1 - s) * upper.inv() + sym) * v)
    neg = -positive_margin(-(n.transpose() * (lower.inv() + sym) * n))
    if not (pos > 0 and neg < 0):
        raise ArithmeticError(f"metric inertia unresolved: positive {pos}, negative {neg}")
    return dict(
        sensor_count=len(x),
        negative_index=index,
        positive_gap_lower=float(gap),
        positive_congruence_margin=str(pos),
        negative_quadratic_upper=str(neg.upper()),
        reference_gram_margins=[str(low_pos), str(up_pos)],
        proposal_metric_values=values[:3].tolist(),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("witness")
    cli.add_argument("--gap", type=float, default=0.001)
    args = cli.parse_args()
    ctx.prec = 256
    pub = json.loads(FIXTURE.with_name("ccf_whole_line_cpu.json").read_text())
    if hashlib.sha256(FIXTURE.read_bytes()).hexdigest() != pub["profile_fixture_sha256"]:
        raise ValueError("profile proof fixture differs")
    eps = arb(str(pub["profile"]["density_weighted_error_upper"])).upper()
    blocks, _, _ = normalized_inverse_center(json.loads(FIXTURE.read_text()))
    with np.load(args.witness, allow_pickle=False) as w:
        result = check(blocks, eps, w["poles"], w["co"], w["X"], args.gap)
    with open(args.witness, "rb") as witness:
        result["witness_sha256"] = hashlib.sha256(witness.read()).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
