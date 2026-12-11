# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-omnibias-Commercial
# Copyright (C) 2026 Derivon
"""Enclose the CCF2 right trial plane in the exact corrected phase metric."""

from ccf2_displacement_gram import DisplacementGram
from ccf2_phase_metric import conjugates
from ccf_outer_metric import real_matrix
from flint import acb, acb_mat, arb, arb_mat, ctx


class ZeroProfile:
    def moments(self, t, *, phase=False):
        return 0 * t


def coordinates(representatives, rows):
    width = sum(1 + bool(a.imag) for a in representatives)
    if not len(rows) or any(len(row) != width for row in rows):
        raise ValueError("coefficient count differs from pole dictionary")
    columns = []
    i = 0
    for a in representatives:
        is_complex = bool(a.imag)
        b = [acb(float(v[i]), -float(v[i + 1]) if is_complex else 0) for v in rows]
        if is_complex:
            b = [z / 2 for z in b]
            columns.extend([b, [z.conjugate() for z in b]])
        else:
            columns.append(b)
        i += 1 + is_complex
    return columns


def real_part(a):
    return arb_mat([[a[i, j].real for j in range(a.ncols())] for i in range(a.nrows())])


def bracket(mean, e1, e2):
    out = arb_mat(mean.nrows(), mean.ncols())
    for i in range(out.nrows()):
        for j in range(out.ncols()):
            loss = (e1[i, i].abs_upper() * e2[j, j].abs_upper()).sqrt()
            out[i, j] = mean[i, j] + arb(0, loss.upper())
    return out


def plane(profile, fit, trial, eps):
    if not (eps >= 0 and len(trial["coefficients"]) == 2):
        raise ValueError("two trial columns and a nonnegative density radius required")
    roots = conjugates(fit["weight_zeros"])
    poles = conjugates(fit["weight_poles"])

    def offsets(reps):
        return [v for a in map(complex, reps) for v in ((a, a.conjugate()) if a.imag else (a,))]

    a = [*offsets(trial["poles"]), 1 + 0j]
    b = offsets(fit["poles"])
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        raise ValueError("the phase reference or a sensor was duplicated")
    geom = DisplacementGram(profile, [-20, *roots], poles)
    basis = coordinates(trial["poles"], trial["coefficients"])
    obs_basis = acb_mat(coordinates(fit["poles"], fit["co"]))

    # A real reference coefficient makes sum c_a h_a vanish for the unknown true profile.
    def hbox(k):
        h = geom.profile_jet(k, 1, ctx.prec)[0]
        z = acb(k).sqrt()
        e = (
            2
            / arb.pi()
            * eps
            * abs(z)
            / z.real
            * min(arb(3), (arb.pi() / (arb(2) * abs(z)).sqrt()).upper())
        ).upper()
        return h + acb(arb(0, e), arb(0, e) if k.imag else 0)

    hs = [hbox(k) for k in a]
    basis.append(
        [
            -sum((v[i] * h).real for v, h in zip(basis, hs[:-1], strict=True)) / hs[-1].real
            for i in range(len(basis[0]))
        ]
    )
    mode_basis = acb_mat(basis)
    b0 = real_part(mode_basis.transpose() * geom.gram(a, arb(0)) * mode_basis)
    env = ZeroProfile()
    eg = DisplacementGram(env, [-20, *roots], poles)
    e0 = real_part(mode_basis.transpose() * eg.gram(a, eps) * mode_basis)
    sensor_env = DisplacementGram(env, [0, 0, *poles], [-20, *roots])
    el = real_part(obs_basis.transpose() * sensor_env.gram(b, eps) * obs_basis)
    # x/[(x+a)(x+b)] is integrated via the same divided difference with S=x.
    cn = list(dict.fromkeys([*a, *b]))
    mixed = DisplacementGram(profile, [0], [])
    mixed.jets = geom.jets
    joint = mixed.gram(cn, arb(0))
    ii = {t: i for i, t in enumerate(cn)}
    cross = acb_mat([[joint[ii[k], ii[node]] for node in a] for k in b])
    mean = real_part(obs_basis.transpose() * cross * mode_basis)
    obs = bracket(mean, el, e0)
    base = bracket(b0, e0, e0)
    metric = base + obs.transpose() * real_matrix(fit["X"]) * obs
    if not (metric.nrows() == 2 and metric[0, 0] < 0 and metric.det() > 0):
        raise ArithmeticError(f"right plane unresolved {metric}")
    return metric, base, obs


def certificate():
    import hashlib
    import json

    from ccf2_displacement_moments import ProfileMoments
    from ccf2_interval_proof import FIXTURE
    from ccf2_phase_energy import read_proposal

    metric = FIXTURE.with_name("ccf2_displacement_metric.json")
    trials = FIXTURE.with_name("ccf2_local_trials.json")
    trial = json.loads(trials.read_bytes())
    trial["poles"] = [complex(*p) for p in trial["poles"]]
    profile = ProfileMoments.from_model(json.loads(FIXTURE.read_bytes())["profile"])
    signed, _, _ = plane(profile, read_proposal(metric), trial, arb("1e-10").upper())
    return {
        **{
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in (
                ("fixture_sha256", FIXTURE),
                ("metric_sha256", metric),
                ("trial_sha256", trials),
            )
        },
        "conditional_density_radius": "1e-10",
        "signed_trial_gram": [[str(signed[i, j]) for j in range(2)] for i in range(2)],
        "determinant_lower": str(signed.det().lower()),
        "negative_plane_dimension": 2,
    }


if __name__ == "__main__":
    import json

    with ctx.workprec(384):
        print(json.dumps(certificate(), indent=2))
