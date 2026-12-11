"""Plot the archived numerical centers in coordinates that put each peak at one."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

DATA = ROOT / "docs" / "benchmarks"


def centers():
    from ccf_orientation import profile
    from ccf2_patch_score import analytic_correction, compact_fields, profile_components

    first = json.loads((DATA / "ccf_recovered_cpu.json").read_text())
    evaluate = profile(first, np.array(first["coefficients"], dtype=np.longdouble))

    def first_density(y):
        return -evaluate(np.asarray(y, dtype=np.longdouble))[0]

    second = json.loads((DATA / "ccf2_polished_modes.json").read_text())["profile"]
    joins, polynomials, background = profile_components(second)

    def second_density(y):
        y = np.atleast_1d(np.asarray(y, dtype=np.longdouble))
        return -(
            background(y)[0]
            + compact_fields(y, joins, polynomials)[0]
            + analytic_correction(y, second["analytic_correction"])[0]
        )

    return first_density, second_density


def peak_position(density):
    grid = np.geomspace(0.05, 50, 1200)
    i = int(np.argmax(density(grid)))
    if i in (0, len(grid) - 1):
        raise ValueError("Peak outside the plotted search interval")
    optimum = minimize_scalar(lambda x: -float(density(np.array([x]))[0]),
                              bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                              options={"xatol": 1e-12})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    return optimum.x


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.55), sharey=True,
                             gridspec_kw={"width_ratios": [1.35, 1]})
    wide = np.unique(np.r_[np.linspace(0, 2.5, 501), np.linspace(0.92, 1.08, 401)])
    zoom = np.linspace(0.955, 1.045, 401)
    for density, label, color, style in zip(centers(), ("CCF1", "CCF2"),
                                            ("#224F75", "#A73E21"), ("--", "-"), strict=True):
        peak = peak_position(density)
        for ax, x in zip(axes, (wide, zoom), strict=True):
            ax.plot(x, density(x * peak), linestyle=style, color=color, label=label, linewidth=1.6)
    for ax, x in zip(axes, (wide, zoom), strict=True):
        ax.set(xlim=(x[0], x[-1]), xlabel=r"$y/y_{\mathrm{peak}}$", ylim=(0, 8.8))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.4, color="#d8d8d8")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_ylabel(r"$-\Omega(y)$")
    axes[1].set_xticks([0.96, 0.98, 1, 1.02, 1.04])
    fig.tight_layout(pad=0.6, w_pad=1.1)
    fig.savefig(ROOT / "paper" / "profiles.pdf",
                metadata={"Title": "CCF1 and CCF2 numerical profile centers",
                          "CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    main()
