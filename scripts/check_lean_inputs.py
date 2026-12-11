#!/usr/bin/env python3
"""Check the Lean constants against exact rational endpoints of the archived balls."""

import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from replay_ccf1 import DATA, ROOT, ball, read, transcript


def rational(value):
    q = Fraction(value)
    return f"({q.numerator} / {q.denominator} : Rat)"


def main():
    examples = ["import CCFCertificates", "open CCF"]

    def compare(lower, upper):
        examples.append(f"example : {lower} ≤ {upper} := by decide +kernel")

    def check_upper(field, value):
        compare(rational(ball(value)[1]), field)

    ccf1 = read("ccf_whole_line_cpu.json")
    log = (DATA / ccf1["replay_transcript"]).read_text()
    for field, key in {
        "residual": "preconditioned_residual_upper",
        "defect": "linear_defect_upper",
        "inverseNorm": "preconditioner_norm_upper",
        "curvature": "second_derivative_norm_upper",
    }.items():
        compare(rational(transcript(log, key)[1]), f"ccf1Radii.{field}")

    lo, hi = ccf1["profile"]["newton_ball_radius_between"]
    compare("ccf1Radii.radiusLo", rational(lo))
    compare(rational(hi), "ccf1Radii.radiusHi")
    for field, key in {
        "retainedDefect": "retained_defect_upper",
        "discardedNorm": "discarded_norm_upper",
        "signedNumerator": "signed_numerator_upper",
    }.items():
        check_upper(f"ccf1Disk.{field}", ccf1["physical_complex_disk"][key])

    ccf2 = read("ccf2_stationary_contraction.json")
    lift = read("ccf2_stationary_hat.json")
    spectral = read("ccf2_branch_implication.json")
    curvature = read("ccf2_continuum_bounds.json")["whole_line_curvature_and_velocity_projection"]
    for field, value in {
        "ccf2Radii.residual": lift["center_image_upper"],
        "ccf2Radii.defect": ccf2["whole_line_inverse_defect_upper"],
        "ccf2Radii.inverseNorm": lift["norm_upper"],
        "ccf2Radii.curvature": curvature["second_derivative_norm_upper"],
        "ccf2Rows.signedRows": ccf2["finite_source_row_upper"],
        "ccf2Rows.unresolvedOutputs": ccf2["unresolved_output_transfer_upper"],
        "ccf2Rows.omittedSources": ccf2["truncated_source_transfer_upper"],
        "ccf2DensityError": ccf2["density_error_upper"],
    }.items():
        check_upper(field, value)

    radius = rational(spectral["if_stationary_log_radius_at_most"])
    for label in ("radiusLo", "radiusHi"):
        examples.append(f"example : ccf2Radii.{label} = {radius} := by decide +kernel")
    for record in (ccf2, lift):
        lo, hi = ball(record["log_density_radius"])
        compare(rational(lo), radius)
        compare(radius, rational(hi))
    tube = rational(spectral["assumes_smooth_stationary_profile_in_density_tube"])
    examples.append(f"example : ccf2SpectralTube = {tube} := by decide +kernel")

    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "ArchivedInputs.lean"
        source.write_text("\n".join(examples) + "\n")
        subprocess.run(["lake", "env", "lean", str(source)], cwd=ROOT / "lean", check=True)
    print(f"Lean checked {len(examples) - 2} comparisons with archived certificate inputs.")


if __name__ == "__main__":
    main()
