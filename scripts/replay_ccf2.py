#!/usr/bin/env python3
"""Check the CCF2 whole-line stationary inclusion and physical index-two certificate."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
ARCHIVE = ROOT / "docs" / "benchmarks"
VENDOR = ROOT / "packages" / "omnibias-core" / "src"
ZIP_HASH = "f73f90242e2785486e07a4411f2a10c70cfb1731421df8a4cce49236f6206e94"
NODE_HASH = "ae11ca7d835277623d459d4cc90abe4fb3b1d47da7757d548a4035ec2754fc6e"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


PROPOSALS = {
    "ccf2_polished_modes.json",
    "ccf2_displacement_metric.json",
    "ccf2_local_trials.json",
    "ccf2_stationary_hat_dyadics.npz",
}


def check_inputs(only=None):
    manifest = ROOT / "scripts" / "ccf2-inputs.sha256"
    for line in manifest.read_text().splitlines():
        fingerprint, filename = line.split("  ", 1)
        if only is not None and filename not in only:
            continue
        if sha(ARCHIVE / filename) != fingerprint:
            raise ValueError(f"CCF2 input checksum differs: {filename}")


def inputs(directory):
    archive = ARCHIVE / "ccf2_stationary_replay_inputs.zip"
    if sha(archive) != ZIP_HASH:
        raise ValueError("CCF2 chart archive checksum differs")
    directory.mkdir()
    charts = [directory / f"{name}.jsonl" for name in ("left", "peak", "right")]
    nodes = directory / "targets.npy"
    with zipfile.ZipFile(archive) as z:
        for file in [*charts, nodes]:
            file.write_bytes(z.read(file.name))
    energy = json.loads((ARCHIVE / "ccf2_displacement_energy.json").read_text())
    if [sha(path) for path in charts] != energy["cached_chart_sha256"]:
        raise ValueError("CCF2 archived field chart checksum differs")
    return charts, nodes


def check_theorem(proof):
    from flint import arb, ctx

    if (
        proof["stationary_existence_verified"] is not True
        or proof["weighted_odd_unstable_algebraic_count"] != 2
    ):
        raise ArithmeticError("CCF2 stationary existence or global count failed")
    expected = [
        ("0.47132422775378", "0.47132422777560"),
        ("0.3384725380", "0.3440725382"),
        ("0.7210983858", "0.7254983860"),
    ]
    actual = [proof["similarity_rate_interval"], *proof["real_simple_growth_intervals"]]
    if len(actual) != len(expected):
        raise ArithmeticError("expected a similarity interval and two growth intervals")
    with ctx.workprec(192):
        for pair, (low, high) in zip(actual, expected, strict=True):
            left, right = (arb(value) for value in pair)
            if not arb(low) < left < right < arb(high):
                raise ArithmeticError(
                    f"replayed enclosure misses the paper's interval ({low}, {high})"
                )


def run(args):
    deep = args.mode == "deep"
    check_inputs(PROPOSALS if deep else None)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(VENDOR),
    )
    with tempfile.TemporaryDirectory(prefix="ccf2-replay-") as tmp:
        if args.workdir:
            out = args.workdir.resolve()
            out.mkdir(parents=True, exist_ok=True)
            if any(out.iterdir()):
                raise ValueError("choose an empty output directory")
        else:
            out = Path(tmp)
        # A private repository layout lets the original programs compose new
        # receipts through their fixture-relative paths. Never modify an input.
        root = out / "work"
        records = root / "docs" / "benchmarks"
        if args.mode != "fast":
            root.mkdir()
            shutil.copytree(
                BENCH, root / "benchmarks", ignore=shutil.ignore_patterns("__pycache__")
            )
            records.mkdir(parents=True)
            for path in ARCHIVE.glob("ccf2_*"):
                if not deep or path.name in PROPOSALS:
                    (records / path.name).symlink_to(path)
        else:
            root = ROOT

        def stage(name, *options, output):
            start = time.monotonic()
            dest = Path(output)
            partial = dest.with_suffix(dest.suffix + ".partial")
            command = [
                sys.executable,
                "-s",
                str(root / "benchmarks" / f"ccf2_{name}.py"),
                *map(str, options),
            ]
            print(f"Running ccf2_{name}", file=sys.stderr, flush=True)
            with partial.open("wb") as f:
                subprocess.run(command, check=True, cwd=root, stdout=f, env=env)
            partial.replace(dest)
            print(f"Verified {name} in {time.monotonic()-start:.2f} s", file=sys.stderr, flush=True)

        if deep:
            # No bound receipts or field charts are mounted into the private
            # tree. All subsequent consumers read the outputs produced below.
            def receipt(name, *options, producer=None):
                stage(producer or name, *options, output=records / f"ccf2_{name}.json")

            receipt("interval_certificate", "--bits", 1536, producer="interval_proof")
            receipt("flux_reduction", "--bits", 1536)
            receipt("flux_rate")
            receipt("inverse_projection")
            curvature = out / "curvature.json"
            far = out / "far.json"
            stage("continuum_curvature", output=curvature)
            stage("far_defect", "--exponent", 68, "--bits", 1280, output=far)
            combined = {
                "fixture_sha256": sha(records / "ccf2_polished_modes.json"),
                "whole_line_curvature_and_velocity_projection": json.loads(curvature.read_text()),
                "far_defect": json.loads(far.read_text()),
            }
            (records / "ccf2_continuum_bounds.json").write_text(json.dumps(combined))
            receipt("center_origin_signed")
            receipt(
                "patch_flux", "1/8", 131072, "--degree", 80, "--bits", 384, "--tolerance", "1e-18"
            )
            receipt(
                "center_outer_17",
                "--start",
                17,
                "--end",
                18,
                "--subdivisions",
                16,
                "--degree",
                40,
                "--n-moments",
                96,
                "--bits",
                256,
                producer="center_outer",
            )
            receipt("center_outer")
            receipt("center_outer_response_17", "--start", 17, producer="center_outer_response")
            receipt("center_whole_line")
            schur = ["--aligned-refinements", 1, "--linear", "--power", 12]
            matrices = out / "schur"
            stage(
                "inverse_schur",
                *schur,
                "--save-matrices",
                matrices,
                output=out / "schur-proposal.json",
            )
            receipt(
                "inverse_schur_signed",
                *schur,
                "--signed-candidate",
                matrices / "candidate.npy",
                producer="inverse_schur",
            )
            receipt("continuum_lift")
            chart_dir = out / "charts"
            chart_dir.mkdir()
            charts = []
            for part, lo, hi, order in [
                ("left", -30, 1, 64),
                ("peak", 1, 3, 32),
                ("right", 3, 55, 32),
            ]:
                path = chart_dir / f"{part}.jsonl"
                stage(
                    "displacement_chart",
                    path,
                    "--left",
                    lo,
                    "--right",
                    hi,
                    "--order",
                    order,
                    "--tolerance",
                    "2e-10",
                    "--bits",
                    256,
                    output=out / f"{part}-chart.log",
                )
                charts.append(path)
            nodes = out / "regenerated.npy"
        elif args.mode != "fast":
            charts, nodes = inputs(out / "charts")
        if args.mode in ("spectrum", "combined", "deep"):
            for name, receipt, opts in [
                ("displacement_gram", "displacement_inertia", []),
                ("displacement_plane", "displacement_plane", []),
                (
                    "phase_energy",
                    "displacement_energy",
                    ["--cells-per-unit", 512, "--charts", *charts],
                ),
                (
                    "local_metric_bounds",
                    "local_metric_bounds",
                    ["--cells-per-unit", 256, "--charts", *charts],
                ),
            ]:
                stage(name, *opts, output=records / f"ccf2_{receipt}.json")
        if args.mode in ("rows", "combined", "deep", "sample"):
            coarse = records / "ccf2_stationary_hat_dyadics.npz"
            base = ["--coarse", coarse, "--targets", nodes, "--charts", *charts]
            if not deep:
                base.extend(["--expect-output-sha256", NODE_HASH])
            if args.mode == "sample":
                stage(
                    "signed_adjoint",
                    *base,
                    "--q-ref",
                    4,
                    "--t-ref",
                    8,
                    "--batch",
                    1,
                    "--start",
                    1328,
                    "--stop",
                    1329,
                    output=out / "interior-row.jsonl",
                )
                sample = [
                    json.loads(line)
                    for line in (out / "interior-row.jsonl").read_text().splitlines()
                ]
                if not (
                    len(sample) == 3
                    and sample[0]["first_output"] == 1328
                    and sample[0]["stop_output"] == 1329
                    and sample[0]["output_sha256"] == NODE_HASH
                    and sample[-1]["first_output"] == 1328
                    and sample[-1]["stop_output"] == 1329
                    and sample[-1]["partial_source_rows_upper"] >= 0
                ):
                    raise ArithmeticError("partial stationary row output is incomplete")
            else:
                regen = out / "regenerated.npy"
                stage("stationary_hat", coarse, output=records / "ccf2_stationary_hat.json")
                stage(
                    "stationary_interpolation",
                    "--charts",
                    *charts,
                    "--tolerance",
                    ".12",
                    "--mesh",
                    regen,
                    output=records / "ccf2_stationary_interpolation.json",
                )
                if not deep and regen.read_bytes() != nodes.read_bytes():
                    raise ValueError("regenerated spatial mesh differs")
                stage(
                    "signed_adjoint",
                    *base,
                    "--q-ref",
                    4,
                    "--t-ref",
                    8,
                    "--batch",
                    16,
                    output=records / "ccf2_stationary_rows_coarse.jsonl",
                )
                stage(
                    "signed_adjoint",
                    *base,
                    "--q-ref",
                    16,
                    "--t-ref",
                    32,
                    "--batch",
                    24,
                    "--start",
                    1200,
                    "--stop",
                    1560,
                    output=records / "ccf2_stationary_rows_refined.jsonl",
                )
        result = out / "ccf2-proof.json"
        stage("stationary_contraction", output=result)
        proof = json.loads(result.read_text())
        check_theorem(proof)
        print(result.read_text(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["fast", "sample", "rows", "spectrum", "combined", "deep"],
        default="fast",
        help="Select the interval bounds to regenerate before composing the proof.",
    )
    parser.add_argument(
        "--workdir", type=Path, help="Keep generated records and logs in this empty directory."
    )
    run(parser.parse_args())
