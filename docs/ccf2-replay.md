# Replaying the CCF2 certificate

The command below checks the stationary existence enclosure and the two real, algebraically simple growth rates in the weighted odd symmetry quotient. Run it from the repository root. An absolute path to the script also works from any other directory.

```sh
python scripts/replay_ccf2.py
```

The program writes its proof record as JSON to standard output and timings to standard error. The entry point checks the CCF2 input-file checksums before running any stage. The default computation reads the two stored signed-row sweeps, checks every batch, includes both limiting rows, and recomputes the norm and residual bound of the 1,935-node dyadic preconditioner. It performs the Newton radii inequalities, compares the resulting density tube with the spectral tube, checks the compatibility and bounds of the dissipation, inertia and physical trial records, repeats the two disk separation tests from their Gram enclosures, and independently encloses six physical flux quotients of the certified density. In every mode Arb checks that the computed rate and both growth intervals lie strictly inside the outward-rounded intervals stated in the manuscript. [Proof](ccf2-proof.md) · [Input checksums](../scripts/ccf2-inputs.sha256) · [Archived output](benchmarks/ccf2_stationary_contraction.json)

## Inputs and numerical environment

The coefficient archive fixes the approximate profile. The corrected profile enclosed by the proof has similarity exponent between 0.47132422775378 and 0.47132422777560. Two disjoint spectral disks and a negative-index-two bound exhaust the open right half-plane. The physical eigenspaces have growth rates in (0.3384725380, 0.3440725382) and (0.7210983858, 0.7254983860). [Coefficients](benchmarks/ccf2_polished_modes.json) · [Profile inclusion](ccf2-stationary-contraction.md) · [Mode enclosures](ccf2-local-spectrum.md) · [Global count](ccf2-displacement.md)

Python 3.11, NumPy, SciPy and python-flint suffice for the replay modes. The isolated test used Python 3.11.0, NumPy 2.4.6, SciPy 1.16.3 and python-flint 0.9.0. The driver loads the two bundled interval-arithmetic modules from `packages/omnibias-core/src` and sets BLAS to one thread. Binary64 steps assume round-to-nearest IEEE arithmetic and conventional binary64 or more accurate BLAS reductions. Install the repository's requirements in a virtual environment before running. [Replayer](../scripts/replay_ccf2.py)

## Regenerating selected interval bounds

Choose an empty directory for `--workdir` to retain freshly computed receipts, an extracted copy of the charts and an isolated benchmark directory. The driver composes the final theorem using any regenerated receipts. Other bounds, including the center residual inputs, curvature, tail estimates and flux-reduction receipt, are read from the distributed archive. The reusable origin, crest and exterior field charts and the 2,229 finite target coordinates are frozen inputs to these regeneration modes. Their archive checksum is checked on extraction and the three chart digests are matched against the energy receipt. [Field charts and target nodes](benchmarks/ccf2_stationary_replay_inputs.zip) · [Dyadic preconditioner](benchmarks/ccf2_stationary_hat_dyadics.npz)

| Command option | Fresh work beyond the default replay |
| --- | --- |
| `--mode sample` | Integrates the complete signed functional at interior output index 1328, using the coarse quadrature. The final theorem still uses the complete archived sweeps. |
| `--mode rows` | Rebuilds the hat bound, interpolation mesh, all 2,231 signed-output rows including the two limits, and a sharper sweep on indices 1200–1559. Checks the regenerated mesh bytes, then uses the new rows and interpolation in the theorem. |
| `--mode spectrum` | Regenerates the continuous Gram inertia, the independent negative-plane test, the dissipation estimate on 14,015 finite cells and both rays, and the local disk estimates on 7,878 finite cells and both rays. Uses all four new receipts in the theorem. |
| `--mode combined` | Runs both the complete stationary-row and the spectral regeneration before composing their results. |

```sh
python scripts/replay_ccf2.py --mode sample --workdir ccf2-sample
python scripts/replay_ccf2.py --mode spectrum --workdir ccf2-spectrum
python scripts/replay_ccf2.py --mode combined --workdir ccf2-combined
```

The reference metric's 47 observation functionals and its correction matrix, and the trial displacements giving the two local disks, are archived mathematical inputs. Their discovery histories and any optimization software are unnecessary for the interval checks. [Metric data](benchmarks/ccf2_displacement_metric.json) · [Rational trials](benchmarks/ccf2_local_trials.json)

The original field-chart generator is included for checking the chart archive independently. In the repository root, set `PYTHONPATH=packages/omnibias-core/src` and run the following commands with a destination directory of your choice. The energy record lists the three reference chart digests in left, peak and right order.

```sh
export PYTHONPATH=packages/omnibias-core/src
mkdir -p regenerated-charts
python benchmarks/ccf2_displacement_chart.py regenerated-charts/left.jsonl --left -30 --right 1 --order 64
python benchmarks/ccf2_displacement_chart.py regenerated-charts/peak.jsonl --left 1 --right 3 --order 32
python benchmarks/ccf2_displacement_chart.py regenerated-charts/right.jsonl --left 3 --right 55 --order 32
```

## Starting from the four mathematical inputs

```sh
python scripts/replay_ccf2.py --mode deep --workdir ccf2-deep
```

Deep mode admits four data files to its private proof tree. These are the polished profile coefficient archive, the displacement metric, the two rational trial functions and the dyadic normalized-hat preconditioner. Each is a freely chosen mathematical witness checked by the subsequent inequalities. Their SHA-256 values are in the input manifest. Deep mode derives every field chart and numerical enclosure consumed by the stationary and spectral arguments. The distribution's archived row values, field charts, disk receipts and curvature estimates are excluded from this private tree. [Four witness fingerprints](../scripts/ccf2-inputs.sha256) · [Numerical pipeline](../scripts/replay_ccf2.py)

The following table identifies the command-line producers. Names below abbreviate the files `benchmarks/ccf2_<name>.py`. The driver redirects output into the fixture-relative directory used by subsequent producers and shares the bundled interval arithmetic. Chart commands write their JSONL to the path supplied as their first argument.

| Fresh bound | Producer and parameters |
| --- | --- |
| Raw Hilbert field, density and drift; normalized flux bounds; independent interval for the exact rate | `interval_proof --bits 1536`, `flux_reduction --bits 1536`, `flux_rate` |
| Coarse projection, nonlinear derivative and curvature, absolute origin remainder and the exterior beyond the last cutoff | `inverse_projection`, `continuum_curvature`, `far_defect --exponent 68 --bits 1280` |
| Signed origin remainder and central patch defect on `[1/8, 2^17]` | `center_origin_signed`, `patch_flux 1/8 131072 --degree 80 --bits 384 --tolerance 1e-18` |
| Exterior patch defects on `[2^17,2^18]` and `[2^18,2^68]` | `center_outer --start 17 --end 18 --subdivisions 16 --degree 40 --n-moments 96 --bits 256`, then `center_outer` with its defaults |
| Weighted exterior response and joined center defect | `center_outer_response --start 17`, `center_whole_line` |
| Auxiliary Schur comparison, recomputed from a newly constructed proposal | `inverse_schur --aligned-refinements 1 --linear --power 12 --save-matrices DIR`, then the same invocation replacing `--save-matrices DIR` by `--signed-candidate DIR/candidate.npy`. Run `continuum_lift` on the resulting interval receipt. |
| Three full spatial field charts | The preceding three `displacement_chart` commands, at 256-bit precision and tolerance `2e-10` |
| Inertia, spectral disk and stationary bounds | The four spectral stages and both complete row sweeps described above, using the freshly generated charts and mesh |

The driver assembles the curvature/origin and far-tail JSON objects into the two input fields used by the original center checker. This operation copies bounds without arithmetic. The numerical code for every claim-driving enclosure is included. The construction of the four input witnesses, such as fitting the floating-point profile or optimizing the metric, precedes the proof and is unnecessary for validating its conclusions. [Center checker](../benchmarks/ccf2_center_whole_line.py) · [Stationary radii and spectral composition](../benchmarks/ccf2_stationary_contraction.py)
