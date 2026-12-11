# Reproducing the CCF1 certificate

The Newton ball selects the stationary profile with point gauge \(\Omega(1/2)=-1/20\). In the weighted odd physical quotient with \(\sigma=11/20\), removal of the symmetry rates \(0,1\) leaves exactly one growing eigenvalue, real and algebraically simple. The stationary rate satisfies \(0.60573337334936<\lambda<0.60573402916168\) and the growing rate satisfies \(0.36464227<\mu<0.36585768\). [Stationary inclusion](ccf-flux-matching.md#whole-line-inverse-for-the-normalized-profile) · [Local algebraic count and Riesz localization](ccf-contour.md#transferring-the-disk-count-to-the-continuum) · [Global physical count](ccf-displacement.md#whole-line-test-for-a-rational-metric)

## Recorded enclosures

From the repository root, run the following with a standard Python 3.11 interpreter.

```sh
python -IS scripts/replay_ccf1.py records
```

This reads the published interval records and the frozen witness bytes. It checks fixture hashes and proposal agreement, including the recorded matrix fingerprints, then evaluates the final rational inequalities for the Newton ball, disk homotopy, inverse, projected velocity, Riesz radius and exterior cutoff. It checks the strict signs and index in the full-space metric record. The spatial quadratures, Taylor bounds, Gram enclosures and retained winding are inputs in this mode. The code evaluates decimal endpoints as rational numbers. [Runner](../scripts/replay_ccf1.py) · [Whole-line interval record](benchmarks/ccf_whole_line_cpu.json) · [Stationary and local transcript](benchmarks/ccf_whole_line_replay.txt) · [Global Gram record](benchmarks/ccf_global_replay.json)

## Rebuild from profile and mode coefficients

Use the pinned dependencies in the repository requirements. The runner sets each supported BLAS thread setting to one before importing numerical libraries. The reference record uses CPython 3.11.0, NumPy 2.4.6, SciPy 1.16.3 and python-flint 0.9.0 on an IEEE binary64 host. Sparse and dense interval calculations use the two bundled Apache-licensed arithmetic modules. CVXPY is used by an optional historical search for a metric proposal. The archived coefficient proposal suffices for this rebuild.

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/replay_ccf1.py full
```

The full run recomputes the interval Newton inclusion at 160 bits and reference refinement 64. It checks the newly obtained root radius and the density, drift, rate and Lipschitz enclosures against the boxes used by the global proof. It passes the regenerated bounds into the local physical pencil, recomputes the discarded inverse, the degree-five local disk at source refinement 32 and the Riesz localization, then checks an index-one strictly dissipative metric and the exterior estimate at 512 cells per interior log unit. The profile has 2,703 retained coordinates. The local spectral disk has 2,162. Each real dense binary64 matrix of these sizes occupies approximately 56 and 36 MiB, respectively, and the rebuild holds multiple matrices and interval endpoints simultaneously. The program streams refined source calculations. Actual peak memory and elapsed time depend on stage and host.

Each expensive stage can also run separately. In this case the complementary steps use the archived enclosures.

```sh
.venv/bin/python scripts/replay_ccf1.py stationary
.venv/bin/python scripts/replay_ccf1.py disk
.venv/bin/python scripts/replay_ccf1.py metric
.venv/bin/python scripts/replay_ccf1.py exterior
```

The input profile, mode, far-frequency proposal and global metric are the exact archived fixtures. The complex continuum disk plus the negative index and dissipation bound establish the physical count. The optional independent real-endpoint orientation test and the finer exterior check can be rebuilt with the original entry points.

```sh
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/packages/omnibias-core/src"
.venv/bin/python benchmarks/ccf_full_contraction.py --reference 64 --bits 160 --real-refinement 32 --contour-refinement 32
.venv/bin/python benchmarks/ccf_exterior_displacement.py --cells-per-unit 4096 --right 64
```

## Reproduction checks on the standalone tree

An isolated standard-library run from a fresh copy passed the record replay in 0.76 s wall time. An altered record failed its SHA-256 check. Replacing its manifest entry as well still made the zero Gram margin fail the mathematical check. A separate import audit resolved the benchmark modules and both interval helpers from this tree. The 512-cell exterior rebuild returned an error norm upper bound of 0.20492682612, adjoint norm upper bound of 45.09556152 and gain at radius 64 below 0.909544975. It completed in 4 min 4 s elapsed and 18.73 s user CPU on a shared host, with peak resident memory of 92,040 KiB.
