# Two unstable self-similar profiles for the inviscid CCF equation

This repository accompanies Vardan Grigoryants’ computer-assisted proof for two smooth odd profiles of the Córdoba–Córdoba–Fontelos equation. It contains the manuscript, frozen profile coefficients, interval bounds, Python verifiers and Lean proofs of the finite certificate inequalities. The intervals below are open. The count is algebraic in the weighted odd physical space after removing spatial dilation and blow-up-time translation.

| Profile | Similarity exponent \(\lambda\) | Physical growing rates \(\mu\) | Count |
| --- | --- | --- | ---: |
| CCF1 | (0.60573337334936, 0.60573402916168) | (0.36464227, 0.36585768) | 1 |
| CCF2 | (0.47132422775378, 0.47132422777560) | (0.3384725380, 0.3440725382) and (0.7210983858, 0.7254983860) | 2 |

All three eigenvalues are real and simple. The stationary enclosures are local in the normalized charts specified in the paper. [Compiled paper](paper/ccf-profiles.pdf) · [LaTeX source](paper/main.tex)

## Reproduce the certificate arithmetic

Use 64-bit Linux, CPython 3.11 and binary wheels for NumPy, SciPy and python-flint. From a fresh checkout run

~~~sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make verify PYTHON=python
~~~

This verifies the frozen data checksums and runs both certificate checks. For CCF1 the runner uses exact rational arithmetic to recheck the final Newton, spectral disk, Riesz projection and global count inequalities against archived enclosures. The CCF2 runner reads the signed spatial rows, interpolation and profile bounds, checks their connection to the dyadic data, and recomputes the stationary and spectral implications. Its JSON output includes the flag for stationary existence and the weighted odd unstable count. Both runners set the numerical thread counts to one. The arithmetic helper they use is included here. [CCF1 proof and data](docs/ccf-flux-matching.md) · [CCF2 proof and data](docs/ccf2-proof.md)

## Regenerate numerical bounds

The following commands perform new interval calculations. The CCF1 stages can be run separately as well as in sequence.

~~~sh
python scripts/replay_ccf1.py stationary
python scripts/replay_ccf1.py disk
python scripts/replay_ccf1.py metric
python scripts/replay_ccf1.py exterior
python scripts/replay_ccf1.py full
~~~

For CCF2, start with an interior row if you want to test the high-precision spatial calculation. The remaining modes control which intermediate bounds are regenerated before the final check. Supply a new or empty work directory to retain the outputs.

~~~sh
python scripts/replay_ccf2.py --mode sample --workdir build/interior-row
python scripts/replay_ccf2.py --mode spectrum --workdir build/ccf2-spectrum
python scripts/replay_ccf2.py --mode rows --workdir build/ccf2-rows
python scripts/replay_ccf2.py --mode combined --workdir build/ccf2-combined
python scripts/replay_ccf2.py --mode deep --workdir build/ccf2-deep
~~~

The CCF2 deep run starts from four fixed witnesses and regenerates the intermediate interval data. The longer stages use dense matrices, including the CCF1 2,703-coordinate profile inverse and the CCF2 1,935-node dyadic preconditioner. The CCF2 row calculation covers 2,229 finite targets and both ends. Budget substantially more memory and CPU time for these stages than for the certificate arithmetic. The branch notes detail the data used by each stage. [CCF1 replay guide](docs/ccf1-replay.md) · [CCF1 local spectral proof](docs/ccf-contour.md) · [CCF1 global count](docs/ccf-displacement.md) · [CCF2 replay guide](docs/ccf2-replay.md)

## Check the Lean proofs

With Elan on your path, run `make lean` from the repository root. The project pins Lean 4.31.0 and uses its standard library. The command builds the proofs and asks Lean to compare their constants with exact rational endpoints read from the archived certificates.

Lean checks the Newton inequalities for both profiles, the CCF1 spectral homotopy bound, the CCF2 derivative budget and density tolerance, and the multiplicity argument given the disk counts and global index bounds. The manuscript and interval programs supply the analytic estimates for the whole-line equation. [Lean source and theorem guide](lean/README.md)

## Build the paper

Install pdfLaTeX with the standard AMS, geometry, graphicx, booktabs and hyperref packages. The vector figure is committed, so the paper builds without the numerical environment.

~~~sh
make paper
make arxiv
~~~

The compiled paper is written to `paper/ccf-profiles.pdf`. The arXiv source archive is `build/ccf-profiles-arxiv.tar.gz`. It unpacks to `main.tex` and `profiles.pdf`. Run pdfLaTeX twice on `main.tex` to resolve the internal references. To regenerate the figure from the two coefficient records, install `requirements-figure.txt` in the Python environment and run `make figure PYTHON=python`.

## Verification performed for this release

Both certificate replays were run with the pinned numerical packages in an isolated CPython 3.11 environment. The CCF1 whole-line residual, exterior exclusion and 512-cell global metric were independently regenerated. The global metric returned negative index one and a strict Gram margin above 0.63983. For CCF2, fresh calculations reproduced the profile field, flux reduction, inverse projection, inertia, trial-plane tests and the 14,015-cell energy estimate. The interior-row smoke test integrated output 1328. These runs supplement the archived enclosures used by the fast replays. A complete fresh run of every stationary and spectral quadrature is outside the verification recorded here.

## Source and attribution

The numerical material was extracted from the omnibias CCF research workspace. Input digests are listed in [SHA256SUMS](SHA256SUMS). The repository includes the verified-arithmetic source used by the long checks. Original copyright notices and license texts are retained. The manuscript bibliography credits the earlier analytical and numerical work. [Notices](NOTICE) · [Numerical code license](LICENSE) · [Vendored arithmetic license](packages/omnibias-core/LICENSE)
