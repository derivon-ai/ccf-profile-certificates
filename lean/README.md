# Lean checks for the two CCF profiles

From this directory, run `lake build`. The project pins Lean 4.31.0, uses
Lean's core library, and has no external package dependencies. With elan,
running the command here selects the version in `lean-toolchain`.

## Exact bounds

[Bounds.lean](CCFCertificates/Bounds.lean) represents the outward bounds as
rational numbers. Its two Newton tests evaluate the image bound
`Y + Z*r + b*H*r²/2` and the Lipschitz bound `Z + b*H*r` at the upper
endpoint of the tested radius interval. The image must fit below the lower
endpoint, and the Lipschitz bound must be strictly below one. The generic theorem `RadiiBounds.at_radius` transfers these two strict
checks to every radius between the endpoints by monotonicity. The two other
CCF2 tests add the signed-row, interpolation and tail errors and compare
the stationary density error with the spectral tube radius.

For CCF1, the local continuum contour transfer uses the inequality
`e + n/(1-z) < 1`, where `z` bounds the finite inverse defect. Rounding
the three inputs outward before forming this expression gives the upper
bound 0.602822. The original verifier keeps more digits. All closed
rational comparisons use Lean's kernel reduction.

## Algebraic multiplicity

[Spectrum.lean](CCFCertificates/Spectrum.lean) records the algebraic
multiplicities of distinct eigenvalues as positive natural numbers.
For one disk, a lower count of one and an upper index of one imply a
single entry of multiplicity one and an empty exterior list. For two
disjoint disks, the same conclusion holds in each disk when their two
lower counts exhaust an upper index of two. The exterior list can be any
finite selection of additional unstable eigenvalues, including a single
hypothetical eigenvalue. This argument uses the finite-sum index bound
even if finiteness of the entire unstable spectrum has yet to be shown.

The analytic inputs come from the whole-line flux enclosures, boundary
invertibility and signed energy estimates documented in the
[manuscript](../paper/main.tex) and checked by the
[repository replays](../README.md). The Lean theorems verify numerical
inequalities and the conditional algebraic count. The Hilbert transform,
the existence of the stationary profiles and the correspondence between
the operator and the labeled disks are handled by the analytic proof.
