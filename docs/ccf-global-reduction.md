# A velocity pencil across the imaginary axis

For the validated first unstable CCF profile, the physical odd eigenvalue
problem admits an analytic, compact-perturbation-of-identity velocity pencil
on an open strip containing the closed right half-plane. The same formula
covers zero, the time-translation rate one and the imaginary axis. This
supplies a single physical counting problem on a large right half-disk.
The verified physical root count and the determinant multiplicity correspondence give winding one on the radius-64 half-disk.
[Profile and weighted realization](ccf-proof-obligations.md) ·
[Validated local count](ccf-contour.md)

## Origin cancellation from the phase conditions

Write \(b=1+\lambda\), \(\alpha=1/b\), \(d=D/y\),
\(F=\int_0^y\Omega\), \(I=\int_0^y f\), \(m=V_f/y\) and
\(d\tau=dy/D\), with \(\tau(1)=0\). The exact profile satisfies
\(D\Omega=\lambda F\), \(d(0)=\lambda/2\) and
\(d(y)=b+O(y^{-1/2})\) at infinity. Smooth odd regularity gives
\(d(y)-d(0)=O(y^2)\) at zero. The physical slice requires zero slope
in the weighted-domain sense and \(Hf(0)=0\). Its equation is
\((L-z)f=cW\), where \(W=\Omega-y\Omega'\) is the direction of the
moment projection and \(HW(0)=1+\lambda/2\).

Let \(j=I/(\lambda F)\), \(v=f/\Omega\), and set
\[
 B(y)=\frac{\int_0^y W}{D\Omega}
     =\frac{2F-y\Omega}{\lambda F}
     =\frac2\lambda-\frac1d,\qquad x=\frac m d-cB .
\]
Integrating the differential equation gives
\(Df-\Omega V_f=(\lambda-z)I-c\int_0^yW\). Hence
\[
 (\partial_\tau+z)j=x,\qquad v=x+(\lambda-z)j .
\]
The two terms of \(x\) vanish at the origin. This permits evaluating the
causal integral
\[
 \mathcal R_z x(\tau)=\int_{-\infty}^\tau e^{-z(\tau-s)}x(s)\,ds
\]
on the imaginary axis and at zero. In particular \(B=O(y^2)\) at zero
and has a finite, generally nonzero, limit at infinity. At \(z=0\) the
outer primitive may grow logarithmically. The factor \(\Omega\) in
the density reconstruction controls this growth.

## A fixed space for the analytic pencil

Choose \(0<\eta<1\), \(1/2<\sigma<\alpha\), and
\[
 0<\delta<\min\{\eta\lambda/2,\,b(\alpha-\sigma)\}.
\]
For the certified CCF1 rate, \(\eta=1/2\), \(\sigma=11/20\) and
\(\delta=1/16\) satisfy this inequality. Put
\(p(y)=\min(y^\eta,y^{-\sigma})\), and let \(Z\) consist of continuous
velocities with \(m/p\) vanishing at both ends, with the norm
\(\sup|m|/p\). This is a Banach space. Take a fixed continuous cutoff
\(\chi\) that equals one near zero and vanishes for \(y\ge2\).
For raw velocities \(h\) with left limit, let
\(Eh=h(0)\), \(Qh=h-\chi Eh\). Denote the physical Hilbert primitive
divided by \(y\) by \(M\). Define, on \(Z\times\mathbb C\),
\[
 h_z=M\left\{\Omega\left[x+(\lambda-z)\mathcal R_zx\right]\right\},
 \qquad
 \mathcal A(z)(m,c)=(m-Qh_z,\,Eh_z).
\]
The last row enforces the exact moment condition. At a root the first row
therefore gives \(m=h_z\). The choice of \(\chi\) has no effect on these
conditions, including for jets of any finite order. The difference between
\(\mathcal A\) and the identity has a compact first component and a
finite-dimensional second component.

Here are estimates establishing compactness and analyticity. The asymptotic
relations \(\tau=(2/\lambda)\log y+O(1)\) at zero and
\(\tau=b^{-1}\log y+O(1)\) at infinity follow by integrating the stated
drift errors. On a compact subset of \(\Re z>-\delta\) the input \(x\)
is \(O(y^\eta)\) at zero and bounded at infinity, uniformly for
\(\|(m,c)\|\le1\). The integral and its parameter derivatives are
\(O(y^\eta)\) at zero since \(\eta\lambda/2>\delta\).
At infinity, on a neighborhood of each such compact set, the reconstructed
density is \(O(y^{-\beta})\) for some
\(\sigma<\beta<\alpha-\delta/b\). Indeed, the integral grows at most
as \(O((1+|\tau|)^{k+1}e^{\delta\tau})\) for the \(k\)th derivative
on \(\tau\ge0\). The density is \(O(y^{1+\eta})\) at zero.
All these estimates are operator-norm bounds on each compact parameter set.

For an odd density \(g=O(y^a)\) near zero and \(O(y^{-\beta})\) at
infinity with \(0<a<2\), \(0<\beta<1\), the logarithmic kernel gives
\[
 Mg(y)-Mg(0)=O(y^a),\qquad Mg(y)=O(y^{-\beta})\quad(y\to\infty).
\]
For the first bound the rescaled difference kernel against \(dt\) is
proportional to \(y^{-1}[\log|(t+y)/(t-y)|-2y/t]\).
On \(t>2y\) it is \(O(y^2/t^3)\). On \(t<2y\) its absolute
integral against \(t^a\) is \(O(y^a)\). For the outer bound use
\(|g(t)|\le C t^{-\beta}\) globally and rescale \(t/y\) in the
unsubtracted integral. Both the logarithmic singularity and the two
endpoints are integrable. These estimates apply to all reconstructed
densities with \(a=1+\eta\). The output after subtracting its moment
therefore vanishes strictly faster than \(p\) at both ends, uniformly
on bounded sets. On compact interior intervals, truncating the two tails
and translating the locally integrable logarithmic kernel gives uniform
equicontinuity. Arzelà–Ascoli proves compactness in \(Z\).
The same endpoint margins justify operator-norm analyticity, by expanding
the exponential in a small parameter disk and integrating the absolute
majorant for the expansion. No division by \(z\) enters this pencil.

## Equivalence of the count, including the symmetry rates

For a physical eigenvector, the weighted \(H^1(d\tau)\) domain gives
\(f=o(y^2)\) at zero and \(f=o(y^{-\sigma})\) at infinity. Its moment
is zero. The subtracted kernel bound gives \(m=o(y^\eta)\) at zero,
and the outer rescaling and dominated convergence give
\(m=o(y^{-\sigma})\) at infinity. Moreover \(j=o(y)\) at zero. Thus
the homogeneous integration term \(e^{-z(\tau-\tau_0)}j(\tau_0)\)
vanishes as \(\tau_0\to-\infty\), even on the indicated strip.
This proves the causal formula and both rows of the pencil.

Conversely, a null vector first yields \(f=O(y^{1+\eta})\) at zero.
Its moment row then gives \(m=O(y^{1+\eta})\) there. A second use of
the causal formula, with \(B=O(y^2)\), improves the density to
\(f=O(y^{2+\eta})\). On the right it is \(O(y^{-\beta})\) with
\(\beta>\sigma\). These strict gains put \(f\) in the weighted Hilbert
space and in ordinary \(L^2(dy)\). The causal identity gives
\(I=\lambda F j\), since both sides vanish at zero and its derivative
is \(f\). The logarithmic primitive agrees with the \(L^2\) Hilbert
primitive, so differentiating the integrated equation recovers
\((L-z)f=cW\) weakly. The bounded regularized nonlocal term and the
bounded conjugated transport multiplier give \(f/w\in H^1(d\tau)\).
Applying the moment projection now gives the physical eigen-equation.
If the density vanishes, both \(m\) and \(c\) vanish, because \(W\)
has nonzero moment. In particular a trace scalar cannot produce a false
root at zero or one.

The same correspondence holds modulo \((z-z_*)^k\), for every \(k\).
The norm-convergent reconstruction supplies the Taylor coefficients; at
each order the two moment equations and the preceding order of the
affine-in-\(z\) transport equation reproduce the differential root-chain
recurrence. The same two origin estimates hold coefficient by coefficient,
since the derivatives of the causal kernel only add powers of \(\tau-s\).
Conversely each differential chain supplies its \(m,c\) coefficients;
uniqueness of the causal solution at each order recovers these jets.
The null-jet dimension therefore agrees with
\(\dim\ker(B_s-z_*)^k\). Analytic Fredholm reduction to a finite matrix
near each characteristic value identifies the eventual dimension with
its algebraic multiplicity. The pencil is regular, since at a sufficiently
large positive real rate the physical generator has a resolvent. Its
Fredholm index is zero throughout the strip. The weighted physical
realization is Fredholm there as well. Its conjugated transport is
\(-\partial_\tau-a(\tau)\) with
\(a=D\theta'/\theta\) tending to \(\lambda/2\) and
\(b(\alpha-\sigma)\) at the two ends. Both limits exceed
\(\delta\). On each compact parameter set in the strip the
transport inverse kernel is bounded by
\(C e^{-\epsilon(\tau-s)}\) for \(s<\tau\), allowing for the
finite transit time across the middle interval. The same local Rellich
and endpoint estimates as on the right half-plane make the regularized
nonlocal term relatively compact.

This construction uses the projected differential operator directly,
so it counts neither the unprojected spatial scaling eigenvector at zero
nor the unprojected time-translation eigenvector at one. Any independent
physical eigenvalue at one would still be counted. Invertibility of the
normalized profile derivative independently excludes a physical zero
for CCF1, hence this bordered pencil is invertible at zero.
[Proof at zero](ccf-contour.md#the-physical-slice-and-the-extension-at-zero)
