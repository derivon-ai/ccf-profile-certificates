# A finite-rank energy criterion for the physical odd CCF count

The displacement variable turns the symmetric part of the Hilbert coupling
into a finite-rank form for rational weights. This gives a sufficient test
for the count on the *entire* closed right half-plane, including imaginary
frequencies. For the enclosed CCF1 profile the metric has one negative square and the verified form is strictly dissipative. The independently certified disk supplies the unique simple positive eigenvalue.
[Certified local count](ccf-contour.md) · [Continued physical pencil](ccf-global-reduction.md)

## The displacement and its moment

Let \(\rho=-\Omega>0\), \(b=1+\lambda\), \(D=yd\), \(h=H\Omega\),
\(q=\log y\), and \(d_q=b-d-h\). For an odd perturbation write
\(I=\int_0^y f\), \(u=I/\Omega\). Here \(u\) is the displacement;
the velocity in the integral pencil is \(V_f/y\).
The integrated unprojected equation gives the displacement generator
\[
 T u=-D u'+D' u+H(\Omega u).
\]
Indeed \(\int_0^y Lf=\lambda I-D f+\Omega V_f\),
\(D\Omega'=(h-1)\Omega\), and \(D'=b-h\).
The even primitive \(I\) produces the odd velocity \(H I=V_f\).
The symmetric-cutoff half-line integral for \(HI\) converges even for
the permitted sublinear growth of \(I\) at infinity. Distributional
differentiation gives \((HI)'=Hf\), and oddness fixes the constant.

For \(a\ge0\) define
\[
 L_a u=\int_0^\infty\frac{\rho u}{y^2+a}\,dy,\qquad
 h_a=\frac2\pi\int_0^\infty\frac{y\rho(y)}{y^2+a}\,dy .
\]
Integration by parts gives \(Hf(0)=2L_0u/\pi\). The boundary term
\(I/y\) vanishes at both ends for physical modes. The projected generator is
\[
 B u=T u-c(u)u_W,\qquad u_W=\frac{\int_0^y(\Omega-y\Omega')}{\Omega}
 =\frac{2D}{\lambda}-y,\qquad
 c(u)=\frac{4}{\pi h_0}\int_0^\infty\frac{\rho u d_q}{y^2}\,dy
 \quad (L_0u=0).
\]
In fact \(L_0u_W=\pi h_0/2\). For \(a>0\) direct differentiation and
the partial fraction of \(1/[(y^2+a)(y^2-t^2)]\) give
\[
 L_a(Tu)=\int_0^\infty\frac{\rho u}{y^2+a}
 \left[2d_q+h_a-1+\frac{2da}{y^2+a}\right]dy .
\]
The transport multiplier in this expression before adding the Hilbert
contribution is \(2D'+h-1-2dy^2/(y^2+a)\). Interchanging the two Hilbert
factors gives precisely \(h_a-h\). One may first use compactly supported
inputs away from zero with symmetric principal values. The displayed
formula extends to the root functions by truncation, or by Hilbert duality
on compact intervals and the endpoint bounds below. Taking \(a\downarrow0\)
and imposing \(L_0u=0\) gives the stated formula for \(c\). When a pole
of order three is used below, the additional measurement
\(L_{0,2}u=\int \rho u/y^4\) obeys
\[
 L_{0,2}(Tu)=\int_0^\infty\frac{\rho u}{y^4}
                   (2d_q+h_0-1-2d)\,dy \quad(L_0u=0).
\]
Take \((L_0-L_a)/a\) in the preceding identity; the term involving
\((h_a-h_0)L_a u/a\) vanishes since \(L_a u/a\to-L_{0,2}u\).
For all these measurements, \(L(Bu)=L(Tu)-c(u)L(u_W)\). The formula for \(a>0\) continues analytically to \(a\in\mathbb C\setminus(-\infty,0]\), covering conjugate complex poles. Differentiation there gives the measurements at repeated poles.

## The symmetric form and the origin pole

Let \(r\) be real rational and positive for positive arguments, with no
pole there. Set \(p(y)=r(y^2)/y\) and
\(\|u\|_p^2=\int\rho p|u|^2\,dy\). One sufficient endpoint class is
\(r(x)\asymp x^{-k}\) at zero for \(k=2\) or 3, and
\(r(x)\asymp x^{-1}\) at infinity. Take the leading coefficients positive.
Other endpoint powers require their own integrability checks.

Integration by parts gives the diagonal transport contribution
\[
 a_p=\tfrac32D'+\tfrac D2(\rho'/\rho+p'/p)
    =d_q+\lambda/2+d\left(\tfrac12+xr'(x)/r(x)\right),
 \qquad x=y^2 .
\]
For inputs supported away from zero the raw symmetric Hilbert kernel,
integrated against \(\rho(y)\rho(t)\,dy\,dt\), is
\(-[r(x)-r(s)]/[\pi(x-s)]\), with \(s=t^2\).
For the whole physical slice one should use the following equivalent
kernel:
\[
 K_p(y,t)=-\frac{1}{\pi x s}\,
                 \frac{x^2 r(x)-s^2 r(s)}{x-s}.
\]
To obtain it, subtract the zero moment *inside* the Hilbert transform.
Replace \(1/(x-s)\) by \(1/(x-s)+1/s=x/[s(x-s)]\), and then
symmetrize the quadratic form. This order matters when \(r(x)=x^{-3}\):
the raw expansion would contain the divergent integral
\(\int\rho u/y^6\) multiplied by the zero moment. The corrected kernel
is \(+1/(\pi x^2s^2)\) in this case; for \(r(x)=x^{-2}\) it vanishes.
Partial fractions of the corrected rational divided difference give a
finite sum of products of real or conjugate-paired measurements. At zero,
the highest required pole in an individual measurement is \(x^{-2}\)
for \(k=3\) and \(x^{-1}\) for \(k=2\). At infinity these measurements
can all be chosen \(O(x^{-1})\): the polynomial part of \(x^2r(x)\)
has degree one. Each measurement \(L_g=\int\rho g u\) is bounded in
the base energy exactly when its dual norm
\(\int\rho |g|^2/p\) is finite, which holds for these powers.

It follows on the physical slice that
\[
 \Re\langle Bu,u\rangle_p=
 \int\rho p a_p |u|^2
 +\iint\rho(y)\rho(t)K_p(y,t)\overline{u(y)}u(t)\,dy\,dt
 -\Re\big(c(u)\langle u_W,u\rangle_p\big),
\]
using the inner product linear in its first argument.
The phase term is also a bounded finite-rank form:
\(d_q\) is bounded, the origin moment is bounded in the base energy,
and \(u_W=O(y^3)\) at zero, \(O(y)\) at infinity.
The kernel calculation can be made first on compactly supported
displacements with \(L_0u=0\), using Hilbert skew-adjointness. Such inputs
approximate a root function using smooth cutoffs and an interior
moment correction. The bounded measurement norms control the symmetric finite-rank terms.
For a direct justification on root functions put \(\varphi=\rho u/y^2=-I/y^2\).
The bounds below give \(\varphi=O(y^2)\), \(\varphi'=O(y)\) at zero, and
\(\varphi=O(y^{-1-\alpha}(1+\log y)^N)\),
\(\varphi'=O(y^{-2-\alpha}(1+\log y)^N)\) at infinity. The latter
derivative uses \(I'=f=O(y^{-\alpha}(1+\log y)^N)\).
The subtracted Hilbert integral is
\(-2y^3\int\varphi(t)/(y^2-t^2)\,dt/\pi\).
Split at \(y/2,2y\) and subtract \(\varphi(y)\) on the middle region.
Uniformly over symmetric diagonal truncations this is \(O(y^3)\) at zero
and \(O(y(1+\log y)^N)\) at infinity. At zero the outer integral is
bounded by \(C\int_{2y}^\infty|\varphi(t)|dt/t^2\), which stays finite.
At infinity the inner integral costs at most
\(C y^{-2}\int_0^\infty|\varphi(t)|dt\) before multiplication by \(y^3\).
These bounds times \(\rho p|u|\) are integrable at both ends. Thus
symmetrization with the diagonal cut away passes to the principal value
by dominated convergence; each corrected separated product is integrable.

## Form domain and negative index

Every finite chain at \(\Re z\ge0\) belongs to this energy space. The
phase-projected causal reconstruction first gives \(f=O(y^{2+\eta})\)
for some \(0<\eta<1\) at zero. The zero-moment kernel then gives
\(V_f/y=O(y^2)\): in its outer integral, the bound
\(y^2\int_{2y}^1 t^{2+\eta}dt/t^3=O(y^2)\) has a finite coefficient.
Since \(2/\lambda-1/d=O(y^2)\), one more causal substitution gives
\(f=O(y^3)\) and \(u=O(y^3)\). The estimates hold coefficientwise for
jets, since each differentiated exponential kernel has only an extra
power of its integration time. At infinity \(u=Dj\) in the notation of
the continued pencil, so \(u=O(y(1+\log y)^N)\) for a finite chain on
the closed right half-plane. On its open right half-plane \(u=O(y)\)
already follows from the exponential kernel. The transport boundary term
\(D\rho p |u|^2\) is \(O(y^{7-2k})\) at zero and
\(O(y^{-\alpha}(1+\log y)^{2N})\) at infinity. Both limits vanish.
The displacement map is injective since \(I'=f\). Explicitly the spatial
and temporal symmetry displacements are \(u_S=y-D/\lambda\) and
\(u_T=by-D=U\). Both have a nonzero linear term at zero and infinite
base energy for these weights. Their unique slope-zero combination is
\(u_W=u_T-(2+\lambda)u_S\), with \(L_0u_W=\pi h_0/2\ne0\).
Thus the growing physical count excludes the two symmetries by the
same conditions as the original weighted realization.

Consider a bounded Hermitian correction
\[
 [u,u]=\|u\|_p^2+\mathbf L(u)^*G\mathbf L(u)
 \qquad (L_0u=0).
\]
All entries of the measurement vector must be bounded in the base
energy. Its contribution to \(\Re[Bu,u]\) is
\(\Re(\mathbf L(u)^*G\mathbf L(Bu))\). Thus rational measurements with
the explicit adjoint actions above preserve finite rank in this test.
Suppose the metric has at most one negative square on the slice and
\(\Re[Bu,u]<0\) for every nonzero vector in every finite closed-right-
half-plane root space. A stronger, readily testable sufficient inequality
is \(\Re[Bu,u]\le-\epsilon\|u\|_p^2\) on the physical form domain.

On any finite sum of open-right-half-plane root spaces,
\(u(t)=e^{tB}u\to0\) as \(t\to-\infty\).
Integrating \(d[u(t),u(t)]/dt=2\Re[Bu(t),u(t)]\) yields
\([u,u]<0\) on every nonzero vector of that sum. Thus its dimension,
including all Jordan-chain lengths, is at most one. An imaginary-axis
eigenvector contradicts the same strict inequality since
\(\Re[i\omega u,u]=0\). The weighted physical generator is Fredholm of
index zero there, so its entire imaginary axis belongs to the resolvent
under these hypotheses. This argument uses only finite-dimensional root
spaces of the specified physical generator and needs no additional
semigroup generation statement in the displacement norm. For CCF1 the
verified simple eigenvalue exhausts the unstable spectrum by the two finite-form checks below.

For example, negative index can be checked using the Gram matrix of
the measurements restricted to \(L_0=0\), obtained by orthogonally
subtracting the moment representer in \(L^2(\rho p\,dy)\). If the
diagonal damping \(a=-a_p\) is bounded below by a positive constant,
do the analogous Gram calculation in \(L^2(\rho p a\,dy)\) for the
finite-rank part of \(\Re[Bu,u]\). A verified largest eigenvalue
strictly less than one for the resulting finite Hermitian correction
proves the required strict dissipation. Merely fitting a negative
diagonal profile leaves this finite test open.

## A separate exterior-frequency test

Even when a one-negative-square metric has not been found, a certified
diagonal bound \(a_p\le-\epsilon<0\) has a quantitative consequence.
Write the remaining finite-rank part of the **base** energy form as
\(\ell(u)^*J\ell(u)\), including the projection term in this list of
bounded measurements. For each component choose a rational approximation
\(\ell_i\simeq\sum_j A_{ij}L_{a_j}\) with \(a_j>0\) and dual-norm
error at most \(e_i\). The exact on-slice action
\(L_{a_j}(Bu)=\int\rho k_j u\) has weight
\[
 k_j=\frac{2d_q+h_{a_j}-1+2da_j/(y^2+a_j)}{y^2+a_j}
        -\frac{4 L_{a_j}(u_W)}{\pi h_0}\frac{d_q}{y^2}.
\]
Consequently \(D_j^2=\int\rho|k_j|^2/p\) bounds its squared dual norm.
One may subtract any multiple of \(1/y^2\) from \(k_j\) when computing
that norm on the moment-zero slice. For any normalized eigenvector
\(Bu=zu\), the measurement equation gives
\(|L_{a_j}u|\le D_j/|z|\) for \(z\ne0\). Define
\(A_i^*=\sum_j|A_{ij}|D_j\). The base energy identity now gives
\[
 \Re z\ge0\quad\Longrightarrow\quad
 |z|\le\frac{\|A^*\|_2}{\sqrt{\epsilon/\|J\|_2}-\|e\|_2}
\]
whenever the denominator is positive and \(J\ne0\). If \(J=0\) the
base energy is already strictly dissipative.

The required approximants exist in \(L^2(\rho\,dy/p)\). Indeed any
weight orthogonal to all \(1/(y^2+a)\) defines a finite measure by
multiplying its density by \(1/(1+y^2)\). The new measure has zero mass
by choosing \(a=1\), and zero Stieltjes transform from all other positive
\(a\). Its pushforward under \(y\mapsto y^2\) vanishes: constants and
the resolvent kernels generate a dense algebra on the compactified
positive half-line, since distinct-pole products are partial fractions
and repeated poles are uniform limits of difference quotients.
This yields a finite set of sufficient one-dimensional integral checks
for an explicit frequency cutoff. Its numerical value requires the
specific weight, measurement approximants and verified integral errors.

For the rational CCF1 weight with parameters \((150,3,5,150,2)\) in
the proposal generator, write \(H\) for the six raw measurements
\(c,\langle u,u_W\rangle_p,\Re g,\Im g,\Re g^2,\Im g^2\), where the
last four labels mean integration against the indicated real fields and
\(g=1/(y^2-3-5i)\). Let \(S\) be their real symmetric coefficient
matrix for the finite-rank part of the base energy and \(D_s\) the
stored diagonal powers of two. The saved three-row matrix \(X\) satisfies
\(X^TX-D_s^{-1}S D_s^{-1}>0\). All six leading principal minors
have strictly positive Arb lower bounds, the last exceeding
\(1.4778471\times10^{-6}\). The check recomputes \(S\) from the two
exact residues at the double pole and the phase term.

For the exact real observation fields \(L\) and their moment-projected
generator actions \(K\), the two row errors to integrate are
\[
 e=XD_sH-TL-a/y^2,\qquad g_F=TK-b/y^2 .
\]
The free vectors \(a,b\) multiply the vanishing origin moment. Since
\(K(u)=zL(u)\), the operator norms of these errors in the damped dual
energy give a sufficient exterior test \(\|e\|+\|g_F\|/64<1\).
The sampled proposal gives 0.254948 as an upper rounding of its grid
diagnostic. This value excludes spatial quadrature error, infinite tails
and perturbation of the trial background. The verified three-square
inequality is independent of those sampled diagnostics.
[Exact dyadic proposal](benchmarks/ccf_far_proposal.json) ·
[Generator and Sylvester check](../benchmarks/ccf_far_proposal.py)

### Uncertainty of a signed observation

For a real rational observation field \(g(s)\), \(s=y^2\), the
profile-dependent part of its Hilbert adjoint varies by
\[
 \delta H_g(s)=\frac2\pi\int_0^\infty t\,\delta\rho(t)
       \frac{g(s)-g(t^2)}{t^2-s}\,dt .
\]
The integrand extends continuously over the diagonal. With
\(z=(1+s)^{-1}\), \(v=(1+t^2)^{-1}\), its divided difference is
\(zv\) times the secant slope of \(g(1/z-1)\). The verifier encloses
the signed rational field and its derivative in this compact coordinate
before taking magnitudes. On separated pairs of bins it also bounds the
secant from the two value enclosures. The source-bin masses use the
verified density envelope \(|\delta\rho(t)|\le\epsilon\min(t,t^{-1/2})\).

The analogous phase constant has the linear error
\[
 \delta w_g=\int_0^\infty\delta\rho(t)
       \left(2\int_t^\infty g(y^2)\,dy-tg(t^2)\right)dt .
\]
A backward signed sum of \((1+y^2)g(y^2)\) against
\(d(\arctan y)\) bounds the inner integral on each bin and includes the
infinite wing. As an independent check at any \(A>0\), if
\(G\ge\sup|(s+A)g|\) and \(J\ge\sup|(s+A)^2g'|\), then
\[
 |\delta H_g(s)|\le\frac{2\epsilon J}{\pi(s+A)}
       \min\!\left(3,\frac{\pi}{\sqrt 2 A^{1/4}}\right),\qquad
 |\delta w_g|\le\frac{5\pi\epsilon G}{\sqrt 2 A^{1/4}}.
\]
The derivative bound follows by integrating \((s+A)^{-2}\) between
the two inputs. The phase bound uses
\(2\int_0^y|\delta\rho|+y|\delta\rho(y)|\le5\epsilon\sqrt y\).
Both estimates apply to repeated poles off the physical half-line.
[Grouped uncertainty verifier](../benchmarks/ccf_displacement_uncertainty.py)

## Verified exterior cutoff

For a physical eigenvector with \(\Re z\ge0\), normalize
\(\int_0^\infty \rho p A |u|^2\,dy=1\), where \(A=-a_p\).
The base energy and the six verified principal minors imply
\(1\le\|X D_s H(u)\|_2\). Since the moment at zero vanishes and
\(L(Bu)=zL(u)\), the three rows constructed above give
\[
  1\le\|e\|+\|g_F\|/|z| \qquad (z\ne0).
\]
Both norms are operator norms into three-dimensional Euclidean space.
The verifier bounds their squares by the trace or the largest absolute
row sum of the continuum Gram with measure \(\rho\,dy/(pA)\).

Using 512 cells per interior log unit and cutoffs \(-26,62\), the
outward bounds are \(\|e\|<0.204927\), \(\|g_F\|<45.095562\), and
\(\|e\|+\|g_F\|/64<0.909545\). This proves that the entire
closed right half-plane outside radius 64 is in the resolvent of the
weighted physical operator. Its Fredholm index there is zero.

The finite integral uses a common centered Taylor coordinate for the
signed rational measurements. At the origin each row has a bound on
\(y^3|g(y)|\), and at infinity each has a bound on \(y^2|g(y)|\).
The resulting two improper Gram integrals use the lower damping and
weight bounds on the respective rays. The derivative of the exact
drift enters through a separate weighted Dini estimate
\(\sup|d_q-d_{c,q}|/\min(y,y^{-1/2})<5.915793\times10^{-6}\).
The replay derives this derivative bound from stationarity and the
enclosed profile, then rebuilds the source cells and both tails.
[Exterior verifier](../benchmarks/ccf_exterior_displacement.py) ·
[Exact-profile drift derivative](../benchmarks/ccf_outer_drift.py) ·
[Continuum Gram bounds](../benchmarks/ccf_outer_gram.py)

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_exterior_displacement.py --cells-per-unit 512
```

Refining to 4,096 cells per interior log unit with cutoffs \(-26,64\)
gives \(\|e\|<0.139237\), \(\|g_F\|<10.445200\), and a gain
below \(0.302444\) at radius 64. This puts every possible unstable
eigenvalue in \(|z|<12.135\). The second run uses
\(\|g_F\|/(1-\|e\|)\) for the cutoff.

## Whole-line test for a rational metric

For the fixed rational observation matrix \(L\), take
\([u,u]_G=\|u\|_p^2+(Lu)^*X(Lu)\) on the zero-moment slice,
with an exactly symmetric real matrix \(X\). The same \(L,X\) must
enter both checks.

For the metric index write \(G_L\) for the Gram of the sensors after
orthogonal projection off \(L_0\) in the base energy. Its quadratic form
is the minimum over all multiples of the phase representer subtracted
from the sensor combination. The two densities
\(\rho_c\pm 4\epsilon\Im(1-iy)^{-1/2}\) bound the exact density.
The minimum therefore orders the corresponding projected Grams.
The rational weight makes each comparison Gram an explicit linear
combination of Hardy values and their derivatives. Positive definiteness
of both finite Grams, a strict negative direction for \(G_L^{-1}+X\),
and positivity of \((1-s)G_L^{-1}+X\) on a codimension-one subspace for \(0<s<1\)
certify the negative index and the positive spectral gap. The operator
is the identity on the common kernel of the sensors.
[Metric index verifier](../benchmarks/ccf_outer_metric.py)

For dissipation, write the added real quadratic form as
\(\Re[(Lu)^*X(Ku)]\), where \(Ku=L(Bu)\). Express every product
as a difference of two squares. Together with the base form this gives
\[
 \Re[Bu,u]_G=-\|u\|_A^2+\|F_+u\|_2^2-\|F_-u\|_2^2.
\]
The fixed real matrices \(P,Q\) and column \(v\) define the row
operator \(R=P F_+-Q F_- -v L_0\) and
\(D_0=P P^T-Q Q^T\). The test is strict positive definiteness
of \(D_0-RR^*\), where the adjoint uses the damped energy norm.
It implies \(P\) is invertible and
\(\|[P^{-1}Q, P^{-1}R]\|=\alpha<1\).
On the phase slice it follows that
\[
 \Re[Bu,u]_G\le -(1-\alpha^2)(\|u\|_A^2+\|F_-u\|_2^2).
\]
This sign applies to complex root vectors and their generalized
eigenvectors; real coefficients define complex-linear measurements.

For the integral test put \(x=y^2\). On a cell use its actual range
enlarged to \([x_c-h,x_c+h]\) and the signed Taylor coordinate
\(t=(x-x_c)/h\). Bound the positive density
\(\rho/(2ypA)\) against \(dx\) from above by a constant.
Decompose each row into a polynomial plus an enclosed remainder.
Converting the polynomials to Legendre coefficients integrates the
signed cross products exactly against \(dt/2\). Extending the positive
integral of each squared linear combination to the entire Taylor
interval gives a Loewner upper bound. The norm of the error operator
comes from the nonnegative Gram of the row remainder bounds. For any
\(\delta>0\), the finite part of \(RR^*\) is bounded above by
\((1+\delta)G_{\rm polynomial}+(1+1/\delta)\|E\|^2 I\).
Both infinite rays contribute an additional positive form bounded by
their trace. A real congruence and outward row sums verify strict
positivity for the resulting matrix. [Polynomial Gram verifier](../benchmarks/ccf_displacement_jet_gram.py) · [Complete replay](../benchmarks/ccf_global_count.py)

The saved metric uses 35 real sensor coordinates from seven real poles and fourteen conjugate pairs, with 38 residual rows. The JSON stores the metric and both square-completion matrices as exact binary64 inputs. Optimization selects the inputs; the replay reads those coefficients directly.
The index calculation proves exactly one negative square on the phase
slice, with the remainder of the metric spectrum above \(1/8\).
At 512 cells per interior log unit, the verified lower bound on the
smallest eigenvalue of the finite Gram difference \(D_0-RR^*\) exceeds
0.6398. The combined residual remainder has norm below 0.028176, and the two tails contribute less than \(1.419758\times10^{-14}\) to the squared norm. A second replay at 768 cells per interior log unit (15,840 finite cells) gives a lower Gram margin above 0.7326 with the same coefficient fixture. The square identity therefore proves strict dissipation on the entire physical space. [Exact coefficient fixture](benchmarks/ccf_displacement_metric.json) · [Replay output](benchmarks/ccf_global_replay.json) · [Spectral count](ccf-contour.md#coverage-of-the-unstable-half-plane)

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_global_count.py --cells-per-unit 512
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_exterior_displacement.py --cells-per-unit 4096 --right 64
```
