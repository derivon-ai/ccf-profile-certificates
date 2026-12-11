# Localizing positive CCF2 modes

## One-sided localization from a dissipative metric

Let the physical phase-sliced generator be \(L\). Suppose its displacement
realization satisfies \(\Re[Lu,u]_G\le0\) on the vectors considered
below, for a bounded, invertible Hermitian metric with exactly two negative
squares. Choose two physical trial displacements spanning a negative plane
\(E\), with \(-[\cdot,\cdot]_G\) as its inner product. On
\(F=E^{[\perp]}\) the inner product is \([\cdot,\cdot]_G\).
Suppose the trial vectors and their images belong to the spaces defining
these norms. In these coordinates write
\[
L=\begin{pmatrix}A&B\\ C&D\end{pmatrix},\qquad
a=\|\operatorname{Herm}A\|,\quad c=\|C\|.
\]
A verified strict dissipation margin on \(F\) can be used as
\(-\Re(Dv,v)\ge\gamma\|v\|^2\). One can always take \(\gamma=0\)
under the stated sign assumption.

On a closed disk with leftmost real part \(s>0\), a sufficient local
test is
\[
 \min_{z\in\partial\mathbb D}s_{\min}(zI-A)
     > \frac{c^2}{s+\gamma}+c\sqrt{a/s}.
\]
The left side uses singular values in an orthonormal negative-plane
basis. Under the physical Fredholm domain conditions below, the disk then
contains exactly as many eigenvalues, counted with algebraic multiplicity,
as the two-dimensional matrix \(A\). Separate real-centered disks of
count one enclose simple real eigenvalues by conjugation.

To prove the test, fix the homotopy \(L_t=L-(1-t)CP_E\), \(0\le t\le1\);
only the finite lower-left block changes. On the boundary, an eigenvector
\((x,v)\) would solve \((z-D)v=tCx\). Consequently
\(\|v\|\le tc\|x\|/(s+\gamma)\) and
\[
 -\Re(Dv,v)=\Re(t Cx,v)-\Re z\,\|v\|^2
        \le (tc\|x\|)^2/(4s).
\]
For every \(e\in E\), the discriminant of the nonnegative Hermitian form
\(-\operatorname{Herm}(GL)\) on \(\operatorname{span}\{e,v\}\) gives
\[
 |(Bv,e)-(v,Ce)|^2
 \le4\Re(Ae,e)\,[-\Re(Dv,v)].
\]
Hence \(\|Bv\|\le t[c^2/(s+\gamma)+c\sqrt{a/s}]\|x\|\).
The upper row \((z-A)x=Bv\) contradicts the strict test unless
\(x=v=0\). No resolvent for the compressed operator \(D\) is required.
At \(t=0\) positivity of \(\Re z\) forces the \(F\) component of an
eigenvector to vanish. Induction gives the same conclusion for every
generalized chain. Conversely all chains of \(A\) lift into the invariant
plane. Boundary invertibility along the Fredholm homotopy therefore
preserves its full algebraic count.

### Physical-domain conditions

The fixed rational CCF2 weight has an origin pole of order two.
The original density space has norm
\(\|f\|_X^2=\int|f/w|^2dy/D\), with \(w\asymp y^2\) near zero and
\(w\asymp y^{-\sigma}\) at infinity. Cauchy–Schwarz gives
\(I=\int_0^y f=O(y^3)\|f\|_X\) at zero and
\(O(y^{1-\sigma})\|f\|_X\) at infinity. The displacement
\(u=I/\Omega\) therefore belongs boundedly to the metric's base energy.
The origin integrand satisfies \(\rho p|u|^2=O(1)\|f\|_X^2\);
the far integrand is \(O(y^{-1-2\sigma+\alpha})\|f\|_X^2\), with
\(2\sigma>\alpha\). Consequently \(P_E\) is bounded from the original
physical chart. The integrated stationary equation yields a smooth odd
profile at the origin. In particular the even drift differs from its
origin value by \(O(y^2)\), so \(u_W=O(y^3)\). Smooth rational odd trial displacements that vanish
cubically at zero and grow at most linearly at infinity yield physical
trial densities \((\Omega u)'\) and images with the required endpoint
weights. The rank-two perturbation maps the original domain into its
target and preserves Fredholm index zero. A root function of the
perturbed pencil has an added finite combination of these smooth forcing
terms. The same causal origin bootstrap and tail estimates apply to
it and to its projection onto \(F\), so the signed energy identity
applies along the homotopy. [Profile regularity](ccf-flux-matching.md#regularity-if-the-traces-match)
· [Physical weighted realization](ccf-contour.md#which-spectrum-the-matching-equations-describe)
· [Displacement form](ccf-displacement.md#form-domain-and-negative-index)

### From the anchored nonlinear chart to the physical domain

Let a fixed point in the indicated log ball give a positive half-line
density \(\rho\), and extend \(\Omega=-\rho\) oddly. Write
\(m=U/y\), \(h=H\Omega\), \(d=1+\lambda-m\), and \(q=\log y\).
The chart imposes \(\lambda=2m(0)-2\) and the prescribed nonzero origin
slope. The verified lower bound for \(d\) and the tube estimates
\(m-m(0)=O(y)\) at zero and \(m=O(y^{-1/2})\) at infinity make the
correction to either end power integrable in \(dq\). Indeed
\((\log(y d\rho))_q=\lambda/d\). Consequently
\(\rho=A_0 y(1+O(y))\) at zero and
\(\rho\sim A_\infty y^{-\alpha}\), \(\alpha=(1+\lambda)^{-1}\), at
infinity, with positive constants. In particular \(\Omega\in L^2\).

For a bounded input the log-velocity kernel has uniform translation
modulus \(O(s(1+|\log s|))\) in its integral norm for \(0<s<1/2\).
Its constant step contributes \(O(s)\); the remainder has a logarithmic
singularity and an integrable derivative off a neighborhood of zero.
Splitting at distance \(2s\) gives the stated modulus, by integrating
\(s/|q|\) on \(2s<|q|<1\). The flux formula gives, at comparable
positive points, a log-density increment bounded by a constant times
this modulus plus the log-coordinate increment. Multiplying by a
bound on \(\rho\), comparable to \(y\) at zero, gives ordinary local
Hölder continuity of the odd extension for every \(0<\gamma<1\).
For noncomparable points at zero the linear envelope suffices.
The local Hölder estimate for the Hilbert transform applies. With
\(d=1+\lambda-\int_0^1h(sy)\,ds\), the origin formula for
\(\log(\rho/y)\) preserves this regularity. Its integral term is
\(\int_0^1[(\lambda/d)(sy)-(\lambda/d)(0)]ds/s\), which preserves
\(C^{k,\gamma}\): use \(s^{\gamma-1}\) at order zero and
\(s^{j-1}\) at derivative order \(j\ge1\). The differential equation
\(\Omega'=(\Omega/y)(h-1)/d\) gains one derivative through zero.
Iteration gives smoothness on compact sets; parity yields \(d_q=O(y^2)\).

For \(R\ge1\), the functions \(F_R(t)=R^\alpha\Omega(Rt)\) have
uniform \(C^\gamma\) norms on any compact positive annulus by the
same increment estimate, and obey \(|F_R(t)|\le C|t|^{-\alpha}\)
globally. On a smaller annulus the Hilbert transform of their
complementary cutoff has uniformly bounded derivatives of every order:
the majorant is integrable at zero since \(\alpha<1\), and the far
kernel times the majorant is integrable since \(\alpha>0\).
The local Hilbert estimate therefore transfers any uniform
\(C^{k,\gamma}\) bound there to \(HF_R=R^\alpha h(R\,\cdot)\).
Also \(m(y)=y^{-1}\int_0^y h\) is \(O(y^{-\alpha})\) and
\(m_q=h-m\). The equation
\(tF_R'=F_R(h(Rt)-1)/d(Rt)\) now gives the next uniform derivative
on a smaller annulus. Nested annuli can be chosen for every fixed
order. Thus \(\partial_y^j\Omega,\partial_y^j h,\partial_y^j m
=O(y^{-\alpha-j})\) at infinity for all fixed \(j\).
This supplies the differentiated tails for the generator. In particular
\(d_q=m-h\) has finite norm with weight \(\min(y,y^{-1/2})\) before
using any quantitative Dini estimate. The normalized frozen center has
the same finite norm by its compact patches and analytic tail, so their
difference is an admissible input to the Dini bound.
 [Stationary chart](ccf2-proof.md#continuum-newton-bounds)
· [Origin bootstrap](ccf-flux-matching.md#regularity-if-the-traces-match)

### Rational right trial functions

With \(s=y^2\), let \(R_a(s)=s/(s+a)\) for poles away from the physical
half-line. A real or complex linear combination
\(u=y\sum c_aR_a\) lies in the phase slice precisely when
\(\sum c_a h_a=0\), since
\(L_0(yR_a)=(\pi/2)h_a\). The regular profile moments are
\(h_a=(2/\pi)\int_0^\infty t\rho(t)/(t^2+a)\,dt\). A single
real reference pole can eliminate the phase exactly.
For \(h=H\Omega\), partial fractions yield
\[
 \frac{H(\Omega y R_a)}{y}=R_a h+
                \frac{a h_a}{s+a}.
\]
Taking the phase-constrained sum cancels \(\sum c_a h_a\) before
subtracting any origin values. Together with \(D'+h=1+\lambda\) this
gives the unprojected action
\[
 \frac{T u}{y}=\sum_a c_a R_a(s)
       \left(1+\lambda-d-h_a-\frac{2da}{s+a}\right).
\]
The projected action subtracts
\(u_W L_0(Tu)/L_0(u_W)\).
Thus exact right residuals for this trial family require only regular
profile moments, density and drift.

The phase coefficient itself has an exact moment formula. Integrating the
term \(\int F(R+yR_y)/y^2\) by parts gives
\(-L_0(yR)+2\int FR/y^2\). For the constrained combination the first
term vanishes. Since \(2\int F/(s+a)=w_a+\pi h_a/2\), one obtains
\[
 c(u)=-\frac{1}{h_0}\sum_a c_a\left(h_a^2+\frac{2\lambda}{\pi}w_a\right).
\]
Combine each conjugate pair before taking the real part. This formula
removes the physical phase from the right residuals using only bounded
moments. [Rational trial coefficients](benchmarks/ccf2_local_trials.json)
· [Interval verifier](../benchmarks/ccf2_local_metric_bounds.py)

### Whole-line interval check

For the two archived rational trials the base norms of
\(e_i=(L-\mu_i)u_i\) are less than \(7.768\times10^{-6}\) and
\(5.686\times10^{-6}\). These bounds include the physical origin,
infinity, and the variation of every stationary profile in the stipulated
density tube of radius \(10^{-10}\). Interval integration on 7,878 cells
encloses the full signed Gram matrix of \((u_1,u_2,e_1,e_2)\).
It combines the Taylor polynomials of the density, drift and rational
fields before integrating their products in \(x=y^2\).
Both excluded rays use analytic bounds on the measure and fields.
A real reference-pole coefficient dependent on the profile imposes the
exact phase constraint. The other coefficients are the archived binary64
numbers. [Right trial coefficients](benchmarks/ccf2_local_trials.json)
· [Metric coefficients](benchmarks/ccf2_displacement_metric.json)

Write \(U=(u_1,u_2)\), \(E_r=(e_1,e_2)\) and
\(R^*R=-U^*G U\) with upper triangular \(R\). The interval
Cholesky factor has positive diagonal entries. In the orthonormal
negative basis \(UR^{-1}\) the compression is
\(A=A_0+P\), where
\[
 A_0=R\operatorname{diag}(\mu_1,\mu_2)R^{-1},\qquad
 P=-R^{-*}U^*GE_rR^{-1},\qquad
 C^*C=R^{-*}E_r^*GE_rR^{-1}+P^*P .
\]
With \(k=|R_{12}/R_{22}|\), both spectral projections of \(A_0\)
have norm \(\sqrt{1+k^2}\). On the circle with center \(\mu_i\)
and radius \(r\), the resolvent of \(A_0\) is bounded by
\(\sqrt{1+k^2}[r^{-1}+(|\mu_j-\mu_i|-r)^{-1}]\). Subtract
\(\|P\|\) from its reciprocal to lower-bound the boundary singular
value of \(z-A\). The same strict bound preserves the count one along
the two-dimensional homotopy \(A_0+tP\).

| Center | Radius | Lower bound on the strict margin, using the printed Gram intervals |
| --- | --- | --- |
| 0.3412725381 | 0.0028 | 0.0000614 |
| 0.7232983859 | 0.0022 | 0.0000424 |

The separate interval energy check gives strict dissipation for this same
index-two metric with a domination margin above 0.80506. Under the
stationary density-tube hypothesis each disk therefore contains one
real, algebraically simple physical eigenvalue. Their intervals are
\((0.3384725380,0.3440725382)\) and
\((0.7210983858,0.7254983860)\), with endpoints rounded outward.
The negative-index bound then exhausts the open right half-plane.
The whole-line stationary contraction supplies a smooth background in this tube.
The combined verifier checks that the density radius used in the local Gram
calculation covers the radius required by the spectral proof.
[Stationary inclusion](benchmarks/ccf2_stationary_contraction.json) · [Whole-line local verification](benchmarks/ccf2_local_metric_bounds.json)
· [Dissipation](benchmarks/ccf2_displacement_energy.json)
· [Negative index](benchmarks/ccf2_displacement_inertia.json)
