# A displacement metric for the second unstable CCF profile

Fix the CCF2 coefficient archive and let `rho_c` denote its amplitude-normalized positive density. The metric result assumes a smooth odd stationary solution with the prescribed slope and
\[
 |\rho(y)-\rho_c(y)|\le 10^{-10}\min(y,y^{-1/2})\qquad(y>0).
\]
The whole-line stationary contraction gives an exact smooth profile in this neighborhood. [Stationary inclusion](benchmarks/ccf2_stationary_contraction.json) [Stationary proof record](benchmarks/ccf2_center_whole_line.json) · [Stationary inverse](ccf2-stationary-contraction.md)

## The two negative directions

Set \(x=y^2\), \(u=(\int_0^y f)/\Omega\) and \(p=r(x)/y\). The real rational weight used here is
\[
 r(x)=\frac{(x+20)\prod_j(x-z_j)}{x^2\prod_j(x-t_j)}.
\]
Both products include the conjugate of each nonreal root. On the phase slice \(L_0u=\int\rho u/y^2=0\), the corrected squared form is \(G[u]=\int\rho p|u|^2+L(u)^*XL(u)\). Its 47 real observations consist of combinations of the real and imaginary parts of \(L_a u=\int\rho u/(y^2+a)\). [Weight, observations and correction matrix](benchmarks/ccf2_displacement_metric.json)

The checker integrates the observation Gram over the continuous half-line. For each compact polynomial patch it evaluates the Cauchy transform of the polynomial and its primitive. At a distant pole it expands in inverse powers of the pole coordinate and bounds the tail by a geometric series, including the binomial factors for derivatives. The analytic part of the archived profile contributes its value and derivative at \(i\sqrt a\). These give \(h_a=(2/\pi)\int y\rho_c/(y^2+a)\) and the phase moment \(w_a=\int(2\int_0^y\rho_c-y\rho_c)/(y^2+a)\). [Profile moments](../benchmarks/ccf2_displacement_moments.py)

Write \(S=1/r\). The bilinear product of two elementary observations is the integral of \(y\rho S/[(y^2+a)(y^2+b)]\). Partial fractions reduce this to divided differences of the profile transform, including its derivatives at coincident poles. At the phase pole, the double zero of \(S\) at zero cancels the singular factors. Replacing the density by \(\rho_c\pm4\epsilon\operatorname{Im}(1-iy)^{-1/2}\) bounds the Gram in quadratic form. Minimizing over the phase observation preserves this order. Both bounding observation Grams are positive definite. [Integration and phase projection](../benchmarks/ccf2_displacement_gram.py)

For the resulting bounds \(H_-\le H\le H_+\), the checker verifies negativity on a two-dimensional compression of \(H_-^{-1}+X\) and positivity on a 45-dimensional compression of \((1-0.4)H_+^{-1}+X\). The off-diagonal entries within each compression enter the sign test. Inverting the Gram order and applying congruence gives exactly two negative eigenvalues of the corrected metric and puts its positive spectrum above \(0.4\). The identity on the orthogonal complement of the observation span has eigenvalue one. [Outward inertia certificate](benchmarks/ccf2_displacement_inertia.json)

## Coefficients on the whole line

The energy test also uses \(d=1+\lambda-U/y\), \(d_q=U/y-H\Omega\) for \(q=\log y\), and \(W=2d/\lambda-1\). Physical intervals split at every compact-patch endpoint. On each cell a Chebyshev interpolant encloses the three center fields \(\rho_c,U_c/y,H\Omega_c\). When a complex interpolation disk intersects a knot, subtract its explicit logarithmic term. The coefficient of this logarithm for the Hilbert transform vanishes to order five at the knot by the blending identity. For the velocity it vanishes to order six. Bounding these removed terms on the real interval and the analytic part on the surrounding disk gives a uniform interpolation error. [Chart generator](../benchmarks/ccf2_displacement_chart.py)

The physical uncertainty in \(d_q\) uses the weighted Dini estimate with a Lipschitz bound for the trial on every patch and power tail. In detail, write \(E=\rho-\rho_c\), \(b=\min(y,y^{-1/2})\) and \(D_E=\|(m_E-HE)/b\|_\infty\), using the consistent signed Hilbert and velocity conventions. The exact stationary equation bounds \(\|E_q/b\|_\infty\) by the trial derivative norm plus \(19\cdot65(1+\|H\Omega_c\|_\infty+|\delta m|+D_E)\). The logarithmic kernel estimate then bounds \(D_E\) using the amplitude of \(E\) and this derivative bound. Since \(d(0)=\lambda/2\), integration from the origin also controls the error in \(d-\lambda/2\) by \(y D_E\). This cancellation is needed in the displacement phase term. The finite cells use quadratic Taylor models in \(y^2\), with separate errors for the polynomial approximation and the profile uncertainty. On both omitted rays the density and drift power bounds extend to the endpoints. [Field and tail checker](../benchmarks/ccf2_displacement_fields.py) · [Weighted Hilbert estimate](../benchmarks/ccf_outer_drift.py)

The two odd symmetry generators have rates zero and one. Imposing the zero origin slope excludes the scaling direction. The surviving slope-zero combination has nonzero Hilbert moment at the origin, so that imposing \(L_0u=0\) removes the second direction. The weighted odd spectral problem uses both conditions. [Physical projection](ccf-displacement.md#the-displacement-and-its-moment)

The independent analytic integration of the two right trial displacements gives a negative definite Gram matrix consistent with spatial integration. [Trial plane cross-check](benchmarks/ccf2_displacement_plane.json)

The dissipation margin exceeds 0.80506 over 14,015 finite cells and the two infinite rays. Integrating the signed energy identity backward on each growing root space bounds the sum of algebraic multiplicities by two. Each of the two disjoint spectral disks contributes one real simple eigenvalue. Together these facts exhaust the unstable spectrum of the enclosed profile in the weighted odd quotient. [Energy record](benchmarks/ccf2_displacement_energy.json) · [Two local spectral tests](ccf2-local-spectrum.md) · [Combined certificate](benchmarks/ccf2_branch_implication.json)

## Replay

Run `python scripts/replay_ccf2.py --mode spectrum --workdir ccf2-spectrum-run` from the repository root to regenerate the enclosure of the negative index, the independent negative-plane test, the whole-line dissipation bound and the local spectral disks using the archived field charts. The final certificate reads those four new interval receipts. [Standalone replay instructions](ccf2-replay.md)
