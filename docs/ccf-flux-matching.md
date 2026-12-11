# A whole-line contraction for the normalized CCF profile

The exactly gauged odd stationary equation has a unique solution in a verified ball about the recovered profile, with \(0.60573337334936<\lambda<0.60573402916168\). The direct log-density contraction and replay appear below. The panel formulation gives an independent check on the flux equation and its endpoint estimates. [Whole-line inverse and radii](#whole-line-inverse-for-the-normalized-profile)

## Removing the endpoint defect

Write \(\rho=-\Omega\) on the positive half-line, \(m=U/y\), \(d=1+\lambda-m\), and \(M=m(0)\). Stationarity becomes \((yd\rho)'=\lambda\rho\). For \(a=1/2\) the integrated density map satisfies
\[
 \log\frac{\rho_{\rm out}(y)}{\rho(a)}
 =\log\frac{d(a)}{d(y)}+\int_a^y(\lambda/d(t)-1)\,dt/t .
\]
The slope condition gives \(\lambda=2M-2\); the desired gauge is \(\rho(a)=1/20\). A nonzero mismatch in the slope condition, even at the rounding scale, leaves a logarithmically divergent integral at zero when bounding the absolute log defect.

For the frozen Hardy coefficients, \(M=C-B/(1+\lambda)\) follows by evaluating the analytic derivative at zero. Solving the resulting quadratic fixes the trial rate at \(0.60573370125551789361111835902248\ldots\). The potential powers are rebuilt at that rate. A spatial dilation \(s\in[1-2^{-36},1+2^{-36}]\) fixes the gauge and preserves \(M\). Denote the result by \(\rho_*\) and its rate by \(\lambda_*\). These operations select a member of the trial family. A check of the stationary equation is still necessary.

For stationary residual \(R_*\) of \(\Omega_*\), the integral of \(|R_*|/(\rho_*yd_*)\) over the positive half-line is less than \(Y=1.028\times10^{-7}\). This bounds the absolute variation of the log fixed-point defect between *any* two anchors, including the ends after the leading power is extracted. Arb verifies positivity of both denominators, exact removal of the linear residual at zero and algebraic decay in the exterior. The integral is invariant under the gauge dilation. [Normalized-defect verifier](../benchmarks/ccf_normalized_defect.py)

## Whole-line logarithmic velocity

Use \(x=\log y\), \(w(y)=\min(y,y^{-1/2})\) and the Banach space with norm \(\|f\|_w=\operatorname{ess\,sup}_{y>0}|f(y)|/w(y)\). The odd extension of the vorticity gives the linear map
\[
 m_f(y)=\frac1\pi\int_0^\infty f(yu)K(u)\,du,\quad
 K(u)=\log\left|\frac{1+u}{1-u}\right|,\quad
 M_f=\frac2\pi\int_0^\infty f(t)\,dt/t .
\]
For this definition, \(f\) is a density; a perturbation written in vorticity has the opposite sign. The estimates below use absolute values and also hold for complex inputs.

* \(|m_f(y)-M_f|\le C_0 y\|f\|_w\), where \(C_0\) bounds \(\pi^{-1}\int u|K(u)-2/u|\,du\). Over \([0,2]\), use \(uK+2\le2K+2\) and \(\int_0^2K=3\log3\). For \(u\ge2\) the power series gives \(0\le K(u)-2/u\le8/(9u^3)\). This gives \(C_0<4\).
* \(|m_f(y)|\le C_\infty y^{-1/2}\|f\|_w\), where \(C_\infty\) bounds \(\pi^{-1}\int u^{-1/2}K(u)\,du\). Split at \(1/2,2\). On the ends use \(K\le8u/3\) and \(K\le8/(3u)\); on the middle use \(u^{-1/2}\le\sqrt2\). This gives \(C_\infty<3\).
* For a log shift of at most \(h\le1/2\), \(|\Delta m_f|\le b(h)\|f\|_w\), where \(b(h)=2h[1+e^h(1+\log(6/h))]/\pi\). The log kernel \(k(v)=e^v K(e^v)\), minus \(2\mathbf1_{v>0}\), is positive, increasing to its pole on the left and decreasing from the pole on the right. Its superlevel sets are intervals. Integrating translated level sets bounds the translation difference in \(L^1\) by twice the largest integral of this unimodal function over length \(h\) (equivalently integrate twice the minima of \(h\) and the level-set lengths). Such an interval can be taken to meet zero. There \(k(v)\le e^h\log(3/|v|)\), whose integral on length \(h\) is largest when centered at zero. The step adds \(2h\).

For the level-set bound the maximizing interval may be chosen as the superlevel interval of length \(h\), since the superlevel sets are nested. The logarithmic spike is integrable.

## Contracting the continuum variables

Use logarithmic panels \([x_i,x_{i+1}]\) between \(r=2^{-12}\) and \(R=2^{24}\) in physical coordinates. Prescribe the left density \(q_i\) and drift \(d_i\), the end amplitudes \(A_0,A_\infty\), and \(\lambda\). For a trial input \(f\), set, with \(y_i=e^{x_i}\),
\[
 d_f(y)=d_i-[m_f(y)-m_f(y_i)],\qquad
 (T f)(y)=q_i\frac{d_i}{d_f(y)}\exp\!\int_{x_i}^{\log y}(\lambda/d_f(e^v)-1)\,dv .
\]
On each end use \((B,e)=(\lambda/2,m_f-M_f)\) at zero and \((1+\lambda,m_f)\) at infinity. Write \(x_e=-\infty\) or \(+\infty\), respectively. Then
\[
 (T f)(y)=A_e\, y^{\lambda/B-1}\frac{B}{B-e(y)}
 \exp\!\int_{x_e}^{\log y}\frac{\lambda e(e^v)}{B[B-e(e^v)]}\,dv .
\]
The two end estimates make these integrals converge uniformly after the powers have been extracted. These maps are well defined even for piecewise densities with jumps. The continuous representatives on the individual pieces supply the one-sided traces for matching.

The uniform-mesh checker proves a self-map and contraction on \(\|f\|_w\le24\) whenever \(0.60\le\lambda\le0.61\), \(d_i\ge1/8\), \(|q_i|\le12w(y_i)\), \(|A_0|\le0.11\) and \(|A_\infty|\le1.5\). For an end with \(|e|\le C\|f\|_w\) at the cut and exponent \(\nu=1\) or \(1/2\) into the end, write \(l=B-24C>0\). An image-size bound is \(S=|A_e|(1+24C/l)\exp(24\lambda C/(\nu Bl))\). Its Lipschitz constant is at most \(SC(1/l+\lambda/(\nu l^2))\). Inside a panel use the shift bound \(b(h)\) and the finite integration length \(h\) instead. The wide-parameter check gives a global contraction constant below 0.236 with 4,096 panels per octave. [Uniform verifier](../benchmarks/ccf_flux_matching.py)

For a smaller matching system, center the density ball at \(\rho_*\) with radius \(r_b=0.01\). Let the log density anchors and log end amplitudes vary by at most \(\epsilon=5\times10^{-5}\) from their reference values, and vary nodal drifts and rate additively by the same amount. Fix these parameters while applying Banach's theorem. On an octave let \(H\ge\sup\rho_*/w\) and \(d_0\le\inf d_*\) be its verified bounds. At fixed parameters the local Lipschitz constant is bounded by
\[
 H\exp(Y+P+r_bG)G,\qquad
 l=d_0-\epsilon-r_b b(h),\quad
 G=b(h)(1/l+h\lambda_{\max}/l^2),\quad
 P=\epsilon[1+(2+h)/l+h\lambda_{\max}/l^2].
\]
Here \(G\) bounds the density derivative of the *log* output via the reciprocal drift, and \(P\) bounds the change at the center due to the three perturbed panel data. At an end, differentiate the convergent exponential integral in \(B\) and \(\lambda\). Varying the outer power costs the additional bound \(y^{1/2-\alpha}\log y\le1/[\mathrm e(\alpha-1/2)]\) with \(\alpha=1/(1+\lambda)>1/2\). The end-amplitude and envelope bounds include the spatial dilation.

The adaptive replay doubles the panel count on an octave until its Lipschitz bound is below one half. With 658 panels the complete map has Lipschitz constant below 0.461446 and sends the radius-0.01 ball into radius 0.007093. This proves existence and uniqueness of the continuum density **for each prescribed parameter vector** in the stated neighborhood. [Centered verifier](../benchmarks/ccf_matching_residual.py)

## What the matching residual measures

With exactly the reference parameters, \(\|T\rho_*-\rho_*\|_w\le\|\rho_*\|_w(e^Y-1)\). Dividing by one minus the contraction constant gives \(\|f_*-\rho_*\|_w<2.220\times10^{-6}\) for the conditional fixed point \(f_*\). For \(N\) panels the remaining \(2N+3\) scalar equations have the following form.

* \(N\) left-node equations \(d_i=1+\lambda-m_{f_*}(y_i)\).
* \(N+1\) trace equalities at the joins between the ends and the panels, and between adjacent panels.
* \(\lambda=2M_{f_*}-2\), and the gauge at the node \(y=1/2\).

If all vanish, the drifts agree with the physical drift on every piece and the positive density obeys the whole-line integrated flux equation. At the reference anchors, the gauge holds exactly for the right trace. The other equations have maximum absolute residual below \(7.982\times10^{-6}\) for drift, \(4.440\times10^{-6}\) for jumps after division by \(w\), and \(8.480\times10^{-6}\) for the rate. These follow from the density-error bound, \(\|M\|\le6/\pi\), and \(\sup|m_f|\le(3\log3+8)\|f\|_w/\pi\). For the last estimate use \(w\le1\) below \(t=2y\), and integrate the bound \(8y/(3t)\) on the rest using \(\int w(t)dt/t=3\).

The known Schauder existence theorem for generalized Constantin–Lax–Majda profiles uses an invariant cone in which \(\rho(y)/y\) is nonincreasing. The interval regression at \(7/2\) shows \(\rho(7/2)/(7/2)>0.38\) throughout the radius-0.01 ball, whereas the target gauge gives \(\rho(1/2)/(1/2)=0.1\). Dilation and positive amplitude scaling preserve monotonicity. Consequently that existence result cannot supply the missing zero for this branch. [Invariant set in §3.1](https://arxiv.org/html/2305.05895#S3.SS1)

The rate-equation residual bounds a mismatch at one point in matching-data space. An enclosure for a zero calls for a checked inverse acting on the derivative of this *same* matching map and bounds on its variation over a parameter ball. The 1,281-node projected log-equation inverse uses a different discretization and requires an additional consistency estimate before it could establish this result. [Finite Newton check](../benchmarks/ccf_picard_inverse.py) · [Complex spectrum and the remaining contour test](ccf-contour.md)

## Inverse tests on the retained equations

On the 658-panel mesh the numerical Schur calculation differentiates the conditional fixed point before imposing the scalar equations. It uses the recovered coefficients, the normalized rate and the spatial gauge above. At eight internal quadrature cells per panel its maximum matching residual was \(6.77\times10^{-9}\). A numerical Newton correction had maximum component \(6.64\times10^{-8}\) and rate component \(-5.23\times10^{-11}\). These are measurements on the truncated quadrature system.

Accumulating adjacent log-density jumps from the gauge yields an inverse proposal with matrix infinity norm 152.96. Applying the fourfold proposal on the right of the eightfold Jacobian gives a numerical identity defect of 0.00554. This comparison tests two finite resolutions. Let \(B\) be the proposal, \(L=I-T_f\), \(G=T_z\), \(C=E_f\), and \(D=E_z\), where \(E(f,z)\) contains the retained equations in these same cumulative log coordinates. Then the true retained Jacobian is \(S=D+CL^{-1}G\). For an approximate response \(U\) to the preconditioned parameter directions, a sufficient right-inverse bound is
\[
 \|I-DB-CU\|+\|C\|\frac{\|LU-GB\|}{1-\|T_f\|}<1 .
\]
The two residual terms need quadrature and tail validation for the continuum operators. A root also requires the preconditioned nonlinear residual and a derivative bound on its parameter neighborhood. For a right-preconditioned Newton map one can work in coordinates \(z=z_*+Bv\) and bound \(I-S(z)B\) there. [Matching inverse proposal](../benchmarks/ccf_schur_profile.py)

A separate projected log-equation check gives a rigorous finite inverse norm below 18.400 at 1,281 nodes on \(|\log(2y)|\le18\). For the same mesh the available whole-line estimate for replacing an arbitrary bounded weighted source by cell means is 58.261, already too large for a Neumann test. Even smoothing the outputs on a grid requires controlling the discarded variations. In the original log Picard map a rational trial direction preserving both the gauge and the Hilbert moment has certified gain above 1.7908 in the weighted log sup norm. Multiplying such a direction by smooth notches at every input sampling node preserves its limiting integrated response while making all those sampled inputs zero. Consequently input point sampling alone cannot approximate this derivative in operator norm in that space. Cell averages and interpolation of the *output* impose different consistency estimates. [Picard counterexample](../benchmarks/ccf_picard_check.py) · [Continuum transfer check](../benchmarks/ccf_picard_inverse.py)

## Regularity if the traces match

Suppose the finite equations vanish. The matched density and drift are continuous and the flux equation holds across all joins. On any compact interval away from zero, the velocity shift bound gives local Hölder continuity of the density for every exponent \(0<\gamma<1\). At zero the end formula gives \(\rho(y)=A_0 y(1+O(y))\). For two comparable small positive arguments, the flux formula bounds the density increment by a constant times \(y(|\Delta\log y|+b(|\Delta\log y|))\). This is \(O(|\Delta y|^\gamma)\). For separated scales or opposite signs, the linear envelope gives the same Hölder estimate for the odd extension of \(\Omega\).

The local Hölder estimate for the Hilbert transform now gives \(h=H\Omega\in C^\gamma_{\rm loc}\). A smooth cutoff reduces this statement to compactly supported data since the separated tail is smooth on each compact interval. Set \(d=1+\lambda-\int_0^1 h(sy)\,ds\). If \(\Omega\in C^{k,\gamma}_{\rm loc}\), the same cutoff argument applied to derivatives yields \(d,h\in C^{k,\gamma}_{\rm loc}\). Near zero the end formula for \(\Omega/y\) preserves this regularity. In particular the operation \(v\mapsto\int_0^1[v(sy)-v(0)]\,ds/s\) preserves it for \(v=\lambda/d\). For \(k=0\) use \(\int_0^1 s^{\gamma-1}ds\); for positive derivative orders differentiate under the integral. The equation \(\Omega'=(\Omega/y)(h-1)/d\) therefore gains one derivative, also at zero by continuity and the known slope. This proves smoothness at every finite point for a matched root. [Plemelj–Privalov estimate for compactly supported Hölder densities, Appendix C](https://faubox.rrze.uni-erlangen.de/dl/fi6NRZqyNQpHdARouR9UTK/Scattering.pdf?inline=&skipCounter=true#page=41)

The outer formula gives \(\rho(y)\sim A_\infty y^{-\alpha}\). On \([y/2,2y]\) the same log shift bound gives a uniform scaled Hölder estimate for \(y^\alpha\rho(y\,\cdot)\) as \(y\to\infty\). In the odd Hilbert integral, the regions below \(y/2\) and above \(2y\) contribute \(O(y^{-\alpha})\) by the power envelope. The local principal value satisfies the same bound by subtracting the value at \(y\). Thus \(h=O(y^{-\alpha})\) and the flux equation gives \(\Omega'=O(y^{-1-\alpha})\).

With python-flint available, replay from the repository root.

```sh
python benchmarks/ccf_normalized_defect.py --bits 160
python benchmarks/ccf_flux_matching.py --bits 128
python benchmarks/ccf_matching_residual.py --bits 192
```

## Whole-line inverse for the normalized profile

Write \(q=\log(2y)\), \(W=1+\log(1+y^2)/2\), \(g=\log(-\Omega/y)\), \(M=H\Omega(0)\), and \(d=2M-1-U/y\). Perturb the exactly normalized trial \(g_c\) by elements of the real Banach space in which \(u/W\) extends continuously to both logarithmic ends and \(u(0)=0\) in the \(q\) coordinate. The norm is \(\|u/W\|_\infty\). The flux map is
\[
 (Tg)(q)=\log(0.1)+\log\frac{d(1/2)}{d(y)}
       +\int_{1/2}^y \left(\frac{2M-2}{d(t)}-2\right)\frac{dt}{t}.
\]
The parameter varies with the density in this equation. The velocity is the integrated odd Hilbert kernel. On the tested ball, the density has a linear envelope at zero and decays faster than \(y^{-1/2}\) at infinity. The velocity bounds give \(U/y-M=O(y)\) at zero and \(U/y=O(y^{-1/2})\) at infinity. The integrand vanishes to first order at zero and approaches a constant with integrable error at infinity. Thus \(Tg-g_c\) belongs to the perturbation space. Differentiation under the integral is justified by the same envelopes with additional powers of \(W\), and the checked positive lower bounds for \(d\). A fixed point satisfies \((D\Omega)'=\lambda\Omega\), the center gauge and \(\lambda=2M-2\). These end formulas give a nonzero slope and a nonzero leading power at infinity. The regularity argument above applies to this integrated equation.

Let \(K=DT(g_c)\). The extraction \(E\) takes values of the **output** divided by \(W\) at all retained nodes and the limit of that ratio at infinity. The interpolation \(P\) is linear on the scaled outputs between nodes. Outside the nodes it continues the unscaled output by a constant on the left and by a line with the retained slope on the right. It reinstates the zero gauge value. Then \(EP=I\) and \(\|P\|\le1+2^{-80}\). The 2,703 retained coordinates include the independent slope. On the exterior as well as on each interior slab the kernel interpolation check bounds \((I-PE)K\) on **arbitrary** unit inputs. [Output interpolation and logarithmic tails](../benchmarks/ccf_picard_inverse.py)

For \(A=I-EKP\) take a dyadic matrix \(C\), proposed by a binary64 solve. To bound \(z=\|I-CA\|\) the verifier encloses the refined finite matrix in interval arithmetic, checks its product with \(C\), and adds the continuum quadrature error row by row. It verifies the identity of the dyadic matrices in the two calculations. Let \(N\) bound \(\|CEK\|\). Integration of signed cell masses alone could underestimate this norm. For each combined kernel row the calculation adds the within-cell variation, weighted source midpoint error, singular Simpson error, finite arithmetic error and omitted tails. These checks also give \(N_Y\) bounding \(\|CEK(g_c-Tg_c)\|\), and \(N_\eta\) bounding \(\|CEK(I-PE)K\|\), using the local envelopes of these particular inputs. [Retained products](../benchmarks/ccf_streamed_projection.py) · [Quadrature](../benchmarks/ccf_hat_quadrature.py) · [Kernel variation](../benchmarks/ccf_kernel_variation.py) · [Finite arithmetic](../benchmarks/ccf_output_roundoff.py)

When \(z<1\), the exact operator \(B=(I-PEK)^{-1}=I+PA^{-1}EK\) exists. Write \(Y=\|g_c-Tg_c\|\) and \(\eta=\|(I-PE)K\|\), and put \(p=(1+2^{-80})/(1-z)\). For the map \(g\mapsto g-B(g-Tg)\), the preconditioner norm, displacement and center derivative are at most
\[
 b=1+pN,\qquad Y_B=Y+pN_Y,\qquad Z_B=\eta+pN_\eta .
\]
Here the center derivative is \(B(I-PE)K\). The full nonlinear calculation bounds \(H=\sup\|D^2T\|\) on a ball of radius \(10^{-5}\). A checked radius \(r\le 10^{-5}\) must satisfy both
\[
 Y_B+Z_Br+bHr^2/2<r,\qquad Z_B+bHr<1.
\]
The moment derivative gives \(|\lambda-\lambda_c|\le2r\sup\|DM\|\). All bounds use the same normalized trial, including the spatial gauge dilation. [Nonlinear curvature and density conversion](../benchmarks/ccf_log_curvature.py) · [End-to-end radii test](../benchmarks/ccf_full_contraction.py)

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_full_contraction.py --reference 8 --bits 160
```

At 160 bits with refinement eight the retained inverse defect was below 0.099356 and the discarded output norm below 0.024727. The verified bounds were \(Y_B<2.514\times10^{-8}\), \(Z_B<0.383881\), \(b<21.219\) and \(H<4717.834\). The tested radius was \(4.50267594\times10^{-8}\) to nine significant digits. Its image radius was below \(4.253\times10^{-8}\), and the Lipschitz bound was below 0.388389. The resulting weighted density error is below \(1.119\times10^{-6}\) and \(|\lambda-\lambda_c|<3.610\times10^{-7}\). The componentwise calculation uses directed bounds before rounding these reported numbers.

An independent refinement-64 assembly verified the same inverse proposal with retained inverse defect below 0.007571. This gave \(Y_B<2.409\times10^{-8}\), \(Z_B<0.350665\), \(b<19.349\), a root radius below \(4.091\times10^{-8}\), and Lipschitz constant below 0.354399. The exact rate satisfies **\(0.60573337334936<\lambda<0.60573402916168\)**. The density error in the norm with weight \(\min(y,y^{-1/2})\) is below \(1.017\times10^{-6}\). The same run propagates the errors to the complex spectral correction. [Compressed reference check](../benchmarks/ccf_projected_rules.py)

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_full_contraction.py --reference 64 --bits 160 --spectral
```
