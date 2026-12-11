# CCF contour counts and the spectrum at zero

For the validated CCF1 profile, the physical weighted odd operator has exactly one eigenvalue in the closed right half-plane. It is real and algebraically simple, with \(0.36464227<\mu<0.36585768\). The analytic retained matching determinant has counterclockwise winding \(+1\) on the boundary of the radius-64 right half-disk. The local disk count supplies the eigenvalue, while a dissipative metric of negative index one bounds the global algebraic count. [Physical contour proof](#coverage-of-the-unstable-half-plane) · [Whole-line profile](ccf-flux-matching.md)

## The finite complex count

Set \(d_*=1+\bar\lambda\), \(h=H\bar\Omega\), \(D=d_*y-\bar U\), \(h_0=h(0)\) and \(W=\bar\Omega-y\bar\Omega'\). On the smooth odd slice, perturbations satisfy \(f'(0)=Hf(0)=0\). At an exact stationary profile these conditions remove the two symmetry directions. At the frozen profile they specify the trial space. Independent of stationarity, \(W'(0)=0\) and \(HW(0)=h_0\). The latter follows from \(H[y\bar\Omega'](0)=-(2/\pi)\int_0^\infty\bar\Omega' =0\).

Generate \(n+2\) trial functions \(f_k=-\Re G_k'\), where \(G_k=3t^{1/4}(2/t-1)^k\), \(t=1-iy/3\) and \(0\le k<n+2\). Their Hilbert transforms and primitives are \(-\Im G_k'\) and \(-\Im G_k\). Eliminate the first two coefficients using the two phase functionals. This gives \(n\) slice columns and an extension column with zero slope and unit moment. The perturbation basis is independent of the stored eigenmode and its fitted growth.

Use \(m\) equally spaced angular midpoints on \((0,\pi/2)\), mapped by \(y=3\tan\theta\). For each trial column form the regularized linear action
\[
(h-1)f-D f' +\bar\Omega (Hf-Hf(0))+\bar\Omega'(V-yHf(0)),\qquad V'=Hf,\quad V(0)=0.
\]
Subtract its sampled odd Hilbert moment along \(W/h_0\). Fit the resulting values to the slice columns by weighted least squares, with mapped midpoint measure \(dy/(Dw^2)\), \(w=-\bar\Omega y(1+y^2)^{(1/d_*-11/20-1)/2}\). The midpoint rule defines both the finite moment and the finite inner product. Arb verifies the positivity of the weights, solves the projected normal equations, and isolates all complex eigenvalues of the real reduced matrix \(M\).

| Slice dimension | Midpoints | Positive root, rounded | All other real parts below | Roots in \(\lvert z-0.365\rvert<0.05\) |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 96 | 0.3748956670 | −0.06818 | 1 |
| 36 | 144 | 0.3662988331 | −0.06921 | 1 |
| 48 | 192 | 0.3653749482 | −0.07083 | 1 |
| 72 | 288 | 0.3653402669 | −0.07588 | 1 |
| 48 | 384 | 0.3657281003 | −0.07078 | 1 |

Every enclosure lies strictly on one side of the imaginary axis and of the indicated circle. The number of enclosed roots, with algebraic multiplicities, equals the winding number of \(\det(zI-M)\) along the counterclockwise circle. Reality follows by conjugate pairing and the verified count of one in the entire right half-plane. Replays at 640 and 896 bits agree for the 48- and 72-dimensional matrices with fourfold oversampling. Changing the quadrature at fixed dimension shifts the positive eigenvalue, as the two 48-dimensional rows show.

In coordinates consisting of the slice followed by the unit-moment extension, the extended matrix is \(\left(\begin{smallmatrix}M&b\\0&0\end{smallmatrix}\right)\). Its exact characteristic polynomial is \(z\det(zI-M)\). The validated spectrum of \(M\) excludes zero, so the additional zero is simple in this finite extension. A separate argument below establishes simplicity at zero for the continuum extension using the normalized contraction. [Finite verifier](../benchmarks/ccf_contour.py)

### Finite resolvent on the entire counting circle

Let \(G\) be the positive sampled Gram matrix of the phase slice. For a validated diagonalization with right columns \(r_j\), inverse rows \(l_j\), and poles \(\nu_j\), the induced energy norm of its spectral projector equals \(p_j=\sqrt{(r_j^*Gr_j)(l_jG^{-1}l_j^*)}\). On the whole region \(\Re z\ge0,\ |z-c|\ge r\), take \(d_j=-\Re\nu_j\) for left poles and \(d_j=r-|\nu_j-c|\) for the single pole inside the circle. The partial fractions give
\[
 \sup_z\|(zI-M)^{-1}\|_G\le\sum_j p_j/d_j.
\]
For the 72-dimensional slice and \((c,r)=(0.365,0.05)\) the 2,304-bit calculation gives an upper bound of 800.992. An additive error below 0.0012484 in the same energy operator norm suffices to preserve the finite count. For the 48-dimensional slice the corresponding bound is 536.136. On its narrower circle \((0.36525,0.0002)\) the bound is 27,374.751, giving a sufficient error below \(3.6530\times10^{-5}\). The homogeneous extension zero is excluded before computing the resolvent. Applying these thresholds to a spectral-parameter-dependent reduction requires analyticity inside the circle, an invertible eliminated block and a bound on the actual reduced-operator difference. Root residuals alone supply none of those estimates.

## A zero-free whole-line correction block

Write \(d=D/y\), \(t=\log y\), \(\ell=\bar\lambda-\mu\), \(g(y)=y^{-1}\int_0^y f(s)\,ds\), and \(m(y)=V(y)/y\). Direct differentiation gives
\[
(D f-\bar\Omega V)'=\ell f-(Lf-\mu f).
\]
At a putative slice eigenvalue the removed output has the form \(Lf-\mu f=cW\). Indeed \((Lf)'(0)=0\) when both phase conditions hold. Retain \(c\) as a scalar matching unknown. Define \(J_W(y)=y^{-1}\int_0^y W(s)\,ds\). The integrated equations are
\[
 f=(\ell g+\bar\Omega m-cJ_W)/d,\qquad
 \partial_tg=(\ell/d-1)g+(\bar\Omega m-cJ_W)/d.
\]
The integration constant is zero because the perturbation is smooth and odd, with \(D(0)=V(0)=0\). At the origin \(g=O(y^3)\) on the slope-zero slice. Transport of a possible homogeneous term from \(t=-\infty\) vanishes under the origin gap below. At the outer cutoff the forward integration starts from a prescribed \(g\).

Use the norm \(\|f\|_b=\sup_{y>0}|f(y)|/b(y)\), \(b(y)=\min(y,y^{-1/2})\). Fix \(c\), the traces of \(g\) at panel starts, and the corresponding values of \(m\). The origin moment is fixed at zero. Subtracting these prescribed values means that the infinite-dimensional correction sees \(m(t)-m(t_i)\) on interior panels, \(m(t)-m(-\infty)\) at the origin, and \(m(t)\) on the final half-line. The phase forcing cancels between inputs with the same matching data. The angular trial matrix above uses different matching conditions.

Let \(M\) bound \(\|\bar\Omega\|_b\), let \(r=2^{-16}, R=2^{32}\), and let \(h_p=\log(2)/4096\) be the log-panel width. The odd logarithmic kernel bounds in the flux verifier give, for inputs of norm one, \(|m(y)-m(0)|\le C_0 y\) at the origin, \(|m(y)|\le C_\infty y^{-1/2}\) at infinity, and \(|m(t)-m(t_i)|\le\omega_K(h_p)\) on an interior panel. Here \(m(0)\) denotes the limit in the spatial variable. The same kernel estimates apply to complex inputs by absolute values. Positive drift lower bounds on the inner, middle and outer regions are denoted by \(d_n,d_i,d_f\). The certificate uses \(d_i=0.1275\) from the whole-line drift verification, \(d_n=d_*-h_0-M C_0 r\), and \(d_f=d_*-M C_\infty R^{-1/2}\). [Kernel bounds](../benchmarks/ccf_flux_matching.py) · [Frozen drift verification](../benchmarks/ccf_proof_bounds.py)

For \(\Re\mu\ge0,\ |\mu|\le64\), use \(\Re\ell\le\bar\lambda\) and \(|\ell|\le A=64+\bar\lambda\). On the inner region the inhomogeneous term in the ODE for \(g\) is bounded by \(MC_0 y^2/d_n\). Integrating that power from the origin gives the denominator \(3-\bar\lambda/d_n>0\). On the outer region the ratio of output weights in the forward integral gives \(1/2-\bar\lambda/d_f>0\). On an interior panel the weight ratio is at most \(e^{h_p/2}\). Substitution into the algebraic equation for \(f\) gives these bounds on the three pieces of the linear correction \(T_\mu\).

| Region | Upper bound | Outward-rounded result |
| --- | --- | ---: |
| \(y\le r\) | \((MC_0r/d_n)[1+A/(3d_n-\bar\lambda)]\) | 0.444957 |
| Interior | \((M\omega_K(h_p)/d_i)[1+(A h_p/d_i)\exp((\bar\lambda/d_i+1/2)h_p)]\) | 0.133198 |
| \(y\ge R\) | \((MC_\infty R^{-1/2}/d_f)[1+A/(d_f/2-\bar\lambda)]\) | 0.104993 |

Thus \(I-T_\mu\) is invertible on the weighted bounded-density space at prescribed matching data, uniformly on the closed half-disk, with inverse norm below 1.801660. This removes that block as a possible source of zeros of the integrated matching system. Deciding which nonzero smooth eigenfunctions exist requires enforcing all trace equations, the phase conditions, matching at the cuts and the retained scalar equation. Counting a different finite matrix requires a verified comparison with this matching system. The bound on the half-disk leaves larger complex growth untested. [Whole-line correction verifier](../benchmarks/ccf_contour_flux.py)

## Which spectrum the matching equations describe

The following correspondence is conditional on a smooth odd exact background with nonzero origin slope, \(d=D/y\) bounded above and below by positive constants, \(d(0)=\lambda/2\), \(d(\infty)=1+\lambda\), and the nonzero leading algebraic tail and differentiated bounds of the weighted realization. In particular \(\Omega,W=O(y^{-\alpha})\) at infinity, \(W=O(y^3)\) at zero, and \(1/2<\sigma<\alpha=1/(1+\lambda)<1\). Write \(X=L^2(w^{-2}d\tau)\), \(d\tau=dy/D\), with \(w\asymp y^2\) at zero and \(w\asymp y^{-\sigma}\) at infinity. The operator domain is \(f/w\in H^1(d\tau)\). On \(Y=\{f\in X:Hf(0)=0\}\) the operator is \(B_s f=Q_0 Lf\), where \(Q_0v=v-Hv(0)W/h_0\). Use the boundedness of the regularized nonlocal term on \(X\) and the bounded multiplication term in the conjugated transport operator. [Weighted operator and hypotheses](ccf-proof-obligations.md#an-obstruction-in-ordinary-l2)

For an exact profile in the normalized density neighborhood below, the needed leading tail and first differentiated tail bound follow from stationarity. Its nonzero negative slope makes \(\Omega<0\) initially. The exact identity \(D\Omega=\lambda\int_0^y\Omega\) precludes a first positive zero. For \(F=-\int_0^y\Omega>0\) it gives
\[
\frac{d\log F}{d\log y}=\frac{\lambda}{d(y)}.
\]
The odd logarithmic kernel gives \(U/y=O(y^{-1/2})\). Thus \(\lambda/d-\lambda/(1+\lambda)=O(y^{-1/2})\) has an integrable tail in \(d\log y\). It follows that \(F/y^{\lambda/(1+\lambda)}\) approaches a finite, strictly positive constant with relative error \(O(y^{-1/2})\). The identity for \(D\Omega\) now gives \(-\Omega=C y^{-\alpha}(1+O(y^{-1/2}))\), \(C>0\).

To bound the derivative, write \(\log(-\Omega)=\log F-\log y-\log d+\log\lambda\). On a logarithmic displacement of length \(s\le1/2\) its change is bounded by \(C_1(s+\omega_K(s))\), using the drift floor and the modulus for \(U/y\). Since \(\omega_K(s)=O(s(1+|\log s|))\), this gives a Dini modulus relative to \(|\Omega(y)|\) for neighboring values. In the odd Hilbert integral, the parts with spatial coordinate \(v<y/2\) and \(v>2y\) have magnitude \(O(y^{-\alpha})\) by the preceding tail. In the middle part subtract \(\Omega(y)\) at the pole. The relative Dini modulus bounds that integral by \(O(|\Omega(y)|)\), and the principal value of the constant term on this rescaled central interval is bounded. Thus \(H\Omega=O(y^{-\alpha})\). The equation \(y\Omega'/\Omega=(H\Omega-1)/d\) yields \(y\Omega'/\Omega=-\alpha+O(y^{-1/2})\). These estimates supply \(w\asymp y^{-\sigma}\), \(W=O(y^{-\alpha})\) and \(\Omega'=O(y^{-1-\alpha})\) for the correspondence. All these implications still assume exact stationarity.

**From the operator to matching.** One-dimensional Sobolev embedding on the full \(\tau\)-line gives \(f/w\in C_0\). In particular \(f=o(y^2)\) at the origin and \(f=o(y^{-\sigma})\) at infinity. Thus \(f\) belongs to the bounded-density space used for the correction and to ordinary \(L^2(dy)\). Its Hilbert primitive is locally absolutely continuous, and its origin moment is the absolutely convergent odd moment integral. For a root chain write \((B_s-\mu)f_j=f_{j-1}\) with \(f_{-1}=0\). Then \((L-\mu)f_j=f_{j-1}+c_jW\) for a scalar \(c_j\). Integrating the distributional flux identity at zero gives the displayed matching equations with the extra source \(-y^{-1}\int_0^y f_{j-1}\) in \(d f_j\). If \(g_j=y^{-1}\int_0^y f_j\), the inner integrating factor transports \(g_j(t_0)=O(e^{2t_0})\) to zero as \(t_0\to-\infty\). Indeed \(\Re(\ell/d-1)\to1-2\Re\mu/\lambda\le1\). This justifies the inner integration condition for the entire operator domain at a root, including rates on the imaginary axis.

**From matching to the operator.** Start with a fully matched bounded-density solution on the slice, with the inner Volterra integration condition. At zero the kernel estimate gives \(m=O(y)\). Since \(\Omega=O(y)\) and \(J_W=O(y^3)\), integration first gives \(g,f=O(y^2)\). The coefficient of \(g\) has real part below 2 sufficiently near zero, as above. This improves the cancellation in the odd primitive. The subtracted kernel is
\[
m(y)-m(0)=\frac1\pi\int_0^\infty f(t)\left[\frac1y\log\left|\frac{y-t}{y+t}\right|+\frac2t\right]dt .
\]
For \(0<t<2y\), rescaling \(t=yu\) bounds the integral by \(O(y^2)\), including the integrable logarithmic singularity. For \(t>2y\) the kernel in brackets is \(O(y^2/t^3)\). The range \(2y<t<1\) contributes \(O(y^2|\log y|)\). The range \(t\ge1\) contributes \(O(y^2)\). With \(m(0)=0\), a second integration gives \(g,f=O(y^{5/2})\), using \(y^3(1+|\log y|)=O(y^{5/2})\).

At infinity choose any \(\sigma<\beta<\alpha\). For all sufficiently large \(y\) the real part of \(\ell/d-1\) is below \(-\beta-\epsilon\) for some \(\epsilon>0\), because its limit is \(-(1+\Re\mu)\alpha\). The terms \(\Omega m\) and \(J_W\) are \(O(y^{-\alpha-1/2})\) and \(O(y^{-\alpha})\), respectively. Forward integration from the last cutoff gives \(g,f=O(y^{-\beta})\). For a root chain, induction applies the same argument with the source \(y^{-1}\int_0^y f_{j-1}\), which is \(O(y^{5/2})\) at zero and \(O(y^{-\beta})\) at infinity.

These two strict improvements give \(f\in X\) and \(f\in L^2(dy)\). The logarithmic primitive agrees with the primitive of the \(L^2\) Hilbert transform: this follows first for smooth compactly supported approximations and then by the \(L^2\) continuity of \(f\mapsto\int_0^y Hf\), equivalently pairing with the square-integrable logarithmic kernel for each fixed \(y\). The matched algebraic equation gives local absolute continuity away from zero, with no jumps at panel boundaries. Distributional differentiation yields \((L-\mu)f_j=f_{j-1}+c_jW\). Its regularized nonlocal part belongs to \(X\), so the transport part does as well. After division by \(w\), the conjugated transport equation shows \(\partial_\tau(f_j/w)\in L^2(d\tau)\). Each matched coefficient therefore belongs to the operator domain and applying \(Q_0\) recovers the root chain. This establishes the weighted-domain statement without requiring a Taylor series for perturbations.

**Algebraic multiplicity.** For \(N\) interior panels a square matching system retains \(N+1\) cut values of \(g\), \(N\) values of \(m\) at interior left endpoints, and \(c\). Impose \(N+1\) matching conditions for \(g\) from the region on the left, \(N\) moment-value conditions, and the global origin moment equation \(Hf(0)=0\). The outermost region uses the last retained \(g\) as its initial value. Once these conditions hold, the algebraic equation also matches \(f\) across every cut. An independent additional equation for \(c\) would duplicate the moment projection of the differential equation.

In a neighborhood of a contour point where the strict contraction and endpoint gaps hold, the integrated reconstruction depends analytically on the complex rate. The Volterra factors are exponentials of integrals affine in the rate, and the strict endpoint gaps dominate their derivatives, including the resulting logarithmic powers. The Neumann inverse of the discarded block is analytic. Let \(S(z)\) be the square matrix of the indicated trace discrepancies after this reconstruction.

For any \(k\ge1\), impose \(S(z)p(z)=0\) modulo \((z-\mu)^k\) on matching-data polynomials of degree less than \(k\). Successive Taylor coefficients of the reconstructed perturbation then satisfy the flux recurrence above, including the preceding coefficient from \((\lambda-z)g(z)\). Each meets the matching conditions and belongs to the operator domain by the endpoint argument. Conversely a length-\(k\) chain gives the matching coefficients through its traces and \(c_j\). Uniqueness of the discarded-block solve at each Taylor order gives the inverse correspondence. Zero coefficients create no free anchors, since the traces are fixed and \(HW(0)=h_0\ne0\). Thus the space of matching jets has dimension \(\dim\ker(B_s-\mu)^k\). For an isolated eigenvalue and a regular analytic matching matrix, the order of the determinant zero equals the eventual dimension of this kernel, because a local Smith factor of degree \(m\) contributes \(\min(k,m)\) dimensions to the matching jets. This identifies algebraic multiplicities for this matching formulation. This identity also determines the winding from a certified physical count and boundary invertibility. [Güttel and Tisseur, analytic matrix Smith form](https://eprints.maths.manchester.ac.uk/2531/2/main.pdf#page=12)

At \(\mu=0\) the preceding result concerns the slice \(Y\). If zero is isolated and has finite multiplicity, the extended operator on \(X=Y\oplus\operatorname{span}(e)\), where \(e\) is a smooth compactly supported odd function, vanishing near zero and scaled to unit origin moment, adds one to its algebraic multiplicity. Indeed the extension is upper triangular with lower diagonal block zero. Its Riesz projection has diagonal blocks equal to the slice Riesz projection and the scalar identity. Coupling in the upper-right block can change Jordan chain lengths. For \(\mu\ne0\) every root chain already lies in the slice. The table of finite matrix spectra and the weighted density neighborhood alone do not establish existence of an exact profile or a continuum eigenvalue count.

### The physical slice and the extension at zero

The validated exact profile has \(0.6057333403<\lambda<0.6057340622\) and satisfies the regularity and endpoint bounds above. Its preconditioned Newton map has contraction constant below \(0.389\). Since its preconditioner is invertible, \(I-D\mathcal T\) is invertible at the exact profile for the gauge-normalized log-density map \(\mathcal T\). Write \(a=1/2\), \(q=\log(2y)\), and \(\omega_{\log}=1+\log(1+y^2)/2\). [Normalized contraction](ccf-flux-matching.md)

For \(Lv=\delta\lambda\,S\), set \(m_v=y^{-1}\int_0^y Hv\), \(\delta d=\delta\lambda-m_v\), and \(u=v/\Omega\). The stationary flux equation and its linearization give \((Dv+y\,\delta d\,\Omega)'=\lambda v+\delta\lambda\,\Omega\). Dividing by \(D\Omega\) and integrating yields
\[
 u(q)-u(0)=[-\delta d/d]_0^q+
 \int_0^q\left(\frac{\delta\lambda}{d}-\frac{\lambda\delta d}{d^2}\right)\,ds.
\]
All primitives here are locally absolutely continuous away from zero. If \(\delta\lambda=2Hv(0)\) and \(|v(y)|\le C\min(y,y^{-1/2})\), the moment estimates give \(m_v-Hv(0)=O(y)\) at zero and \(m_v=O(y^{-1/2})\) at infinity. Since \(d(0)=\lambda/2\), the integrand is \(O(y)\) at zero. At infinity it equals \(\delta\lambda/(1+\lambda)^2+O(y^{-1/2})\). Thus \(u/\omega_{\log}\) has limits at both ends. When \(v(a)=0\), this is precisely the equation \(u=D\mathcal T\,u\) in the normalized space.

First apply this identity to \(v=S=y\Omega'\), with \(LS=0\) and \(HS(0)=0\). The ratio \(S/\Omega\) tends to one at the origin. If \(S(a)=0\), it would give a nonzero element of the kernel of \(I-D\mathcal T\). Hence \(S(a)\ne0\).

Now any zero eigenvector of the physical slice satisfies \(Lf=cW\). Put \(v=f-cT+kS\), where \(T=\Omega+(1+\lambda)S\), and choose \(k\) so that \(v(a)=0\). From \(LT=T\), \(W=T-(2+\lambda)S\), and \(Hf(0)=0\), one obtains \(Lv=\delta\lambda S\) and \(\delta\lambda=2Hv(0)=-c(2+\lambda)\). The weighted operator domain gives \(f=o(y^2)\) at zero and \(f=o(y^{-\sigma})\) at infinity, so \(v\) satisfies the required density envelope. Invertibility now gives \(v=0\). Taking the origin moment of \(f=cT-kS\) yields \(c=0\), and \(f=o(y^2)\) forces \(k=0\). This excludes a zero eigenvalue of the physical slice. Counting its other eigenvalues still requires a continuum spectral argument.

The reference transport operator \(A\) is invertible at zero and the correction is relatively compact, so the closed extension \(B\) is Fredholm of index zero. Choose a smooth compactly supported odd \(e\), supported away from zero, with \(He(0)=1\). Its span complements the slice \(Y\) in the space and in the domain. In these coordinates \(B\) differs from \(\operatorname{diag}(B_s,0)\) by the rank-at-most-one column \(Be\), where \(B_s=B|_Y\). The scalar zero block has index zero. Consequently \(B_s\) is Fredholm of index zero and the injectivity just proved gives \(0\in\rho(B_s)\). Replacing \(e\) by \(e-B_s^{-1}Be\) diagonalizes the extension. Its zero has algebraic multiplicity one. [Relative compactness in this realization](ccf-proof-obligations.md#an-obstruction-in-ordinary-l2)

## Conditional transfer to a nearby exact profile

Let \(\Omega_c(y)=\widetilde\Omega(sy)\) be the origin-normalized trial at rate \(\lambda_c\), with the exact gauge \(\Omega_c(1/2)=-1/20\) and \(1-2^{-36}<s<1+2^{-36}\). Assume a smooth odd exact stationary profile with rate \(\lambda\) satisfies
\[
\|\Omega-\Omega_c\|_b\le0.001,\qquad |\lambda-\lambda_c|\le10^{-8}.
\]
The following bounds apply to every profile in this example neighborhood. Its rate half-width of \(10^{-8}\) is narrower than the proved rate enclosure. Replaying the same estimate with the actual density and rate radii gives a discarded inverse bound below 1.801665 on the closed right half-disk of radius 64. [Normalized trial](../benchmarks/ccf_normalized_defect.py) · [Conditional verifier](../benchmarks/ccf_contour_flux.py)

The analytic envelope of the centered trial is below 11.634778, including the gauge dilation factor \(\max(s,s^{-1/2})\). The envelope of the exact density is therefore below 11.635778. Since \(b(y)=y\) near zero, the difference of the two origin slopes has magnitude at most 0.001. The verified centered slope interval guarantees \( |\Omega'(0)|>0.0971946\). Differentiating the exact stationary residual at zero now gives \(H\Omega(0)=1+\lambda/2\). This permits using \(\lambda_{\min}/2-M C_0r\) at the inner end. The outer end uses \(1+\lambda_{\min}-M C_\infty R^{-1/2}\).

For the global floor start from the certified raw-profile drift bound 0.1275. Changing a basis power \(p=1-q\), \(q\ge 1/2\), changes the primitive divided by \(y\) by at most \(\sqrt 2(2+\pi/2)\|P\|_1|\Delta p|\) uniformly. Indeed, writing \(z=y/s_{\rm basis}\), \(t=1-iz\), the power derivative contains \(t^p\log(t)/z\). For \(z\le1\), \(|\log t|\le z\). For \(z\ge1\), use \(1/z\le\sqrt 2/|t|\) and \(|t|^{-q}\log|t|\le1/q\). Summing over the basis blocks gives a normalization error below \(3.501\times10^{-14}\) in \(U/y\) before the gauge dilation. A positive spatial dilation preserves the global drift infimum because \(U_s(y)/y=U(sy)/(sy)\).

The density error changes \(U/y\) by at most \((3\log3+8)\|\Omega-\Omega_c\|_b/\pi\). In the scaled odd logarithmic kernel, the integral of the absolute kernel over \(0<u<2\) equals \(3\log3\) before division by \(\pi\). For \(u>2\) use \(8/(3u)\) and \(\int_0^\infty b(v)\,dv/v=3\). Subtract this density error, the normalization velocity error and both rate errors \(|\lambda_c-\bar\lambda|\) and \(10^{-8}\) from the raw floor. This gives \(d_i>0.1239044\), while the endpoint bounds give \(d_n>0.3022431\) and \(d_f>1.6052216\). With \(\bar\lambda\) in the growth estimates replaced by \(\lambda_c+10^{-8}\), the upper bounds on the three blocks are 0.444995, 0.137390 and 0.105002. Hence the inverse bound is below 1.801785 over the same complex half-disk. This controls the discarded block uniformly in the profile and rate. The matching determinant can still depend on both.

With python-flint available, the finite calculations and the separate whole-line bound can be replayed from the repository root.

```sh
python benchmarks/ccf_contour.py --sizes 24 36 48 72 --bits 640
python benchmarks/ccf_contour.py --sizes 48 72 --bits 896
python benchmarks/ccf_contour.py --sizes 48 --oversample 8 --bits 640
python benchmarks/ccf_contour.py --sizes 72 --bits 2304 --resolvent
python benchmarks/ccf_contour.py --sizes 48 --bits 1536 --center 0.36525 --radius 0.0002 --resolvent
python benchmarks/ccf_contour_flux.py --bits 192
python benchmarks/ccf_contour_flux.py --nearby --bits 192
```

## Velocity equation on the growing-mode disk

On \(|\mu-0.365|\le 0.05\), both symmetry eigenvalues are outside the disk. In the unprojected equation put \(F=\int_0^y\Omega\), \(I=\int_0^y f\), \(j=I/(\lambda F)\), \(v=f/\Omega\), \(m=V_f/y\), and \(u=m/d\). Stationarity gives \(D\Omega=\lambda F\). With \(d\tau=dy/D\) the integrated equations become
\[
 (\partial_\tau+\mu)j=u,\qquad v=u+(\lambda-\mu)j .
\]
The solution bounded at the origin is \(j=R_\mu u\), with \(R_\mu u(\tau)=\int_{-\infty}^{\tau}e^{-\mu(\tau-s)}u(s)\,ds\). Thus the velocity satisfies the analytic equation \(m=K_\mu m\), where \(K_\mu m=V_{\Omega[I+(\lambda-\mu)R_\mu](m/d)}/y\).

The unprojected equation allows the left velocity moment to vary. On this disk an eigenvector of the quotient has a unique lift to an unprojected eigenvector, because \(L-\mu\) restricted to the symmetry span is invertible. The same elimination applies recursively to root chains. A lifted eigenvector starts with \(f=O(y)\), so \(I/F\) is bounded at zero. The resolvent formula then bounds \(f/\Omega\) to infinity. Conversely a matched bounded velocity yields \(f=O(\min(y,y^{-\alpha}))\) and the integrated equation. To see the phase-quotient domain at the origin, the velocity formula gives \(m(y)-m(0)=O(y)\). Since \(d(y)-d(0)=O(y^2)\), the transport solution gives \(f(y)=Ay+O(y^2)\) with \(A=2\Omega'(0)m(0)/\mu\). Subtract a smooth odd cutoff with the same slope. For the \(O(y^2)\) remainder, split the log kernel at \(2y\). The inner part and moment there are \(O(y^2)\), and the outer correction to the limiting moment is bounded by \(O(y^2\int_{2y}^1 dt/t)+O(y^2)\). The smooth cutoff has velocity increment \(O(y^2)\). Substitution again gives \(f=Ay+O(y^3(1+|\log y|))\). Removing the slope yields a square-integrable weighted perturbation. Differentiation of the flux and the bounded regularized nonlocal operator recover the transport domain as in the matching proof above.

The same formula defines a reference operator using \(\Omega_c,d_c,\lambda_c\) from the normalized trial. In the common coordinate \(q=\log y\), write \(d j'+\mu j=u\). For exact and reference solutions with the same velocity input, one obtains
\[
  (\partial_\tau+\mu)(j-j_c)=u-u_c+(1-d/d_c)(u_c-\mu j_c).
\]
Writing \(s=\Re\mu\), one has \(\|R_\mu\|\le1/s\). The positive velocity kernel for a one-signed profile bounds the velocity produced by \(\Omega v\) by \(\sup|U/y|\|v\|\). These estimates bound the operator perturbation directly from the density, drift and rate errors. The conjugated reference and the original flux formula can differ at a nonstationary trial; each comparison in the verifier specifies its reference. [Profile-to-spectrum transfer](../benchmarks/ccf_spectral_transfer.py)

At refinement 64 the verified radius gives errors below \(1.017\times10^{-6}\) in density, \(3.427\times10^{-7}\) in drift, and \(3.280\times10^{-7}\) in rate. On the entire disk the reference-to-exact operator difference is below 0.000178 in the velocity supremum norm and \(\|\partial_\mu K_\mu\|<70.781\). The resolvent identity gives a norm-convergent expansion at \(\mu_0=0.365\). Its order-12 Taylor remainder is below \(1.334\times10^{-10}\) on the entire circle, using \(\|R_{\mu_0}\|\le 1/\mu_0\). The retained determinant test below combines the complex-parameter bound with verified spatial integrals.

For equally spaced exact velocity-operator samples at 16 points of the circle, the analytic polynomial of degree 15 interpolating those samples has uniform error below \(6.857\times10^{-13}\). Sampling aliases every Taylor coefficient of degree \(k\ge16\) into its residue class modulo 16. The difference from the exact operator therefore costs at most twice the Taylor tail. If every spatially approximate operator sample has error at most \(\epsilon\), the interpolated polynomial gains at most \(4\epsilon\) additional error. Cauchy–Schwarz applied to the 16 cardinal polynomials gives this factor since their squared magnitudes sum to one on the circle. These statements concern operator samples and do not bound a winding number obtained solely by sampling determinant phases.

## Testing for a positive real eigenvalue

For a real endpoint let \(A=I-EK_\mu P\), \(z\ge\|I-CA\|\), \(e\ge\|(I-PE)K_\mu\|\) and \(n\ge\|CEK_\mu(I-PE)K_\mu\|\). Here \(C\) is the same dyadic matrix in the retained and signed-kernel tests and \(\|P\|=1\). The interpolation acts on the velocity. Both limits of the physical kernel are included and the left moment is retained. The exact endpoint operator is compact because its logarithmic convolution gives uniform continuity on compact intervals and the verified endpoint estimates give uniform limits on the compactified line. The following inequalities connect the sign of the finite determinant to the degree of the full real operator:
\[
 z<1,\qquad e+\frac{n}{1-z}<1 .
\]
Indeed \((I-PEK_\mu)^{-1}=I+P A^{-1} E K_\mu\). Along the straight homotopy adding \(t(I-PE)K_\mu\), its inverse applied to that correction has norm at most the second bound. Leray–Schauder degree is therefore constant along this path and equals \(\operatorname{sign}\det A\) by finite-rank reduction. Opposite verified signs at two real endpoints force at least one real eigenvalue between them. This conclusion uses compactness and smallness on the whole velocity space, including oscillatory inputs between samples. [Retained real interval calculation](../benchmarks/ccf_real_reference.py) · [Signed coupling integrals](../benchmarks/ccf_spectral_matching.py) · [Combined real test](../benchmarks/ccf_spectral_transfer.py)

## A rank-one determinant test on the velocity disk

Put \(c=73/200\), \(r=1/20\), \(w=(\mu-c)/r\), \(U=P/d\),
\(T=cR_c\) and \(\kappa=\lambda_c/c-1>0\). Write \(H v=E V_{\Omega_c v}/y\),
including the limiting moment as its last coordinate. The trace rows of \(H\)
are positive on the negative profile with the official Hilbert orientation.
The resolvent identity gives the coefficients of the retained pencil
\(A=I-EK_\mu P\):
\[
 A_0=I-H(U+\kappa TU),\qquad
 A_j=-(-r/c)^j H(T^jU+\kappa T^{j+1}U)\quad(j\ge1).
\]
Since \(T\) is a positive average of norm one, its powers have a geometric
tail bound. The same identities apply when \(T\) is obtained from a
backward-Euler transport rule. The latter gives an independent finite
calculation on 534 velocity coordinates. At source refinement 2 and Taylor
degree 9 the stabilized disk defect was below 0.02493 and the boundary
inverse norm was below 39.058. Its determinant has one zero in the disk,
counted with multiplicity. [Finite-rule verifier](../benchmarks/ccf_velocity_contour.py)

For each input matrix polynomial take real dyadic vectors \(b,\ell\)
suggested by a small eigenvalue of \(A_0\) and form \(S=A+b\ell^T\).
A polynomial approximate left inverse \(B\) certifies
\(z=\|I-BS\|<1\) uniformly on the disk, by summing the norms of the
Taylor coefficients of the residual. Thus \(S\) is invertible and
\(\|S^{-1}\|\le\|B\|/(1-z)\). The determinant lemma gives
\[
 \det A=\det S\,g,\qquad g=1-\ell^TS^{-1}b .
\]
Two polynomial vector proposals approximate \(S^{-1}b\) and
\(\ell^TS^{-1}\); their evaluated residuals bound the sup-norm errors
throughout the disk. The verified linear coefficient of the resulting
scalar polynomial dominates its constant, higher coefficients and the
uniform scalar approximation error on the circle. Rouché's theorem gives
one zero. Real coefficients and conjugation then force that zero to be real
and simple. The code bounds the numerator of
\(A^{-1}=[gS^{-1}+(S^{-1}b)(\ell^TS^{-1})]/g\) on 128 angular subarcs
with Arb trigonometric enclosures and derivative bounds between arc centers.

For continuous spatial integration, transposing the transport powers against
the positive test rows bounds every Taylor coefficient on its full logarithmic
source cells. Exact means of the trace hats enter the transported terms, and
the two infinite tails have separate majorants. The midpoint polynomial and
the continuous retained pencil are joined by a straight-line homotopy.
If the midpoint's certified boundary inverse norm is \(N\), then a uniform
induced-norm error \(\delta<1/N\) preserves its winding and bounds the
new boundary inverse by \(N/(1-N\delta)\). Both the trace restriction and its
positive interpolation have sup norm one. The same error budget therefore
includes the 0.000178 operator perturbation of the exact profile.
[Coefficient enclosures](../benchmarks/ccf_spectral_coefficients.py) ·
[Retained-contour verifier](../benchmarks/ccf_retained_velocity_contour.py)

With 2,162 coordinates, the verified interpolation error on the disk is below 0.017124. At \(0.315\) and \(0.415\) the signed continuum numerators are below 0.433661 and 0.350124. The retained interval calculation at source refinement 32 gives signs \(+1\) and \(-1\). Including the profile perturbation in the retained matrices keeps the two homotopy norms below 0.49 and 0.39. Thus the **exact, symmetry-reduced odd operator has at least one real eigenvalue in \((0.315,0.415)\)**. The two symmetry eigenvalues 0 and 1 are outside this interval. The real endpoint argument alone establishes an odd total real multiplicity, without determining the exact count.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_full_contraction.py --reference 64 --bits 160 --real-refinement 32
```

On the 534-coordinate chart, source refinement 16 and Taylor degree 5
give a midpoint boundary inverse below 39.209403. The scalar linear
coefficient exceeds 0.0423090 and its full remainder is below 0.00830740.
The row-wise sum of quadrature errors and the Taylor tail is below
0.017480716. Adding the exact-profile perturbation gives a total below
0.017658716 against a sufficient threshold of 0.0255040865.
Consequently **the continuous retained pencil of the exact profile has
one simple real characteristic value in \((0.315,0.415)\)** and its
boundary inverse norm is below 127.464. To obtain the operator count on the
full velocity space one must also control functions between trace nodes.

Run the two checks from the repository root with NumPy, SciPy and python-flint
available:

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_velocity_contour.py --refinement 2 --degree 9
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_retained_velocity_contour.py --mesh coarse --refinement 16 --degree 5
```

On the 2,162-coordinate chart, source refinement 32 and Taylor degree 5
give a stabilized defect below 0.024548. The detector's linear term exceeds
0.04243958 on the circle, while its remainder is below 0.00830765. This
certifies winding one for the midpoint polynomial having SHA-256
`c73e9c48084823f4587fccea966784d1e9c97baa25c609d5f4789e2bccb1c435`
over its six concatenated row-major little-endian binary64 coefficient
matrices. The midpoint inverse norm is below 39.117833. Spatial integration
and the Taylor tail add at most 0.002817203 in the velocity norm. With the
0.000178 exact-profile error included, the **continuous retained pencil on
2,162 coordinates** also has exactly one simple real characteristic value
in the disk and its boundary inverse norm is below 44.309377. A further
uniform perturbation below 0.02256858 preserves this count. To reproduce
directly, use `--mesh fine --refinement 32 --degree 5` with the retained
verifier. The midpoint digest identifies the polynomial in the separate
spatial homotopy calculation.

## Transferring the disk count to the continuum

On the circle \(w=(\mu-0.365)/0.05\), use a Laurent polynomial \(C(w)=\sum_{j=-1}^2 C_jw^j\) with exactly specified real dyadic matrices. The pole at \(w=0\) is permissible because this polynomial is used only to test invertibility on the boundary. Let \(A_m(w)\) be the Taylor midpoint polynomial, \(A(w)=I-EK_\mu P\) the true trace pencil, and \(J=(I-PE)K_\mu\). The calculation bounds three quantities on the entire circle,
\[
 z\ge\sup_{0\le t\le1}\|I-C(w)[(1-t)A_m(w)+tA(w)]\|,\quad
 e\ge\|J\|,\quad n\ge\|C(w) E K_\mu J\|.
\]
For \(z\), sum the row norms of each coefficient of \(I-C A_m\), then add the effects of the coefficient quadrature radii, the omitted Taylor series and the exact-profile perturbation through each \(|C_j|\). For \(n\), multiply the signed mass of each spatial integration cell by \(C_j\) before taking absolute values. Use \(|(\lambda-\mu)R_\mu u|\le(\lambda-0.315)R_{0.315}|u|\) throughout the disk. The uniform signed estimate sums the four bounds in each output row before taking the maximum. The identical dyadic matrices occur in both inequalities.

If \(z<1\), the homotopy of retained analytic pencils preserves the midpoint winding. Next use \((I-PEK_\mu)^{-1}=I+P A^{-1}E K_\mu\) and \(A^{-1}=(C A)^{-1}C\). If \(h=e+n/(1-z)<1\), then \(I-PEK_\mu-tJ\) is invertible on the circle for every \(0\le t\le1\). Each member is an analytic identity-minus-compact family on the closed disk. The analytic Fredholm argument principle preserves its sum of algebraic multiplicities under this boundary-invertible homotopy. At \(t=0\) finite-rank reduction gives the winding of \(A\), and at \(t=1\) the family is the exact velocity pencil. The bounded Volterra solve and the invertible symmetry block lift every root chain on this disk, so the multiplicities apply to the physical operator. [Uniform boundary test](../benchmarks/ccf_velocity_homotopy.py)

For localization of a single zero, bound \(n_0\ge\|C E K_\mu\|\) by the same signed integrals with unit input envelope on every slab and both infinite tails. Then \(\|(I-K_\mu)^{-1}\|\le(1+n_0/(1-z))/(1-h)=G\) on the circle. For the explicit mode \(f_0\) of trial growth \(\mu_0\), let \(M f=V_f/y\) and \(F_0\) bound the velocity produced by its exact integrated residual through the forced transport equation. The observed resolvent defect \(M[(\mu-\mu_0)(\mu-L)^{-1}f_0-f_0]\) has norm at most \(H=GF_0\). With circle center \(c\), radius \(r\), and Riesz projector \(\Pi\), integrating the defect divided by \(\mu-\mu_0\) yields \(\|M\Pi f_0\|\ge\|Mf_0\|-rH/(r-|\mu_0-c|)\). Integrating the defect itself gives \(|\mu_*-\mu_0|\,\|M\Pi f_0\|\le rH\) if the total algebraic multiplicity is one. Both estimates use the full lifted realization, where the symmetry eigenvalues lie outside the circle. [Integrated forcing](../benchmarks/ccf_integrated_mode_defect.py) · [Continuum inverse](../benchmarks/ccf_velocity_resolvent.py)

The lifted space is the direct sum of the phase slice and \(\operatorname{span}\{S,T\}\), with the corresponding direct-sum domain. To place the rational trial mode in this domain, subtract \(f_0'(0)S/\Omega'(0)+Hf_0(0)W/h_0\). This uses the exact profile's slope and moment. The remainder vanishes to cubic order at zero and decays faster than the weight at infinity. For matched root chains the differentiated Volterra kernels gain powers of \(\tau-s\), integrable against \(e^{-\Re\mu(\tau-s)}\) uniformly near the disk. Applying the same origin bootstrap to each Taylor coefficient gives a slope term plus \(O(y^3(1+|\log y|))\). Subtracting the two phases places the chain in the physical domain. The analytic inverse of the two-dimensional symmetry block gives the converse lift.

On the same 2,162-node chart the uniform bounds are \(z<0.201427\), \(e<0.017124\), \(n<0.467722\), and \(h<0.602821\) using the unrounded values. Thus the physical operator has **exactly one eigenvalue in this disk, counted with algebraic multiplicity**. The coefficients are real, so the eigenvalue is real and simple. The signed unit-input bound gives \(n_0<83.081806\) and \(G<264.459\). Direct integration of the positive velocity kernel over the forced density, including both tails, gives \(F_0<7.817359\times10^{-6}\), and the observed mode has \(\|Mf_0\|>0.17217611\). The recovered mode has a nonzero component in the true eigenspace, with \(\|M\Pi f_0\|>0.1700982\). The Riesz estimate gives **\(0.36464227<\mu_*<0.36585768\)** about the fitted growth \(0.3652499727385671\). [Recorded bounds and matrix fingerprints](benchmarks/ccf_whole_line_cpu.json) · [End-to-end replay output](benchmarks/ccf_whole_line_replay.txt)

The following command rebuilds the profile, spatial integrals, contour count and final rate enclosure from the two recovered fixtures.

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/ccf_full_contraction.py --reference 64 --bits 160 --contour-refinement 32
```

## Coverage of the unstable half-plane

Let \(S_{64}(z)\) denote the phase-projected flux matching matrix obtained from 196,608 interior panels. Its \(2N+2=393{,}218\) coordinates retain velocity and primitive matching data and the phase scalar. Its discarded block is analytically invertible throughout a neighborhood of the closed half-disk, with inverse norm below 1.801665 on the half-disk. As established above, each determinant zero has the algebraic multiplicity of the corresponding physical root. Thus \(\det S_{64}\) is holomorphic here and has no poles. [Trace equations and root chains](#which-spectrum-the-matching-equations-describe)

For the exact enclosed profile, a bounded real self-adjoint metric has exactly one negative square and satisfies \(\Re[Bu,u]_G<0\) on every nonzero physical root vector and every nonzero linear combination within a finite sum of root spaces. For an imaginary-axis eigenvector the same quantity equals zero, so the Fredholm index-zero realization has a resolvent along the imaginary diameter. For a vector in any finite sum of open-right-half-plane generalized eigenspaces, integrate the strict inequality along \(e^{tB}u\) from \(-\infty\) to zero. The resulting strict negativity of \([u,u]_G\) bounds the dimension of that sum by one, including Jordan chains. The local disk contains one simple physical root. The independent exterior estimate puts the full outer semicircle in the resolvent. [Whole-line metric and sign checks](ccf-displacement.md#whole-line-test-for-a-rational-metric) · [Exterior cutoff](ccf-displacement.md#verified-exterior-cutoff)

Consequently the argument principle gives
\[
  \operatorname{wind}_{\partial\{\Re z>0,\ |z|<64\}}
            \det S_{64}(z)=1
\]
in the counterclockwise orientation. This certifies the winding from the exact determinant's zeros and their multiplicities. The slope and Hilbert-moment conditions remove the symmetry rates zero and one before this count. [Replay](../benchmarks/ccf_global_count.py) · [Recorded certificate](benchmarks/ccf_whole_line_cpu.json)
