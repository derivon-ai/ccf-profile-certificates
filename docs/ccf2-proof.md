# Computer-assisted proof of the second unstable CCF profile

There exists a smooth odd stationary profile of the inviscid Córdoba–Córdoba–Fontelos equation with similarity exponent \(0.47132422775378<\lambda<0.47132422777560\). With the origin slope fixed to that of the normalized archive, the profile is unique in the weighted log-density ball of radius \(2.23\times10^{-12}\). Its weighted odd linearization, after removing spatial dilation and blow-up-time translation, has exactly two unstable eigenvalues. Both are real and algebraically simple. Their growth rates in similarity time satisfy
\[
  0.3384725380<\mu_1<0.3440725382,\qquad
  0.7210983858<\mu_2<0.7254983860 .
\]
[Stationary inclusion](benchmarks/ccf2_branch_inclusion.json) · [Physical spectral proof](ccf2-local-spectrum.md) · [Combined certificate](benchmarks/ccf2_stationary_contraction.json)

This profile is distinct from the certified first unstable profile even up to spatial dilation. Dilation preserves the similarity exponent, and the first profile has \(0.6057333<\lambda<0.6057341\) and one physical growing mode. [First profile and mode count](ccf-contour.md)

The count covers the entire open right half-plane, with algebraic multiplicity, for odd perturbations in the physical phase quotient. Its norm is \(\|f/w\|_{L^2(dy/D)}\) on \(y>0\), where \(D=(1+\lambda)y-U\) and \(w=y^2(1+y^2)^{-(2+11/20)/2}\). Spatial dilation has eigenvalue zero and blow-up-time translation has eigenvalue one before taking the quotient. [Symmetries and function space](#symmetries-and-the-physical-weighted-spectrum)
Let \(F(v)\) be the whole-line stationary flux residual in the log-density chart with fixed origin slope, and let \(P\) be the certified preconditioner. The signed row enclosures at 2,229 finite targets and both limits give \(\|I-PF'(0)\|<0.701054\), including interpolation between targets and both source tails. The map \(v\mapsto v-PF(v)\) has Lipschitz constant below \(0.702242\) on the stated ball and maps it into the ball of radius \(1.881\times10^{-12}\). Banach's theorem gives a unique fixed point \(v_*\). To recover the original equation, observe that \(PF'(0)\) is invertible by the Neumann series. Hence \(P\) is surjective, and since it is the identity plus a finite-rank operator, it has index zero and is injective. Thus \(PF(v_*)=0\) implies \(F(v_*)=0\).

In physical variables this zero satisfies \(D(y)\Omega(y)=\lambda\int_0^y\Omega(s)\,ds\), with \(U'=H\Omega\) and \(U(0)=0\). The positive drift on \(y>0\) and the fixed nonzero origin slope give the smooth odd profile by the flux regularity argument. Its weighted density error is below \(4.738\times10^{-11}\), inside the \(10^{-10}\) tube used for the spectral proof. [Whole-line contraction and replay](ccf2-stationary-contraction.md) · [Regularity of the fixed point](ccf2-local-spectrum.md#from-the-anchored-nonlinear-chart-to-the-physical-domain)

To locate the physical eigenvalues, project the generator onto the negative plane spanned by two trial displacements. The projected matrix has one eigenvalue in each of two disks, of radii \(0.0028\) and \(0.0022\). On the two boundaries the lower bounds for the least singular value exceed the bounds for coupling to the complementary space by more than \(6.14\times10^{-5}\) and \(4.24\times10^{-5}\), respectively. Turning on that coupling therefore preserves the algebraic count in each disk. Conjugation preserves each disk as well, so the exact generator has one real, simple eigenvalue in each. [Disk comparison and homotopy](ccf2-local-spectrum.md#one-sided-localization-from-a-dissipative-metric) · [Replayed disk margins](benchmarks/ccf2_branch_implication.json)

To see why these eigenvalues exhaust the count, let \(E\) be any finite sum of generalized eigenspaces in the open right half-plane. For \(0\ne v\in E\), the finite-dimensional orbit \(v(s)=e^{sL|_E}v\) tends to zero as \(s\to-\infty\), including along every Jordan chain. For the certified displacement form \([\cdot,\cdot]_G\), strict dissipation gives
\[
 [v,v]_G=2\int_{-\infty}^0 \operatorname{Re}[Lv(s),v(s)]_G\,ds<0.
\]
Thus \(E\) is a negative subspace. The form has negative index two, so \(\dim E\le 2\). The physical Fredholm reduction gives isolated eigenvalues of finite multiplicity throughout the open right half-plane, and the two disks already account for both dimensions. [Disk counts and physical domain](ccf2-local-spectrum.md) · [Metric inertia and dissipation](ccf2-displacement.md) · [Fredholm reduction](#outer-spectral-exclusion-conditional-on-profile-existence)

## Symmetries and the physical weighted spectrum

For a smooth, decaying, exact odd profile the two odd generators are $S=y\Omega'$ and $T=\Omega+(1+\lambda)S$, with $LS=0$ and $LT=T$. Translation is even. For smooth trial perturbations, $Q f=f-f'(0)S/\Omega'(0)-Hf(0)(\Omega-S)/H\Omega(0)$ implements the two phase conditions. The symmetry identities for a trial profile contain its stationary defect. [Weighted physical domain](ccf2-local-spectrum.md#physical-domain-conditions)

The physical spectral estimate uses the weight $w=y^2(1+y^2)^{-(2+11/20)/2}$ and $d\tau=dy/D$ on $y>0$. For the frozen reference transport $A f=(H\bar\Omega-1)f-D f'$, conjugation by $f=wg$ yields $-\partial_\tau+q$, with $q=H\bar\Omega-1-Dw'/w$. Its limits are $H\bar\Omega(0)-1-2(1+\bar\lambda-H\bar\Omega(0))$ at the origin and $-1+(11/20)(1+\bar\lambda)$ at infinity. The latter uses $H\bar\Omega\to0$ from the analytic blocks and compact Cauchy transform, and $\bar U/y\to0$ from the norm bound. Both limits are strictly below $-0.18$. The positive drift makes each compact interior interval have finite transit time. The shift semigroup on $L^2(d\tau)$ therefore has a bound $M e^{-ct}$ for some $c>0.18$, giving a resolvent on $\Re z\ge-0.18$ for this transport component.


### Spectral reduction on a right half-disk

For the normalized background, and conditionally for each smooth exact density with nonzero origin slope within \(\|\rho-\rho_*\|_w\le10^{-10}\), the discarded density block has norm below \(0.456\) uniformly on \(\Re\mu\ge0,\ |\mu|\le64\). For such an exact density the moment identity gives \(|\lambda-\bar\lambda|\le (12/\pi)10^{-10}\). This spectral reduction takes a stationary density in the ball as input. The bound on \(\lambda\) follows by integrating \(w(y)/y\) on the half-line.

For a perturbation \(f\) write \(g=I_f/y\), \(m=V_f/y\) in the vorticity convention, and \(\ell=\lambda-\mu\). Integration of the homogeneous mode equation gives \(f=(\ell g+\Omega m)/d\), \(g_x=(\ell/d-1)g+\Omega m/d\). The phase forcing is a retained scalar. When comparing two inputs at fixed retained data, the incoming \(g\), nodal \(m\), and the phase forcing cancel. The variation of \(m\) is \((I-P)m_f\) inside each panel. Variation of constants bounds the resulting operator on a panel by
\[
 \frac{\|\Omega/w\|_{\rm panel}\, e}{d_{\min}}
 \left[1+\frac{(|\mu|+\lambda_{\max})h}{d_{\min}}
 e^{(\lambda_{\max}/d_{\min}+1/2)h}\right].
\]
At the origin, subtract the Hilbert moment and use \(m_f-m_f(0)=O(y)\). Smooth, slope-zero perturbations select the regular integrated solution there. At infinity \(m_f=O(y^{-1/2})\) and the incoming primitive is retained. The two endpoint Volterra gaps \(3-\lambda_{\max}/d_{\rm near}\) and \(1/2-\lambda_{\max}/d_{\rm far}\) are positive. The resulting fixed-data inverse norm is below \(1.838\). [Endpoint comparison](../benchmarks/ccf_contour_flux.py)

For each stationary profile in the specified tube the omitted block is analytically invertible in a neighborhood of the closed half-disk. Analytic elimination preserves the algebraic multiplicities of the physical root chains. The two disjoint local disks each contain one simple root. Strict dissipation excludes imaginary-axis roots and bounds the total dimension of growing root spaces by the negative index two. The whole contour is therefore in the resolvent, and the argument principle gives counterclockwise winding **+2** for the retained determinant. This count follows from its zeros and their multiplicities. [Trace and multiplicity proof](ccf-contour.md#which-spectrum-the-matching-equations-describe) · [CCF2 disk and domain estimates](ccf2-local-spectrum.md)

### Outer spectral exclusion conditional on profile existence

For a smooth exact stationary profile in the specified \(10^{-10}\) density ball, the weighted odd realization has no spectrum in \(\Re\mu\ge0,\ |\mu|\ge\exp(3.2\times10^{11})\) after taking the two odd phases. This exterior estimate alone controls only very large frequencies. The whole-line index-two energy estimate now also excludes additional physical spectrum in the entire intervening annulus under the same profile hypothesis.

Here are the CCF2-specific inputs to the annular energy estimate. The interval checks give \(0.47<\lambda<0.48\), \(d>1/65\), \(0.17<A_0<0.19\), and \(\rho\le19w\). The slope condition and the positive drift make \(\rho\) positive by the exact flux ODE. The positive density kernel gives \(d\le1+\lambda<2\). Also \(|m-M|\le76y\) and \(|m|\le57/\sqrt y\). Write \(b=1+\lambda,\ \alpha=1/b,\ \sigma=11/20,\ C=\exp(40000)\). From the integrated equation,
\[
 |\log(\rho/(A_0y))|\le3(65)(76)y\quad(0<y\le1).
\]
Here the drift ratio in the logarithm costs \(65(76)y\) and the integral contributes twice this. On \(y\ge1\) the logarithm relative to \(\rho(1)y^{-\alpha}\) costs at most \(\log130+2(0.48)(65)(57)/b\). Thus \(C^{-1}\min(y,y^{-\alpha})\le\rho\le C\min(y,y^{-\alpha})\). The first estimate also gives \(|\rho-A_0y|\le 3\times10^5 y^2\) for \(y\le1\), since both densities are bounded by \(19y\).

For \(s=|\log(t/y)|\le\log2\), the velocity-kernel translation bound is at most \(5\sqrt s\) per unit input norm. This follows from the explicit translation modulus up to \(s=1/2\) and a split into two half-shifts beyond that point. The flux ODE gives \(|\Delta\log\rho|\le65|\Delta m|+(1+65\cdot0.48)s\), so \(|\Delta\rho|<10^6 w(y)\sqrt{s}\). Splitting the Hilbert integral at \(y/2,2y\) and subtracting the diagonal value gives \(|H\Omega|<10^9\). Indeed the middle integrand after subtraction is bounded in the rescaled variable \(u=t/y\) by \(2\times10^6 |u-1|^{-1/2}\), its constant principal value costs at most \(2\rho(y)\), and the separated tails cost less than \(100\) by \(\rho\le19w\). Subtract \(-A_0y/(1+y^2)\) near the origin. The remainder has magnitude at most \(3.1\times10^5 t^2\) up to one and \(20/\sqrt t\) thereafter. For \(y\le1/4,\ y/2\le t\le2y\) the geometric mean of its quadratic bound and its difference bound gives a modulus \(10^7 y^{3/2}s^{1/4}\). Integration against the moment-subtracted kernel gives \(|H\Omega(y)-H\Omega(0)|\le C y^{3/2}\). The inner tail costs \(O(10^6y^2)\), the exterior below one costs at most \(10^7 y^2(1+|\log y|)\), and the local difference uses \(\int_0^1 t^{-3/4}\,dt=4\). Averaging gives the same estimate for \(m-M\).

For \(\theta=y(1+y^2)^{(\alpha-\sigma-1)/2}\), \(p=\rho\theta\sqrt D\), and \(P=\min(y^{5/2},y^{-1/20})\), these estimates give \(C^{-2}P\le p\le C^2P\), \(|yp'/p|\le C^3\), and \(|y\Omega'|\le C^2\min(y,y^{-\alpha})\) from \(y\Omega'=\Omega(H\Omega-1)/d\). The origin cancellation gives \(|\Omega-y\Omega'|\le C^3\min(y^{5/2},y^{-\alpha})\). The weighted transport damping is at least \((\alpha-\sigma)\inf d>1/1000\). These are the coefficient hypotheses of the weighted eigenfunction, phase-functional, and symmetric-kernel estimates. The norm with density weight \(\rho\theta\) is equivalent to the specified \(y^2(1+y^2)^{-(2+\sigma)/2}\) norm by the two-sided density estimate. [Eigenfunction and cutoff estimates](ccf-high-frequency.md#testing-an-eigenfunction)

Apply those estimates with \(N=C^{100}\), \(L=C^{20000}\), and diagonal cutoff \(\epsilon=C^{-2000000}\). When \(|\mu|\ge C^{8000000}\), the largest exponent in the expanded upper energy estimate is \(-7\). The verifier checks the sum against the CCF2 damping lower bound. This contradicts the necessary energy inequality for a normalized eigenfunction. Relative compactness of the regularized nonlocal perturbation and the phase projection gives Fredholm index zero in this half-plane, so eigenvalue exclusion gives resolvent there. [Annular argument](ccf-high-frequency.md#annular-and-diagonal-cutoffs) · [Weighted Fredholm realization](ccf-proof-obligations.md#an-obstruction-in-ordinary-l2)


## Continuum Newton bounds

Write \(x=\log y\), \(W=1+\max(x,0)\), and let \(\rho_v=\rho_*\exp(v)\) with \(v\) tending to zero at the origin. Use \(\|v\|=\sup |v|/W\). Set \(\lambda_v=2M_{\rho_v}-2\) and \(d_v=1+\lambda_v-m_{\rho_v}\). The full log-flux fixed-point map, relative to the frozen profile, is
\[
 T(v)(x)=\log\frac{\lambda_v}{\bar\lambda}
 -\log\frac{d_v(x)}{d_*(x)}
 +\int_{-\infty}^x\left(\frac{\lambda_v}{d_v}-\frac{\bar\lambda}{d_*}\right)\,ds
 -\int_{-\infty}^x r'(s)\,ds .
\]
A fixed point gives the stationary flux equation with the chosen origin slope. Regularity and the leading power follow from the integrated equation. [Recovery of the smooth physical solution](ccf2-local-spectrum.md#from-the-anchored-nonlinear-chart-to-the-physical-domain)

On \(\|v\|\le10^{-11}\) the verifier encloses
\[
 d_v>0.01562499975,\qquad
 \|D^2T(v)\|<1.810\times10^6,\qquad
 \|D\lambda_v\|<10.298,\qquad
 \|D\rho_v\|_{\|\cdot\|\to\|\cdot\|_w}<44.738 .
\]
The derivatives of the density are bounded by \(\rho_*e^{10^{-11}W}W^j\) for \(j=0,1,2\). Integrate these envelopes against the positive part of the odd velocity kernel and its constant step. For the integral starting at the origin, differentiate the identity \(\lambda_v/d_v-2=2(m_{\rho_v}-M_{\rho_v})/d_v\). The resulting numerator bounds carry a factor \(y\). At infinity the known leading tail exponent controls the two additional powers of \(W\), and the output is divided by \(W\). Every stationary root within radius \(2.23\times10^{-12}\) therefore meets the density hypothesis of the spectral reduction and satisfies \(|\lambda-\bar\lambda|<2.30\times10^{-11}\). [Interval verifier](../benchmarks/ccf2_continuum_curvature.py)


[Stationary and spectral replay instructions](ccf2-replay.md)
