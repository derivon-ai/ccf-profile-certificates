# A quantitative outer bound for the physical odd CCF spectrum

For the validated CCF1 profile in the physical weighted odd realization with \(\sigma=11/20\), the closed right half-plane outside the radius-64 half-disk belongs to the resolvent. A finite-rank displacement energy and whole-line interval integrals give this bound. The independent localization proof below gives the coarser cutoff \(\exp(8\cdot10^{10})\). [Verified exterior estimate](ccf-displacement.md#verified-exterior-cutoff) · [Weighted realization](ccf-proof-obligations.md)

### Profile bounds

Write \(\rho=-\Omega\) on the positive half-line, \(b=1+\lambda\), \(\alpha=1/b\), \(h=H\Omega\), \(m=U/y\), \(d=b-m\), and \(D=yd\). The validated profile obeys \(0.60<\lambda<0.61\), \(0.62<\alpha<0.625\), \(d\ge1/10\), and \(0<\rho\le12\min(y,y^{-1/2})\). Positivity of the density kernel gives \(d\le b<2\). The endpoint kernel bounds give \(|m-h(0)|\le48y\) and \(|m|\le36/\sqrt y\). Put \(C=e^{10000}\) and \(P(y)=\min(y^{5/2},y^{-1/20})\).

The flux formula gives \(C^{-1}\min(y,y^{-\alpha})\le\rho\le C\min(y,y^{-\alpha})\). Indeed \(a=1/2\), \(\rho(a)=1/20\), and the two integrals correcting the end powers in the logarithm are bounded by
\[
 \int_0^a |\lambda/d-2|\,dy/y\le960a,\qquad
 \int_a^\infty |\lambda/d-\lambda/b|\,dy/y
 \le (0.61)(36)(20)/\sqrt a.
\]
The remaining drift factor lies between \(1/20\) and 20. The same inner formula and \(|m-h(0)|\le48y\) give \(|\log(\rho(y)/y)-\log A_0|\le1440y\), \(A_0=\lim_{y\to0}\rho(y)/y\le12\). Thus \(|\rho(y)-A_0 y|\le 17280y^2\) for \(y\le1\).

Here are quantitative Hilbert bounds used below. For \(y/2\le t\le2y\), the logarithmic velocity shift estimate and \(d\ge1/10\) give
\[
 |\rho(t)-\rho(y)|\le10^6\min(y,y^{-1/2})\,|\log(t/y)|^{1/2}.
\]
In fact the log-density increment is at most \(10|m(t)-m(y)|+8|\log(t/y)|\). The velocity shift bound is \(12\cdot2s[1+e^s(1+\log(6/s))]/\pi\) for \(s\le1/2\); split a larger shift in two. Multiply by the larger of the two densities. Splitting the odd Hilbert integral at \(y/2,2y\), subtract the value at \(y\) on the middle interval. The local difference costs at most \(10^8\min(y,y^{-1/2})\), using \(|\log u|\le2|u-1|\) there. The constant middle principal value is bounded by \(2\rho(y)\). On \((0,y/2)\) bound the ordinary kernel by \(2t/y^2\), and on \((2y,\infty)\) by \(2/t\) including its \(1/\pi\) factor. In particular \(|h|<10^9\).

For a stronger origin estimate subtract the model vorticity \(-A_0y/(1+y^2)\), whose Hilbert transform is \(A_0/(1+y^2)\). The remainder \(v\) satisfies \(|v(t)|\le2\cdot10^4 t^2\) for \(t\le1\) and \(|v(t)|\le24t^{-1/2}\) for \(t\ge1\). For \(y\le1/4\) on the middle interval its increment is bounded by \(10^7 y^{3/2}|\log(t/y)|^{1/4}\), by taking the geometric mean of the uniform quadratic bound and the preceding local increment bound. In the subtracted transform \(Hv(y)-Hv(0)\) the kernel is \(2y^2/[\pi t(y^2-t^2)]\). Its inner contribution is bounded by \(2\int_0^{y/2}|v(t)|dt/t\); its outer contribution by \(2y^2\int_{2y}^\infty |v(t)|dt/t^3\). The latter is at most \(10^5 y^{3/2}\) since \(\sqrt y\log(1/y)\le1\). The middle constant costs at most \(4|v(y)|\), by the primitive in the rescaled variable \(u=t/y\); the differences use \(\int_0^1 s^{-3/4}ds=4\). Hence \(|h(y)-h(0)|\le C y^{3/2}\) on \((0,1]\), enlarging the bound on \([1/4,1]\) using \(|h|<10^9\). Averaging gives the same bound for \(|m-h(0)|\).

Put \(\theta=y(1+y^2)^{(\alpha-\sigma-1)/2}\), \(p=\rho\theta\sqrt D\), and \(W=\Omega-y\Omega'\). Using stationarity \(y\Omega'=\Omega(h-1)/d\), \(h(0)-1=d(0)\), and \(D'=b-h\) gives
\[
 C^{-2}P\le p\le C^2P,\qquad
 |yp'/p|\le C^3,\quad |y\Omega'|\le C^2\min(y,y^{-\alpha}),\quad
 |W|\le C^3\min(y^{5/2},y^{-\alpha}).
\]

### Testing an eigenfunction

Set \(u=f/p\), normalized in \(L^2(dy)\). This is the unitary form of the stated weighted norm. Set \(V=\int_0^y Hf\), \(Hf(0)=0\), and write \(Lf=\mu f+cW\). Integrating the flux identity divided by \(y\) gives
\[
 c=\frac{2}{\pi h(0)}\int_0^\infty (d f/y-\Omega V/y^2)\,dy .
\]
The boundary terms vanish since the domain gives \(f=o(y^2)\) at zero, \(f=o(y^{-\sigma})\) at infinity, and \(|V|\le C^2\sqrt y\) by Hilbert isometry; also \(HW(0)=h(0)>1\). The formula and Cauchy–Schwarz give \(|c|\le C^6\), since \(\|P/y\|_2<2\) and \(\int\min(y,y^{-\alpha})y^{-3/2}dy<4\). The end bounds give \(\|W/p\|_2<C^8\).

Write \(J=(\Omega Hf+\Omega' V)/p\). On \([s,2s]\), \(0<s\le1/4\), the subtracted transform satisfies \(\|Hf\|_{L^2([s,2s])}\le C^3 s^{9/4}\). For \(t<s/2\) use \(2\int|f|dt/t\le 2C^2s^2\). On \([s/2,4s]\) use the ordinary Hilbert isometry with \(\|f\|_2\le C^2(4s)^{5/2}\) there, and bound the subtracted moment by Cauchy–Schwarz on that interval. For \(t>4s\), Cauchy–Schwarz gives a pointwise bound \(8C^2s^2(1+|\log s|)^{1/2}\) from \(\int_{4s}^\infty P(t)^2dt/t^6\). Summing the annular \(L^1\) estimates yields \(|V(y)|\le C^4y^{11/4}\) for \(y\le1/4\). Thus
\[
 \|J\|_{(0,r)}\le C^{12}r^{3/4},\qquad
 \|J\|_{(R,\infty)}\le C^{12}R^{-1/2}\qquad(0<r\le1/4,\ R\ge1).
\]
The outer bound uses \(\|Hf\|_2\le C^2\), \(|V|\le C^2\sqrt y\) and \(\alpha-1/20>1/2\). These estimates and the compact middle interval give \(\|J\|_2<C^{13}\).

In the \(u\) variable the transport is \(-D\partial_y-D\theta'/\theta-D'/2\), with real form at most \(-\delta\), \(\delta\ge(\alpha-\sigma)/10>1/200\). Testing the eigen-equation against a compactly supported Lipschitz function gives
\[
 |\langle u,\psi\rangle|\le C^{25}(\|\psi\|_2+\|y\psi'\|_2)/|\mu|.
\]
Indeed the other terms are \(J-c W/p\) and \(D'/2-D\theta'/\theta\) in the adjoint transport multiplication. The preceding bounds control each. For \(\Re\mu\ge0\) the energy inequality requires \(\delta\le|\Re\langle J,u\rangle|+|c|\|W/p\|_2\).

### Annular and diagonal cutoffs

Choose \(N=C^{100}\), \(L=N^{200}\), and \(\epsilon=L^{-100}\). For \(s=N,L\) let \(\chi_s\) be one on \([1/s,s]\), zero outside \([1/(2s),2s]\), and linear on the intervening intervals. Its Lipschitz constant is at most \(2s\). Removing the part of \(J\) outside \(\chi_N\) costs at most \(2C^{12}N^{-1/2}\) in the energy form. Replacing the Hilbert input \(pu\) by \(\chi_Lpu\) on the remaining output costs at most \(C^6N^{5/2}L^{-1/20}\), by the Hilbert isometry and the bound on \(p\).

Let \(v_* = \sup_{1/(2N)\le y\le 2N}|V(y)|\). Its odd half-line kernel is \(\pi^{-1}\log|(t-y)/(t+y)|\). Discarding \((1-\chi_L)pu\) costs at most \(C^2\sqrt{2N}L^{-1/20}\) by Cauchy–Schwarz in the primitive. Cut away \(|t-y|<2\epsilon\) using a ramp which is zero up to \(\epsilon\) and one from \(2\epsilon\). The resulting error is at most \(C^3 L\epsilon^{1/4}\), by integrating \(\log^2(4L/|t-y|)\) on that interval and using \(p\le C^2\). On the rest the logarithm has absolute value at most \(4L/\epsilon\) and its derivative at most \(2/\epsilon+2L\). Applying the weak test bound to the cutoff kernel multiplied by \(p\) gives
\[
 v_*\le C^4\sqrt N L^{-1/20}+C^3 L\epsilon^{1/4}
                   +C^{35}L^4\epsilon^{-2}/|\mu|.
\]
Here the support has length at most \(2L\), \(|p'|\le 2C^5L\) there, and the diagonal cutoff has derivative at most \(1/\epsilon\). The contribution to the energy from \(\chi_N\Omega' V/p\) is at most \(C^6 N^3 v_*\).

For the moment formula, removing \((1-\chi_N)\) from each integral costs at most \(C^5 N^{-1/2}\) by the same Cauchy–Schwarz bounds on the two ends. Apply the weak test to \(\chi_N d p/y\) in the first integral, using \(|yd'|=|m-h|\le 2+10^9\). Bound the second by \(v_*\int_{1/(2N)}^{2N}\rho(y)dy/y^2\). Including the prefactor gives
\[
 |c|\le C^{35}\big(N^{-1/2}+N^4/|\mu|+N v_*\big).
\]

It remains to bound the real part of the localized Hilbert term. Set \(a=\chi_N\Omega/p\), \(b_1=\chi_Lp\). Its symmetric kernel is
\[
 s(y,t)=\frac{a(y)b_1(t)-b_1(y)a(t)}{2\pi(y-t)}
       -\frac{a(y)b_1(t)+b_1(y)a(t)}{2\pi(y+t)}.
\]
Both factors have sup and Lipschitz constants below \(C^{10}L^5\) and vanish outside \([1/(2L),2L]\). The numerator cancels on the diagonal, so \(|s|\le4 C^{20}L^{11}\). The part removed by the diagonal cutoff has operator norm at most \(C^{21}L^{11}\epsilon\) by the Schur test. Off the diagonal the cutoff kernel and its weak derivative in \(t\) have sup bounds \(C^{22}L^{12}/\epsilon^2\) by the quotient rule. Its support is contained in a square of side \(2L\). Apply the weak test to each kernel row, then use Cauchy–Schwarz against \(u(y)\). This bounds the remaining real energy by \(C^{50}L^{15}\epsilon^{-2}/|\mu|\).

For \(|\mu|\ge L^{400}\), substitute these powers into the energy inequality. Its right side is at most
\[
 2C^{12}N^{-1/2}+C^6N^{5/2}L^{-1/20}
 +C^6N^3v_*+C^8|c|+C^{21}L^{11}\epsilon
 +C^{50}L^{15}\epsilon^{-2}/|\mu| < 1/200 .
\]
Each monomial after substituting the displayed bounds for \(v_*\) and \(|c|\) is at most \(2 C^{-7}\); the largest comes from \(C^{43}N^{-1/2}\). This contradicts \(\delta>1/200\). Finally \(L^{400}=\exp(8\cdot 10^{10})\).

### Verified transport damping

On the weighted odd realization with \(\sigma=11/20\), the exact transport damping satisfies
\[
 \delta=\inf_{y>0}\frac{D\theta'}{\theta}
       =\inf_{y>0}d(y)\frac{1+(\alpha-\sigma)y^2}{1+y^2}>0.02129123722.
\]
The proof uses the normalized rational reference and the certified uniform errors \(\|d-d_c\|_\infty<3.425772\times10^{-7}\) and \(|\lambda-\lambda_c|<3.279062\times10^{-7}\). In \(q=\log y\), it divides each unit interval in \([-10,14]\) into 128 panels. On each panel it bounds \(d_c\) by its value at the midpoint and a local enclosure for \(\partial_q d_c=U_c/y-H\Omega_c\). The factor multiplying \(d\) decreases with \(y\) and increases with \(\alpha\). The lower bound therefore uses the right endpoint and the upper bound on \(\lambda\). The origin bound uses \(U_c'(0)=1+\lambda_c/2\) and a uniform bound for \(|U_c''|\). The far bound uses the rational potential's exterior estimate for \(|U_c/y|\). The respective lower bounds on the origin, finite interval and tail are \(0.30260239\), \(0.02129123722\) and \(0.11678653\). The replay checks the reference fixture hash against the profile certificate. [Transport damping verifier](../benchmarks/ccf_energy_damping.py) · [Profile certificate](benchmarks/ccf_whole_line_cpu.json)

```sh
python benchmarks/ccf_energy_damping.py --panels 128
```

### A sufficient adjoint Gram bound for a smaller outer radius

Let \(B\) denote the physical operator on the zero-moment weighted phase slice. Suppose there are \(\eta>0\), nonnegative \(c_j\) and finitely many test vectors \(\phi_j\in D(B^*)\) such that, for every \(v\in D(B)\),
\[
 \Re\langle Bv,v\rangle\le-\eta\|v\|^2+
                 \sum_j c_j|\langle v,\phi_j\rangle|^2.
\]
For example, an upper bound on the symmetric part of the nonlocal perturbation by \(\epsilon I+\sum_j c_j\phi_j\otimes\phi_j\), with \(\epsilon<\delta\), gives \(\eta=\delta-\epsilon\). Define \(G\) as the Gram matrix of the full vectors \(\sqrt{c_j}B^*\phi_j\) in the physical Hilbert space. For a unit eigenvector with \(\Re\mu\ge0\), multiplication of the displayed inequality by \(|\mu|^2\) and the adjoint identity give
\[
 \eta|\mu|^2\le \sum_j c_j|\langle v,B^*\phi_j\rangle|^2
              \le\lambda_{\max}(G).
\]
Thus **if** the continuum form bound holds with \(\eta=0.01\) and \(\lambda_{\max}(G)<40.96\) is verified, all physical eigenvalues in the closed right half-plane satisfy \(|\mu|<64\). The continuum form bound must control all directions omitted by the test space. The Gram calculation must include the components of \(B^*\phi_j\) outside that space.

An exterior estimate using the rational displacement weight verifies the exclusion at radius 64 directly. Inside that radius the verified discarded-block inverse applies at prescribed trace and phase data. [Verified exterior estimate](ccf-displacement.md#verified-exterior-cutoff) The physical retained matching determinant has winding one on the radius-64 right half-disk. [Flux and contour tests](ccf-contour.md)

A second sufficient global test uses a bounded self-adjoint metric \(G\) with one negative square. Suppose the exact physical generator satisfies \(\Re\langle GBu,u\rangle\le-\eta\|u\|^2\) throughout its domain for some \(\eta>0\). On any finite sum of unstable generalized eigenspaces, \(e^{tB}u\to0\) as \(t\to-\infty\). Integrating the form inequality gives \(\langle Gu,u\rangle<0\) on every nonzero vector in that sum. Its dimension is therefore at most one. The rational displacement metric satisfies this criterion for the enclosed profile. [Whole-line verification](ccf-displacement.md#whole-line-test-for-a-rational-metric)

The form inequality must hold on inputs coupling the fitted basis to its complement. A nested numerical test illustrates the obstruction. A matched-damping metric fitted on 128 modes had a negative maximum energy on those modes. Extending its finite-rank correction by zero made the maximum positive on 160 modes. A raised-cosine taper of a rank-256 correction fitted on 320 modes retained one negative metric eigenvalue and gave a positive maximum energy near 0.019 on the 320-mode test. These candidates fail the sign requirement already on the larger numerical space.
