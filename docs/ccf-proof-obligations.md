# Whole-line CCF bounds and the instability count

The recovered odd Córdoba–Córdoba–Fontelos (CCF) candidate gives a smooth exact stationary profile with \(\Omega(1/2)=-1/20\) and \(0.60573337334936<\lambda<0.60573402916168\). The whole-line contraction proves local uniqueness in the specified weighted log-density ball. The continuum winding is one on \(|\mu-0.365|=0.05\) after removing the two odd symmetry modes. Its unique eigenvalue is real and algebraically simple, with \(0.36464227<\mu<0.36585768\). The growing-mode residual below belongs to the recovered witness. [Profile proof and replay](ccf-flux-matching.md#whole-line-inverse-for-the-normalized-profile) · [Continuum count and eigenvalue enclosure](ccf-contour.md#transferring-the-disk-count-to-the-continuum)

In the odd phase quotient the enclosed profile has no residual neutral eigenvalue. On the closed right half-disk of radius 64 the spectral flux calculation controls the discarded block. The exterior energy excludes spectrum from radius 64 to infinity. The retained determinant winds once on that half-disk. A verified dissipative metric of negative index one excludes every further unstable or imaginary-axis mode. [Symmetry removal and complex count](ccf-contour.md)

| Verified quantity for the frozen witness | Bound |
| --- | ---: |
| Stationary residual, all real \(y\) | \(<10^{-9}\) |
| Eigen-equation residual at stored \(\bar\mu=0.3652499727385671\), all real \(y\) | \(<1.3\times10^{-8}\) |
| \(((1+\bar\lambda)y-\bar U(y))/y\), all \(y>0\) | \(>0.1275\) |
| \(2H\bar\Omega(0)-2\) | In \((0.6057337012555163,\,0.6057337012555164)\) |
| \(\bar f(4)\) | In \((0.99999999999999,\,1.00000000000001)\) |

The last two intervals enclose evaluations of the supplied functions. The origin diagnostic is close to the independently fitted rate \(\bar\lambda=0.6057337012555123\). [Recovered profile](benchmarks/ccf_recovered_cpu.json) · [Normalized mode](benchmarks/ccf_mode_cpu.json) · [Numerical reproduction](unstable-singularity-audit.md#recovering-the-rate-as-an-unknown)

## Interval computation on the whole line

The replay uses Arb through python-flint. It interprets the stored binary64 coefficients as exact dyadics and computes the powers from the exact algebraic relations in the rates. The profile and mode use finite sums of potentials
\[
G(z)=s\,t_s(z)^p P(w_s(z)),\qquad t_s(z)=1-iz/s,\quad w_s(z)=2/t_s(z)-1.
\]
The formulas are \(\Omega=-\Re G'\), \(H\Omega=-\Im G'\), and \(U=-\Im G\), applied blockwise. The derivative is analytic in the upper half-plane and decays there as \(|z|^{-q}\) for \(q=1-p>0\). The Hilbert sign follows by the Cauchy integral for the decaying derivative. Real coefficients give odd parity for \(\Omega,U\) and even parity for \(H\Omega\). Reflection across the real axis gives analytic extensions of the real and imaginary components for the Taylor bound.

On a cell \(y=x+hz\), \(|z|\le1\), the verifier evaluates the first 20 Taylor coefficients of each residual in Arb. It bounds the analytic continuation on \(|z|\le4\) using the complex potential and its first two derivatives. In that disk the modulus of \(t_s(y)\) lies between \(T-4h/s\) and \(T+4h/s\), with \(T=|t_s(x)|\), and
\[
|w_s(y)|\le 1+\frac{8h}{sT(T-4h/s)}.
\]
The disks avoid the cut of the principal power. Absolute coefficient sums bound \(P,P',P''\). A Cauchy bound \(M\) on the disk gives the Taylor remainder \(M/(3\cdot4^{19})\). The same argument bounds \(U\) within each cell. Near the origin, the verifier bounds \(U(y)/y\) by a running upper bound of \(H\Omega\) on \([0,y]\).

The 1,984 cells cover \([0,2^{32}]\). For \(y\ge2^{32}\), \(|w_s|=1\) and \(|t_s|\) increases. Factoring \(mG'+(1+\bar\lambda)yG''\) cancels the leading power on the core block, where \(m=1\) for the background and \(m=1+\bar\mu\) for the mode. The coefficient of \(P(w_s)\) in the remaining bracket is \(p[m-(1+\bar\lambda)q+(1+\bar\lambda)q/t_s]\), with \(q=1-p\). The tail estimates bound \(|G'|\), \(|yG''|\), and \(|G/y|\) by decreasing functions. Here \(|t_s|^p/y\) decreases for \(p<1\). Products of these bounds enclose the nonlinear and mixed terms. Oddness covers the other half-line.

| Residual upper bounds rounded up | Finite cells | Exterior |
| --- | ---: | ---: |
| Stationary equation | \(9.788\times10^{-10}\) | \(1.041\times10^{-11}\) |
| Eigen-equation | \(1.289\times10^{-8}\) | \(1.568\times10^{-14}\) |

Replays at 128 and 192 bits give the same bounds at this reporting precision. The verifier rejects a series context that would silently discard higher Taylor coefficients. [Replay](../benchmarks/ccf_proof_bounds.py)

## Exact removal of the two odd symmetry directions

The enclosed smooth odd profile \(\Omega\) has \(\Omega'(0)\ne0\), the stated algebraic decay, and \(\lambda>0\). Let \(h=H\Omega\), \(U'=h\), \(U(0)=0\), \(D=(1+\lambda)y-U\), and let \(V'=Hf\), \(V(0)=0\). Then
\[
R=(1-h)\Omega+D\Omega',\qquad Lf=(h-1)f-D f'+\Omega Hf+\Omega'V .
\]
The origin equation gives \(h_0=h(0)=1+\lambda/2\). The two symmetry vectors are \(S=y\Omega'\) and \(T=\Omega+(1+\lambda)S\). Even at a smooth trial profile,
\[
LS=-yR',\qquad LT-T=-2R-(1+\lambda)yR'.
\]
The first identity follows by differentiating spatial dilation. For the second, differentiating amplitude gives \(L\Omega=\Omega+(1+\lambda)y\Omega'-2R\). At an exact profile \(LS=0\) and \(LT=T\).

On odd functions \(Hf(0)=-(2/\pi)\int_0^\infty f(t)\,dt/t\). In particular \(HS(0)=0\), by integration of \(\Omega'\). Define \(W=T-(2+\lambda)S=\Omega-S\). It satisfies \(W'(0)=0\) and \(HW(0)=h_0\). The two phase conditions \(f'(0)=0\) and \(Hf(0)=0\) give the projection
\[
Qf=f-\frac{f'(0)}{\Omega'(0)}S-\frac{Hf(0)}{h_0}W.
\]
Its kernel is \(\operatorname{span}\{S,T\}\). Since that kernel is \(L\)-invariant, \(QL\) on the slice represents the quotient whenever the closed realization admits these phase conditions. For the weighted realization below, invertibility of the stationary log equation excludes zero from the spectrum of the physical slice at the validated profile. The local continuum count below uses this realization. This calculation concerns odd perturbations with a fixed center. [Physical slice at zero](ccf-contour.md#the-physical-slice-and-the-extension-at-zero) · [Published symmetry and mode equations, pp. 19–21](https://recercat.cat/bitstream/handle/2072/536852/AsymptoticSelfSimilar.pdf?isAllowed=y&sequence=1#page=19)

## An obstruction in ordinary \(L^2\)

For the enclosed profile, a closed odd \(L^2(dy)\) realization containing smooth, compactly supported odd perturbations has an approximate spectral line in the open right half-plane. Put \(\kappa=\lambda/2\). Near zero \(D(y)/y\to\kappa\) and \(h-1\to\kappa\). In \(s=\log y\), the unitary map \(f(y)=y^{-1/2}g(s)\) changes the limiting transport part to \(-\kappa\partial_s+3\kappa/2\).

For real \(\xi\), take smooth normalized cutoffs of \(e^{i\xi s}\) supported in intervals of length \(O(n)\) about \(-n^2\). The cutoff derivative tends to zero in norm. The transport errors tend to zero by the coefficient limits. Let \(f_n\) be the odd transforms, which converge weakly to zero in \(L^2\).

- \(\Omega Hf_n\) tends to zero near zero by the vanishing of \(\Omega\) and \(L^2\)-boundedness of \(H\). Outside any fixed neighborhood of zero, the Hilbert kernel bounds the tail in \(L^2\) by a constant times \(\|f_n\|_1\), which tends to zero as the support shrinks.
- \(V_n(y)=\int_0^y Hf_n\) tends to zero at every finite \(y\) by weak convergence. Since \(|V_n(y)|^2\le |y|\|Hf_n\|_2^2\) and \(|y||\Omega'(y)|^2\) is integrable, \(\Omega' V_n\to0\) in \(L^2\).

This gives weakly null approximate eigenvectors for every \(3\lambda/4-i\lambda\xi/2\). They survive quotienting by any finite-dimensional invariant subspace, since their distance to that subspace tends to one. An isolated one-dimensional unstable spectral subspace thus requires a different realization even after symmetry removal.

The smooth odd phase slice admits a dissipative reference transport operator. If the exact \(D/y\) has a positive lower bound \(d_0\) and \(-\Omega\) is positive with a nonzero leading tail, put \(\alpha=1/(1+\lambda)\), \(1/2<\sigma<\alpha<1\), and
\[
\theta=y(1+y^2)^{(\alpha-\sigma-1)/2},\qquad
w=-\Omega\theta,\qquad d\tau=dy/D.
\]
The weight behaves like \(y^2\) at zero and \(y^{-\sigma}\) at infinity. It admits cubic smooth odd perturbations in the norm \(X=L^2(w^{-2}d\tau)\). Using the stationary equation, the transport operator \(A f=(h-1)f-D f'\) conjugates under \(f=w g\) to
\[
-\partial_\tau-D\,\theta'/\theta,\qquad D\,\theta'/\theta\ge d_0(\alpha-\sigma).
\]
On \(L^2(d\tau)\) the shift semigroup therefore gives
\(\|(\mu-A)^{-1}\|\le 1/(\Re\mu+d_0(\alpha-\sigma))\) for \(\Re\mu\ge0\), with the conjugated \(H^1(d\tau)\) domain. The nonlocal part on the Hilbert-moment slice can use the subtractive identity
\[
Hf(y)-Hf(0)=\frac{2y^2}{\pi}\operatorname{pv}
     \int_0^\infty\frac{f(t)}{t(y^2-t^2)}\,dt
\]
and the primitive \(V-yHf(0)\).

These choices also give qualitative relative compactness for the regularized nonlocal part on \(X\), under smoothness and differentiated tail bounds for the exact coefficients. The embedding \(X\to L^2(dy)\) is bounded because \(w^2D\) is bounded, and its restriction to the ends has norm tending to zero since \(w^2D\to0\) there. The transport resolvent gains \(H^1\) on bounded intervals in \(\tau\). Rellich compactness on those intervals and the two end estimates make \((\mu-A)^{-1}:X\to L^2(dy)\) compact for each fixed \(\Re\mu\ge0\).

To pass from this to the regularized terms, split the subtracted Hilbert kernel on \(y\in[r,2r]\), small \(r\), into \(t<r/2\), \(r/2\le t\le4r\), and \(t>4r\). For unit input in \(X\), the inner part is bounded pointwise by a constant times \(r^2\) from \(\int_0^{r/2}|f(t)|\,dt/t\). On the middle part use ordinary \(L^2\) boundedness and \(\|f\|_{L^2([r/2,4r])}\lesssim r^{5/2}\), including the moment subtraction. On the exterior part bound the kernel by a constant times \(r^2/t^3\) and use Cauchy–Schwarz against \(X\). The squared weight integral there grows at most as \(1+|\log r|\). Thus \(Hf-Hf(0)\) has annular \(L^2(dy)\) norm \(O(r^{5/2}\sqrt{1+|\log r|})\). Summing its annular \(L^1\) bounds gives \(V-yHf(0)=O(y^3\sqrt{1+|\log y|})\). Multiplication by \(\Omega\) and \(\Omega'\), respectively, and division by \(w\) give square-summable bounds with vanishing norm at zero.

At infinity, \(L^2\) boundedness of \(H\), the estimate \(|V(y)|\le \sqrt y\,\|Hf\|_2\), and \(\sigma<\alpha\) give vanishing end norms for the same terms, including the subtracted moment. On bounded interior intervals the compact embedding after the transport resolvent controls \(Hf,V\). The moment \(Hf(0)\) is bounded on \(X\) and its integration over the two ends tends uniformly to zero, so it too passes to the compact interior limit.

Define \(Q_0 f=f-Hf(0)W/h_0\) on \(X\), with the slope condition already imposed by the weight in the smooth class. Write \(K_{\rm reg}f=\Omega(Hf-Hf(0))+\Omega'(V-yHf(0))\). The extension \(B=Q_0(A+K_{\rm reg})\) has range in the Hilbert-moment slice. For \(\mu\ne0\), its generalized eigenvectors belong to that slice because the induced action on the one-dimensional quotient is zero. The functional \(H(Af)(0)\) is bounded by integration by parts in the moment integral, with coefficient \((D/y)' +(h-1)/y\). Thus \(B=A+\widehat K\) has a bounded \(\widehat K\), with \(\widehat K(\mu-A)^{-1}\) compact at each fixed \(\mu\) in the resolvent half-plane of \(A\). Large positive real \(\mu\) gives a Neumann inverse. Analytic Fredholm theory therefore gives a discrete spectrum in an open neighborhood of the closed right half-plane under the exact-profile hypotheses.

There is also a route to a bounded counting contour. The symmetric part \(C=(\widehat K+\widehat K^*)/2\) is compact on \(X\). For the velocity term this follows from the vanishing end norms and the local \(H^1\) bound for \(V\). The moment and phase terms have finite rank. For the remaining Hilbert term, use the vanishing output norm at the ends to localize to a compact interval. Input supported outside a slightly larger interval gives a separated square-integrable kernel as an operator from \(L^2(dy)\) to the localized output. The commensurate bounded weights on the compact interval then give a kernel \(a(y)b(t)/(y-t)\) after unitarily transforming \(X\) to ordinary \(L^2\). In its symmetric part the numerator \(a(y)b(t)-a(t)b(y)\) vanishes on the diagonal. The remaining term involving \(1/(y+t)\) in the odd Hilbert kernel is smooth on this interval. These localized symmetric kernels are compact and converge in operator norm up to compact terms as the cutoffs are moved to the ends.

For a normalized eigenvector \(v\) with \(\Re\mu\ge0\), the energy inequality gives
\[
d_0(\alpha-\sigma)\le \langle Cv,v\rangle.
\]
An eigenvector sequence with \(|\mu|\to\infty\) would converge weakly to zero by testing against the dense adjoint domain of \(B\), contradicting this inequality and compactness of \(C\). This proves finiteness under the exact-profile hypotheses. Quantitatively, writing \(\delta=d_0(\alpha-\sigma)\), a self-adjoint finite-rank approximation \(\sum_j c_j \langle \,\cdot\,,\phi_j\rangle\phi_j\) to \(C\) with error \(\le\delta/2\) and \(\phi_j\in D(B^*)\) would give
\[
|\mu|^2\le \frac{2}{\delta}\sum_j |c_j|\|B^*\phi_j\|^2 .
\]
This follows by moving \(B\) onto each adjoint test vector. A direct localization estimates the action on Lipschitz test functions after removing the two spatial ends and a strip around the kernel's diagonal. For the validated profile and \(\sigma=11/20\) it excludes every \(\Re\mu\ge0\) eigenvalue with \(|\mu|\ge\exp(8\cdot10^{10})\). The rational displacement energy gives a sharper, independently verified bound below radius 64. [Displacement exterior estimate](ccf-displacement.md#verified-exterior-cutoff) [Quantitative high-frequency proof](ccf-high-frequency.md)

## Profile and eigenvalue validation

**Existence and the rate.** For a sign-definite exact odd profile set \(g=\log(-\Omega/y)\), \(M=H\Omega(0)\), and \(a=0.5\). With \(\lambda=2M-2\), the stationary equation is equivalent to
\[
g(y)=\log(0.05/a)+\int_a^y
    \frac{H\Omega(t)+U(t)/t-2M}{(2M-1)t-U(t)}\,dt,\qquad \Omega(y)=-y e^{g(y)}.
\]
The integrand is \(O(y)\) at the origin for a smooth odd profile with nonzero slope. Extracting the prescribed logarithmic tail from \(g\) makes the integrated remainder finite at infinity when \(H\Omega,U/y=O(y^{-\alpha})\). The whole-line log-density calculation now verifies an inverse and a contraction for this equation after integration by parts. [Validated radii](ccf-flux-matching.md#whole-line-inverse-for-the-normalized-profile) The archived CCF certificate used a capped ratio of two fitted coefficients to estimate the infinite tail, then reused that estimate as an operator defect. The ratio does not imply an infinite-tail bound. A collocation closure on its own applies to the finite equations.

For example, a proof that a nearby exact profile satisfies
\[
|\Omega(y)-\bar\Omega(y)|\le E\min(y,y^{-1/2})
\]
with \(E\) sufficiently small to preserve its nonzero origin slope would immediately imply
\[
|\lambda-(2H\bar\Omega(0)-2)|\le \frac{12}{\pi}E.
\]
This follows by integrating \(\min(y,y^{-1/2})/y\), whose integral equals three. The same envelope gives
\[
\sup_{y>0}\frac{|U(y)-\bar U(y)|}{y}\le\frac{3\log3+8}{\pi}E.
\]
Use the logarithmic kernel for the odd velocity. Over \(0<t<2y\), bound the weight by one and integrate the log singularity exactly. For \(t\ge2y\), the log kernel is bounded by \(8y/(3t)\). These two inequalities transfer positivity of \(D/y\) from the verified frozen drift floor whenever \(E\) is sufficiently small. The residual bound alone gives no value of \(E\).

**Eigenvalue and count.** After profile validation, set \(K(\mu)=\widehat K(\mu-A)^{-1}\), where \(\widehat K\) includes the nonlocal terms and phase projection on a closed domain implementing the smooth odd slice. For a finite-rank approximation \(K_N\), a sufficient contour bound is
\[
\sup_{\mu\in\Gamma}
   \big\|(I-K_N(\mu))^{-1}(K(\mu)-K_N(\mu))\big\|<1.
\]
This requires finite-to-tail and tail-to-finite coupling bounds, the discarded block bound, and propagation of the profile enclosure. The growing-mode disk now satisfies these bounds. Its unique eigenvalue survives the projection and is algebraically simple. The whole-line displacement metric gives the global upper bound of one in the weighted odd space, including nonreal eigenvalues and algebraic multiplicity. [Global count](ccf-contour.md#coverage-of-the-unstable-half-plane)

The completed arithmetic checks use python-flint.

    python benchmarks/ccf_proof_bounds.py --bits 128
    python benchmarks/ccf_proof_bounds.py --bits 192
