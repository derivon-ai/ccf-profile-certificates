# Whole-line stationary contraction for the second CCF profile

The unknown is the logarithmic correction to the positive density on the half-line. Write \(q=\log y\), \(W(q)=1+q_+\) and \(\rho=\rho_c\exp(Wv)\). Work on bounded continuous \(v\) with limits at both ends and \(v(-\infty)=0\). This last condition fixes the origin slope. The exact moment sets \(\lambda=2M_\rho-2\). Let \(F(v)=v-T(v)\) be the normalized integrated flux equation in this chart and let \(K=DT(0)\). [Stationary equation and curvature](ccf2-proof.md#continuum-newton-bounds)

The completed contraction gives a unique stationary profile in the gauge-fixed ball of radius \(2.23\cdot10^{-12}\). Its density error is below \(4.738\cdot10^{-11}\) in the weight \(\min(y,y^{-1/2})\). The six independent physical flux quotients give \(0.4713242276656<\lambda<0.4713242278638\). The stationary moment and the proved log-density error sharpen this to **\(0.47132422775378<\lambda<0.47132422777560\)**. This puts the exact solution inside the domain of the two-mode spectral theorem. [Combined proof record](benchmarks/ccf2_stationary_contraction.json) · [Physical mode count](ccf2-local-spectrum.md)

## A preconditioner acting on arbitrary continuous inputs

Let \(L_j\) average the input against the continuous hat centered at coarse node \(q_j\), divided by the integral of that hat on the finite mesh. The two endpoint hats have one side. Let \(S\) linearly interpolate the coarse values. Below the first node it multiplies the left value by \(e^{q-q_0}\). Above the last node it continues the last value constantly. The preconditioner is \(P=I+SHL\) for the archived dyadic matrix \(H\) on 1,935 nodes. Both \(S\) and \(L\) have norm at most one. The row sums of the actual matrix give \(\|P\|<294.327\). The split at \(y=2^{17}\) in the whole-line center residual gives \(Y=\|PF(0)\|<3.160\cdot 10^{-13}\), including hats whose support straddles the split. [Exact matrix and nodes](benchmarks/ccf2_stationary_hat_dyadics.npz) · [Center calculation](../benchmarks/ccf2_stationary_hat.py) · [Bounds](benchmarks/ccf2_stationary_hat.json)

For a fixed target \(q\), let \(h_q(t)\,dt\) be the source functional of \(SHL\). Its density is piecewise linear in the source variable \(t\). In the truncated chart put
\[
 A_q(dt)=\frac{\delta_q(dt)+h_q(t)\,dt}{W(t)},\qquad
 B_q(t)=\int_{[t,q_R]} A_q(dz),\qquad d=1+\lambda-U_c/y .
\]
The derivative defect is \(I-P(I-K)=(I+SHL)K-SHL\). With \(k(s)=e^s\log\coth(|s|/2)/\pi\) and \(f(s)=\rho_c(e^s)W(s)\), its truncated signed source density at a finite target is
\[
 f(s)\left[C_q+\int (k(s-t)-2/\pi)
 \left(\frac{A_q(dt)}{d(t)}+\frac{\lambda B_q(t)}{d(t)^2}\,dt\right)\right]-h_q(s),
\]
where
\[
 C_q=\frac2\pi\left[\int(2/\lambda-1/d)\,A_q(dt)+
                  \int(2/d-\lambda/d^2) B_q(t)\,dt\right].
\]
These identities follow by exchanging the order of integration in the linearized primitive. At the left limiting target the whole functional is zero. At the right limiting target the evaluation of \(K\) is \(2M_f/(1+\lambda)^2\), with the input included in the moment. The last row of \(HL\) still contributes to both terms of the defect. [Adjoint formulas and midpoint errors](../benchmarks/ccf2_adjoint_quadrature.py)

The drift derivative in this calculation is that of the frozen density. Differentiating its explicit polynomial patches and analytic blocks gives an unconditional weighted Lipschitz bound. The weighted Dini estimate then gives \(\|d_{c,q}/\min(y,y^{-1/2})\|_\infty<154\), within the ray majorant used by the signed integration. This verifies the coefficient at the stage where existence is still being tested. [Frozen field bounds](../benchmarks/ccf2_displacement_fields.py)

The logarithmic atom from \(\delta_q\) is integrated separately on every source cell. The remaining velocity integral uses validated differences of the logarithmic primitive and signed midpoint coefficients. The bounds include the variations of those coefficients, the error in the scalar moment, the cell oscillation of the atom, the source density range and arithmetic errors. The verifier takes absolute values after subtracting the hat density. Integrating its cellwise majorants bounds the action on every unit input, including inputs that vary between source nodes. [Convolution](../benchmarks/ccf2_adjoint_kernel.py) · [Spatial integration](../benchmarks/ccf2_adjoint_variation.py) · [Signed rows](../benchmarks/ccf2_signed_adjoint.py)

## Continuum and nonlinear estimates

There are 2,229 finite target nodes and two limiting functionals. Between consecutive finite nodes, the interpolant reproduces \(SHL(K-I)\) exactly. Only the interpolation error of \(K\) is required. On the two spatial rays the variable is \(e^q\) or \(1/W(q)\), respectively. The largest interpolation error for arbitrary inputs is below 0.119865. The cost of omitting sources outside the finite chart and truncating the inner primitive is below \(1.192\cdot10^{-7}\) before applying \(P\). Thus if \(b\) bounds the signed row norms at all targets, the full derivative defect satisfies \(Z\le b+0.119865+0.0000351\). [Whole-line spatial estimates](../benchmarks/ccf2_stationary_interpolation.py) · [Mesh and tail record](benchmarks/ccf2_stationary_interpolation.json)

Set \(R=2.23\cdot10^{-12}\) and \(C=\|P\|\sup_{\|v\|\le R}\|D^2T(v)\|\). The two radii inequalities are \(Y+ZR+CR^2/2<R\) and \(Z+CR<1\). The first puts the image of the closed ball in itself, and the second gives a contraction. Since \(P(I-K)\) is invertible if \(Z<1\), \(P\) is surjective. Its finite-rank correction to the identity makes it Fredholm of index zero, hence injective. The fixed point of the preconditioned map therefore solves \(F(v)=0\) and is unique in that gauge-fixed ball. The density derivative bound sends this ball into the \(10^{-10}\) spectral tube. [Radii checker](../benchmarks/ccf2_stationary_contraction.py) · [Regularity of the fixed point](ccf2-local-spectrum.md#from-the-anchored-nonlinear-chart-to-the-physical-domain)

The complete signed-row sweep and the refined sweep on indices 1200 through 1559 give a uniform row norm below 0.581155. Adding interpolation and source truncation gives \(Z<0.701054\). The Newton image radius is below \(1.881\cdot10^{-12}\) and its Lipschitz constant is below 0.702242. At the fixed point, \(\|v\|\le Y/(1-Z-CR/2)<1.059\cdot10^{-12}\). [Coarse signed rows](benchmarks/ccf2_stationary_rows_coarse.jsonl) · [Refined signed rows](benchmarks/ccf2_stationary_rows_refined.jsonl)

The two quadratures bound the same functional at each common target, so each such row can use the smaller enclosure. The batch containing the infinity functional attains the largest of these bounds. [Coarse rows](benchmarks/ccf2_stationary_rows_coarse.jsonl) · [Refined rows](benchmarks/ccf2_stationary_rows_refined.jsonl)

A separate quadrature on 304 central targets gives a second check of the contraction. Combine the same full coarse sweep with only the 10/24 quadrature on indices 1248 through 1551. The resulting whole-line derivative defect is below 0.747067, the Newton image has radius below \(1.984\times10^{-12}\), and the Lipschitz constant is below 0.748254. The density error is then below \(5.602\times10^{-11}\), still within the \(10^{-10}\) tube used to count the two physical modes. To replay this bound, use the combined verifier with `docs/benchmarks/ccf2_stationary_rows_10_24_middle.jsonl` as the sole additional row file. [Alternative central quadrature](benchmarks/ccf2_stationary_rows_10_24_middle.jsonl)

The same whole-line calculation bounds the inverse of the stationary derivative itself. Write \(A=I-K\). The Neumann bound for \(PA\) gives
\[
 \|A^{-1}\|\le \|(PA)^{-1}\|\,\|P\|\le\frac{\|P\|}{1-Z}<984.547 .
\]
This estimate uses the stored, outward-rounded preconditioner norm and defect. [Preconditioner norm](benchmarks/ccf2_stationary_hat.json) · [Whole-line defect](benchmarks/ccf2_stationary_contraction.json)


## Replay

The standalone driver verifies the theorem from the frozen interval rows and recomputes the signed rows in its `rows` mode. It loads the two arithmetic modules bundled with this repository, checks the archive and chart fingerprints, and validates the regenerated target mesh byte for byte. [User instructions and inputs](ccf2-replay.md) · [Archived charts and mesh](benchmarks/ccf2_stationary_replay_inputs.zip) · [Recorded chart hashes](benchmarks/ccf2_displacement_energy.json)
