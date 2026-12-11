import Init

/-!
# Exact rational inequalities for the profile certificates

All bounds refer to the normalized charts and their norms in the manuscript.
The exact decimal fractions round the numerical estimates outward. This file
checks implications among those bounds, without assuming a model of the PDE.
-/
namespace CCF

/-- Data for a preconditioned Newton map at its center, with an enclosing
interval for the tested radius. -/
structure RadiiBounds where
  residual : Rat
  defect : Rat
  inverseNorm : Rat
  curvature : Rat
  radiusLo : Rat
  radiusHi : Rat

def RadiiBounds.imageUpper (p : RadiiBounds) (r : Rat) : Rat :=
  p.residual + p.defect * r + (p.inverseNorm * p.curvature) * r * r / 2

def RadiiBounds.lipschitzUpper (p : RadiiBounds) (r : Rat) : Rat :=
  p.defect + p.inverseNorm * p.curvature * r

/-- Evaluating at the upper end of the radius interval bounds the map on the
whole ball. Comparing with its lower end allows the true radius to vary. -/
def RadiiBounds.closes (p : RadiiBounds) : Prop :=
  0 ≤ p.residual ∧ 0 ≤ p.defect ∧ 0 ≤ p.inverseNorm ∧ 0 ≤ p.curvature ∧
  0 < p.radiusLo ∧ p.radiusLo ≤ p.radiusHi ∧
  p.imageUpper p.radiusHi < p.radiusLo ∧ p.lipschitzUpper p.radiusHi < 1

instance (p : RadiiBounds) : Decidable p.closes := by unfold RadiiBounds.closes; infer_instance

/-- The two tests apply at every admissible radius, even when the exact
radius is known only through an interval enclosure. -/
theorem RadiiBounds.at_radius {p : RadiiBounds} (valid : p.closes) {r : Rat}
    (lo : p.radiusLo ≤ r) (hi : r ≤ p.radiusHi) :
    p.imageUpper r < r ∧ p.lipschitzUpper r < 1 := by
  obtain ⟨_, hZ, hB, hH, hLo, _, image, contraction⟩ := valid
  have hr : 0 ≤ r := by grind
  have hHi : 0 ≤ p.radiusHi := Rat.le_trans hr hi
  have hC := Rat.mul_nonneg hB hH
  have hLinear := Rat.mul_le_mul_of_nonneg_left hi hZ
  have hSlope := Rat.mul_le_mul_of_nonneg_left hi hC
  have hQuadFirst := Rat.mul_le_mul_of_nonneg_right hSlope hr
  have hQuadSecond := Rat.mul_le_mul_of_nonneg_left hi (Rat.mul_nonneg hC hHi)
  unfold RadiiBounds.imageUpper at image ⊢
  unfold RadiiBounds.lipschitzUpper at contraction ⊢
  grind

def ccf1Radii : RadiiBounds where
  residual := 2409 / 10 ^ 11
  defect := 350665 / 10 ^ 6
  inverseNorm := 19349 / 10 ^ 3
  curvature := 4717834 / 10 ^ 3
  radiusLo := 40908 / 10 ^ 12
  radiusHi := 4091 / 10 ^ 11

def ccf2Radii : RadiiBounds where
  residual := 3160 / 10 ^ 16
  defect := 701054 / 10 ^ 6
  inverseNorm := 294327 / 10 ^ 3
  curvature := 1809363
  radiusLo := 223 / 10 ^ 14
  radiusHi := 223 / 10 ^ 14

theorem ccf1_radii_close : ccf1Radii.closes := by decide +kernel
theorem ccf2_radii_close : ccf2Radii.closes := by decide +kernel

/-- Retained defect, discarded spatial norm, and signed numerator from the
contour proof on |μ − 0.365| = 0.05. -/
structure DiskBounds where
  retainedDefect : Rat
  discardedNorm : Rat
  signedNumerator : Rat

def ccf1Disk : DiskBounds where
  retainedDefect := 201427 / 10 ^ 6
  discardedNorm := 17124 / 10 ^ 6
  signedNumerator := 467722 / 10 ^ 6

/-- Strict constants for the two boundary homotopies. Using the rounded input
fractions yields the slightly wider upper bound 0.602822 for the second. -/
theorem ccf1_disk_homotopy_bounds :
    0 ≤ ccf1Disk.retainedDefect ∧ ccf1Disk.retainedDefect < 1 ∧
    ccf1Disk.discardedNorm + ccf1Disk.signedNumerator / (1 - ccf1Disk.retainedDefect)
      < (602822 / 10 ^ 6 : Rat) ∧ (602822 / 10 ^ 6 : Rat) < 1 := by decide +kernel

/-- Three distinct errors for CCF2: signed source rows, unresolved outputs,
and omitted tails after preconditioning. -/
structure StationaryRows where
  signedRows : Rat
  unresolvedOutputs : Rat
  omittedSources : Rat

def ccf2Rows : StationaryRows where
  signedRows := 581154133 / 10 ^ 9
  unresolvedOutputs := 119864657 / 10 ^ 9
  omittedSources := 35066033 / 10 ^ 12

theorem ccf2_rows_fit_derivative_budget :
    ccf2Rows.signedRows + ccf2Rows.unresolvedOutputs + ccf2Rows.omittedSources <
      ccf2Radii.defect := by decide +kernel

/-- Upper bound for the stationary density error and the tolerance used
as input to the CCF2 physical spectral verification. -/
def ccf2DensityError : Rat := 4738 / 10 ^ 14
def ccf2SpectralTube : Rat := 1 / 10 ^ 10

theorem ccf2_root_inside_spectral_tube :
    0 < ccf2DensityError ∧ ccf2DensityError < ccf2SpectralTube := by decide +kernel

end CCF
