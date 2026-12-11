import Init

/-!
# Algebraic multiplicity and the global count

For a finite collection of distinct eigenvalues, a list records their positive
algebraic multiplicities. A disk count supplies a local lower bound. The
displacement metric bounds the sum after adjoining any finite collection of
additional distinct unstable eigenvalues. The arguments below use no candidate
frequency as an eigenvalue and make no assumption of finite global spectrum.
-/
namespace CCF

/-- All entries represent actual eigenvalues, each with positive multiplicity. -/
def PositiveMultiplicities (xs : List Nat) : Prop := ∀ n ∈ xs, 0 < n

theorem empty_of_zero_weight {xs : List Nat} (pos : PositiveMultiplicities xs)
    (zero : xs.sum = 0) : xs = [] := by
  cases xs with
  | nil => rfl
  | cons n ns =>
    have hn : 0 < n := pos n (by simp)
    simp only [List.sum_cons] at zero
    omega

theorem single_simple_of_weight_one {xs : List Nat} (pos : PositiveMultiplicities xs)
    (one : xs.sum = 1) : xs = [1] := by
  cases xs with
  | nil => simp at one
  | cons n ns =>
    have hn : 0 < n := pos n (by simp)
    have hs : PositiveMultiplicities ns := fun k hk => pos k (List.mem_cons_of_mem n hk)
    simp only [List.sum_cons] at one
    have htail : ns = [] := empty_of_zero_weight hs (by omega)
    have hhead : n = 1 := by omega
    simp [htail, hhead]

/-- The outside list is arbitrary. It can in particular be the singleton
consisting of any putative eigenvalue outside the disk. -/
theorem one_disk_exhausts_index_one {inside outside : List Nat}
    (pIn : PositiveMultiplicities inside) (pOut : PositiveMultiplicities outside)
    (localCount : 1 ≤ inside.sum) (indexCap : inside.sum + outside.sum ≤ 1) :
    inside = [1] ∧ outside = [] := by
  exact ⟨single_simple_of_weight_one pIn (by omega), empty_of_zero_weight pOut (by omega)⟩

/-- The two lists refer to disjoint disks; the third can be any finite
selection of distinct eigenvalues outside both. -/
theorem two_disks_exhaust_index_two {slow fast outside : List Nat}
    (pSlow : PositiveMultiplicities slow) (pFast : PositiveMultiplicities fast)
    (pOut : PositiveMultiplicities outside) (slowCount : 1 ≤ slow.sum)
    (fastCount : 1 ≤ fast.sum) (indexCap : slow.sum + fast.sum + outside.sum ≤ 2) :
    slow = [1] ∧ fast = [1] ∧ outside = [] := by
  exact ⟨single_simple_of_weight_one pSlow (by omega), single_simple_of_weight_one pFast (by omega),
    empty_of_zero_weight pOut (by omega)⟩

end CCF
