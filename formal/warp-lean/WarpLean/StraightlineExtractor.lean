import WarpLean.SpotCheck

/-!
# WARP Straightline Erasure-Correction Extractor (`ePrint 2025/753`)

Formalizes WARP's straightline erasure-correction soundness over `M` committed children:
1. Bad-set / erasure-set decomposition:
   - `errorMask wAcc cAcc`: coordinates where `w_acc` differs from its unique decoded codeword `c_acc`.
   - `spotDisagreeMask w r wAcc`: coordinates where `w_acc` differs from `∑ r_j w_j`.
   - `combinedErasureMask w r wAcc cAcc`: union of the two masks, with size
     `|E| ≤ Δ(w_acc, c_acc) + Δ(w_acc, ∑ r_j w_j)`.
2. `ErasureRecoverable C E u c`: `c ∈ C`, `u` agrees with `c` outside `E`, and `|E| < d`.
   Proves `straightline_erasure_unique`: any two erasure-recoverable codewords for `(E, u)` coincide.
3. **WARP Accumulation Soundness Theorem (`warp_erasure_extraction_sound`):**
   If `w_acc` is within unique decoding radius `e` (`2 * e < d`) of `c_acc ∈ C`, and
   `w_acc` agrees with `∑ r_j w_j` on `|A| ≥ n - k` positions with `e + k < d`, then:
   - `c_acc` is the unique codeword within distance `e` of `w_acc`,
   - `∑ r_j w_j` agrees with `c_acc` outside `E = combinedErasureMask w r wAcc cAcc` with `|E| < d`,
   - `c_acc` is the UNIQUE codeword agreeing with `∑ r_j w_j` outside `E`,
   - if every child `w_j` is a codeword in `C`, then `∑ r_j w_j = c_acc` identically.
4. **Per-Child Erasure Lifting (`warp_erasure_children_recovery`):**
   If each child `w_j` agrees with a codeword `c_j ∈ C` outside a common erasure mask `E_child`
   such that `|E ∪ E_child| < d`, then `∑ r_j c_j = c_acc`.
5. **End-to-End Spot-Check + Erasure Dichotomy (`warp_soundness_dichotomy`):**
   Combines `LinearCode` and `SpotCheck`: for any `w, r, w_acc, c_acc ∈ C`, `e, k, t`
   with `Δ(w_acc, c_acc) ≤ e`, `2 * e < d`, and `e + k ≤ d`, EITHER:
   - `∑ r_j w_j` uniquely erasure-recovers `c_acc` outside `< d` erasures, OR
   - the exact number of `t`-query tuples passing all spot-checks is at most `(n - k)^t`
     out of `n^t` (`passingCount * n^t ≤ (n - k)^t * totalTuples n t`).
6. **Linear Evaluation Claim Consistency (`warp_linear_claim_consistency`):**
   For any `F`-linear functional `eval : Vec F n → F` (such as multilinear extension
   evaluation `f ↦ f~(r_acc)` in `Keccak-WARP-v1`), `∑ r_j c_j = c_acc` implies
   `eval c_acc = ∑ r_j * eval c_j`.
-/

namespace WarpLean

section StraightlineExtractor
variable {F : Type u} [CommRing F] [DecidableEq F] {n M : Nat}

/-! ## 1. Bad-Set / Erasure-Set Decomposition -/

/-- Coordinates where the claimed accumulated word `w_acc` differs from codeword `c_acc`. -/
def errorMask (wAcc cAcc : Vec F n) : ErasureMask n :=
  diffMask wAcc cAcc

/-- Coordinates where `w_acc` disagrees with the folded linear combination `∑ r_j w_j`. -/
def spotDisagreeMask (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) : ErasureMask n :=
  diffMask wAcc (vLinComb r w)

/-- Combined erasure set `E = Err(w_acc, c_acc) ∪ Dis(w_acc, ∑ r_j w_j)`. -/
def combinedErasureMask (w : Fin M → Vec F n) (r : Fin M → F) (wAcc cAcc : Vec F n) :
    ErasureMask n :=
  maskUnion (errorMask wAcc cAcc) (spotDisagreeMask w r wAcc)

omit [CommRing F] in
theorem erasureSize_errorMask (wAcc cAcc : Vec F n) :
    erasureSize (errorMask wAcc cAcc) = hammingDist wAcc cAcc :=
  erasureSize_diffMask wAcc cAcc

theorem erasureSize_spotDisagreeMask (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) :
    erasureSize (spotDisagreeMask w r wAcc) = disagreementSize w r wAcc :=
  erasureSize_diffMask wAcc (vLinComb r w)

/-- **Bad-Set Decomposition Lemma:**
    `∑ r_j w_j` agrees with `c_acc` outside `E = Err(w_acc, c_acc) ∪ Dis(w_acc, ∑ r_j w_j)`,
    and `|E| ≤ Δ(w_acc, c_acc) + Δ(w_acc, ∑ r_j w_j)`. -/
theorem bad_set_decomposition (w : Fin M → Vec F n) (r : Fin M → F) (wAcc cAcc : Vec F n) :
    agreeOutside (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc ∧
    erasureSize (combinedErasureMask w r wAcc cAcc) ≤
      hammingDist wAcc cAcc + disagreementSize w r wAcc := by
  constructor
  · intro i hi
    simp only [combinedErasureMask, maskUnion, Bool.or_eq_false_iff] at hi
    have h1 : wAcc i = cAcc i := agreeOutside_diffMask wAcc cAcc i hi.1
    have h2 : wAcc i = vLinComb r w i := agreeOutside_diffMask wAcc (vLinComb r w) i hi.2
    exact h2.symm.trans h1
  · calc
      erasureSize (combinedErasureMask w r wAcc cAcc)
          ≤ erasureSize (errorMask wAcc cAcc) + erasureSize (spotDisagreeMask w r wAcc) :=
            erasureSize_union_le _ _
      _ = hammingDist wAcc cAcc + disagreementSize w r wAcc := by
            rw [erasureSize_errorMask, erasureSize_spotDisagreeMask]

/-! ## 2. Unique Decoding and Straightline Erasure Recovery -/

/-- `c` lies in `C` and is within unique decoding radius `e` of `u`. -/
def WithinUniqueDecoding (C : LinearCode F n) (e : Nat) (u c : Vec F n) : Prop :=
  C.mem c ∧ hammingDist u c ≤ e ∧ 2 * e < C.minDist

/-- Straightline erasure recovery witness: `c ∈ C` agrees with `u` outside an erasure set `E`
    strictly smaller than `C.minDist`. -/
def ErasureRecoverable (C : LinearCode F n) (E : ErasureMask n) (u c : Vec F n) : Prop :=
  C.mem c ∧ agreeOutside E u c ∧ erasureSize E < C.minDist

theorem unique_decoded_codeword (C : LinearCode F n) {e : Nat} {u c₁ c₂ : Vec F n}
    (h₁ : WithinUniqueDecoding C e u c₁) (h₂ : WithinUniqueDecoding C e u c₂) :
    c₁ = c₂ := by
  apply unique_decoding_radius C (u := u) h₁.1 h₂.1
  · have := h₁.2.1; have := h₁.2.2; omega
  · have := h₂.2.1; have := h₂.2.2; omega

/-- Straightline erasure correction yields a UNIQUE codeword whenever `|E| < C.minDist`. -/
theorem straightline_erasure_unique (C : LinearCode F n) {E : ErasureMask n} {u c₁ c₂ : Vec F n}
    (h₁ : ErasureRecoverable C E u c₁) (h₂ : ErasureRecoverable C E u c₂) :
    c₁ = c₂ := by
  apply unique_erasure_recovery C h₁.1 h₂.1 _ h₁.2.2
  intro i hi
  exact (h₁.2.1 i hi).symm.trans (h₂.2.1 i hi)

/-! ## 3. WARP Accumulation Soundness Theorems -/

/-- **WARP Accumulation Soundness Theorem (`warp_erasure_extraction_sound`):**
    Suppose:
    1. `w_acc` is within unique decoding radius `e` (`2 * e < d`) of `c_acc ∈ C`,
    2. `w_acc` agrees with `∑ r_j w_j` on at least `n - k` coordinates (`|A| ≥ n - k`,
       equivalently `Δ(w_acc, ∑ r_j w_j) ≤ k`), and
    3. `e + k < d` (combined decider error + spot-check disagreement is below minimum distance `d`).

    Then for `E = combinedErasureMask w r wAcc cAcc`:
    - (1) `c_acc` is uniquely determined within distance `e` of `w_acc`;
    - (2) `ErasureRecoverable C E (vLinComb r w) cAcc` holds (`∑ r_j w_j` agrees with `c_acc`
          outside `< d` erasures);
    - (3) `c_acc` is the UNIQUE codeword in `C` agreeing with `∑ r_j w_j` outside `E`. -/
theorem warp_erasure_extraction_sound (C : LinearCode F n)
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc cAcc : Vec F n) (e k : Nat)
    (hdec : WithinUniqueDecoding C e wAcc cAcc)
    (hagree : n - k ≤ agreementSize w r wAcc)
    (hk_le : k ≤ n)
    (hbudget : e + k < C.minDist) :
    (∀ c', WithinUniqueDecoding C e wAcc c' → c' = cAcc) ∧
    ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc ∧
    (∀ c', C.mem c' → agreeOutside (combinedErasureMask w r wAcc cAcc) (vLinComb r w) c' →
      c' = cAcc) := by
  have hdis_le : disagreementSize w r wAcc ≤ k := by
    have hsum := agreementSize_add_disagreementSize w r wAcc
    omega
  have hdecomp := bad_set_decomposition w r wAcc cAcc
  have hE_lt : erasureSize (combinedErasureMask w r wAcc cAcc) < C.minDist := by
    have h1 := hdec.2.1
    have h2 := hdecomp.2
    omega
  have hrec : ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc :=
    ⟨hdec.1, hdecomp.1, hE_lt⟩
  refine ⟨fun c' hc' => unique_decoded_codeword C hc' hdec, hrec, ?_⟩
  intro c' hc' hagree'
  exact straightline_erasure_unique C ⟨hc', hagree', hE_lt⟩ hrec

/-- Strict-inequality variant (when `disagreementSize < k` and `e + k ≤ C.minDist`). -/
theorem warp_erasure_extraction_of_lt (C : LinearCode F n)
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc cAcc : Vec F n) (e k : Nat)
    (hdec : WithinUniqueDecoding C e wAcc cAcc)
    (hlt : disagreementSize w r wAcc < k)
    (hbudget : e + k ≤ C.minDist) :
    ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc ∧
    (∀ c', C.mem c' → agreeOutside (combinedErasureMask w r wAcc cAcc) (vLinComb r w) c' →
      c' = cAcc) := by
  have hdecomp := bad_set_decomposition w r wAcc cAcc
  have hE_lt : erasureSize (combinedErasureMask w r wAcc cAcc) < C.minDist := by
    have h1 := hdec.2.1
    have h2 := hdecomp.2
    omega
  have hrec : ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc :=
    ⟨hdec.1, hdecomp.1, hE_lt⟩
  refine ⟨hrec, ?_⟩
  intro c' hc' hagree'
  exact straightline_erasure_unique C ⟨hc', hagree', hE_lt⟩ hrec

/-- **Exact Recovery for Valid Child Codewords (`warp_codeword_children_exact`):**
    If every child `w j` is a codeword in `C` and `ErasureRecoverable C E (vLinComb r w) cAcc`
    holds, then `∑ r_j w_j = c_acc` identically across all `n` coordinates. -/
theorem warp_codeword_children_exact (C : LinearCode F n)
    (w : Fin M → Vec F n) (r : Fin M → F) (cAcc : Vec F n) (E : ErasureMask n)
    (hw : ∀ j, C.mem (w j))
    (hrec : ErasureRecoverable C E (vLinComb r w) cAcc) :
    vLinComb r w = cAcc := by
  have hfold_mem : C.mem (vLinComb r w) := linear_combination_mem C r w hw
  exact unique_erasure_recovery C hfold_mem hrec.1 hrec.2.1 hrec.2.2

/-- **Per-Child Erasure Lifting (`warp_erasure_children_recovery`):**
    Suppose each child word `w j` agrees with a codeword `c j ∈ C` outside a common erasure mask
    `E_child` (e.g., the union of per-child corruption masks), and `∑ r_j w_j` agrees with `c_acc ∈ C`
    outside `E_acc`. Whenever `|E_acc ∪ E_child| < d`, the folded extracted codewords equal `c_acc`:
      `∑_j r_j c_j = c_acc`. -/
theorem warp_erasure_children_recovery (C : LinearCode F n)
    (w c : Fin M → Vec F n) (r : Fin M → F) (cAcc : Vec F n)
    (E_acc E_child : ErasureMask n)
    (hc : ∀ j, C.mem (c j))
    (hcAcc : C.mem cAcc)
    (hchild : ∀ j, agreeOutside E_child (w j) (c j))
    (hacc : agreeOutside E_acc (vLinComb r w) cAcc)
    (hsize : erasureSize (maskUnion E_acc E_child) < C.minDist) :
    vLinComb r c = cAcc := by
  have hfold_c_mem : C.mem (vLinComb r c) := linear_combination_mem C r c hc
  have hfold_agree : agreeOutside E_child (vLinComb r c) (vLinComb r w) := by
    intro i hi
    unfold vLinComb
    apply finSum_congr
    intro j
    rw [hchild j i hi]
  have hcomb : agreeOutside (maskUnion E_acc E_child) (vLinComb r c) cAcc := by
    intro i hi
    simp only [maskUnion, Bool.or_eq_false_iff] at hi
    exact (hfold_agree i hi.2).trans (hacc i hi.1)
  exact unique_erasure_recovery C hfold_c_mem hcAcc hcomb hsize

/-! ## 4. End-to-End WARP Soundness Dichotomy (Spot-Check + Erasure Extraction) -/

/-- **End-to-End WARP Soundness Dichotomy (`warp_soundness_dichotomy`):**
    Links unique decoding of `w_acc`, exact `t`-query spot-check counting, and linear-code
    erasure extraction into a single exact dichotomy.

    For any `w : Fin M → Vec F n`, `r : Fin M → F`, `w_acc`, `c_acc ∈ C`, decider error bound `e`,
    spot-check disagreement threshold `k`, and query count `t` satisfying:
    - `WithinUniqueDecoding C e wAcc cAcc`, and
    - `e + k ≤ C.minDist`,

    **EITHER:**
    - **(Sound Straightline Extraction)** `ErasureRecoverable C E (vLinComb r w) cAcc` holds
      (uniquely determining `c_acc` from `∑ r_j w_j` outside `< d` erasures, and forcing
      `vLinComb r w = cAcc` whenever all children are valid codewords),
    - **OR (Exact Spot-Check Soundness Bound)** at most `(n - k)^t` out of `n^t` query tuples pass:
      `passingCount w r wAcc t ≤ (n - k)^t ∧ passingCount w r wAcc t * n^t ≤ (n - k)^t * totalTuples n t`. -/
theorem warp_soundness_dichotomy (C : LinearCode F n)
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc cAcc : Vec F n) (e k t : Nat)
    (hdec : WithinUniqueDecoding C e wAcc cAcc)
    (hbudget : e + k ≤ C.minDist) :
    (ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc ∧
      (∀ c', C.mem c' →
        agreeOutside (combinedErasureMask w r wAcc cAcc) (vLinComb r w) c' → c' = cAcc)) ∨
    (passingCount w r wAcc t ≤ (n - k) ^ t ∧
      passingCount w r wAcc t * n ^ t ≤ (n - k) ^ t * totalTuples n t) := by
  by_cases hlt : disagreementSize w r wAcc < k
  · left
    exact warp_erasure_extraction_of_lt C w r wAcc cAcc e k hdec hlt hbudget
  · right
    have hge : k ≤ disagreementSize w r wAcc := by omega
    exact spot_check_soundness_of_disagreement w r wAcc t k hge

/-- Parameterized RBR dichotomy: given any verified integer inequality
    `(n - k)^t * target ≤ n^t`, either straightline erasure extraction succeeds uniquely,
    or `passingCount * target ≤ totalTuples n t`. -/
theorem warp_soundness_rbr_dichotomy (C : LinearCode F n)
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc cAcc : Vec F n) (e k t target : Nat)
    (hdec : WithinUniqueDecoding C e wAcc cAcc)
    (hbudget : e + k ≤ C.minDist)
    (hparam : (n - k) ^ t * target ≤ n ^ t) :
    (ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc ∧
      (∀ c', C.mem c' →
        agreeOutside (combinedErasureMask w r wAcc cAcc) (vLinComb r w) c' → c' = cAcc)) ∨
    (passingCount w r wAcc t * target ≤ totalTuples n t) := by
  by_cases hlt : disagreementSize w r wAcc < k
  · left
    exact warp_erasure_extraction_of_lt C w r wAcc cAcc e k hdec hlt hbudget
  · right
    have hge : k ≤ disagreementSize w r wAcc := by omega
    exact spot_check_rbr_bound w r wAcc t k target hge hparam

end StraightlineExtractor

/-! ## 5. Linear Evaluation Claim Consistency (Matching `v_acc = ∑ β^j u_j`) -/

section LinearClaimConsistency
variable {F : Type u} [CommRing F] {n M : Nat}

/-- Any `F`-linear functional on codewords (e.g. decoding followed by MLE evaluation
    `f ↦ f~(r_acc)` in `Keccak-WARP-v1`). -/
structure LinearFunctional (F : Type u) [CommRing F] (n : Nat) where
  eval : Vec F n → F
  map_zero : eval vZero = CommRing.zero
  map_add : ∀ u v, eval (vAdd u v) = CommRing.add (eval u) (eval v)
  map_smul : ∀ a u, eval (vSmul a u) = CommRing.mul a (eval u)

theorem LinearFunctional.map_vLinComb (L : LinearFunctional F n)
    (r : Fin M → F) (c : Fin M → Vec F n) :
    L.eval (vLinComb r c) = finSum (fun j => CommRing.mul (r j) (L.eval (c j))) := by
  induction M with
  | zero =>
    rw [vLinComb_zero, L.map_zero]
    rfl
  | succ M ih =>
    rw [vLinComb_succ, L.map_add, L.map_smul, ih]
    rfl

/-- **Linear Evaluation Consistency (`warp_linear_claim_consistency`):**
    Once straightline erasure recovery yields `∑ r_j c_j = c_acc`, any linear evaluation claim
    (such as `f_acc~(r_acc) = v_acc` verified by the terminal decider) satisfies
    `L.eval c_acc = ∑ r_j * L.eval (c_j)`. -/
theorem warp_linear_claim_consistency (L : LinearFunctional F n)
    (r : Fin M → F) (c : Fin M → Vec F n) (cAcc : Vec F n)
    (hfold : vLinComb r c = cAcc) :
    L.eval cAcc = finSum (fun j => CommRing.mul (r j) (L.eval (c j))) := by
  rw [← hfold]
  exact L.map_vLinComb r c

end LinearClaimConsistency

end WarpLean
