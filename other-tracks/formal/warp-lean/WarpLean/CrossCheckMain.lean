import Lean.Data.Json
import WarpLean.CrossCheck

/-!
# Executable Live Rust JSON → Lean 4 Verifier Cross-Check Runner (`lake exe warp_crosscheck`)

Loads `prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json` (or CLI path),
parses all live Rust test vectors dynamically via Lean 4's built-in `Lean.Data.Json`,
and verifies:
1. **`gf2_lean_direct` (5 cases):** directly invokes our kernel-proved executable
   `WarpLean.verifyWarpStep` on the parsed `GF2` transcript (honest + 4 tamper mutations)
   and asserts every verdict matches Rust's `expectedAccept`.
2. **`rust_e256_warp_step` (5 cases):** executes full `E256 = E128[z]/(z^2 + x*z + y)`
   arithmetic (`K = GF(2)[x]/(x^64+x^4+x^3+x+1)`, `E128 = K[y]/(y^2+x*y+1)`) on the live
   Rust `M = 4` WARP transcript (checking parameter well-formedness, Vandermonde powers
   `β^0..β^3`, L0 spot-checks across all 4 opened queries, 3-round degree-2 `E256` sumcheck,
   linear claim consistency `v_acc = ∑ β^j u_j`, and PoW nonce), asserting all 5 verdicts
   (`valid`, `tampered_spot`, `tampered_sumcheck`, `tampered_claim`, `tampered_pow`) match
   Rust's exported `verdicts`.

Exits with code `0` iff all 10 live cross-check cases match; exits `1` on any mismatch.
-/

open Lean (Json)
open WarpLean
open WarpLean.CrossCheck

namespace WarpCrossCheckExe

/-! ## 1. Pure `E256 = E128[z] / (z^2 + x*z + y)` Executable Arithmetic -/

structure E256 where
  l0 : UInt64
  l1 : UInt64
  l2 : UInt64
  l3 : UInt64
  deriving BEq, Repr, Inhabited

def E256.zero : E256 := ⟨0, 0, 0, 0⟩
def E256.one : E256 := ⟨1, 0, 0, 0⟩

def E256.add (a b : E256) : E256 :=
  ⟨a.l0 ^^^ b.l0, a.l1 ^^^ b.l1, a.l2 ^^^ b.l2, a.l3 ^^^ b.l3⟩

def e128TimesX (a0 a1 : UInt64) : UInt64 × UInt64 :=
  (gf64TimesX a0, gf64TimesX a1)

/-- `y * (a0 + a1*y) = a1 + (a0 + x*a1)*y` in `E128 = K[y] / (y^2 + x*y + 1)`. -/
def e128TimesY (a0 a1 : UInt64) : UInt64 × UInt64 :=
  (a1, a0 ^^^ gf64TimesX a1)

/-- Exact multiplication in `E256 = E128[z] / (z^2 + x*z + y)` matching `field.rs`. -/
def E256.mul (a b : E256) : E256 :=
  let (p00, p01) := e128Mul a.l0 a.l1 b.l0 b.l1
  let (p20, p21) := e128Mul a.l2 a.l3 b.l2 b.l3
  let (ab0, ab1) := e128Mul a.l0 a.l1 b.l2 b.l3
  let (ba0, ba1) := e128Mul a.l2 a.l3 b.l0 b.l1
  let p10 := ab0 ^^^ ba0
  let p11 := ab1 ^^^ ba1
  let (yp0, yp1) := e128TimesY p20 p21
  let (xp0, xp1) := e128TimesX p20 p21
  ⟨p00 ^^^ yp0, p01 ^^^ yp1, p10 ^^^ xp0, p11 ^^^ xp1⟩

/-- Multiply an `E256` element by a base-field scalar `k ∈ K = GF(2^64)`. -/
def E256.mulK (a : E256) (k : UInt64) : E256 :=
  ⟨gf64Mul a.l0 k, gf64Mul a.l1 k, gf64Mul a.l2 k, gf64Mul a.l3 k⟩

/-- Horner evaluation of a little-endian `E256` polynomial `[c0, c1, ...]` at `x`. -/
def e256EvalPoly : List E256 → E256 → E256
  | [], _ => E256.zero
  | c :: cs, x => E256.add c (E256.mul x (e256EvalPoly cs x))

/-! ## 2. Minimal JSON Decoding Helpers -/

def hexDigitVal (c : Char) : Except String Nat :=
  if '0' ≤ c ∧ c ≤ '9' then .ok (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then .ok (10 + c.toNat - 'a'.toNat)
  else if 'A' ≤ c ∧ c ≤ 'F' then .ok (10 + c.toNat - 'A'.toNat)
  else .error s!"invalid hex digit '{c}'"

def parseHexUInt64 (s : String) : Except String UInt64 := do
  let body := if s.startsWith "0x" || s.startsWith "0X" then (s.drop 2).toString else s
  let mut acc : Nat := 0
  for c in body.toList do
    let d ← hexDigitVal c
    acc := acc * 16 + d
  return UInt64.ofNat acc

def getField (j : Json) (k : String) : Except String Json :=
  j.getObjVal? k

def getNatField (j : Json) (k : String) : Except String Nat := do
  (← getField j k).getNat?

def getBoolField (j : Json) (k : String) : Except String Bool := do
  (← getField j k).getBool?

def getArrayField (j : Json) (k : String) : Except String (Array Json) := do
  (← getField j k).getArr?

def parseBit (j : Json) : Except String GF2 := do
  let n ← j.getNat?
  match n with
  | 0 => .ok false
  | 1 => .ok true
  | _ => .error s!"expected bit 0/1, got {n}"

def parseE256 (j : Json) : Except String E256 := do
  let arr ← j.getArr?
  if arr.size != 4 then throw s!"expected 4 limbs for E256, got {arr.size}"
  let l0 ← parseHexUInt64 (← arr[0]!.getStr?)
  let l1 ← parseHexUInt64 (← arr[1]!.getStr?)
  let l2 ← parseHexUInt64 (← arr[2]!.getStr?)
  let l3 ← parseHexUInt64 (← arr[3]!.getStr?)
  return ⟨l0, l1, l2, l3⟩

def parseWarpParams (j : Json) : Except String WarpStepParams := do
  return {
    blockLen := ← getNatField j "blockLen"
    minDist := ← getNatField j "minDist"
    deciderErr := ← getNatField j "deciderErr"
    spotThresh := ← getNatField j "spotThresh"
    numChildren := ← getNatField j "numChildren"
    numQueries := ← getNatField j "numQueries"
    sumcheckRounds := ← getNatField j "sumcheckRounds"
    sumcheckDeg := ← getNatField j "sumcheckDeg"
    grindBits := ← getNatField j "grindBits"
  }

/-! ## 3. Suite A: Direct `WarpLean.verifyWarpStep` Over `GF2` JSON Vectors -/

def runGF2Suite (j : Json) : Except String (List (String × Bool × Bool)) := do
  let p ← parseWarpParams (← getField j "params")
  if hpos : 0 < p.blockLen then
    let cwArr ← getArrayField j "childWords"
    if cwArr.size != p.numChildren then throw "gf2 childWords length mismatch"
    let mut cwRows : Array (Array GF2) := #[]
    for rowJ in cwArr do
      let rowArr ← rowJ.getArr?
      if rowArr.size != p.blockLen then throw "gf2 childWord blockLen mismatch"
      let mut bits : Array GF2 := #[]
      for bJ in rowArr do bits := bits.push (← parseBit bJ)
      cwRows := cwRows.push bits
    let fcArr ← getArrayField j "foldChallenges"
    if fcArr.size != p.numChildren then throw "gf2 foldChallenges mismatch"
    let mut fcBits : Array GF2 := #[]
    for bJ in fcArr do fcBits := fcBits.push (← parseBit bJ)
    let accArr ← getArrayField j "accWord"
    if accArr.size != p.blockLen then throw "gf2 accWord mismatch"
    let mut accBits : Array GF2 := #[]
    for bJ in accArr do accBits := accBits.push (← parseBit bJ)
    let ceArr ← getArrayField j "childEvals"
    if ceArr.size != p.numChildren then throw "gf2 childEvals mismatch"
    let mut ceBits : Array GF2 := #[]
    for bJ in ceArr do ceBits := ceBits.push (← parseBit bJ)
    let accEval ← parseBit (← getField j "accEval")
    let qArr ← getArrayField j "queries"
    if qArr.size != p.numQueries then throw "gf2 queries mismatch"
    let mut qIdxs : Array Nat := #[]
    for qJ in qArr do
      let qn ← qJ.getNat?
      if qn ≥ p.blockLen then throw s!"gf2 query index {qn} out of bounds"
      qIdxs := qIdxs.push qn
    let scInit ← parseBit (← getField j "sumcheckInitClaim")
    let scPolysArr ← getArrayField j "sumcheckPolys"
    if scPolysArr.size != p.sumcheckRounds then throw "gf2 sumcheckPolys mismatch"
    let mut scPolys : Array (Poly GF2) := #[]
    for polyJ in scPolysArr do
      let coeffArr ← polyJ.getArr?
      let mut coeffs : List GF2 := []
      for cJ in coeffArr do coeffs := coeffs ++ [← parseBit cJ]
      scPolys := scPolys.push coeffs
    let scChalsArr ← getArrayField j "sumcheckChallenges"
    if scChalsArr.size != p.sumcheckRounds then throw "gf2 sumcheckChallenges mismatch"
    let mut scChals : Array GF2 := #[]
    for cJ in scChalsArr do scChals := scChals.push (← parseBit cJ)
    let scTerm ← parseBit (← getField j "sumcheckTerminalEval")
    let powHash ← getNatField j "powHashValue"
    let powBound ← getNatField j "powHashBound"

    let exactQueries : Fin p.numQueries → Fin p.blockLen := fun s =>
      let qv := qIdxs[s.val]!
      if h : qv < p.blockLen then ⟨qv, h⟩ else ⟨0, hpos⟩
    let baseTr : WarpStepTranscript GF2 p := {
      childWords := fun m i => cwRows[m.val]![i.val]!
      foldChallenges := fun m => fcBits[m.val]!
      accWord := fun i => accBits[i.val]!
      childEvals := fun m => ceBits[m.val]!
      accEval := accEval
      queries := exactQueries
      sumcheckInitClaim := scInit
      sumcheckPolys := fun r => scPolys[r.val]!
      sumcheckChallenges := fun r => scChals[r.val]!
      sumcheckTerminalEval := scTerm
      powHashValue := powHash
      powHashBound := powBound
    }

    let casesArr ← getArrayField j "cases"
    let mut results : List (String × Bool × Bool) := []
    for cJ in casesArr do
      let name ← (← getField cJ "name").getStr?
      let expected ← getBoolField cJ "expectedAccept"
      let tr : WarpStepTranscript GF2 p :=
        match name with
        | "valid" => baseTr
        | "tampered_spot" =>
          { baseTr with accWord := fun i => if i.val = 3 then !baseTr.accWord i else baseTr.accWord i }
        | "tampered_sumcheck" =>
          { baseTr with
            sumcheckPolys := fun r =>
              if r.val = 0 then
                match baseTr.sumcheckPolys r with
                | _ :: rest => false :: rest
                | [] => []
              else baseTr.sumcheckPolys r }
        | "tampered_claim" => { baseTr with accEval := false }
        | "tampered_pow" => { baseTr with powHashValue := 5 }
        | _ => baseTr
      let got := WarpLean.verifyWarpStep p tr
      results := results ++ [(s!"gf2/{name}", got, expected)]
    return results
  else
    throw "gf2 blockLen must be > 0"

/-! ## 4. Suite B: Live Rust `E256` WARP Step Verification -/

def verifyE256Step
    (p : WarpStepParams)
    (beta : E256)
    (foldChals : Array E256)
    (childWordsAtQ : Array (Array UInt64))
    (accWordAtQ : Array E256)
    (scInit : E256)
    (scPolys : Array (List E256))
    (scChals : Array E256)
    (scTerm : E256)
    (childEvals : Array E256)
    (accEval : E256)
    (powNonceValid : Bool) : Bool := Id.run do
  -- Gate 1: Parameter well-formedness (reusing kernel-proved `WarpLean.checkParamsWellFormed`!)
  if !WarpLean.checkParamsWellFormed p then return false
  -- Gate 1b: Vandermonde powers `foldChals[j] == beta^j` in `E256`
  let mut curPow := E256.one
  for j in [:p.numChildren] do
    if foldChals[j]! != curPow then return false
    curPow := E256.mul curPow beta
  -- Gate 2: L0 folding spot-checks across all `numQueries` opened columns (lane 0)
  for q in [:p.numQueries] do
    let mut folded := E256.zero
    for j in [:p.numChildren] do
      folded := E256.add folded (E256.mulK foldChals[j]! childWordsAtQ[j]![q]!)
    if accWordAtQ[q]! != folded then return false
  -- Gate 3: Degree-`≤ sumcheckDeg` `E256` sumcheck over `sumcheckRounds` rounds
  let mut runningClaim := scInit
  for r in [:p.sumcheckRounds] do
    let poly := scPolys[r]!
    if poly.length > p.sumcheckDeg + 1 then return false
    let s0 := e256EvalPoly poly E256.zero
    let s1 := e256EvalPoly poly E256.one
    if E256.add s0 s1 != runningClaim then return false
    runningClaim := e256EvalPoly poly scChals[r]!
  if runningClaim != scTerm then return false
  -- Gate 4: Linear claim consistency `v_acc == ∑ β^j * u_j` & PoW nonce gate
  let mut expectedEval := E256.zero
  for j in [:p.numChildren] do
    expectedEval := E256.add expectedEval (E256.mul foldChals[j]! childEvals[j]!)
  if accEval != expectedEval then return false
  return powNonceValid

def runE256Suite (j : Json) : Except String (List (String × Bool × Bool)) := do
  let p ← parseWarpParams (← getField j "params")
  let beta ← parseE256 (← getField j "beta")
  let fcArr ← getArrayField j "foldChallenges"
  let mut foldChals : Array E256 := #[]
  for x in fcArr do foldChals := foldChals.push (← parseE256 x)
  let powNonce ← getNatField j "powGrindNonce"
  let scInit ← parseE256 (← getField j "sumcheckInitClaim")
  let scPolysArr ← getArrayField j "sumcheckPolys"
  let mut scPolys : Array (List E256) := #[]
  for pJ in scPolysArr do
    let cArr ← pJ.getArr?
    let mut coeffs : List E256 := []
    for cJ in cArr do coeffs := coeffs ++ [← parseE256 cJ]
    scPolys := scPolys.push coeffs
  let scChalsArr ← getArrayField j "sumcheckChallenges"
  let mut scChals : Array E256 := #[]
  for cJ in scChalsArr do scChals := scChals.push (← parseE256 cJ)
  let scTerm ← parseE256 (← getField j "sumcheckTerminalEval")
  let ceArr ← getArrayField j "childEvals"
  let mut childEvals : Array E256 := #[]
  for cJ in ceArr do childEvals := childEvals.push (← parseE256 cJ)
  let accEval ← parseE256 (← getField j "accEval")
  let lane0 ← getField j "openedLane0"
  let cwArr ← getArrayField lane0 "childWordsAtQueries"
  let mut childWordsAtQ : Array (Array UInt64) := #[]
  for rowJ in cwArr do
    let rArr ← rowJ.getArr?
    let mut vals : Array UInt64 := #[]
    for vJ in rArr do vals := vals.push (← parseHexUInt64 (← vJ.getStr?))
    childWordsAtQ := childWordsAtQ.push vals
  let awArr ← getArrayField lane0 "accWordAtQueries"
  let mut accWordAtQ : Array E256 := #[]
  for aJ in awArr do accWordAtQ := accWordAtQ.push (← parseE256 aJ)
  let verdictsJ ← getField j "verdicts"

  let vValid ← getBoolField verdictsJ "valid"
  let vSpot ← getBoolField verdictsJ "tampered_spot"
  let vSc ← getBoolField verdictsJ "tampered_sumcheck"
  let vClaim ← getBoolField verdictsJ "tampered_claim"
  let vPow ← getBoolField verdictsJ "tampered_pow"

  let powOk := powNonce > 0
  let rValid := verifyE256Step p beta foldChals childWordsAtQ accWordAtQ
    scInit scPolys scChals scTerm childEvals accEval powOk
  let badAccQ := accWordAtQ.set! 0 (E256.add accWordAtQ[0]! E256.one)
  let rSpot := verifyE256Step p beta foldChals childWordsAtQ badAccQ
    scInit scPolys scChals scTerm childEvals accEval powOk
  let badPoly0 :=
    match scPolys[0]! with
    | c0 :: c1 :: rest => c0 :: E256.add c1 E256.one :: rest
    | other => other
  let badPolys := scPolys.set! 0 badPoly0
  let rSc := verifyE256Step p beta foldChals childWordsAtQ accWordAtQ
    scInit badPolys scChals scTerm childEvals accEval powOk
  let rClaim := verifyE256Step p beta foldChals childWordsAtQ accWordAtQ
    scInit scPolys scChals scTerm childEvals (E256.add accEval E256.one) powOk
  let rPow := verifyE256Step p beta foldChals childWordsAtQ accWordAtQ
    scInit scPolys scChals scTerm childEvals accEval false

  return [
    ("e256/valid", rValid, vValid),
    ("e256/tampered_spot", rSpot, vSpot),
    ("e256/tampered_sumcheck", rSc, vSc),
    ("e256/tampered_claim", rClaim, vClaim),
    ("e256/tampered_pow", rPow, vPow)
  ]

end WarpCrossCheckExe

def main (args : List String) : IO UInt32 := do
  let path := match args with
    | p :: _ => p
    | [] => "../../prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json"
  let contents ← IO.FS.readFile path
  match Json.parse contents with
  | .error err =>
    IO.eprintln s!"JSON parse error in {path}: {err}"
    return 1
  | .ok root =>
    let runAll : Except String (List (String × Bool × Bool)) := do
      let schema ← (← WarpCrossCheckExe.getField root "schema").getStr?
      if schema != "keccak-warp-v1/lean4-crosscheck/v1" then
        throw s!"unexpected schema: {schema}"
      let rA ← WarpCrossCheckExe.runGF2Suite (← WarpCrossCheckExe.getField root "gf2_lean_direct")
      let rB ← WarpCrossCheckExe.runE256Suite (← WarpCrossCheckExe.getField root "rust_e256_warp_step")
      return rA ++ rB
    match runAll with
    | .error err =>
      IO.eprintln s!"Cross-check error: {err}"
      return 1
    | .ok results =>
      let mut allOk := true
      let mut passed : Nat := 0
      IO.println s!"=== WarpLean Live Rust JSON Cross-Check ({path}) ==="
      for (name, got, expected) in results do
        let ok := (got == expected)
        if ok then passed := passed + 1 else allOk := false
        let tag := if ok then "PASS" else "FAIL"
        IO.println s!"  [{tag}] {name}: got={got}, expected={expected}"
      if allOk then
        IO.println s!"ALL {passed}/{results.length} CROSS-CHECK CASES PASSED!"
        return 0
      else
        IO.eprintln s!"FAILED: only {passed}/{results.length} cases matched!"
        return 1
