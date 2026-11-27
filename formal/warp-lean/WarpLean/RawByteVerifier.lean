import WarpLean.VerifiedVerifier

/-!
# Native Zero-JSON Raw-Byte Binary Codec & Formally Verified Wire Verifier

Pure Lean 4 core formalization (zero Mathlib, zero JSON, zero `native_decide`, zero `sorry`)
closing the spec-to-code gap from raw little-endian wire bytes (`ByteArray` / `List UInt8`)
directly to the kernel-verified `WarpLean.verifyWarpStep` theorem:

1. **Canonical Little-Endian Binary Primitives (`u8`, `u32`, `u64`, `Bool`, `RawE256` 4×u64 limbs):**
   - `encU8`/`decU8`, `encU32LE`/`decU32LE`, `encU64LE`/`decU64LE`, `encBool`/`decBool`,
     `encRawE256`/`decRawE256`, and length-prefixed `encList`/`decList`.
   - Proved exact round-trip theorems for EVERY primitive (`decU8_encU8`, `decU32LE_encU32LE`,
     `decU64LE_encU64LE`, `decBool_encBool`, `decRawE256_encRawE256`, `decList_encList`)!
2. **Canonical Wire Records (`RawWarpHeader`, `RawWarpStep`) & Strict Trailing-Byte Rejection:**
   - Wire magic `warpMagic = 0x31505257` (`"WRP1"` LE), format version `warpVersion = 1`.
   - **`header_encode_decode_roundtrip`:** `decodeHeaderBytes (encodeHeaderBytes h) = some h`.
   - **`step_encode_decode_roundtrip`:** `decodeStepBytes (encodeStepBytes s) = some s`.
   - **`trailing_byte_rejected`:** appending ANY non-empty byte suffix to `encodeStepStream s`
     causes `decodeStepBytes` to return `none`!
3. **End-to-End Verified Raw-Byte Verifier (`verifyRawStream` & `verifyRawWireBytes`):**
   - Decodes raw `ByteArray` → checks canonical header/dimensions/trailing bytes → converts
     to `WarpStepTranscript GF2 p` → executes **`WarpLean.verifyWarpStep p tr`**.
   - **`verifyRawWireBytes_sound`:** If `verifyRawWireBytes bytes = true`, then `bytes`
     decodes cleanly (zero trailing bytes) to `(p, tr)` satisfying `verifyWarpStep p tr = true`,
     inheriting ALL soundness guarantees of `verifyWarpStep_sound` (`warp_soundness_dichotomy`,
     `sumcheck_union_bound`, linear claim consistency, PoW threshold)!
   - Kernel-checked wire smoke theorems (`raw_wire_valid_passes`, `raw_wire_trailing_byte_fails`,
     `raw_wire_corrupt_magic_fails`) proved by `decide`!
-/

namespace WarpLean.RawByteVerifier

/-! ## 1. Little-Endian Binary Primitives & Proved Round-Trips -/

/-- Canonical wire magic `"WRP1"` (`0x31505257` little-endian). -/
def warpMagic : UInt32 := 0x31505257

/-- Canonical wire format version `1`. -/
def warpVersion : UInt32 := 1

/-- Raw 256-bit `E256` field element encoded as 4 little-endian `UInt64` limbs (32 bytes). -/
structure RawE256 where
  l0 : UInt64
  l1 : UInt64
  l2 : UInt64
  l3 : UInt64
  deriving DecidableEq, Repr

/-- Encode/decode a single `UInt8`. -/
def encU8 (b : UInt8) : List UInt8 := [b]

def decU8 : List UInt8 → Option (UInt8 × List UInt8)
  | b :: rest => some (b, rest)
  | [] => none

theorem decU8_encU8 (b : UInt8) (rest : List UInt8) :
    decU8 (encU8 b ++ rest) = some (b, rest) := rfl

/-- Encode/decode a `Bool` strictly (`0x00` = `false`, `0x01` = `true`, any other byte rejected!). -/
def encBool (b : Bool) : List UInt8 := [if b then 1 else 0]

def decBool : List UInt8 → Option (Bool × List UInt8)
  | b :: rest =>
    if b = 0 then some (false, rest)
    else if b = 1 then some (true, rest)
    else none
  | [] => none

theorem decBool_encBool (b : Bool) (rest : List UInt8) :
    decBool (encBool b ++ rest) = some (b, rest) := by
  cases b <;> rfl

/-- Encode/decode a `UInt32` in canonical little-endian order (4 bytes). -/
def encU32LE (x : UInt32) : List UInt8 :=
  let n := x.toNat
  [ UInt8.ofNat (n % 256),
    UInt8.ofNat ((n / 256) % 256),
    UInt8.ofNat ((n / 65536) % 256),
    UInt8.ofNat ((n / 16777216) % 256) ]

def decU32LE : List UInt8 → Option (UInt32 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: rest =>
    let n := b0.toNat + 256 * (b1.toNat + 256 * (b2.toNat + 256 * b3.toNat))
    some (UInt32.ofNat n, rest)
  | _ => none

theorem u8_toNat_ofNat_mod (k : Nat) : (UInt8.ofNat (k % 256)).toNat = k % 256 := by
  have hlt : k % 256 < 256 := Nat.mod_lt k (by decide)
  exact UInt8.toNat_ofNat_of_lt hlt

theorem decU32LE_encU32LE (x : UInt32) (rest : List UInt8) :
    decU32LE (encU32LE x ++ rest) = some (x, rest) := by
  simp only [encU32LE, List.cons_append, List.nil_append, decU32LE, u8_toNat_ofNat_mod]
  have hx : x.toNat < 4294967296 := x.toFin.isLt
  have hrec : x.toNat % 256 + 256 * (x.toNat / 256 % 256 +
      256 * (x.toNat / 65536 % 256 + 256 * (x.toNat / 16777216 % 256))) = x.toNat := by
    omega
  rw [hrec, UInt32.ofNat_toNat]

/-- Encode/decode a `UInt64` in canonical little-endian order (8 bytes). -/
def encU64LE (x : UInt64) : List UInt8 :=
  let n := x.toNat
  [ UInt8.ofNat (n % 256),
    UInt8.ofNat ((n / 256) % 256),
    UInt8.ofNat ((n / 65536) % 256),
    UInt8.ofNat ((n / 16777216) % 256),
    UInt8.ofNat ((n / 4294967296) % 256),
    UInt8.ofNat ((n / 1099511627776) % 256),
    UInt8.ofNat ((n / 281474976710656) % 256),
    UInt8.ofNat ((n / 72057594037927936) % 256) ]

def decU64LE : List UInt8 → Option (UInt64 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest =>
    let lo := b0.toNat + 256 * (b1.toNat + 256 * (b2.toNat + 256 * b3.toNat))
    let hi := b4.toNat + 256 * (b5.toNat + 256 * (b6.toNat + 256 * b7.toNat))
    some (UInt64.ofNat (lo + 4294967296 * hi), rest)
  | _ => none

theorem decU64LE_encU64LE (x : UInt64) (rest : List UInt8) :
    decU64LE (encU64LE x ++ rest) = some (x, rest) := by
  simp only [encU64LE, List.cons_append, List.nil_append, decU64LE, u8_toNat_ofNat_mod]
  have hx : x.toNat < 18446744073709551616 := x.toFin.isLt
  have hrec :
      x.toNat % 256 + 256 * (x.toNat / 256 % 256 +
        256 * (x.toNat / 65536 % 256 + 256 * (x.toNat / 16777216 % 256))) +
      4294967296 *
        (x.toNat / 4294967296 % 256 + 256 * (x.toNat / 1099511627776 % 256 +
          256 * (x.toNat / 281474976710656 % 256 + 256 * (x.toNat / 72057594037927936 % 256)))) =
      x.toNat := by
    omega
  rw [hrec, UInt64.ofNat_toNat]

/-- Encode/decode a `RawE256` (32 bytes = 4 little-endian `UInt64` limbs). -/
def encRawE256 (e : RawE256) : List UInt8 :=
  encU64LE e.l0 ++ encU64LE e.l1 ++ encU64LE e.l2 ++ encU64LE e.l3

def decRawE256 (bs : List UInt8) : Option (RawE256 × List UInt8) :=
  match decU64LE bs with
  | none => none
  | some (l0, bs1) =>
    match decU64LE bs1 with
    | none => none
    | some (l1, bs2) =>
      match decU64LE bs2 with
      | none => none
      | some (l2, bs3) =>
        match decU64LE bs3 with
        | none => none
        | some (l3, bs4) => some (⟨l0, l1, l2, l3⟩, bs4)

theorem decRawE256_encRawE256 (e : RawE256) (rest : List UInt8) :
    decRawE256 (encRawE256 e ++ rest) = some (e, rest) := by
  unfold decRawE256 encRawE256
  simp only [List.append_assoc, decU64LE_encU64LE]

/-- Encode/decode `n` consecutive elements of type `α`. -/
def encExact {α : Type} (enc : α → List UInt8) : List α → List UInt8
  | [] => []
  | a :: xs => enc a ++ encExact enc xs

def decExact {α : Type} (dec : List UInt8 → Option (α × List UInt8)) :
    Nat → List UInt8 → Option (List α × List UInt8)
  | 0, bs => some ([], bs)
  | n + 1, bs =>
    match dec bs with
    | none => none
    | some (a, bs1) =>
      match decExact dec n bs1 with
      | none => none
      | some (xs, bs2) => some (a :: xs, bs2)

theorem decExact_encExact {α : Type} (enc : α → List UInt8)
    (dec : List UInt8 → Option (α × List UInt8))
    (hrt : ∀ a rest, dec (enc a ++ rest) = some (a, rest)) :
    ∀ (xs : List α) (rest : List UInt8),
      decExact dec xs.length (encExact enc xs ++ rest) = some (xs, rest)
  | [], rest => rfl
  | a :: xs, rest => by
    simp only [List.length_cons, encExact, List.append_assoc, decExact, hrt,
      decExact_encExact enc dec hrt xs rest]

/-- Stream parser sequencing combinator (reduces cleanly via `bindStream_some`). -/
@[inline] def bindStream {α β : Type} (m : Option (α × List UInt8))
    (f : α → List UInt8 → Option (β × List UInt8)) : Option (β × List UInt8) :=
  match m with
  | none => none
  | some (a, rest) => f a rest

@[simp] theorem bindStream_some {α β : Type} (a : α) (rest : List UInt8)
    (f : α → List UInt8 → Option (β × List UInt8)) :
    bindStream (some (a, rest)) f = f a rest := rfl

theorem byteArray_mk_toList (l : List UInt8) :
    (ByteArray.mk (Array.mk l)).data.toList = l := rfl

/-- Length-prefixed (`u32` count) list encoder/decoder (for lists of length `< 2^32`). -/
def encList {α : Type} (enc : α → List UInt8) (xs : List α) : List UInt8 :=
  encU32LE (UInt32.ofNat xs.length) ++ encExact enc xs

def decList {α : Type} (dec : List UInt8 → Option (α × List UInt8))
    (bs : List UInt8) : Option (List α × List UInt8) :=
  bindStream (decU32LE bs) fun len bs1 => decExact dec len.toNat bs1

theorem decList_encList {α : Type} (enc : α → List UInt8)
    (dec : List UInt8 → Option (α × List UInt8))
    (hrt : ∀ a rest, dec (enc a ++ rest) = some (a, rest))
    (xs : List α) (hlen : xs.length < 4294967296) (rest : List UInt8) :
    decList dec (encList enc xs ++ rest) = some (xs, rest) := by
  unfold decList encList
  rw [List.append_assoc, decU32LE_encU32LE, bindStream_some]
  have hto : (UInt32.ofNat xs.length).toNat = xs.length :=
    UInt32.toNat_ofNat_of_lt hlen
  rw [hto]
  exact decExact_encExact enc dec hrt xs rest

/-! ## 2. Canonical Wire Records (`RawWarpHeader` & `RawWarpStep`) -/

/-- Canonical fixed-size 44-byte header (`magic + version + 9 × u32` `WarpStepParams`). -/
structure RawWarpHeader where
  magic : UInt32
  version : UInt32
  blockLen : UInt32
  minDist : UInt32
  deciderErr : UInt32
  spotThresh : UInt32
  numChildren : UInt32
  numQueries : UInt32
  sumcheckRounds : UInt32
  sumcheckDeg : UInt32
  grindBits : UInt32
  deriving DecidableEq, Repr

def RawWarpHeader.toParams (h : RawWarpHeader) : WarpStepParams where
  blockLen := h.blockLen.toNat
  minDist := h.minDist.toNat
  deciderErr := h.deciderErr.toNat
  spotThresh := h.spotThresh.toNat
  numChildren := h.numChildren.toNat
  numQueries := h.numQueries.toNat
  sumcheckRounds := h.sumcheckRounds.toNat
  sumcheckDeg := h.sumcheckDeg.toNat
  grindBits := h.grindBits.toNat

def encHeaderStream (h : RawWarpHeader) : List UInt8 :=
  encU32LE h.magic ++ encU32LE h.version ++
  encU32LE h.blockLen ++ encU32LE h.minDist ++
  encU32LE h.deciderErr ++ encU32LE h.spotThresh ++
  encU32LE h.numChildren ++ encU32LE h.numQueries ++
  encU32LE h.sumcheckRounds ++ encU32LE h.sumcheckDeg ++
  encU32LE h.grindBits

def decHeaderStream (bs : List UInt8) : Option (RawWarpHeader × List UInt8) :=
  bindStream (decU32LE bs) fun magic bs =>
  bindStream (decU32LE bs) fun version bs =>
  bindStream (decU32LE bs) fun blockLen bs =>
  bindStream (decU32LE bs) fun minDist bs =>
  bindStream (decU32LE bs) fun deciderErr bs =>
  bindStream (decU32LE bs) fun spotThresh bs =>
  bindStream (decU32LE bs) fun numChildren bs =>
  bindStream (decU32LE bs) fun numQueries bs =>
  bindStream (decU32LE bs) fun sumcheckRounds bs =>
  bindStream (decU32LE bs) fun sumcheckDeg bs =>
  bindStream (decU32LE bs) fun grindBits bs =>
  some ({ magic, version, blockLen, minDist, deciderErr, spotThresh,
          numChildren, numQueries, sumcheckRounds, sumcheckDeg, grindBits }, bs)

theorem decHeaderStream_encHeaderStream (h : RawWarpHeader) (rest : List UInt8) :
    decHeaderStream (encHeaderStream h ++ rest) = some (h, rest) := by
  unfold decHeaderStream encHeaderStream
  simp only [List.append_assoc, decU32LE_encU32LE, bindStream_some]

/-- Exact stream-to-value wrapper enforcing **strict trailing-byte rejection** (`rest = []`). -/
def requireNoTrailing {α : Type u} (res : Option (α × List UInt8)) : Option α :=
  match res with
  | some (v, []) => some v
  | _ => none

def encodeHeaderBytes (h : RawWarpHeader) : ByteArray :=
  ByteArray.mk (Array.mk (encHeaderStream h))

def decodeHeaderBytes (ba : ByteArray) : Option RawWarpHeader :=
  requireNoTrailing (decHeaderStream ba.data.toList)

/-- **Header Binary Round-Trip Theorem (`header_encode_decode_roundtrip`):**
    Encoding any `RawWarpHeader` to `ByteArray` and decoding it back yields `some h`. -/
theorem header_encode_decode_roundtrip (h : RawWarpHeader) :
    decodeHeaderBytes (encodeHeaderBytes h) = some h := by
  unfold decodeHeaderBytes encodeHeaderBytes requireNoTrailing
  rw [byteArray_mk_toList]
  have hr := decHeaderStream_encHeaderStream h []
  rw [List.append_nil] at hr
  rw [hr]

/-- Complete raw binary wire representation of a `GF2` WARP accumulation step transcript. -/
structure RawWarpStep where
  header : RawWarpHeader
  childWords : List (List Bool)
  foldChallenges : List Bool
  accWord : List Bool
  childEvals : List Bool
  accEval : Bool
  queries : List UInt32
  sumcheckInitClaim : Bool
  sumcheckPolys : List (List Bool)
  sumcheckChallenges : List Bool
  sumcheckTerminalEval : Bool
  powHashValue : UInt64
  powHashBound : UInt64
  deriving DecidableEq, Repr

/-- Length invariant guaranteeing all list lengths fit in `u32` (`< 2^32`). -/
def RawWarpStep.LengthsFitU32 (s : RawWarpStep) : Prop :=
  s.childWords.length < 4294967296 ∧
  (∀ row ∈ s.childWords, row.length < 4294967296) ∧
  s.foldChallenges.length < 4294967296 ∧
  s.accWord.length < 4294967296 ∧
  s.childEvals.length < 4294967296 ∧
  s.queries.length < 4294967296 ∧
  s.sumcheckPolys.length < 4294967296 ∧
  (∀ p ∈ s.sumcheckPolys, p.length < 4294967296) ∧
  s.sumcheckChallenges.length < 4294967296

def encStepStream (s : RawWarpStep) : List UInt8 :=
  encHeaderStream s.header ++
  encList (encList encBool) s.childWords ++
  encList encBool s.foldChallenges ++
  encList encBool s.accWord ++
  encList encBool s.childEvals ++
  encBool s.accEval ++
  encList encU32LE s.queries ++
  encBool s.sumcheckInitClaim ++
  encList (encList encBool) s.sumcheckPolys ++
  encList encBool s.sumcheckChallenges ++
  encBool s.sumcheckTerminalEval ++
  encU64LE s.powHashValue ++
  encU64LE s.powHashBound

def decStepStream (bs : List UInt8) : Option (RawWarpStep × List UInt8) :=
  bindStream (decHeaderStream bs) fun header bs =>
  bindStream (decList (decList decBool) bs) fun childWords bs =>
  bindStream (decList decBool bs) fun foldChallenges bs =>
  bindStream (decList decBool bs) fun accWord bs =>
  bindStream (decList decBool bs) fun childEvals bs =>
  bindStream (decBool bs) fun accEval bs =>
  bindStream (decList decU32LE bs) fun queries bs =>
  bindStream (decBool bs) fun sumcheckInitClaim bs =>
  bindStream (decList (decList decBool) bs) fun sumcheckPolys bs =>
  bindStream (decList decBool bs) fun sumcheckChallenges bs =>
  bindStream (decBool bs) fun sumcheckTerminalEval bs =>
  bindStream (decU64LE bs) fun powHashValue bs =>
  bindStream (decU64LE bs) fun powHashBound bs =>
  some ({ header, childWords, foldChallenges, accWord, childEvals, accEval,
          queries, sumcheckInitClaim, sumcheckPolys, sumcheckChallenges,
          sumcheckTerminalEval, powHashValue, powHashBound }, bs)

theorem decExact_nested_bool :
    ∀ (rows : List (List Bool)) (rest : List UInt8),
      (∀ row ∈ rows, row.length < 4294967296) →
      decExact (decList decBool) rows.length (encExact (encList encBool) rows ++ rest) =
        some (rows, rest)
  | [], _, _ => rfl
  | row :: rows, rest, hlen => by
    simp only [List.length_cons, encExact, List.append_assoc, decExact]
    rw [decList_encList encBool decBool decBool_encBool row (hlen row List.mem_cons_self)]
    dsimp only
    rw [decExact_nested_bool rows rest (fun r hr => hlen r (List.mem_cons_of_mem row hr))]

theorem decList_nested_bool (rows : List (List Bool)) (hlen : rows.length < 4294967296)
    (hrows : ∀ row ∈ rows, row.length < 4294967296) (rest : List UInt8) :
    decList (decList decBool) (encList (encList encBool) rows ++ rest) = some (rows, rest) := by
  unfold decList encList
  rw [List.append_assoc, decU32LE_encU32LE, bindStream_some]
  have hto : (UInt32.ofNat rows.length).toNat = rows.length :=
    UInt32.toNat_ofNat_of_lt hlen
  rw [hto]
  exact decExact_nested_bool rows rest hrows

theorem decStepStream_encStepStream (s : RawWarpStep) (hfit : s.LengthsFitU32)
    (rest : List UInt8) :
    decStepStream (encStepStream s ++ rest) = some (s, rest) := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := hfit
  unfold decStepStream encStepStream
  simp only [List.append_assoc, bindStream_some,
    decHeaderStream_encHeaderStream,
    decList_nested_bool s.childWords h1 h2,
    decList_encList encBool decBool decBool_encBool s.foldChallenges h3,
    decList_encList encBool decBool decBool_encBool s.accWord h4,
    decList_encList encBool decBool decBool_encBool s.childEvals h5,
    decBool_encBool,
    decList_encList encU32LE decU32LE decU32LE_encU32LE s.queries h6,
    decList_nested_bool s.sumcheckPolys h7 h8,
    decList_encList encBool decBool decBool_encBool s.sumcheckChallenges h9,
    decU64LE_encU64LE]

def encodeStepBytes (s : RawWarpStep) : ByteArray :=
  ByteArray.mk (Array.mk (encStepStream s))

def decodeStepBytes (ba : ByteArray) : Option RawWarpStep :=
  requireNoTrailing (decStepStream ba.data.toList)

/-- **Full `RawWarpStep` Binary Round-Trip Theorem (`step_encode_decode_roundtrip`):**
    Encoding any `RawWarpStep` (with `u32`-bounded list lengths) to `ByteArray` and
    decoding it back returns `some s`. -/
theorem step_encode_decode_roundtrip (s : RawWarpStep) (hfit : s.LengthsFitU32) :
    decodeStepBytes (encodeStepBytes s) = some s := by
  unfold decodeStepBytes encodeStepBytes requireNoTrailing
  rw [byteArray_mk_toList]
  have hr := decStepStream_encStepStream s hfit []
  rw [List.append_nil] at hr
  rw [hr]

/-- **Strict Trailing-Byte Rejection Theorem (`trailing_byte_rejected`):**
    Appending ANY non-empty byte suffix `extra ≠ []` to `encodeStepBytes s` causes
    `decodeStepBytes` to reject (`none`)! -/
theorem trailing_byte_rejected (s : RawWarpStep) (hfit : s.LengthsFitU32)
    (extra : List UInt8) (hne : extra ≠ []) :
    decodeStepBytes (ByteArray.mk (Array.mk (encStepStream s ++ extra))) = none := by
  unfold decodeStepBytes requireNoTrailing
  rw [byteArray_mk_toList]
  rw [decStepStream_encStepStream s hfit extra]
  cases extra with
  | nil => exact False.elim (hne rfl)
  | cons _ _ => rfl

/-! ## 3. Bridge from Raw `ByteArray` Directly to Verified `WarpLean.verifyWarpStep` -/

/-- Total list lookup with default fallback (only called after exact length validation). -/
def getOrDefault {α : Type u} (d : α) : List α → Nat → α
  | [], _ => d
  | a :: _, 0 => a
  | _ :: xs, n + 1 => getOrDefault d xs n

/-- Check all list lengths and bounds of a decoded `RawWarpStep` against its header
    (including magic `"WRP1"`, version `1`, and every query `< blockLen`), then construct
    the typed `WarpStepTranscript GF2 p`. -/
def rawStepToTranscript (s : RawWarpStep) :
    Option (Σ p : WarpStepParams, WarpStepTranscript GF2 p) :=
  let p := s.header.toParams
  if hmagic : s.header.magic = warpMagic ∧ s.header.version = warpVersion ∧
      0 < p.blockLen ∧
      s.childWords.length = p.numChildren ∧
      s.childWords.all (fun row => row.length == p.blockLen) ∧
      s.foldChallenges.length = p.numChildren ∧
      s.accWord.length = p.blockLen ∧
      s.childEvals.length = p.numChildren ∧
      s.queries.length = p.numQueries ∧
      s.queries.all (fun q => q.toNat < p.blockLen) ∧
      s.sumcheckPolys.length = p.sumcheckRounds ∧
      s.sumcheckChallenges.length = p.sumcheckRounds then
    have hbl : 0 < p.blockLen := hmagic.2.2.1
    let tr : WarpStepTranscript GF2 p := {
      childWords := fun j i => getOrDefault false (getOrDefault [] s.childWords j.val) i.val
      foldChallenges := fun j => getOrDefault false s.foldChallenges j.val
      accWord := fun i => getOrDefault false s.accWord i.val
      childEvals := fun j => getOrDefault false s.childEvals j.val
      accEval := s.accEval
      queries := fun idx =>
        let qv := (getOrDefault 0 s.queries idx.val).toNat
        if hlt : qv < p.blockLen then ⟨qv, hlt⟩ else ⟨0, hbl⟩
      sumcheckInitClaim := s.sumcheckInitClaim
      sumcheckPolys := fun r => getOrDefault [] s.sumcheckPolys r.val
      sumcheckChallenges := fun r => getOrDefault false s.sumcheckChallenges r.val
      sumcheckTerminalEval := s.sumcheckTerminalEval
      powHashValue := s.powHashValue.toNat
      powHashBound := s.powHashBound.toNat
    }
    some ⟨p, tr⟩
  else none

/-- Stream-level verifier (100% kernel-reducible on `List UInt8`). -/
def verifyRawStream (bs : List UInt8) : Bool :=
  match requireNoTrailing (decStepStream bs) with
  | none => false
  | some s =>
    match rawStepToTranscript s with
    | none => false
    | some ⟨p, tr⟩ => verifyWarpStep p tr

/-- **End-to-End Raw Wire Verifier (`verifyRawWireBytes`):**
    Decodes raw little-endian bytes (`ByteArray`) with strict magic/version/dimension/trailing-byte
    checks and runs the kernel-verified `WarpLean.verifyWarpStep`! -/
def verifyRawWireBytes (ba : ByteArray) : Bool :=
  verifyRawStream ba.data.toList

/-- **Soundness Theorem for Raw Wire Verifier (`verifyRawWireBytes_sound`):**
    Whenever `verifyRawWireBytes ba = true`, `ba` decodes strictly (zero trailing bytes) to a
    canonical `RawWarpStep` whose typed transcript `(p, tr)` passes `verifyWarpStep p tr = true`
    — thereby inheriting ALL mathematical soundness guarantees of `verifyWarpStep_sound`
    (`warp_soundness_dichotomy`, `sumcheck_union_bound`, linear claim consistency, PoW bound)! -/
theorem verifyRawWireBytes_sound (ba : ByteArray) (hok : verifyRawWireBytes ba = true) :
    ∃ (s : RawWarpStep) (p : WarpStepParams) (tr : WarpStepTranscript GF2 p),
      decodeStepBytes ba = some s ∧
      rawStepToTranscript s = some ⟨p, tr⟩ ∧
      verifyWarpStep p tr = true ∧
      passesSpotCheck tr.childWords tr.foldChallenges tr.accWord tr.queries ∧
      (2 * p.deciderErr < p.minDist ∧
        p.deciderErr + p.spotThresh ≤ p.minDist ∧
        p.spotThresh ≤ p.blockLen) := by
  unfold verifyRawWireBytes verifyRawStream at hok
  unfold decodeStepBytes
  cases hdec : requireNoTrailing (decStepStream ba.data.toList) with
  | none => rw [hdec] at hok; contradiction
  | some s =>
    rw [hdec] at hok
    dsimp only at hok
    cases htr : rawStepToTranscript s with
    | none => rw [htr] at hok; contradiction
    | some ptr =>
      rcases ptr with ⟨p, tr⟩
      rw [htr] at hok
      dsimp only at hok
      have hsnd := verifyWarpStep_sound p tr hok
      exact ⟨s, p, tr, rfl, htr, hok, hsnd.2.1, hsnd.1⟩

/-! ## 4. Canonical Wire Sample & Kernel-Checked Smoke Theorems -/

def canonicalSampleHeader : RawWarpHeader where
  magic := warpMagic
  version := warpVersion
  blockLen := 8
  minDist := 4
  deciderErr := 1
  spotThresh := 3
  numChildren := 2
  numQueries := 3
  sumcheckRounds := 2
  sumcheckDeg := 2
  grindBits := 2

/-- Canonical valid `RawWarpStep` matching `SmokeTests.sampleValidTranscript` & Rust `gf2_lean_direct`. -/
def canonicalSampleStep : RawWarpStep where
  header := canonicalSampleHeader
  childWords := [[true, false, true, false, true, false, true, false],
                 [true, true, true, true, false, false, false, false]]
  foldChallenges := [true, true]
  accWord := [false, true, false, true, true, false, true, false]
  childEvals := [true, false]
  accEval := true
  queries := [0, 3, 6]
  sumcheckInitClaim := false
  sumcheckPolys := [[true, true, true], [true, false, true]]
  sumcheckChallenges := [true, false]
  sumcheckTerminalEval := true
  powHashValue := 3
  powHashBound := 16

theorem canonicalSampleStep_fits : canonicalSampleStep.LengthsFitU32 := by
  unfold RawWarpStep.LengthsFitU32 canonicalSampleStep
  decide

/-- Kernel-checked smoke test 1: canonical encoded wire bytes pass `verifyRawWireBytes = true`. -/
theorem raw_wire_valid_passes :
    verifyRawWireBytes (encodeStepBytes canonicalSampleStep) = true := by
  unfold verifyRawWireBytes encodeStepBytes verifyRawStream
  rw [byteArray_mk_toList]
  have hr := decStepStream_encStepStream canonicalSampleStep canonicalSampleStep_fits []
  rw [List.append_nil] at hr
  rw [hr]
  decide

/-- Kernel-checked smoke test 2: appending a single trailing byte `0x00` is rejected! -/
theorem raw_wire_trailing_byte_fails :
    verifyRawWireBytes (ByteArray.mk (Array.mk (encStepStream canonicalSampleStep ++ [0]))) = false := by
  unfold verifyRawWireBytes verifyRawStream
  rw [byteArray_mk_toList]
  rw [decStepStream_encStepStream canonicalSampleStep canonicalSampleStep_fits [0]]
  rfl

/-- Kernel-checked smoke test 3: corrupting magic word is rejected! -/
theorem raw_wire_corrupt_magic_fails :
    verifyRawWireBytes (encodeStepBytes
      { canonicalSampleStep with header := { canonicalSampleHeader with magic := 0xDEADBEEF } }) =
      false := by
  let badStep := { canonicalSampleStep with header := { canonicalSampleHeader with magic := 0xDEADBEEF } }
  have hfit : badStep.LengthsFitU32 := canonicalSampleStep_fits
  unfold verifyRawWireBytes encodeStepBytes verifyRawStream
  rw [byteArray_mk_toList]
  have hr := decStepStream_encStepStream badStep hfit []
  rw [List.append_nil] at hr
  rw [hr]
  decide

end WarpLean.RawByteVerifier
