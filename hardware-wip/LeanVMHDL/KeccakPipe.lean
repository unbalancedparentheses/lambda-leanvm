import LambdaHDL.Core.Type
import LambdaHDL.Core.Expr
import LambdaHDL.Core.Module
import LambdaHDL.Core.Builder

/-!
# `LeanVMHDL.KeccakPipe` — Keccak-$f[1600]$ Round, M5–M16 `K=3` Witness Tap & M16 Merkle Absorber

Clean-sheet `lambda-hdl` hardware RTL for standard 24-round Ethereum Keccak-$f[1600]$:
- **`KeccakRoundStage`**: Single-cycle combinational+registered Keccak-$f[1600]$ round (`theta` +
  0-gate wire-only `rho`/`pi` + `chi` + `iota`), instantiable 24× for `1 perm/cycle` or iteratively.
- **`KeccakK3WitnessCore` (M5–M16 Sync)**: 24-round iterative Keccak-$f[1600]$ core with **`K=3` sparse
  witness checkpoint tap** (`tap_en` fires on `round % 3 == 0` -> `r ∈ {0,3,6,9,12,15,18,21}`, matching
  `leanvm-cpu-turbo`'s `WITNESS_K=3` `~3×` witness RAM reduction!).
- **`MerkleLeafAbsorber` (M16 Sync)**: Branchless specialized Merkle leaf input formatter supporting:
  - `mode = 0`: **`rw56_pad8`** (L0 `leanXMSS` leaf/rec: 7 `u64` words = 56 bytes + Ethereum Keccak-256 `0x01 .. 0x80` pad)
  - `mode = 1`: **`rw32_pad0`** (WHIR `L1..L4`: 4 `u64` words = 32 bytes + Ethereum Keccak-256 `0x01 .. 0x80` pad)
-/

namespace LeanVMHDL.KeccakPipe

open LambdaHDL HExpr LambdaHDL.Builder

local instance {w : Nat} : Inhabited (HExpr (.bv w)) := ⟨.litBV (BitVec.ofNat w 0)⟩

/-! ## Exact Standard Ethereum Keccak-$f[1600]$ Constants -/

/-- Standard 24 Keccak-$f[1600]$ round constants `RC[0..23]`. -/
def keccakRC : Array (BitVec 64) := #[
  0x0000000000000001#64, 0x0000000000008082#64, 0x800000000000808A#64, 0x8000000080008000#64,
  0x000000000000808B#64, 0x0000000080000001#64, 0x8000000080008081#64, 0x8000000000008009#64,
  0x000000000000008A#64, 0x0000000000000088#64, 0x0000000080008009#64, 0x000000008000000A#64,
  0x000000008000808B#64, 0x800000000000008B#64, 0x8000000000008089#64, 0x8000000000008003#64,
  0x8000000000008002#64, 0x8000000000000080#64, 0x000000000000800A#64, 0x800000008000000A#64,
  0x8000000080008081#64, 0x8000000000008080#64, 0x0000000080000001#64, 0x8000000080008008#64
]

/-- Inverse `pi` + `rho` table: for destination lane `dst ∈ 0..24`, `(src, rot)` such that
    `B[dst] = rotl64(A'[src], rot)` (pure wire rewiring in FPGA/ASIC = 0 LUTs!). -/
def invPiRho : Array (Nat × Nat) := #[
  (0, 0),   (6, 44),  (12, 43), (18, 21), (24, 14),
  (3, 28),  (9, 20),  (10, 3),  (16, 45), (22, 61),
  (1, 1),   (7, 6),   (13, 25), (19, 8),  (20, 18),
  (4, 27),  (5, 36),  (11, 10), (17, 15), (23, 56),
  (2, 62),  (8, 55),  (14, 39), (15, 41), (21, 2)
]

/-! ## Pure Lean Keccak-$f[1600]$ Spec (Verified Against Ethereum Keccak-256) -/

def rotl64Spec (x : BitVec 64) (r : Nat) : BitVec 64 :=
  if r % 64 == 0 then x else (x <<< (r % 64)) ||| (x >>> (64 - (r % 64)))

def keccakRoundSpec (s : Array (BitVec 64)) (rc : BitVec 64) : Array (BitVec 64) :=
  -- Theta
  let c : Array (BitVec 64) := Array.ofFn (n := 5) fun x =>
    s[x.val]! ^^^ s[x.val + 5]! ^^^ s[x.val + 10]! ^^^ s[x.val + 15]! ^^^ s[x.val + 20]!
  let d : Array (BitVec 64) := Array.ofFn (n := 5) fun x =>
    c[(x.val + 4) % 5]! ^^^ rotl64Spec c[(x.val + 1) % 5]! 1
  let a' : Array (BitVec 64) := Array.ofFn (n := 25) fun i =>
    s[i.val]! ^^^ d[i.val % 5]!
  -- Rho + Pi
  let b : Array (BitVec 64) := Array.ofFn (n := 25) fun dst =>
    let (src, rot) := invPiRho[dst.val]!
    rotl64Spec a'[src]! rot
  -- Chi + Iota
  Array.ofFn (n := 25) fun i =>
    let y := i.val / 5
    let x := i.val % 5
    let v := b[i.val]! ^^^ ((~~~b[y * 5 + ((x + 1) % 5)]!) &&& b[y * 5 + ((x + 2) % 5)]!)
    if i.val == 0 then v ^^^ rc else v

def keccakF1600Spec (init : Array (BitVec 64)) : Array (BitVec 64) :=
  keccakRC.foldl keccakRoundSpec init

/-! ## Deeply-Embedded `lambda-hdl` Wire-DAG Keccak Round -/

/-- Pure 0-gate wire rotation of a 64-bit signal by constant `r` bits (`bvCat` of slices). -/
def rotl64Wire (x : HExpr (.bv 64)) (r : Nat) : HExpr (.bv 64) :=
  let k := r % 64
  if hk : k = 0 then x
  else
    let loPart := HExpr.bvSlice x (64 - k) k
    let hiPart := HExpr.bvSlice x 0 (64 - k)
    -- `hiPart` has width `64 - k`, `loPart` has width `k`; their concatenation is `64` bits!
    have hEq : (64 - k) + k = 64 := by omega
    hEq ▸ (hiPart ++ loPart)

/-- Single Keccak-$f[1600]$ round over 25 `bv 64` lane expressions in `ModuleM`. -/
def keccakRoundDAG (pfx : String) (s : Array (HExpr (.bv 64))) (rc : HExpr (.bv 64)) :
    ModuleM (Array (HExpr (.bv 64))) := do
  -- 1. Theta column parities C[0..4] and D[0..4]
  let mut c : Array (HExpr (.bv 64)) := #[]
  for x in [:5] do
    let cx ← wire s!"{pfx}_c{x}"
      (s[x]! ^^^ s[x + 5]! ^^^ s[x + 10]! ^^^ s[x + 15]! ^^^ s[x + 20]!)
    c := c.push cx
  let mut d : Array (HExpr (.bv 64)) := #[]
  for x in [:5] do
    let dx ← wire s!"{pfx}_d{x}" (c[(x + 4) % 5]! ^^^ rotl64Wire c[(x + 1) % 5]! 1)
    d := d.push dx
  -- 2. Theta XOR + zero-gate Rho/Pi permutation -> B[0..24]
  let mut a' : Array (HExpr (.bv 64)) := #[]
  for i in [:25] do
    let ai ← wire s!"{pfx}_a{i}" (s[i]! ^^^ d[i % 5]!)
    a' := a'.push ai
  let mut b : Array (HExpr (.bv 64)) := #[]
  for dst in [:25] do
    let (src, rot) := invPiRho[dst]!
    let bi ← wire s!"{pfx}_b{dst}" (rotl64Wire a'[src]! rot)
    b := b.push bi
  -- 3. Chi + Iota -> Out[0..24]
  let mut out : Array (HExpr (.bv 64)) := #[]
  for i in [:25] do
    let y := i / 5
    let x := i % 5
    let chi := b[i]! ^^^ ((~~~b[y * 5 + ((x + 1) % 5)]!) &&& b[y * 5 + ((x + 2) % 5)]!)
    let oi ← wire s!"{pfx}_o{i}" (if i == 0 then chi ^^^ rc else chi)
    out := out.push oi
  return out

/-! ## Synthesizable `HModule`s -/

/-- **Unit 3a: `KeccakRoundStage`** — 1-cycle pipelined Keccak-$f[1600]$ round stage (`~2,560 LUT6`,
    0-gate `rho`/`pi`). Takes `Vec 25 (bv 64)` state + 64-bit round constant -> next `Vec 25 (bv 64)`. -/
def keccakRoundStageMod : HModule :=
  buildModule "KeccakRoundStage" do
    let stateIn ← input "state_in" (.vec 25 (.bv 64))
    let rcIn    ← inputBV "rc" 64
    let inLanes : Array (HExpr (.bv 64)) := Array.ofFn (n := 25) fun i => .vecGet stateIn i
    let nxtLanes ← keccakRoundDAG "r" inLanes rcIn
    let stReg ← regVec "state_r" 25 (.bv 64)
    alwaysRule "latch_round" do
      assignVec stReg (.vecLit fun i => nxtLanes[i.val]!)
    output "state_out" stReg.val

/-- **Unit 3b (M5–M16 Sync): `KeccakK3WitnessCore`** — 24-round iterative Keccak-$f[1600]$ core with
    **`K=3` sparse witness checkpoint tap** (`tap_en` pulses on `round ∈ {0,3,6,9,12,15,18,21}` ->
    `~3×` less witness BRAM/HBM traffic, matching `leanvm-cpu-turbo`'s `WITNESS_K=3`!). -/
def keccakK3WitnessCoreMod : HModule :=
  buildModule "KeccakK3WitnessCore" do
    let start   ← inputBit "start"
    let stateIn ← input "state_in" (.vec 25 (.bv 64))

    let busy    ← reg (ty := .bit) "busy_r" false
    let rnd     ← reg (ty := .bv 5) "round_idx" 0#5
    let stateR  ← regVec "state" 25 (.bv 64)
    let doneR   ← reg (ty := .bit) "done_r" false

    -- 24-entry round-constant mux lookup
    let rcCases : List (HExpr .bit × HExpr (.bv 64)) :=
      (List.range 24).map fun i => (rnd.val === .litBV (BitVec.ofNat 5 i), .litBV keccakRC[i]!)
    let curRC ← wire "cur_rc" (HExpr.priorityMux rcCases (.litBV 0#64))

    let curLanes : Array (HExpr (.bv 64)) := Array.ofFn (n := 25) fun i => stateR.get i
    let nxtLanes ← keccakRoundDAG "k3" curLanes curRC

    -- K=3 checkpoint tap enable: true at rounds 0, 3, 6, 9, 12, 15, 18, 21 while busy!
    let isK3Tap ← wire "is_k3_tap"
      (busy.val &&& (
        (rnd.val === .litBV 0#5) ||| (rnd.val === .litBV 3#5) |||
        (rnd.val === .litBV 6#5) ||| (rnd.val === .litBV 9#5) |||
        (rnd.val === .litBV 12#5) ||| (rnd.val === .litBV 15#5) |||
        (rnd.val === .litBV 18#5) ||| (rnd.val === .litBV 21#5)))
    let isLast ← wire "is_last" (rnd.val === .litBV 23#5)

    whenRule "rule_start" (start &&& ~~~busy.val) do
      busy   <== .litBit true
      rnd    <== .litBV 0#5
      doneR  <== .litBit false
      assignVec stateR stateIn

    whenRule "rule_step_mid" (busy.val &&& ~~~isLast) do
      rnd    <== (rnd.val + .litBV 1#5)
      doneR  <== .litBit false
      assignVec stateR (.vecLit fun i => nxtLanes[i.val]!)

    whenRule "rule_step_finish" (busy.val &&& isLast) do
      busy   <== .litBit false
      rnd    <== .litBV 0#5
      doneR  <== .litBit true
      assignVec stateR (.vecLit fun i => nxtLanes[i.val]!)

    whenRule "rule_clear_done" (~~~busy.val &&& ~~~start &&& doneR.val) do
      doneR  <== .litBit false

    -- Formal safety invariant: round index is always < 24!
    assertProp "round_in_bounds" (HExpr.bvUlt rnd.val (.litBV 24#5)) "Keccak round index must stay < 24"
    coverProp "cover_k3_tap"  isK3Tap   "K=3 witness tap fires during permutation"
    coverProp "cover_k3_done" doneR.val "24-round Keccak permutation reaches done"

    output "busy" busy.val
    output "done" doneR.val
    output "tap_en" isK3Tap
    output "tap_round" rnd.val
    output "state_out" stateR.val

/-- **Unit 3c (M16 Sync): `MerkleLeafAbsorber`** — Branchless specialized Merkle leaf absorber
    matching M16 `hash_leaves_x8_rw56_pad8` (`mode=0`: 56B L0 `leanXMSS` leaf/rec) and
    `hash_leaves_x8_rw32_pad0` (`mode=1`: 32B WHIR `L1..L4`), producing the exact 1600-bit
    Ethereum Keccak-256 initial sponge state (rate = 17 lanes = 136 bytes, `0x01` domain + `0x80` at byte 135). -/
def merkleLeafAbsorberMod : HModule :=
  buildModule "MerkleLeafAbsorber" do
    let modeRw32 ← inputBit "mode_rw32"
    let w0 ← inputBV "w0" 64
    let w1 ← inputBV "w1" 64
    let w2 ← inputBV "w2" 64
    let w3 ← inputBV "w3" 64
    let w4 ← inputBV "w4" 64
    let w5 ← inputBV "w5" 64
    let w6 ← inputBV "w6" 64

    -- In `mode_rw32 = 1` (32 bytes = 4 lanes): lanes 0..3 = w0..w3, lane 4 = 0x01, lanes 5..15 = 0, lane 16 = 0x8000..00
    -- In `mode_rw32 = 0` (56 bytes = 7 lanes): lanes 0..6 = w0..w6, lane 7 = 0x01, lanes 8..15 = 0, lane 16 = 0x8000..00
    let l4 ← wire "lane4" (.mux modeRw32 (.litBV 0x0000000000000001#64) w4)
    let l5 ← wire "lane5" (.mux modeRw32 (.litBV 0#64) w5)
    let l6 ← wire "lane6" (.mux modeRw32 (.litBV 0#64) w6)
    let l7 ← wire "lane7" (.mux modeRw32 (.litBV 0#64) (.litBV 0x0000000000000001#64))

    let sponge : HExpr (.vec 25 (.bv 64)) := .vecLit fun i =>
      match i.val with
      | 0  => w0
      | 1  => w1
      | 2  => w2
      | 3  => w3
      | 4  => l4
      | 5  => l5
      | 6  => l6
      | 7  => l7
      | 16 => .litBV 0x8000000000000000#64
      | _  => .litBV 0#64
    output "sponge_init" sponge

/-- **Unit 3d (M16 Sync): `MerkleLeafHashCore`** — End-to-end branchless Merkle leaf hasher composing
    `MerkleLeafAbsorber` (`mode_rw32=0`: L0 `rw56_pad8`; `mode_rw32=1`: WHIR `L1..L4` `rw32_pad0`)
    directly into `KeccakK3WitnessCore` (24-round Ethereum Keccak-$f[1600]$ + `K=3` witness taps).
    Accepts 7 `u64` input words + `mode_rw32` + `start`, outputs exact 256-bit digest (`digest0..3`)! -/
def merkleLeafHashCoreMod : HModule :=
  buildModule "MerkleLeafHashCore" do
    let start    ← inputBit "start"
    let modeRw32 ← inputBit "mode_rw32"
    let w0 ← inputBV "w0" 64
    let w1 ← inputBV "w1" 64
    let w2 ← inputBV "w2" 64
    let w3 ← inputBV "w3" 64
    let w4 ← inputBV "w4" 64
    let w5 ← inputBV "w5" 64
    let w6 ← inputBV "w6" 64

    let l4 ← wire "abs_l4" (.mux modeRw32 (.litBV 0x0000000000000001#64) w4)
    let l5 ← wire "abs_l5" (.mux modeRw32 (.litBV 0#64) w5)
    let l6 ← wire "abs_l6" (.mux modeRw32 (.litBV 0#64) w6)
    let l7 ← wire "abs_l7" (.mux modeRw32 (.litBV 0#64) (.litBV 0x0000000000000001#64))

    let spongeInit : HExpr (.vec 25 (.bv 64)) := .vecLit fun i =>
      match i.val with
      | 0  => w0
      | 1  => w1
      | 2  => w2
      | 3  => w3
      | 4  => l4
      | 5  => l5
      | 6  => l6
      | 7  => l7
      | 16 => .litBV 0x8000000000000000#64
      | _  => .litBV 0#64

    let uCore ← submod "u_k3_core" keccakK3WitnessCoreMod [
      { portName := "start",    ty := .bit,              expr := start },
      { portName := "state_in", ty := .vec 25 (.bv 64),  expr := spongeInit }
    ]

    let stOut := uCore.out "state_out" (.vec 25 (.bv 64))
    output "busy"      (uCore.out "busy" .bit)
    output "done"      (uCore.out "done" .bit)
    output "tap_en"    (uCore.out "tap_en" .bit)
    output "tap_round" (uCore.out "tap_round" (.bv 5))
    output "digest0"   (.vecGet stOut ⟨0, by omega⟩)
    output "digest1"   (.vecGet stOut ⟨1, by omega⟩)
    output "digest2"   (.vecGet stOut ⟨2, by omega⟩)
    output "digest3"   (.vecGet stOut ⟨3, by omega⟩)

def keccakRoundStageDesign : HDesign := { top := "KeccakRoundStage", modules := [keccakRoundStageMod] }
def keccakK3WitnessDesign : HDesign := { top := "KeccakK3WitnessCore", modules := [keccakK3WitnessCoreMod] }
def merkleLeafAbsorberDesign : HDesign := { top := "MerkleLeafAbsorber", modules := [merkleLeafAbsorberMod] }
def merkleLeafHashCoreDesign : HDesign :=
  { top := "MerkleLeafHashCore", modules := [keccakK3WitnessCoreMod, merkleLeafHashCoreMod] }

/-- Pure spec for `MerkleLeafHashCore`: computes exact 256-bit Ethereum Keccak-256 digest of
    either 32 bytes (`modeRw32 = true`) or 56 bytes (`modeRw32 = false`). -/
def merkleLeafHashSpec (modeRw32 : Bool) (w0 w1 w2 w3 w4 w5 w6 : BitVec 64) :
    BitVec 64 × BitVec 64 × BitVec 64 × BitVec 64 :=
  let sponge : Array (BitVec 64) := Array.ofFn (n := 25) fun i =>
    match i.val with
    | 0  => w0
    | 1  => w1
    | 2  => w2
    | 3  => w3
    | 4  => if modeRw32 then 0x0000000000000001#64 else w4
    | 5  => if modeRw32 then 0#64 else w5
    | 6  => if modeRw32 then 0#64 else w6
    | 7  => if modeRw32 then 0#64 else 0x0000000000000001#64
    | 16 => 0x8000000000000000#64
    | _  => 0#64
  let out := keccakF1600Spec sponge
  (out[0]!, out[1]!, out[2]!, out[3]!)

/-! ## Pure Lean Kernel-Checked Ethereum Keccak-256 Proof (`0` `sorry`) -/

/-- Exact Ethereum Keccak-256("") = `c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470`
    (little-endian lanes 0..3) proved by Lean's kernel! -/
theorem ethereum_keccak256_empty :
    let emptySponge : Array (BitVec 64) := Array.ofFn (n := 25) fun i =>
      if i.val == 0 then 0x0000000000000001#64
      else if i.val == 16 then 0x8000000000000000#64
      else 0#64
    let out := keccakF1600Spec emptySponge
    out[0]! = 0x3C23F7860146D2C5#64 ∧
    out[1]! = 0xC003C7DCB27D7E92#64 ∧
    out[2]! = 0x3B2782CA53B600E5#64 ∧
    out[3]! = 0x70A4855D04D8FA7B#64 := by decide

end LeanVMHDL.KeccakPipe
