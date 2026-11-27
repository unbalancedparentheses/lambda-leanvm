import WarpLean.RawByteVerifier

/-!
# Native Executable Raw-Byte WARP Verifier (`lake exe warp_verify_raw`)

Supports:
- `lake exe warp_verify_raw --self-test` (or no args):
  1. Encodes canonical `RawWarpStep` → `ByteArray`, checks exact round-trip decoding,
  2. Runs kernel-proved `verifyRawWireBytes` on the valid wire payload (`true`),
  3. Verifies 1-bit wire corruption rejection on EVERY logical field + trailing byte + truncation,
  4. Verifies canonical 32-byte `RawE256` limb binary round-trip + 1-bit flip detection.
- `lake exe warp_verify_raw <file.bin>`:
  Reads raw bytes via `IO.FS.readBinFile` and verifies via `verifyRawWireBytes`
  (exit `0` on ACCEPT, exit `1` on REJECT).
-/

open WarpLean.RawByteVerifier

def flipByte (ba : ByteArray) (idx : Nat) (mask : UInt8) : ByteArray :=
  if idx < ba.size then
    ba.set! idx (ba.get! idx ^^^ mask)
  else ba

def runSelfTest : IO UInt32 := do
  let step := canonicalSampleStep
  let wire := encodeStepBytes step
  IO.println s!"=== WarpLean Raw-Byte Verifier Self-Test ({wire.size} bytes) ==="

  let mut checks : List (String × Bool) := []

  -- 1. Exact encode → decode round-trip
  let rtOk := decodeStepBytes wire == some step
  checks := checks ++ [("roundtrip/step_exact", rtOk)]

  -- 2. Valid wire payload passes kernel-verified verifier
  let validOk := verifyRawWireBytes wire == true
  checks := checks ++ [("verify/valid_wire", validOk)]

  -- 3. Trailing-byte rejection
  let trailing := ByteArray.mk (wire.data.push 0x00)
  checks := checks ++ [("reject/trailing_byte", verifyRawWireBytes trailing == false)]

  -- 4. Truncation rejection
  let truncated := ByteArray.mk (wire.data.pop)
  checks := checks ++ [("reject/truncated_byte", verifyRawWireBytes truncated == false)]

  -- 5. Systematic 1-bit wire corruption across EVERY field in the binary frame:
  -- Header (44 bytes: magic@0, version@4, blockLen@8, minDist@12, deciderErr@16,
  --         spotThresh@20, numChildren@24, numQueries@28, scRounds@32, scDeg@36, grindBits@40)
  checks := checks ++ [
    ("corrupt/magic_bit0", verifyRawWireBytes (flipByte wire 0 0x01) == false),
    ("corrupt/version_bit0", verifyRawWireBytes (flipByte wire 4 0x01) == false),
    ("corrupt/blockLen_bit0", verifyRawWireBytes (flipByte wire 8 0x01) == false),
    ("corrupt/minDist_bit2", verifyRawWireBytes (flipByte wire 12 0x04) == false),
    ("corrupt/deciderErr_bit1", verifyRawWireBytes (flipByte wire 16 0x02) == false),
    ("corrupt/spotThresh_bit2", verifyRawWireBytes (flipByte wire 20 0x04) == false),
    ("corrupt/numChildren_bit0", verifyRawWireBytes (flipByte wire 24 0x01) == false),
    ("corrupt/numQueries_bit0", verifyRawWireBytes (flipByte wire 28 0x01) == false),
    ("corrupt/scRounds_bit0", verifyRawWireBytes (flipByte wire 32 0x01) == false),
    ("corrupt/scDeg_bit1", verifyRawWireBytes (flipByte wire 36 0x02) == false),
    ("corrupt/grindBits_bit0", verifyRawWireBytes (flipByte wire 40 0x01) == false)
  ]

  -- Semantic payload mutations re-encoded on the wire (spot, sumcheck, claim, pow):
  let badSpot := encodeStepBytes
    { step with accWord := [false, true, false, false, true, false, true, false] }
  let badChild := encodeStepBytes
    { step with childWords := [[false, false, true, false, true, false, true, false],
                               [true, true, true, true, false, false, false, false]] }
  let badFold := encodeStepBytes { step with foldChallenges := [false, true] }
  let badScPoly := encodeStepBytes { step with sumcheckPolys := [[false, true, true], [true, false, true]] }
  let badScClaim := encodeStepBytes { step with sumcheckInitClaim := true }
  let badScTerm := encodeStepBytes { step with sumcheckTerminalEval := false }
  let badEval := encodeStepBytes { step with accEval := false }
  let badPow := encodeStepBytes { step with powHashValue := 5 }
  let badQueryOOB := encodeStepBytes { step with queries := [0, 99, 6] }
  -- Non-canonical bool byte `0x02` inside accEval / bool stream
  let badBoolByte := flipByte wire 52 0x02

  checks := checks ++ [
    ("corrupt/accWord_queried", verifyRawWireBytes badSpot == false),
    ("corrupt/childWord_queried", verifyRawWireBytes badChild == false),
    ("corrupt/foldChallenge", verifyRawWireBytes badFold == false),
    ("corrupt/sumcheckPoly", verifyRawWireBytes badScPoly == false),
    ("corrupt/sumcheckInitClaim", verifyRawWireBytes badScClaim == false),
    ("corrupt/sumcheckTerminal", verifyRawWireBytes badScTerm == false),
    ("corrupt/accEval", verifyRawWireBytes badEval == false),
    ("corrupt/powHashValue", verifyRawWireBytes badPow == false),
    ("corrupt/query_out_of_bounds", verifyRawWireBytes badQueryOOB == false),
    ("corrupt/noncanonical_bool_byte", verifyRawWireBytes badBoolByte == false)
  ]

  -- 6. RawE256 32-byte little-endian limb codec round-trip + flip detection
  let sampleE256 : RawE256 :=
    ⟨0xdb55cbf2a2a54c0f, 0xe6fa5d355f5313f7, 0x7cc32c0026e7e496, 0xb9caebc5e7d93b0e⟩
  let e256Bytes := encRawE256 sampleE256
  let e256Rt := decRawE256 e256Bytes == some (sampleE256, [])
  let e256Len := e256Bytes.length == 32
  let e256Flip :=
    match e256Bytes with
    | b0 :: rest => decRawE256 ((b0 ^^^ 0x01) :: rest) != some (sampleE256, [])
    | [] => false
  checks := checks ++ [
    ("e256/roundtrip_32B", e256Rt && e256Len),
    ("e256/1bit_flip_detected", e256Flip)
  ]

  let mut allOk := true
  let mut passed : Nat := 0
  for (name, ok) in checks do
    if ok then passed := passed + 1 else allOk := false
    let tag := if ok then "PASS" else "FAIL"
    IO.println s!"  [{tag}] {name}"

  if allOk then
    IO.println s!"ALL {passed}/{checks.length} RAW-BYTE VERIFIER CHECKS PASSED!"
    return 0
  else
    IO.eprintln s!"FAILED: only {passed}/{checks.length} raw-byte checks passed!"
    return 1

def main (args : List String) : IO UInt32 := do
  match args with
  | [] => runSelfTest
  | ["--self-test"] => runSelfTest
  | path :: _ =>
    let bytes ← IO.FS.readBinFile path
    if verifyRawWireBytes bytes then
      IO.println s!"[ACCEPT] {path} ({bytes.size} bytes): valid raw WARP step"
      return 0
    else
      IO.eprintln s!"[REJECT] {path} ({bytes.size} bytes): invalid raw WARP step"
      return 1
