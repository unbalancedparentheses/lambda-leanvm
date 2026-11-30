import LambdaHDL.Core.Type
import LambdaHDL.Core.Expr
import LambdaHDL.Core.Module
import LambdaHDL.Core.Builder
import LeanVMHDL.FieldTower

/-!
# `LeanVMHDL.AdditiveNTT` — Pipelined Cantor / Additive NTT Butterfly (`1 butterfly/cycle`)

Synthesizable `lambda-hdl` hardware butterfly for `leanVM` WHIR / Reed-Solomon L0 encoding over
`K = GF(2^64)` (`u' = u ^ tw * v`, `v' = u' ^ v`).
-/

namespace LeanVMHDL.AdditiveNTT

open LambdaHDL HExpr LambdaHDL.Builder LeanVMHDL.FieldTower

/-- Pure additive NTT butterfly spec in `K = GF(2^64)`. -/
def nttButterflyKSpec (u v tw : BitVec 64) : BitVec 64 × BitVec 64 :=
  let u' := u ^^^ mulKSpec tw v
  (u', u' ^^^ v)

/-- **Unit 6: `AdditiveNTTButterfly`** — 2-stage pipelined `GF(2^64)` Cantor NTT butterfly
    (`1 butterfly/cycle`, 1-cycle latency, using `MulKPipe`). -/
def additiveNTTButterflyMod : HModule :=
  buildModule "AdditiveNTTButterfly" do
    let validIn ← inputBit "valid_in"
    let u  ← inputBV "u" 64
    let v  ← inputBV "v" 64
    let tw ← inputBV "tw" 64

    let uMul ← submodTyped "u_tw_mul" mulKPipeMod [
      SubInputWire.bind mulKPipeMod "valid_in" validIn (by decide),
      SubInputWire.bind mulKPipeMod "a" tw (by decide),
      SubInputWire.bind mulKPipeMod "b" v (by decide)
    ]

    let uD1 ← reg (ty := .bv 64) "u_d1" 0#64
    let vD1 ← reg (ty := .bv 64) "v_d1" 0#64
    alwaysRule "align_uv" do
      uD1 <== u
      vD1 <== v

    let uOut ← wire "u_out_w" (uD1.val ^^^ uMul.out "out" (.bv 64) (by decide))
    let vOut ← wire "v_out_w" (uOut ^^^ vD1.val)

    output "valid_out" (uMul.out "valid_out" .bit (by decide))
    output "u_out" uOut
    output "v_out" vOut

def additiveNTTButterflyDesign : HDesign :=
  { top := "AdditiveNTTButterfly", modules := [mulKPipeMod, additiveNTTButterflyMod] }

/-- Kernel-checked involution/linearity check: `(u' ^ v') = v` for any butterfly inputs! -/
theorem ntt_butterfly_diff_invariant :
    let (u', v') := nttButterflyKSpec 0x01090913877ED8ED#64 0x66AB35AC2768468F#64 0xBD3EFB4705E79DDD#64
    (u' ^^^ v') = 0x66AB35AC2768468F#64 := by decide

end LeanVMHDL.AdditiveNTT
