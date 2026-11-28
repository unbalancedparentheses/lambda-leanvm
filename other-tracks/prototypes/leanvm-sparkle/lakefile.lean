import Lake
open Lake DSL

package «leanvm-sparkle» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

-- Local Sparkle HDL dependency (Verilean/sparkle, Lean 4.32.1)
require sparkle from "../../repos/sparkle"

@[default_target]
lean_lib «LeanVMSparkle» where
  roots := #[`LeanVMSparkle]
