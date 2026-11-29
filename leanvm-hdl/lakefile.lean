import Lake
open Lake DSL

package «leanvm-hdl» where
  version := v!"0.2.0"
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

-- Clean-sheet formally verified Lean 4 HDL (zero Sparkle dependency)
require «lambda-hdl» from "../repos/lambda-hdl"

@[default_target]
lean_lib «LeanVMHDL» where
  roots := #[`LeanVMHDL]

lean_exe «leanvm-hdl-gen» where
  root := `LeanVMHDL.Main
