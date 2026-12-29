# standing-defect-patrol

adaptive token-driven standing order that continuously audits omnicompiled repositories for defects, drift, and spec gaps and routes fixes to model tiers matched to structural criticality.

## state

- ecosystem defect queue: failing CI checks, open pull requests with regressions, `[partial: ...]` or `[not-implemented: ...]` tags in `owl/`, compiler/WGSL plan gaps, and differential oracle discrepancies across `tjamescouch` repositories
- workspace boundary ledger: active agent ownership per repository so parallel external builders (such as Claude working on `ologic`, `strataweave`, `exactus`, or `ofinance`) never suffer git worktree or branch collisions

## capabilities

- **continuous defect discovery**: whenever token capacity is available, scan GitHub Actions runs, open PR check rollups, `owl/` implementation tags, and differential test suites (`suite.json`, `RDKit`, `ngspice`, `MuJoCo`, `QuantLib`, `iverilog`) for concrete defects or compiler deficiencies
- **adaptive criticality routing**:
  - **core spine (`Gemini Carbon (High)` / deep-reasoning tier)**: route compiler-core, symbolic-differentiation, formal-verification, and cross-cutting mathematical defects (`sel`, `sel2metal`, `sel2rtl`, `hf2sel`, solver KKT/VJP soundness, or WGSL `--plan` unknown/scan lowering) to **Carbon**
  - **fringe, UI, docs, and leaf polish (`Gemini Hydrogen` / `Gemini Neon` / fast subagent tiers)**: route leaf workbench ergonomics, CSS/ARIA attributes, hero media, lint/formatting, and isolated preset/test additions to **Hydrogen** or **Neon**
- **non-clashing multi-agent coordination**: check open branches, recent commits, and delegated repo assignments before touching any repository so sibling agents (including Claude) never collide in the same directory or branch
- **known compiler spine deficiency backlog**:
  - `sel2metal` already houses the unified closed WGSL emitter (`src/wgsl_codegen.cpp`, coupled directly to `src/msl_codegen.cpp` and `src/cuda_codegen.cpp` on the 51-op Ranked Tensor SSA IR so AST lowering, VJP autodiff, and buffer live-range reuse stay unified), **except** `--target wgsl --plan` currently refuses targets containing unknowns to solve for or `Scan` recurrences (`[partial]` in `sel2metal/owl/components/shader-codegen.md`), forcing downstream browser apps (`ospice`, `omolecule`, `orobotics`) to emit custom JS/WGSL driver wrappers around `sel2metal ir` [not-implemented: extend sel2metal --target wgsl --plan to emit self-contained Scan and VJP/Adam/L-BFGS step plans]

## invariants

- never touch a repository actively assigned to another external agent without explicit user reassignment
- never merge a pull request whose CI or differential corpus check is red
