# pipeline-stages

defines the five ordered stages, differential-fuzzing and formal-verification gates, and cross-tier parity checks of an omnicompiled project.

## state

- stage ledger per project: declarative specification (`owl/`), single-source mathematics (`*.sel`), float64 CPU and differential fuzzing suite (`tests/`), native GPU shaders (`Metal` / `CUDA`), fixed-point hardware and formal proofs (`.v` + `yosys`/`z3` reports), and zero-backend browser instrument (`index.html` + `WGSL`)

## capabilities

- **stage 1 — specify first (`owl/`)**: state components, behaviors, and falsifiable invariants synchronously in `owl/product.md` via the lead agent before any sub-agent writes implementation code, following [two-phase-execution](../behaviors/two-phase-execution.md)
- **stage 2 — test & differentially fuzz on cpu**: evaluate `.sel` programs and symbolic derivatives in IEEE `float64` on Mac (`Accelerate`) and Linux (`PORTABLE=1`), holding each to its referee:
  - syntax trees: `10,000` random trees (`40` seeds of `250`) parse back from their printed form unchanged, on every pull request to `sel`
  - derivatives: within `1e-7` of central finite differences [partial: `sel2metal` holds `1e-8`, `omolecule` and `orobotics` `1e-7`; `strataweave` allows `1e-6`]
  - inputs: seeded random parameters and external corpora, not only chosen cases, such as `ofinance`'s `250` or more random decks and `ospice`'s netlists from outside projects
  - domains: `RDKit` for molecules, `ngspice` for circuits, `QuantLib` for prices, `iverilog` for Verilog, `MuJoCo` for robots [partial: `orobotics` never runs `MuJoCo`; it checks dynamics against closed-form equations and only reads MuJoCo's file format]
  - the referees themselves: a planted bug turns each one red
- **stage 3 — simulate on gpu**: compile the same `.sel` AST to Apple Metal (`f32` and `df64`) and NVIDIA CUDA (`f64`, `df64`, `f32`, `cuda-tc`), checking witnesses and tensors differentially against the `float64` CPU referee across the `108` cases of `conformance/suite.json` and the `34` of `adversarial/suite.json`; a case a backend cannot run is refused by name and listed, and `f32` values hold to `1e-5` relative [partial: `sel2metal`'s CI has the `metal-f32` and `webgpu-f32` suite runs but skips them, because its test for a GPU misses the runner's; CUDA is compiled there and never run]
- **stage 4 — prove in silicon (`sel2rtl`)**: lower fixed-point control, filtering, annealing, and on-chip learning programs from `.sel` + sidecars to synthesizable Verilog-2005, proving exhaustive `yosys + z3` emitter equivalence over all register states and `z3` inductive infinite-horizon no-overflow invariants over bounded input streams wherever decidable, and capturing bit-exact hardware traces on physical FPGA silicon [partial: equivalence is unproved for unrolled builds that hold `sin`, `exp`, `expf` or `log` tables, and only the `4x4` annealer has a trace from a physical board]
- **stage 5 — show in browser**: ship a zero-backend static web instrument (`WebGPU WGSL` primary + `WebGL2` / `Web Worker` WASM fallback + `WebXR` where spatial) reaching 60 FPS telemetry with semantic ARIA DOM inspection and a visual hero `README.md` [partial: no CI job fails on a low frame rate; without WebGPU, `omolecule`, `ologic` and `orobotics` fall back to JavaScript on the CPU, not WebGL2 or WASM]
- check that every target gives the same answer for the same program, as [compare-targets](../behaviors/compare-targets.md) says [partial: `tools/compare.py` does this when a person runs it; no compiler's CI runs it, and CUDA and WebGPU have never been compared]
- publish a live cross-tier parity matrix executing shared canonical `.sel` benchmarks across all four target tiers and flagging any numerical, stationarity, or bit-exact drift [not-implemented: automated cross-tier parity dashboard verifying Tier 1 CPU/Metal, Tier 2 CUDA, Tier 3 sel2rtl Verilog, and Tier 4 WebGPU WGSL on shared canonical .sel benchmarks]

## invariants

- a project takes the stages in order, and stages 4 and 5 both follow stage 3
- a project's `owl/` names each stage that does not apply to it, with a reason; a stage it does not name is required [partial: `omolecule`, `ofinance`, `owavefront` and `strataweave` emit no Verilog and do not name stage 4 as inapplicable]
- mathematical models and constitutive laws are authored once in `.sel`; partial derivatives are never hand-written in C++, Metal, CUDA, WGSL, JS, or Verilog [partial: no CI job enforces this across a project; `orobotics` alone looks, for one function name]
- differential fuzzing is required wherever an analytical, cross-backend, or external oracle exists; formal SMT or inductive proof is required wherever state transitions and word bounds are decidable [partial: across backends, CI fuzzes only the verdicts of `200` programs on two CPU builds, Linux and WASM; no random program is compared between Metal, CUDA and WGSL]
- no stage is complete until both its automated referee and its planted-bug falsifier run green in CI: the referee passes, and the same referee fails on the planted bug [partial: `sel2metal`, `sel2rtl` and `ologic` plant bugs in CI; `omolecule`, `ospice`, `owavefront`, `owaveform`, `orobotics` and `ofinance` plant none, and `owavefront`'s tests do not run in CI]
